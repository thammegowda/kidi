#include "kidi/cli/managed_serve.h"
#include "kidi/cli/agent_speech.h"
#include "kidi/cli/options.h"

#include "kidi/checkpoint/config.h"
#include "kidi/checkpoint/hub.h"
#include "kidi/checkpoint/packages.h"
#include "kidi/core/files.h"
#include "kidi/log/log.h"
#include "kidi/agent/chat/transport.h"
#include "kidi/inference/decoder.h"
#include "kidi/server/routes.h"
#include "kidi/tensor/backend.h"

#include <httplib.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace kidi::cli {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr auto POLL_INTERVAL = 100ms;
constexpr auto IDLE_POLL_INTERVAL = 1s;
constexpr auto IDLE_TIMEOUT = 10min;
constexpr auto STATE_NAME = "server.json";
constexpr auto DEFAULT_MODEL = "@google/gemma-4-E2B-it-qat-mobile-transformers";
constexpr auto FULL_MODEL = "@google/gemma-4-E2B-it";

class File {
public:
    explicit File(int fd) : fd_(fd) {}
    ~File() {
        if (fd_ >= 0) close(fd_);
    }
    File(File&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    File(const File&) = delete;
    auto operator=(const File&) -> File& = delete;
    auto get() const -> int { return fd_; }

private:
    int fd_;
};

struct ClientLease {
    core::LockFile file;
    ~ClientLease() {
        if (futimens(file.native_handle(), nullptr) < 0) log::error("cannot record managed server session end");
    }
};

[[noreturn]] auto fail_io(std::string message) -> void {
    throw std::system_error(errno, std::generic_category(), std::move(message));
}

auto open_file(const fs::path& path, int flags) -> File {
    const auto fd = open(path.c_str(), flags | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) fail_io("cannot open " + path.string());
    if (fd >= 3) return File(fd);
    const auto copy = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    const auto error = errno;
    close(fd);
    if (copy < 0) throw std::system_error(error, std::generic_category(), "cannot duplicate descriptor");
    return File(copy);
}

// Lock files coordinate clients and the background server across processes; failing to use one is fatal here.
auto open_lock(const fs::path& path, bool create) -> core::LockFile {
    auto file = core::LockFile::open(path, create);
    if (!file) throw std::runtime_error(file.error().message);
    return std::move(*file);
}

auto try_lock(core::LockFile& file, core::LockFile::Mode mode) -> bool {
    auto locked = file.try_lock(mode);
    if (!locked) throw std::runtime_error("managed server state: " + locked.error().message);
    return *locked;
}

auto unlock(core::LockFile& file) -> void {
    if (auto unlocked = file.unlock(); !unlocked)
        throw std::runtime_error("managed server state: " + unlocked.error().message);
}

auto private_directory(const fs::path& path, bool create) -> bool {
    if (create && mkdir(path.c_str(), 0700) < 0 && errno != EEXIST) fail_io("cannot create " + path.string());
    struct stat status{};
    return lstat(path.c_str(), &status) == 0 && S_ISDIR(status.st_mode) && status.st_uid == geteuid() &&
           (status.st_mode & 0777) == 0700;
}

auto runtime_directory() -> fs::path {
    auto parent = fs::path("/tmp");
    if (const auto* runtime = std::getenv("XDG_RUNTIME_DIR");
        runtime && fs::path(runtime).is_absolute() && private_directory(runtime, false))
        parent = runtime;
    const auto root = parent / ("kidi-agent-" + std::to_string(geteuid()));
    if (!private_directory(root, true)) throw std::runtime_error("not a private directory: " + root.string());
    return root;
}

auto executable() -> fs::path {
#ifdef __APPLE__
    std::uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (_NSGetExecutablePath(path.data(), &size) != 0) throw std::runtime_error("cannot locate kidi executable");
    return fs::canonical(path.c_str());
#else
    return "/proc/self/exe";
#endif
}

auto choose_model(std::string model) -> Result<std::string> {
    if (model.empty()) {
        const checkpoint::Hub hub;
        if (!hub.resolve(DEFAULT_MODEL) && hub.resolve(FULL_MODEL)) return std::string(FULL_MODEL);
        return std::string(DEFAULT_MODEL);
    }
    if (model.starts_with('@')) return model;
    std::error_code ec;
    const auto resolved = fs::canonical(model, ec);
    if (ec) return std::unexpected(Error{ErrorCode::IO, "cannot locate model '" + model + "': " + ec.message()});
    return resolved.string();
}

auto default_cpu_threads() -> std::int32_t {
    // CPU decode scales to roughly 16 threads; beyond that the per-token dispatch overhead dominates.
    constexpr std::int32_t DEFAULT_THREADS = 16;
    return std::clamp(static_cast<std::int32_t>(std::thread::hardware_concurrency()), 1, DEFAULT_THREADS);
}

auto effective_precision(const agent::RuntimeSettings& runtime, const std::string& model) -> std::string {
    if (runtime.precision != "auto") return runtime.precision;
#if defined(__APPLE__)
    const bool metal = runtime.backend == "auto" || runtime.backend == "mps";
    if (metal)
        if (auto precision = checkpoint::metal_precision(model); !precision.empty()) return precision;
#endif
    return "checkpoint";
}

auto list_available_models() -> std::vector<agent::ModelChoice> {
    std::vector<agent::ModelChoice> models;
    std::set<std::string> seen;
    const checkpoint::Hub hub;
    std::error_code ec;
    const auto root = hub.local();
    if (fs::is_directory(root, ec)) {
        for (const auto& owner : fs::directory_iterator(root, ec)) {
            if (!owner.is_directory(ec)) continue;
            const auto owner_name = owner.path().filename().string();
            if (owner_name.empty() || owner_name.front() == '.') continue;
            for (const auto& repo : fs::directory_iterator(owner.path(), ec)) {
                if (!repo.is_directory(ec)) continue;
                const auto repo_name = repo.path().filename().string();
                if (repo_name.empty() || repo_name.front() == '.') continue;
                if (!fs::exists(repo.path() / "config.json", ec)) continue;
                // Only include chat/agentic checkpoints (skip ASR/TTS/translation caches).
                std::string family;
                if (auto cfg = checkpoint::load_config(repo.path()); cfg) {
                    const auto task = (*cfg)["task"] ? (*cfg)["task"].as<std::string>("") : std::string{};
                    if (task != "chat") continue;
                    family = (*cfg)["model"] && (*cfg)["model"]["type"] ? (*cfg)["model"]["type"].as<std::string>("")
                                                                        : std::string{};
                } else {
                    continue;
                }
                const auto id = "@" + owner_name + "/" + repo_name;
                if (seen.insert(id).second)
                    models.push_back({.id = id, .group = family.empty() ? "cached" : family, .cached = true,
                                      .reasoning_efforts = checkpoint::package_reasoning_efforts(family)});
            }
        }
    }
    std::ranges::sort(models, {}, &agent::ModelChoice::id);
    for (const auto& group : checkpoint::package_examples("chat")) {
        for (const auto& example : group.examples) {
            if (const auto found = std::ranges::find(models, example, &agent::ModelChoice::id); found != models.end()) {
                found->group = group.type;
                found->reasoning_efforts = checkpoint::package_reasoning_efforts(group.type);
                continue;
            }
            seen.insert(example);
            models.push_back({.id = example, .group = group.type, .cached = static_cast<bool>(hub.resolve(example)),
                              .reasoning_efforts = checkpoint::package_reasoning_efforts(group.type)});
        }
    }
    return models;
}

auto start_server(const std::vector<std::string>& launch, const fs::path& dir, const core::LockFile& startup,
                  const std::string& model, const fs::path& cache, const agent::RuntimeSettings& runtime,
                  const std::string& log_level) -> void {
    const auto log = open_file(dir / "serve.log", O_WRONLY | O_CREAT | O_TRUNC);
    const auto input = open_file("/dev/null", O_RDONLY);
    const auto requested_ctx = runtime.context_size;
    const auto cache_tokens = requested_ctx ? requested_ctx : std::size_t{16384};
    const auto precision = effective_precision(runtime, model);
    const auto threads = runtime.threads > 0 ? runtime.threads : default_cpu_threads();
    const bool speculative = runtime.prompt_lookup || runtime.mtp;
    const auto drafts = runtime.draft_tokens ? runtime.draft_tokens : (runtime.mtp ? std::size_t{7} : std::size_t{3});
    std::vector<std::string> flags{
        "--log-level=" + log_level,
        "serve",
        "--model=" + model,
        "--cache=" + cache.string(),
        "--backend=" + runtime.backend,
        "--precision=" + precision,
        "--kv-cache-precision=" + runtime.kv_cache_precision,
        "--threads=" + std::to_string(threads),
        "--context-size=" + std::to_string(requested_ctx),
        "--cache-tokens=" + std::to_string(cache_tokens),
        speculative ? "--max-active=1" : "--max-active=2",
        "--managed-dir=" + dir.string(),
        "--managed-lock-fd=" + std::to_string(startup.native_handle()),
    };
    flags.insert(flags.begin(), launch.begin(), launch.end());
    if (runtime.prompt_lookup) {
        flags.push_back("--prompt-lookup");
        flags.push_back("--draft-tokens=" + std::to_string(drafts));
    } else if (runtime.mtp) {
        flags.push_back("--mtp");
        flags.push_back("--draft-tokens=" + std::to_string(drafts));
    }
    std::vector<char*> argv;
    for (auto& flag : flags) argv.push_back(flag.data());
    argv.push_back(nullptr);
    const auto launcher = fork();
    if (launcher < 0) fail_io("cannot start managed server");
    if (launcher == 0) {
        // The intermediate child is reaped by the client; the daemon survives the client's exit.
        if (setsid() < 0) _exit(1);
        const auto daemon = fork();
        if (daemon < 0) _exit(1);
        if (daemon > 0) _exit(0);
        // The client may block signals (kidi agent --web waits for Ctrl-C with sigwait); exec keeps a blocked mask,
        // and the server must still stop on SIGTERM.
        sigset_t none;
        sigemptyset(&none);
        sigprocmask(SIG_SETMASK, &none, nullptr);
        if (dup2(input.get(), STDIN_FILENO) < 0 || dup2(log.get(), STDOUT_FILENO) < 0 ||
            dup2(log.get(), STDERR_FILENO) < 0 || fcntl(startup.native_handle(), F_SETFD, 0) < 0)
            _exit(1);
        execv(argv[0], argv.data());
        constexpr char message[] = "cannot exec kidi serve\n";
        [[maybe_unused]] const auto written = write(STDERR_FILENO, message, sizeof(message) - 1);
        _exit(127);
    }
    int status;
    while (waitpid(launcher, &status, 0) < 0)
        if (errno != EINTR) fail_io("cannot wait for managed server launcher");
    if (!WIFEXITED(status) || WEXITSTATUS(status)) throw std::runtime_error("cannot detach managed server");
}

struct Endpoint {
    int port;
    pid_t pid;
};

auto read_endpoint(const fs::path& state) -> std::optional<Endpoint> {
    std::ifstream in(state);
    std::array<char, 256> bytes{};
    in.read(bytes.data(), bytes.size());
    if (in.gcount() == 0 || !in.eof()) return {};
    const auto json = agent::Json::parse(bytes.data(), bytes.data() + in.gcount(), nullptr, false);
    if (!json.is_object() || !json.contains("port") || !json["port"].is_number_unsigned() || !json.contains("pid") ||
        !json["pid"].is_number_unsigned())
        return {};
    const auto port = json["port"].get<std::uint64_t>();
    const auto pid = json["pid"].get<std::uint64_t>();
    if (!port || port > 65535 || pid <= 1 || pid > std::numeric_limits<pid_t>::max()) return {};
    return Endpoint{static_cast<int>(port), static_cast<pid_t>(pid)};
}

auto accessible(Endpoint endpoint) -> bool {
    httplib::Client http("127.0.0.1", endpoint.port);
    http.set_connection_timeout(500ms);
    http.set_max_timeout(500ms);
    http.set_payload_max_length(256);
    const auto health = http.Get("/kidi-agent/ready");
    return health && health->status == 200 && health->body == std::to_string(endpoint.pid);
}

// Guards against signalling an unrelated process that reused a stale PID.
auto managed_process(pid_t pid, const fs::path& dir) -> bool {
#ifdef __linux__
    std::ifstream in("/proc/" + std::to_string(pid) + "/cmdline", std::ios::binary);
    const auto expected = "--managed-dir=" + dir.string();
    for (std::string argument; std::getline(in, argument, '\0');)
        if (argument == expected) return true;
    return false;
#else
    int mib[] = {CTL_KERN, KERN_PROCARGS2, pid};
    std::array<char, 65536> bytes{};
    std::size_t size = bytes.size();
    if (sysctl(mib, 3, bytes.data(), &size, nullptr, 0) < 0 || size <= sizeof(int)) return false;
    const auto expected = "--managed-dir=" + dir.string();
    std::string_view args(bytes.data() + sizeof(int), size - sizeof(int));
    while (!args.empty()) {
        const auto end = args.find('\0');
        if (end == std::string_view::npos) break;
        if (args.substr(0, end) == expected) return true;
        args.remove_prefix(end + 1);
    }
    return false;
#endif
}

struct ManagedServer {
    std::mutex mutex;
    fs::path directory;
    bool starting = false;

    auto status() -> Result<agent::Json> {
        const std::lock_guard lock(mutex);
        if (starting) return agent::Json{{"state", "starting"}};
        if (directory.empty()) return agent::Json{{"state", "not_started"}};
        const auto endpoint = read_endpoint(directory / STATE_NAME);
        agent::Json result{{"state", "stopped"}, {"log", (directory / "serve.log").string()}};
        if (!endpoint) return result;
        result["pid"] = endpoint->pid;
        result["url"] = "http://127.0.0.1:" + std::to_string(endpoint->port);
        httplib::Client http("127.0.0.1", endpoint->port);
        http.set_connection_timeout(500ms);
        http.set_max_timeout(1s);
        http.set_payload_max_length(4096);
        const auto response = http.Get("/kidi-agent/status");
        if (!response) {
            result["state"] = managed_process(endpoint->pid, directory) ? "unresponsive" : "stopped";
            return result;
        }
        const auto data = agent::Json::parse(response->body, nullptr, false);
        if (response->status != 200 || !data.is_object() || !data.contains("pid") || !data["pid"].is_number_integer() ||
            data["pid"] != endpoint->pid || !data.contains("ram_bytes") || !data["ram_bytes"].is_number_unsigned() ||
            !data.contains("cpu_percent") || !data["cpu_percent"].is_number())
            return std::unexpected(Error{ErrorCode::IO, "invalid managed server status response"});
        result.update(data);
        result["state"] = "running";
        return result;
    }
};

auto stop_server(const fs::path& dir) -> Result<void> {
    const auto endpoint = read_endpoint(dir / STATE_NAME);
    if (!endpoint || !(managed_process(endpoint->pid, dir) || accessible(*endpoint))) return {};
    log::info("stopping background inference (PID {})", endpoint->pid);
    for (const auto [signal, wait] : {std::pair{SIGTERM, 30s}, std::pair{SIGKILL, 10s}}) {
        if (kill(endpoint->pid, signal) < 0 && errno != ESRCH) fail_io("cannot stop managed server");
        for (const auto deadline = Clock::now() + wait; Clock::now() < deadline;) {
            if (!managed_process(endpoint->pid, dir)) return {};
            std::this_thread::sleep_for(POLL_INTERVAL);
        }
    }
    return std::unexpected(
        Error{ErrorCode::RUNTIME, "background inference PID " + std::to_string(endpoint->pid) + " did not exit"});
}

// A rebuilt or reconfigured kidi starts its own background server. Idle servers of other configurations would hold
// their device memory until their own idle timeout, so they are stopped first; servers with a session are kept.
auto stop_idle_servers(const fs::path& keep) -> void {
    std::error_code error;
    for (const auto& entry : fs::directory_iterator(keep.parent_path(), error)) {
        const auto dir = entry.path();
        if (dir == keep || !private_directory(dir, false) || !fs::exists(dir / STATE_NAME, error) ||
            !fs::exists(dir / "clients.lock", error))
            continue;
        auto clients = open_lock(dir / "clients.lock", false);
        auto startup = open_lock(dir / "server.lock", true);
        if (!try_lock(clients, core::LockFile::Mode::EXCLUSIVE) || !try_lock(startup, core::LockFile::Mode::EXCLUSIVE))
            continue;
        if (auto stopped = stop_server(dir); !stopped) {
            log::error("{}", stopped.error().message);
            continue;
        }
        fs::remove(dir / STATE_NAME, error);
    }
}

auto relay_server_log(const fs::path& log_path, std::uintmax_t& offset) -> void {
    std::error_code size_error;
    const auto size = fs::file_size(log_path, size_error);
    if (size_error || size < offset) {
        if (!size_error) offset = 0;
        return;
    }
    if (size == offset) return;
    std::ifstream in(log_path, std::ios::binary);
    if (!in) return;
    in.seekg(static_cast<std::streamoff>(offset));
    std::string chunk(static_cast<std::size_t>(size - offset), '\0');
    in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    const auto read = static_cast<std::size_t>(in.gcount());
    chunk.resize(read);
    const auto last_newline = chunk.rfind('\n');
    if (last_newline == std::string::npos) return;
    offset += last_newline + 1;
    std::size_t pos = 0;
    while (pos <= last_newline) {
        const auto end = chunk.find('\n', pos);
        std::string_view line(chunk.data() + pos, end - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.starts_with("[kidi] [info] "))
            line.remove_prefix(std::string_view("[kidi] [info] ").size());
        else if (line.starts_with("[kidi] "))
            line.remove_prefix(std::string_view("[kidi] ").size());
        if (!line.empty()) log::info("server: {}", line);
        pos = end + 1;
    }
}

auto ensure_server(const std::vector<std::string>& launch, const fs::path& dir, const std::string& model,
                   const fs::path& cache, const agent::RuntimeSettings& runtime, const std::string& log_level,
                   bool restart) -> Result<Endpoint> {
    bool waiting_for_server = false;
    bool logged_wait = false;
    std::uintmax_t log_offset = 0;
    const auto state = dir / STATE_NAME;
    const auto log_path = dir / "serve.log";
    const auto deadline = Clock::now() + 30min;
    while (Clock::now() < deadline) {
        {
            auto startup = open_lock(dir / "server.lock", true);
            if (try_lock(startup, core::LockFile::Mode::EXCLUSIVE)) {
                if (waiting_for_server) relay_server_log(log_path, log_offset);
                if (std::exchange(restart, false))
                    if (auto stopped = stop_server(dir); !stopped) return std::unexpected(stopped.error());
                if (const auto endpoint = read_endpoint(state); endpoint && accessible(*endpoint)) return *endpoint;
                if (waiting_for_server && !fs::exists(state))
                    return std::unexpected(
                        Error{ErrorCode::RUNTIME,
                              "background inference exited during startup; see " + log_path.string()});
                fs::remove(state);
                stop_idle_servers(dir);
                log::info("starting background inference for {}; log: {}", model, log_path.string());
                log_offset = 0;
                logged_wait = true;
                start_server(launch, dir, startup, model, cache, runtime, log_level);
            } else if (!logged_wait) {
                log::info("waiting for background inference startup for {}; log: {}", model, log_path.string());
                logged_wait = true;
            }
        }
        waiting_for_server = true;
        relay_server_log(log_path, log_offset);
        std::this_thread::sleep_for(POLL_INTERVAL);
    }
    return std::unexpected(
        Error{ErrorCode::IO, "background inference did not become ready; see " + log_path.string()});
}

auto managed_provider(agent::chat::ChatClientOptions options, const agent::RuntimeSettings& runtime,
                      const std::string& log_level, bool restart, bool cli_temperature_positive,
                      const Launcher& launcher, const std::shared_ptr<ManagedServer>& server)
    -> Result<agent::Provider> {
    {
        const std::lock_guard lock(server->mutex);
        if (!restart && !server->directory.empty()) {
            const auto endpoint = read_endpoint(server->directory / STATE_NAME);
            if (!endpoint || !accessible(*endpoint))
                return std::unexpected(
                    Error{ErrorCode::RUNTIME, "server stopped or unavailable; confirm restart with /reload"});
        }
    }
    const auto lookup = runtime.prompt_lookup;
    const auto mtp = runtime.mtp;
    if (lookup && mtp)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "--mtp and --prompt-lookup are mutually exclusive"});
    const bool has_drafts = runtime.draft_tokens != 0;
    const auto drafts = has_drafts ? runtime.draft_tokens : (mtp ? std::size_t{7} : std::size_t{3});
    if ((has_drafts && !lookup && !mtp) || !drafts || drafts > inference::MAX_DRAFT_TOKENS)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT,
                                     "--draft-tokens requires --mtp or --prompt-lookup and a cap from 1 to 16"});
    if (lookup || mtp) {
        if (cli_temperature_positive)
            return std::unexpected(
                Error{ErrorCode::INVALID_ARGUMENT,
                      std::string(mtp ? "--mtp" : "--prompt-lookup") + " requires greedy decoding (--temperature 0)"});
        if (options.temperature > 0) {
            log::info("using greedy decoding (temperature 0) for {}", mtp ? "--mtp" : "--prompt-lookup");
            options.temperature = 0.F;
        }
    }
    auto model = choose_model(runtime.model.empty() ? std::move(options.model) : runtime.model);
    if (!model) return std::unexpected(model.error());
    options.model = std::move(*model);
    const auto launch = launcher.command.empty() ? std::vector<std::string>{executable().string()} : launcher.command;
    struct stat binary{};
    if (stat((launcher.binary.empty() ? executable() : launcher.binary).c_str(), &binary) < 0)
        fail_io("cannot identify kidi executable");
    const auto cache = fs::absolute(checkpoint::Hub::default_cache()).lexically_normal();
    const auto& backend = runtime.backend;
    const auto threads = runtime.threads > 0 ? runtime.threads : default_cpu_threads();
    const auto* visible_devices =
        (backend == "auto" || backend.starts_with("cuda")) ? std::getenv("CUDA_VISIBLE_DEVICES") : nullptr;
    const auto identity =
        agent::Json::array(
            {binary.st_dev, binary.st_ino, binary.st_mtime, binary.st_size, options.model, cache.string(), backend,
             visible_devices ? agent::Json(visible_devices) : agent::Json(nullptr),
             effective_precision(runtime, options.model), runtime.kv_cache_precision, runtime.context_size, threads,
             lookup, mtp, (lookup || mtp) ? drafts : std::size_t{0}})
            .dump();
    const auto dir = runtime_directory() / std::to_string(std::hash<std::string>{}(identity));
    if (!private_directory(dir, true)) throw std::runtime_error("not a private directory: " + dir.string());
    auto lease = std::make_shared<ClientLease>(open_lock(dir / "clients.lock", true));
    const auto deadline = Clock::now() + IDLE_TIMEOUT;
    while (!try_lock(lease->file, core::LockFile::Mode::SHARED)) {
        if (Clock::now() >= deadline)
            return std::unexpected(Error{ErrorCode::IO, "background inference did not finish shutting down"});
        std::this_thread::sleep_for(POLL_INTERVAL);
    }
    if (futimens(lease->file.native_handle(), nullptr) < 0) fail_io("cannot record managed server session start");
    {
        const std::lock_guard lock(server->mutex);
        server->starting = true;
    }
    auto endpoint = ensure_server(launch, dir, options.model, cache, runtime, log_level, restart);
    {
        const std::lock_guard lock(server->mutex);
        server->starting = false;
        if (endpoint) server->directory = dir;
    }
    if (!endpoint) return std::unexpected(endpoint.error());
    options.base_url = "http://127.0.0.1:" + std::to_string(endpoint->port) + "/v1";

    const bool vision = agent::chat::http_supports_vision(options);
    auto provider = agent::chat::completion_provider(
        std::move(options),
        [lease = std::move(lease), dir, endpoint = *endpoint](const agent::chat::ChatClientOptions& http_options,
                                                              std::string payload, std::stop_token stop,
                                                              std::string_view route) -> Result<std::string> {
            auto result = agent::chat::http_completion(http_options, std::move(payload), stop, endpoint.pid, route);
            if (!result) result.error().message += "; see " + (dir / "serve.log").string();
            return result;
        });
    if (provider) provider->vision = vision;
    return provider;
}

/// Largest context that fits in three quarters of free device memory, leaving the rest for activations, other
/// processes and allocator slack; 0 keeps the model's configured context when free memory is unknown.
auto fitted_context_size(inference::Generator& generator, tensor::Device device) -> Result<std::size_t> {
    auto backend = tensor::BackendRegistry::instance().backend(device);
    if (!backend) return std::unexpected(backend.error());
    const auto free = (*backend)->free_memory(device);
    if (!free) return std::size_t{0};
    auto fitted = generator.fit_context_size(free / 4 * 3);
    if (fitted) log::info("context: {} tokens ({} GiB free on {})", *fitted, free >> 30, tensor::to_string(device));
    return fitted;
}

} // namespace

auto configure_managed_agent_parser(ArgumentParser& parser) -> void {
    agent::configure_parser(parser, true);
    auto& runtime = add_runtime_options(parser, {.threads = default_cpu_threads(), .include_profile = false});
    runtime.add_argument("-r", "--restart")
        .action(Action::STORE_TRUE)
        .help("stop the background server for this model/backend/context and start a fresh one");
    add_quantization_options(
        parser,
        {.allow_auto_precision = true,
         .context_help =
             "background server context tokens (default: fitted to device memory); larger contexts use more memory"});
    add_speculative_options(parser, false);
}

auto configure_managed_serve_parser(ArgumentParser& parser) -> void {
    parser.add_argument("--managed-dir").dest("managed_dir").default_value(fs::path{}).help("internal");
    parser.add_argument("--managed-lock-fd").dest("managed_lock_fd").default_value(-1).help("internal");
}

auto managed_agent_command(const Namespace& arguments, const Launcher& launcher) -> int {
    const auto log_level = arguments.get<std::string>("log_level");
    const bool cli_temp_pos = arguments.is_provided("temperature") && arguments.get<double>("temperature") > 0;
    auto server = std::make_shared<ManagedServer>();
    agent::ManagedRuntime managed{
        .create_provider =
            [log_level, cli_temp_pos, &launcher, server](agent::chat::ChatClientOptions options,
                                                         const agent::RuntimeSettings& runtime, bool restart) {
                return managed_provider(std::move(options), runtime, log_level, restart, cli_temp_pos, launcher,
                                        server);
            },
        .list_models = list_available_models,
        .server_status = [server] { return server->status(); },
        .stop_server = [server]() -> Result<void> {
            const std::lock_guard lock(server->mutex);
            if (server->directory.empty()) return {};
            auto startup = open_lock(server->directory / "server.lock", true);
            if (!try_lock(startup, core::LockFile::Mode::EXCLUSIVE))
                return std::unexpected(
                    Error{ErrorCode::RUNTIME, "server is starting or restarting; try again shortly"});
            if (auto stopped = stop_server(server->directory); !stopped) return stopped;
            fs::remove(server->directory / STATE_NAME);
            return {};
        },
    };
    return agent::agent_command(
        arguments, {},
        [&](const agent::SpeechConfig& speech) { return agent_speech(arguments.get<std::string>("backend"), speech); },
        std::move(managed));
}

auto protect_managed_lock(const Namespace& arguments) -> void {
    if (arguments.get<fs::path>("managed_dir").empty()) return;
    const auto fd = arguments.get<int>("managed_lock_fd");
    if (fd < 3) throw std::invalid_argument("managed server requires an inherited server lock");
    struct stat inherited{}, expected{};
    const auto path = arguments.get<fs::path>("managed_dir") / "server.lock";
    if (fstat(fd, &inherited) < 0 || lstat(path.c_str(), &expected) < 0 || inherited.st_dev != expected.st_dev ||
        inherited.st_ino != expected.st_ino || !S_ISREG(expected.st_mode))
        throw std::invalid_argument("invalid inherited managed server lock");
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) < 0) fail_io("cannot protect managed server lock");
}

auto serve_managed(inference::Generator& generator, tensor::Device device, ServeOptions options,
                   inference::ServingOptions serving, const Namespace& arguments) -> int {
    if (!options.generation.context_size) {
        auto fitted = fitted_context_size(generator, device);
        if (!fitted) {
            log::error("{}", fitted.error().message);
            return 2;
        }
        options.generation.context_size = *fitted;
    }
    serving.cache_token_budget = std::max(serving.cache_token_budget, options.generation.context_size);
    serving.compact_cache = true;
    // Agent turns resend the whole conversation; keep the last state so only the new suffix is prefilled,
    // bounded by half of free device memory so multi-slot prefix retention never pushes a 16 GiB host into swap.
    auto backend = tensor::BackendRegistry::instance().backend(device);
    const auto free_bytes = backend ? (*backend)->free_memory(device) : std::size_t{0};
    options.generation.prefix_cache_bytes = free_bytes ? std::max<std::size_t>(free_bytes / 2, std::size_t{256} << 20)
                                                       : std::numeric_limits<std::size_t>::max();
    if (auto configured = generator.configure_serving(serving); !configured) {
        log::error("{}", configured.error().message);
        return 2;
    }
    const auto& dir = arguments.get<fs::path>("managed_dir");
    const auto state = dir / STATE_NAME;
    const auto pid = getpid();
    auto startup = core::LockFile::adopt(arguments.get<int>("managed_lock_fd"));
    const auto clients = dir / "clients.lock";
    auto lease = open_lock(clients, false);
    // Agent histories carry tool output and images; this bounds one request body, not the model context.
    auto http = liteapp::HttpServer::create({.max_body_bytes = 64U * 1024U * 1024U});
    if (!http) {
        log::error("cannot create managed server: {}", http.error().message);
        return 1;
    }
    server::ChatEngine engine(generator);
    server::mount_chat_routes(*http, engine,
                              {.model_name = options.model_name,
                               .defaults = options.generation,
                               .vision = generator.vision_supported() && !generator.speculative()});
    http->get("/kidi-agent/ready", [pid](const auto&) { return liteapp::Response::text(std::to_string(pid)); });
    std::mutex stats_mutex;
    const auto started = Clock::now();
    auto sampled = started;
    double previous_cpu = 0, cpu_percent = 0;
    bool have_cpu_sample = false;
    http->get("/kidi-agent/status", [&](const auto&) {
        const std::lock_guard lock(stats_mutex);
        struct rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) < 0) return liteapp::Response::text("cannot read server CPU usage", 500);
        const auto cpu =
            usage.ru_utime.tv_sec + usage.ru_stime.tv_sec + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1e6;
        const auto now = Clock::now();
        const auto elapsed = std::chrono::duration<double>(now - sampled).count();
        if (!have_cpu_sample || elapsed >= 0.1) {
            cpu_percent = have_cpu_sample ? 100 * (cpu - previous_cpu) / elapsed : 0;
            previous_cpu = cpu;
            sampled = now;
            have_cpu_sample = true;
        }
        std::uint64_t ram = 0;
#ifdef __APPLE__
        task_vm_info_data_t info{};
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
            return liteapp::Response::text("cannot read server RAM usage", 500);
        ram = info.phys_footprint;
#else
        std::ifstream memory("/proc/self/statm");
        std::uint64_t total_pages = 0, resident_pages = 0;
        const auto page_size = sysconf(_SC_PAGESIZE);
        if (!(memory >> total_pages >> resident_pages) || page_size <= 0)
            return liteapp::Response::text("cannot read server RAM usage", 500);
        ram = resident_pages * static_cast<std::uint64_t>(page_size);
#endif
        return liteapp::Response::json(agent::Json{
            {"pid", pid},
            {"ram_bytes", ram},
            {"cpu_percent", cpu_percent},
            {"uptime_seconds", std::chrono::duration<double>(now - started).count()},
            {"device",
             tensor::to_string(device)}}.dump());
    });
    const auto port = http->bind();
    if (!port) {
        log::error("cannot bind managed server: {}", port.error().message);
        return 1;
    }
    auto running = http->start();
    if (!running) {
        log::error("cannot start managed server: {}", running.error().message);
        return 1;
    }
    if (auto written = core::write_atomic(state, agent::Json{{"port", *port}, {"pid", pid}}.dump() + '\n'); !written)
        throw std::runtime_error("cannot write managed server state: " + written.error().message);
    unlock(startup);
    log::info("serving {} on http://127.0.0.1:{}/v1 (PID {}); state: {}", options.model_name, *port, pid,
              state.string());

    const auto owns_state = [&] {
        const auto endpoint = read_endpoint(state);
        return endpoint && endpoint->pid == pid && endpoint->port == *port;
    };
    std::jthread idle([&](std::stop_token stop) {
        try {
            auto last_client = Clock::now();
            auto last_release = fs::last_write_time(clients);
            bool had_clients = false;
            while (!stop.stop_requested()) {
                std::this_thread::sleep_for(IDLE_POLL_INTERVAL);
                if (stop.stop_requested()) return;
                if (!owns_state()) break;
                if (try_lock(lease, core::LockFile::Mode::EXCLUSIVE)) {
                    // The file timestamp also captures sessions shorter than the polling interval.
                    const auto released = fs::last_write_time(clients);
                    if (had_clients || released != last_release) {
                        last_release = released;
                        last_client = Clock::now();
                    }
                    had_clients = false;
                    if (Clock::now() - last_client >= IDLE_TIMEOUT) break;
                    unlock(lease);
                } else {
                    had_clients = true;
                }
            }
        } catch (const std::exception& error) {
            log::error("managed server idle check: {}", error.what());
        }
        http->stop();
    });
    const auto listened = running->wait();
    idle.request_stop();
    idle.join();
    if (try_lock(startup, core::LockFile::Mode::EXCLUSIVE) && owns_state()) fs::remove(state);
    if (listened) return 0;
    log::error("managed server listener failed: {}", listened.error().message);
    return 1;
}

} // namespace kidi::cli
