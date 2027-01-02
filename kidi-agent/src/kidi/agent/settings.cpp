#include "kidi/agent/settings.h"

#include "kidi/core/files.h"
#include "kidi/core/precision.h"
#include "kidi/checkpoint/packages.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <system_error>

#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace kidi::agent {
namespace {

constexpr std::size_t MAX_SETTINGS_BYTES = 256 * 1024;
constexpr std::size_t MAX_SYSTEM_PROMPT_BYTES = 64 * 1024;
constexpr std::size_t MAX_DRAFT_TOKENS = 16;

constexpr std::array<std::string_view, 5> PERMISSION_MODES{"none", "read-only", "ask", "workspace-write",
                                                           "full-access"};
auto invalid(std::string message) -> std::unexpected<Error> {
    return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, std::move(message)});
}

auto trim(std::string_view value) -> std::string_view {
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.front()))) value.remove_prefix(1);
    while (!value.empty() && std::isspace(static_cast<unsigned char>(value.back()))) value.remove_suffix(1);
    return value;
}

auto lower_ascii(std::string_view value) -> std::string {
    std::string out(value);
    for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

auto parse_bool(std::string_view raw) -> std::optional<bool> {
    const auto text = lower_ascii(trim(raw));
    if (text == "1" || text == "true" || text == "on" || text == "yes") return true;
    if (text == "0" || text == "false" || text == "off" || text == "no") return false;
    return std::nullopt;
}

template <typename Int>
auto parse_int(std::string_view raw) -> std::optional<Int> {
    const auto text = trim(raw);
    if (text.empty()) return std::nullopt;
    Int value{};
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || end != text.data() + text.size()) return std::nullopt;
    return value;
}

auto parse_float(std::string_view raw) -> std::optional<float> {
    const auto text = trim(raw);
    if (text.empty()) return std::nullopt;
    std::istringstream input{std::string(text)};
    input.imbue(std::locale::classic());
    float value = 0.F;
    input >> std::noskipws >> value;
    if (!input || !input.eof() || !std::isfinite(value)) return std::nullopt;
    return value;
}

auto valid_precision(std::string_view value) -> bool {
    if (value == "auto") return true;
    const auto parsed = core::parse_precision(value);
    return parsed.has_value() && *parsed != core::InferencePrecision::QAT_FP32;
}

auto valid_kv_precision(std::string_view value) -> bool { return core::parse_kv_cache_precision(value).has_value(); }

auto valid_backend(std::string_view value) -> bool {
    if (value == "auto" || value == "ynnpack" || value == "mps" || value == "vulkan" || value == "npu" ||
        value == "cuda")
        return true;
    if (value.starts_with("cuda:")) return parse_int<std::int32_t>(value.substr(5)).has_value();
    return false;
}

auto canonical_key(std::string_view raw) -> std::string {
    auto key = lower_ascii(trim(raw));
    for (char& ch : key)
        if (ch == '_') ch = '-';
    if (key == "kv" || key == "kv-cache" || key == "kv-precision") return "kv-cache-precision";
    if (key == "context" || key == "ctx") return "context-size";
    if (key == "effort") return "reasoning-effort";
    if (key == "temp") return "temperature";
    if (key == "perm" || key == "mode") return "permissions";
    if (key == "drafts") return "draft-tokens";
    if (key == "system") return "system-prompt";
    return key;
}

auto is_runtime_key(std::string_view key) -> bool {
    return key == "model" || key == "backend" || key == "precision" || key == "kv-cache-precision" ||
           key == "context-size" || key == "threads" || key == "mtp" || key == "prompt-lookup" ||
           key == "draft-tokens";
}

auto model_profile(std::string_view model, std::span<const ModelProfile> models) -> const ModelProfile* {
    const auto path = std::filesystem::path(model).lexically_normal();
    const auto name = path.has_filename() ? path.filename().string() : path.parent_path().filename().string();
    for (const auto& profile : models)
        if (profile.id == model || (!model.starts_with('@') && profile.id.starts_with('@') &&
                                    name == std::filesystem::path(profile.id).filename().string()))
            return &profile;
    return nullptr;
}

} // namespace

auto default_settings_path() -> std::filesystem::path {
    if (const auto* cache = std::getenv("XDG_CACHE_HOME"); cache && *cache)
        return std::filesystem::path(cache) / "kidi" / "agent" / "settings.json";
    if (const auto* home = std::getenv("HOME"); home && *home)
        return std::filesystem::path(home) / ".cache" / "kidi" / "agent" / "settings.json";
#if defined(_WIN32)
    if (const auto* local = std::getenv("LOCALAPPDATA"); local && *local)
        return std::filesystem::path(local) / "kidi" / "agent" / "settings.json";
#endif
    return std::filesystem::path(".") / ".cache" / "kidi" / "agent" / "settings.json";
}

auto default_agent_settings(const AgentConfig& config, std::int32_t default_threads) -> AgentSettings {
    AgentSettings settings;
    settings.runtime.threads = default_threads;
    settings.permissions = "ask";
    settings.reasoning_effort = config.reasoning_effort;
    settings.temperature = config.sampling.temperature;
    settings.max_tokens = 16384;
    settings.system_prompt = config.system_prompt;
    for (const auto& [name, server] : config.mcp_servers) settings.mcp_enabled.emplace(name, server.enabled);
    return settings;
}

auto model_reasoning_efforts(std::string_view model, std::span<const ModelProfile> models) -> std::vector<std::string> {
    if (model.empty()) return {};
    auto efforts = checkpoint::package_reasoning_efforts(model);
    if (!efforts.empty()) return efforts;
    const auto* profile = model_profile(model, models);
    return profile ? checkpoint::package_reasoning_efforts(profile->family) : std::vector<std::string>{};
}

auto effective_reasoning_effort(const AgentSettings& current, const AgentSettings&,
                                std::span<const ModelProfile> models) -> std::string {
    const auto efforts = model_reasoning_efforts(current.runtime.model, models);
    if (efforts.empty()) return current.reasoning_effort;
    if (!current.reasoning_effort_overridden)
        return checkpoint::normalize_reasoning_effort(efforts, {});
    return checkpoint::normalize_reasoning_effort(efforts, current.reasoning_effort);
}

auto permissions_for_mode(std::string_view mode) -> Result<Permissions> {
    if (std::ranges::find(PERMISSION_MODES, mode) == PERMISSION_MODES.end())
        return invalid("permissions must be one of: none, read-only, ask, workspace-write, full-access");
    Permissions permissions;
    const bool read_only = mode == "none" || mode == "read-only";
    permissions.read = mode == "none" ? Access::DENY : Access::ALLOW;
    permissions.write = read_only ? Access::DENY : mode == "ask" ? Access::ASK : Access::ALLOW;
    permissions.execute = read_only ? Access::DENY : mode == "full-access" ? Access::ALLOW : Access::ASK;
    permissions.network = mode == "none" ? Access::DENY : mode == "full-access" ? Access::ALLOW : Access::ASK;
    return permissions;
}

auto validate_settings(const AgentSettings& settings, const AgentSettings& defaults,
                       std::span<const ModelProfile> models) -> Result<void> {
    if (!valid_backend(settings.runtime.backend))
        return invalid("backend must be auto, ynnpack, mps, vulkan, npu, or cuda[:INDEX]");
    if (!valid_precision(settings.runtime.precision))
        return invalid("precision must be auto, checkpoint, bf16, q8, q4, or vq3d-compact");
    if (!valid_kv_precision(settings.runtime.kv_cache_precision))
        return invalid("kv-cache-precision must be auto, fp32, bf16, int8, vq3d, or vq4d");
    if (settings.runtime.threads < 0 || settings.runtime.threads > 1024)
        return invalid("threads must be between 0 (auto) and 1024");
    if (settings.runtime.mtp && settings.runtime.prompt_lookup)
        return invalid("mtp and prompt-lookup are mutually exclusive");
    if (settings.runtime.draft_tokens > MAX_DRAFT_TOKENS)
        return invalid("draft-tokens must be between 0 (default) and 16");
    if (const auto perm = permissions_for_mode(settings.permissions); !perm) return std::unexpected(perm.error());
    const auto resolved_effort = effective_reasoning_effort(settings, defaults, models);
    if (!resolved_effort.empty()) {
        auto efforts = model_reasoning_efforts(settings.runtime.model, models);
        if (efforts.empty()) efforts = checkpoint::package_reasoning_efforts();
        const auto effort = checkpoint::normalize_reasoning_effort(efforts, resolved_effort);
        if (!std::ranges::contains(efforts, effort)) {
            std::string list;
            for (const auto& label : efforts) {
                if (!list.empty()) list += ", ";
                list += label;
            }
            return invalid("reasoning-effort must be one of: " + list);
        }
    }
    if (!std::isfinite(settings.temperature) || settings.temperature < 0.F || settings.temperature > 2.F)
        return invalid("temperature must be in [0, 2]");
    if (settings.max_tokens == 0) return invalid("max-tokens must be positive");
    if (settings.system_prompt.size() > MAX_SYSTEM_PROMPT_BYTES) return invalid("system-prompt exceeds 64 KiB");
    return {};
}

auto load_user_settings(const std::filesystem::path& path) -> Result<Json> {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) return Json::object();
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) return std::unexpected(Error{ErrorCode::IO, "cannot inspect " + path.string() + ": " + ec.message()});
    if (size > MAX_SETTINGS_BYTES)
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "settings file exceeds 256 KiB: " + path.string()});
    std::ifstream input(path, std::ios::binary);
    if (!input) return std::unexpected(Error{ErrorCode::IO, "cannot read " + path.string()});
    std::string text(static_cast<std::size_t>(size), '\0');
    input.read(text.data(), static_cast<std::streamsize>(text.size()));
    auto parsed = Json::parse(text, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object())
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid JSON in " + path.string()});
    return parsed;
}

static auto reset_setting_unvalidated(AgentSettings& target, const AgentSettings& defaults, std::string_view raw_key,
                                      bool* runtime_changed) -> Result<void>;

auto apply_settings_patch(AgentSettings& target, const Json& patch, const AgentSettings& defaults,
                          std::span<const ModelProfile> models) -> Result<void> {
    if (!patch.is_object()) return invalid("settings patch must be a JSON object");
    AgentSettings next = target;
    for (const auto& [raw_key, value] : patch.items()) {
        if (raw_key == "version") continue;
        if (raw_key == "reasoning_effort_overridden") continue;
        if (raw_key == "mcp_enabled" || raw_key == "mcp") {
            if (value.is_null()) {
                next.mcp_enabled = defaults.mcp_enabled;
                continue;
            }
            if (!value.is_object()) return invalid("mcp_enabled must be an object of booleans");
            for (const auto& [server, flag] : value.items()) {
                if (!next.mcp_enabled.contains(server)) continue; // ignore removed servers gracefully
                if (flag.is_null())
                    next.mcp_enabled[server] = defaults.mcp_enabled.at(server);
                else if (flag.is_boolean())
                    next.mcp_enabled[server] = flag.get<bool>();
                else
                    return invalid("mcp_enabled." + server + " must be a boolean");
            }
            continue;
        }
        const auto key = canonical_key(raw_key);
        if (value.is_null()) {
            if (auto r = reset_setting_unvalidated(next, defaults, key, nullptr); !r) return r;
            continue;
        }
        if (key == "model") {
            if (!value.is_string()) return invalid("model must be a string");
            next.runtime.model = value.get<std::string>();
        } else if (key == "backend") {
            if (!value.is_string()) return invalid("backend must be a string");
            next.runtime.backend = value.get<std::string>();
        } else if (key == "precision") {
            if (!value.is_string()) return invalid("precision must be a string");
            next.runtime.precision = value.get<std::string>();
        } else if (key == "kv-cache-precision") {
            if (!value.is_string()) return invalid("kv_cache_precision must be a string");
            next.runtime.kv_cache_precision = value.get<std::string>();
        } else if (key == "context-size") {
            if (!value.is_number_unsigned()) return invalid("context_size must be a non-negative integer");
            next.runtime.context_size = value.get<std::size_t>();
        } else if (key == "threads") {
            if (!value.is_number_integer()) return invalid("threads must be an integer");
            next.runtime.threads = value.get<std::int32_t>();
        } else if (key == "mtp") {
            if (!value.is_boolean()) return invalid("mtp must be a boolean");
            next.runtime.mtp = value.get<bool>();
            if (next.runtime.mtp) next.runtime.prompt_lookup = false;
        } else if (key == "prompt-lookup") {
            if (!value.is_boolean()) return invalid("prompt_lookup must be a boolean");
            next.runtime.prompt_lookup = value.get<bool>();
            if (next.runtime.prompt_lookup) next.runtime.mtp = false;
        } else if (key == "draft-tokens") {
            if (!value.is_number_unsigned()) return invalid("draft_tokens must be a non-negative integer");
            next.runtime.draft_tokens = value.get<std::size_t>();
        } else if (key == "permissions") {
            if (!value.is_string()) return invalid("permissions must be a string");
            next.permissions = value.get<std::string>();
        } else if (key == "reasoning-effort") {
            if (!value.is_string()) return invalid("reasoning_effort must be a string");
            next.reasoning_effort = value.get<std::string>();
            next.reasoning_effort_overridden = true;
        } else if (key == "temperature") {
            if (!value.is_number()) return invalid("temperature must be a number");
            next.temperature = static_cast<float>(value.get<double>());
        } else if (key == "max-tokens") {
            if (!value.is_number_unsigned()) return invalid("max_tokens must be a positive integer");
            next.max_tokens = value.get<std::size_t>();
        } else if (key == "system-prompt") {
            if (!value.is_string()) return invalid("system_prompt must be a string");
            auto text = value.get<std::string>();
            if (text.find_first_not_of(" \t\r\n") == std::string::npos) text = defaults.system_prompt;
            next.system_prompt = std::move(text);
        } else {
            return invalid("unknown setting: " + raw_key);
        }
    }
    if (patch.contains("reasoning_effort_overridden")) {
        const auto& overridden = patch["reasoning_effort_overridden"];
        if (!overridden.is_boolean() || !patch.contains("reasoning_effort") || !patch["reasoning_effort"].is_string())
            return invalid("reasoning_effort_overridden requires a reasoning_effort string");
        next.reasoning_effort_overridden = overridden.get<bool>();
        if (!next.reasoning_effort_overridden) next.reasoning_effort = defaults.reasoning_effort;
    }
    if (auto valid = validate_settings(next, defaults, models); !valid) return valid;
    target = std::move(next);
    return {};
}

auto diff_settings(const AgentSettings& current, const AgentSettings& defaults) -> Json {
    Json diff = Json::object();
    if (current.runtime.model != defaults.runtime.model) diff["model"] = current.runtime.model;
    if (current.runtime.backend != defaults.runtime.backend) diff["backend"] = current.runtime.backend;
    if (current.runtime.precision != defaults.runtime.precision) diff["precision"] = current.runtime.precision;
    if (current.runtime.kv_cache_precision != defaults.runtime.kv_cache_precision)
        diff["kv_cache_precision"] = current.runtime.kv_cache_precision;
    if (current.runtime.context_size != defaults.runtime.context_size)
        diff["context_size"] = current.runtime.context_size;
    if (current.runtime.threads != defaults.runtime.threads) diff["threads"] = current.runtime.threads;
    if (current.runtime.mtp != defaults.runtime.mtp) diff["mtp"] = current.runtime.mtp;
    if (current.runtime.prompt_lookup != defaults.runtime.prompt_lookup)
        diff["prompt_lookup"] = current.runtime.prompt_lookup;
    if (current.runtime.draft_tokens != defaults.runtime.draft_tokens)
        diff["draft_tokens"] = current.runtime.draft_tokens;
    if (current.permissions != defaults.permissions) diff["permissions"] = current.permissions;
    if (current.reasoning_effort_overridden) diff["reasoning_effort"] = current.reasoning_effort;
    if (std::abs(current.temperature - defaults.temperature) > 1e-6F) diff["temperature"] = current.temperature;
    if (current.max_tokens != defaults.max_tokens) diff["max_tokens"] = current.max_tokens;
    if (current.system_prompt != defaults.system_prompt) diff["system_prompt"] = current.system_prompt;
    Json mcp = Json::object();
    for (const auto& [name, enabled] : current.mcp_enabled) {
        const auto found = defaults.mcp_enabled.find(name);
        if (found == defaults.mcp_enabled.end() || found->second != enabled) mcp[name] = enabled;
    }
    if (!mcp.empty()) diff["mcp_enabled"] = std::move(mcp);
    return diff;
}

auto save_user_settings(const AgentSettings& current, const AgentSettings& defaults,
                        const std::filesystem::path& path, std::span<const ModelProfile> models) -> Result<void> {
    if (auto valid = validate_settings(current, defaults, models); !valid) return valid;
    auto diff = diff_settings(current, defaults);
    std::error_code ec;
    if (diff.empty()) {
        std::filesystem::remove(path, ec);
        return {};
    }
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) return std::unexpected(Error{ErrorCode::IO, "cannot create " + path.parent_path().string()});
#if !defined(_WIN32)
    ::chmod(path.parent_path().c_str(), 0700);
#endif
    diff["version"] = 1;
    auto written = core::write_atomic(path, diff.dump(2) + "\n");
    if (!written) return written;
#if !defined(_WIN32)
    ::chmod(path.c_str(), 0600);
#endif
    return {};
}

auto set_setting(AgentSettings& target, const AgentSettings& defaults, std::string_view raw_key,
                 std::string_view raw_value, bool* runtime_changed, std::span<const ModelProfile> models) -> Result<void> {
    const auto key = canonical_key(raw_key);
    const auto value = trim(raw_value);
    if (runtime_changed) *runtime_changed = false;
    if (key.empty() || value.empty()) return invalid("usage: /set <key> <value>");

    if (lower_ascii(value) == "default" && key != "model" && key != "system-prompt")
        return reset_setting(target, defaults, key, runtime_changed, models);

    AgentSettings next = target;
    if (key.starts_with("mcp.")) {
        const auto server = std::string(raw_key.substr(raw_key.find('.') + 1));
        if (!next.mcp_enabled.contains(server)) return invalid("unknown MCP server: " + server);
        const auto flag = parse_bool(value);
        if (!flag) return invalid("mcp." + server + " expects on/off or true/false");
        next.mcp_enabled[server] = *flag;
        target = std::move(next);
        return {};
    }

    if (key == "model") {
        next.runtime.model = lower_ascii(value) == "default" ? defaults.runtime.model : std::string(value);
    } else if (key == "backend") {
        next.runtime.backend = lower_ascii(value);
    } else if (key == "precision") {
        next.runtime.precision = lower_ascii(value);
    } else if (key == "kv-cache-precision") {
        next.runtime.kv_cache_precision = lower_ascii(value);
    } else if (key == "context-size") {
        const auto n = parse_int<std::size_t>(value);
        if (!n) return invalid("context-size expects a non-negative integer (0 = auto-fit)");
        next.runtime.context_size = *n;
    } else if (key == "threads") {
        const auto n = parse_int<std::int32_t>(value);
        if (!n) return invalid("threads expects an integer");
        next.runtime.threads = *n;
    } else if (key == "mtp") {
        const auto flag = parse_bool(value);
        if (!flag) return invalid("mtp expects on/off or true/false");
        next.runtime.mtp = *flag;
        if (*flag) next.runtime.prompt_lookup = false;
    } else if (key == "prompt-lookup") {
        const auto flag = parse_bool(value);
        if (!flag) return invalid("prompt-lookup expects on/off or true/false");
        next.runtime.prompt_lookup = *flag;
        if (*flag) next.runtime.mtp = false;
    } else if (key == "draft-tokens") {
        const auto n = parse_int<std::size_t>(value);
        if (!n) return invalid("draft-tokens expects an integer in [0, 16]");
        next.runtime.draft_tokens = *n;
    } else if (key == "permissions") {
        next.permissions = lower_ascii(value);
    } else if (key == "reasoning-effort") {
        next.reasoning_effort = lower_ascii(value);
        next.reasoning_effort_overridden = true;
    } else if (key == "temperature") {
        const auto t = parse_float(value);
        if (!t) return invalid("temperature expects a number in [0, 2]");
        next.temperature = *t;
    } else if (key == "max-tokens") {
        const auto n = parse_int<std::size_t>(value);
        if (!n) return invalid("max-tokens expects a positive integer");
        next.max_tokens = *n;
    } else if (key == "system-prompt") {
        next.system_prompt = std::string(value);
    } else {
        return invalid("unknown setting '" + std::string(raw_key) +
                       "' (keys: model, backend, precision, kv-cache, context, threads, mtp, prompt-lookup, "
                       "draft-tokens, permissions, effort, temperature, max-tokens, system-prompt, mcp.<name>)");
    }

    if (auto valid = validate_settings(next, defaults, models); !valid) return valid;
    if (runtime_changed) *runtime_changed = is_runtime_key(key) && next.runtime != target.runtime;
    target = std::move(next);
    return {};
}

static auto reset_setting_unvalidated(AgentSettings& target, const AgentSettings& defaults, std::string_view raw_key,
                                      bool* runtime_changed) -> Result<void> {
    if (runtime_changed) *runtime_changed = false;
    if (trim(raw_key).empty()) {
        if (runtime_changed) *runtime_changed = target.runtime != defaults.runtime;
        target = defaults;
        return {};
    }
    const auto key = canonical_key(raw_key);
    const auto before_runtime = target.runtime;
    if (key.starts_with("mcp.")) {
        const auto server = std::string(raw_key.substr(raw_key.find('.') + 1));
        const auto found = defaults.mcp_enabled.find(server);
        if (found == defaults.mcp_enabled.end()) return invalid("unknown MCP server: " + server);
        target.mcp_enabled[server] = found->second;
    } else if (key == "model") {
        target.runtime.model = defaults.runtime.model;
    } else if (key == "backend") {
        target.runtime.backend = defaults.runtime.backend;
    } else if (key == "precision") {
        target.runtime.precision = defaults.runtime.precision;
    } else if (key == "kv-cache-precision") {
        target.runtime.kv_cache_precision = defaults.runtime.kv_cache_precision;
    } else if (key == "context-size") {
        target.runtime.context_size = defaults.runtime.context_size;
    } else if (key == "threads") {
        target.runtime.threads = defaults.runtime.threads;
    } else if (key == "mtp") {
        target.runtime.mtp = defaults.runtime.mtp;
    } else if (key == "prompt-lookup") {
        target.runtime.prompt_lookup = defaults.runtime.prompt_lookup;
    } else if (key == "draft-tokens") {
        target.runtime.draft_tokens = defaults.runtime.draft_tokens;
    } else if (key == "permissions") {
        target.permissions = defaults.permissions;
    } else if (key == "reasoning-effort") {
        target.reasoning_effort = defaults.reasoning_effort;
        target.reasoning_effort_overridden = defaults.reasoning_effort_overridden;
    } else if (key == "temperature") {
        target.temperature = defaults.temperature;
    } else if (key == "max-tokens") {
        target.max_tokens = defaults.max_tokens;
    } else if (key == "system-prompt") {
        target.system_prompt = defaults.system_prompt;
    } else {
        return invalid("unknown setting: " + std::string(raw_key));
    }
    if (runtime_changed) *runtime_changed = target.runtime != before_runtime;
    return {};
}

auto reset_setting(AgentSettings& target, const AgentSettings& defaults, std::string_view raw_key,
                   bool* runtime_changed, std::span<const ModelProfile> models) -> Result<void> {
    auto next = target;
    bool changed = false;
    if (runtime_changed) *runtime_changed = false;
    if (auto result = reset_setting_unvalidated(next, defaults, raw_key, &changed); !result) return result;
    if (auto valid = validate_settings(next, defaults, models); !valid) return valid;
    target = std::move(next);
    if (runtime_changed) *runtime_changed = changed;
    return {};
}

auto settings_to_json(const AgentSettings& settings) -> Json {
    Json mcp = Json::object();
    for (const auto& [name, enabled] : settings.mcp_enabled) mcp[name] = enabled;
    return Json{
        {"model", settings.runtime.model},
        {"backend", settings.runtime.backend},
        {"precision", settings.runtime.precision},
        {"kv_cache_precision", settings.runtime.kv_cache_precision},
        {"context_size", settings.runtime.context_size},
        {"threads", settings.runtime.threads},
        {"mtp", settings.runtime.mtp},
        {"prompt_lookup", settings.runtime.prompt_lookup},
        {"draft_tokens", settings.runtime.draft_tokens},
        {"permissions", settings.permissions},
        {"reasoning_effort", settings.reasoning_effort},
        {"reasoning_effort_overridden", settings.reasoning_effort_overridden},
        {"temperature", settings.temperature},
        {"max_tokens", settings.max_tokens},
        {"system_prompt", settings.system_prompt},
        {"mcp_enabled", std::move(mcp)},
    };
}

auto settings_choices_json() -> Json {
    Json precisions = Json::array({"auto"});
    for (const auto name : core::enum_names<core::InferencePrecision>()) {
        if (name != "qat-fp32") precisions.push_back(std::string(name));
    }
    Json kv_precisions = Json::array();
    for (const auto name : core::enum_names<core::KVCachePrecision>()) kv_precisions.push_back(std::string(name));
    Json permissions = Json::array();
    for (const auto mode : PERMISSION_MODES) permissions.push_back(std::string(mode));
    Json efforts = Json::array({""});
    for (const auto& effort : checkpoint::package_reasoning_efforts())
        efforts.push_back(effort);
    return Json{
        {"precision", std::move(precisions)},
        {"kv_cache_precision", std::move(kv_precisions)},
        {"permissions", std::move(permissions)},
        {"reasoning_effort", std::move(efforts)},
        {"backend", Json::array({"auto", "cuda", "mps", "vulkan", "ynnpack", "npu"})},
    };
}

auto format_settings(const AgentSettings& current, const AgentSettings& defaults, const std::filesystem::path& path,
                     std::string_view effective_reasoning) -> std::string {
    std::ostringstream out;
    const auto row = [&](std::string_view key, const std::string& value, bool modified,
                         std::string_view note = {}) {
        out << (modified ? "* " : "  ") << std::left << std::setw(20) << key << value;
        if (!note.empty()) out << "  (" << note << ")";
        out << '\n';
    };
    const auto fmt_float = [](float v) {
        std::ostringstream s;
        s << std::setprecision(4) << v;
        return s.str();
    };
    out << "Runtime (server):\n";
    row("model", current.runtime.model.empty() ? "default (Gemma 4 E2B)" : current.runtime.model,
        current.runtime.model != defaults.runtime.model);
    row("backend", current.runtime.backend, current.runtime.backend != defaults.runtime.backend);
    row("precision", current.runtime.precision, current.runtime.precision != defaults.runtime.precision);
    row("kv-cache", current.runtime.kv_cache_precision,
        current.runtime.kv_cache_precision != defaults.runtime.kv_cache_precision);
    row("context", current.runtime.context_size ? std::to_string(current.runtime.context_size) : "auto",
        current.runtime.context_size != defaults.runtime.context_size);
    row("threads", current.runtime.threads ? std::to_string(current.runtime.threads) : "auto",
        current.runtime.threads != defaults.runtime.threads);
    row("mtp", current.runtime.mtp ? "on" : "off", current.runtime.mtp != defaults.runtime.mtp);
    row("prompt-lookup", current.runtime.prompt_lookup ? "on" : "off",
        current.runtime.prompt_lookup != defaults.runtime.prompt_lookup);
    if (current.runtime.draft_tokens || defaults.runtime.draft_tokens)
        row("draft-tokens", std::to_string(current.runtime.draft_tokens),
            current.runtime.draft_tokens != defaults.runtime.draft_tokens);

    out << "Behavior (instant):\n";
    row("permissions", current.permissions, current.permissions != defaults.permissions);
    const auto effort = effective_reasoning.empty() ? std::string_view(current.reasoning_effort) : effective_reasoning;
    row("effort", effort.empty() ? "default" : std::string(effort),
        current.reasoning_effort_overridden,
        effort != current.reasoning_effort ? "model default" : std::string_view{});
    row("temperature", fmt_float(current.temperature), std::abs(current.temperature - defaults.temperature) > 1e-6F);
    row("max-tokens", std::to_string(current.max_tokens), current.max_tokens != defaults.max_tokens);
    row("system-prompt",
        current.system_prompt == defaults.system_prompt
            ? "default"
            : ("custom (" + std::to_string(current.system_prompt.size()) + " bytes)"),
        current.system_prompt != defaults.system_prompt);

    if (!current.mcp_enabled.empty()) {
        out << "MCP servers:\n";
        for (const auto& [name, enabled] : current.mcp_enabled) {
            const auto found = defaults.mcp_enabled.find(name);
            const bool modified = found == defaults.mcp_enabled.end() || found->second != enabled;
            row("mcp." + name, enabled ? "on" : "off", modified);
        }
    }
    if (!path.empty()) out << "Saved overrides: " << path.string() << " (* = modified)\n";
    return out.str();
}

} // namespace kidi::agent
