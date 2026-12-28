#include "kidi/agent/tools/workspace.h"

#include "kidi/agent/tools/arguments.h"
#include "kidi/agent/tools/web.h"

#include <liteapp/core/base64.h>
#include <liteapp/workspace/workspace.h>
#include <liteapp/process/jobs.h>

#include <algorithm>
#include <cctype>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace kidi::agent::tools {
namespace {

using liteapp::workspace::Workspace;

// Temporary files of atomic writes; hidden from tools and never addressable.
constexpr auto TEMPORARY_PREFIX = ".kidi-agent-";

auto invalid(std::string message) -> std::unexpected<Error> {
    return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, std::move(message)});
}

auto from_liteapp(const liteapp::Error& error) -> std::unexpected<Error> {
    const auto code = error.code == "io"            ? ErrorCode::IO
                      : error.code == "unsupported" ? ErrorCode::UNSUPPORTED
                      : error.code == "cancelled" || error.code == "conflict" ? ErrorCode::RUNTIME
                                                                               : ErrorCode::INVALID_ARGUMENT;
    if (error.code == "binary") return invalid("expected UTF-8 text");
    return std::unexpected(Error{code, error.message});
}

constexpr std::size_t MAX_IMAGE_FILE_BYTES = 2 * 1024 * 1024;

auto image_extension_mime(std::string_view path) -> std::optional<std::string_view> {
    const auto dot = path.rfind('.');
    if (dot == std::string_view::npos) return std::nullopt;
    std::string ext(path.substr(dot));
    std::ranges::transform(ext, ext.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (ext == ".png") return std::string_view("image/png");
    if (ext == ".jpg" || ext == ".jpeg") return std::string_view("image/jpeg");
    return std::nullopt;
}

auto image_magic_mime(std::string_view bytes) -> std::optional<std::string_view> {
    constexpr std::string_view PNG("\x89PNG\r\n\x1a\n", 8);
    constexpr std::string_view JPEG("\xff\xd8\xff", 3);
    if (bytes.starts_with(PNG)) return std::string_view("image/png");
    if (bytes.starts_with(JPEG)) return std::string_view("image/jpeg");
    return std::nullopt;
}

// The JSON tool handlers; files and commands go through the shared liteapp workspace.
struct Tools {
    Workspace workspace;
    Workspace edit_workspace; // same root; edit_file rewrites whole files, so its size limit is larger
    std::shared_ptr<liteapp::process::Jobs> jobs;

    auto job_json(const liteapp::process::JobStatus& job, std::string_view output, std::uint64_t next_offset) const
        -> Json {
        Json json{
            {"job_id", job.id},
            {"command", job.arguments.size() == 3 && job.arguments[0] == "/bin/sh" ? Json(job.arguments[2])
                                                                                   : Json(job.arguments)},
            {"output", output},
            {"next_offset", next_offset},
            {"total_bytes", job.log_bytes},
            {"running", job.running()},
            {"exit_code", job.exit_code ? Json(*job.exit_code) : Json(nullptr)}};
        if (job.log_limit) json["log_limit"] = true;
        return json;
    }
    auto job_json(const liteapp::process::JobOutput& page) const -> Json {
        return job_json(page.job, page.text, page.next_offset);
    }

    auto job_id(const Json& args) const -> Result<std::int64_t> {
        auto value = size_argument(args, "job_id", 0);
        if (!value) return std::unexpected(value.error());
        if (!*value || *value > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
            return invalid("job_id must be a positive integer");
        return static_cast<std::int64_t>(*value);
    }

    auto read(const Json& args, std::stop_token stop) const -> Result<ToolOutput> {
        auto path = string_argument(args, "path");
        if (!path) return std::unexpected(path.error());
        const auto limit = workspace.options().limits.max_file_bytes;
        const auto offset = size_argument(args, "offset", 0);
        const auto max_bytes = size_argument(args, "max_bytes", std::min<std::size_t>(4096, limit));
        if (!offset) return std::unexpected(offset.error());
        if (!max_bytes) return std::unexpected(max_bytes.error());
        if (*offset == 0 && image_extension_mime(*path)) {
            auto bytes = workspace.read_bytes(*path, MAX_IMAGE_FILE_BYTES, stop);
            if (!bytes) return from_liteapp(bytes.error());
            const auto mime = image_magic_mime(*bytes);
            if (!mime) return invalid("expected a valid PNG or JPEG image");
            const auto encoded = liteapp::base64_encode(*bytes);
            return ToolOutput{
                "Image file: " + *path + " (" + std::to_string(bytes->size()) + " bytes, " + std::string(*mime) + ")",
                {"data:" + std::string(*mime) + ";base64," + encoded}};
        }
        auto page = workspace.read_page(*path, *offset, *max_bytes, stop);
        if (!page) return from_liteapp(page.error());
        if (!*offset && !page->next_offset) return ToolOutput{std::move(page->content)};
        return ToolOutput{Json{{"content", std::move(page->content)},
                               {"offset", page->offset},
                               {"next_offset", page->next_offset ? Json(*page->next_offset) : Json(nullptr)},
                               {"total_bytes", page->total_bytes}}
                              .dump()};
    }

    auto list(const Json& args, std::stop_token stop) const -> Result<ToolOutput> {
        if (stop.stop_requested()) return std::unexpected(Error{ErrorCode::RUNTIME, "cancelled"});
        auto path = string_argument(args, "path");
        if (!path) return std::unexpected(path.error());
        if (path->empty()) return invalid("expected a nonempty relative workspace path");
        auto entries = workspace.list(*path);
        if (!entries) return from_liteapp(entries.error());
        std::vector<std::string> names;
        for (auto& entry : *entries) names.push_back(std::move(entry.name));
        std::ranges::sort(names);
        return ToolOutput{Json(names).dump(-1, ' ', false, Json::error_handler_t::replace)};
    }

    auto write(const Json& args, std::stop_token stop) const -> Result<ToolOutput> {
        auto path = string_argument(args, "path");
        auto content = string_argument(args, "content");
        auto append = bool_argument(args, "append", false);
        if (!path) return std::unexpected(path.error());
        if (!content) return std::unexpected(content.error());
        if (!append) return std::unexpected(append.error());
        if (!*append) {
            auto written = workspace.write(*path, *content, std::nullopt, stop);
            if (!written) return from_liteapp(written.error());
            return ToolOutput{Json{{"written_bytes", content->size()}}.dump()};
        }
        if (stop.stop_requested()) return cancelled();
        if (content->size() > workspace.options().limits.max_file_bytes)
            return invalid("content exceeds max_file_bytes");
        auto existing = edit_workspace.read(*path);
        if (!existing && existing.error().code != "not_found") return from_liteapp(existing.error());
        std::string combined = existing ? std::move(existing->content) : std::string{};
        combined.append(*content);
        auto written =
            edit_workspace.write(*path, combined, existing ? std::optional(existing->modified_ns) : std::nullopt, stop);
        if (!written) return from_liteapp(written.error());
        return ToolOutput{Json{{"written_bytes", content->size()}, {"total_bytes", combined.size()}}.dump()};
    }

    auto edit(const Json& args, std::stop_token stop) const -> Result<ToolOutput> {
        auto path = string_argument(args, "path");
        auto old_text = string_argument(args, "old_text");
        auto new_text = string_argument(args, "new_text");
        if (!path) return std::unexpected(path.error());
        if (!old_text) return std::unexpected(old_text.error());
        if (!new_text) return std::unexpected(new_text.error());
        if (old_text->empty()) return invalid("old_text must be nonempty");
        if (stop.stop_requested()) return cancelled();
        auto file = edit_workspace.read(*path);
        if (!file) return from_liteapp(file.error());
        auto updated = replace_unique(file->content, *old_text, *new_text, *path);
        if (!updated) return std::unexpected(updated.error());
        auto written = edit_workspace.write(*path, *updated, file->modified_ns, stop);
        if (!written) return from_liteapp(written.error());
        return ToolOutput{Json{{"written_bytes", updated->size()}}.dump()};
    }

    auto make_directory(const Json& args, std::stop_token stop) const -> Result<ToolOutput> {
        if (stop.stop_requested()) return std::unexpected(Error{ErrorCode::RUNTIME, "cancelled"});
        auto path = string_argument(args, "path");
        if (!path) return std::unexpected(path.error());
        if (auto made = workspace.make_directory(*path); !made) return from_liteapp(made.error());
        return ToolOutput{"directory created"};
    }

    auto run(const Json& args, std::stop_token stop) const -> Result<ToolOutput> {
        auto command = string_argument(args, "command");
        if (!command) return std::unexpected(command.error());
        if (command->empty() || command->find('\0') != std::string::npos)
            return invalid("command must be nonempty text");
        auto timeout = size_argument(args, "timeout_ms", workspace.options().limits.command_timeout.count());
        if (!timeout) return std::unexpected(timeout.error());
        if (!*timeout || *timeout > 600000) return invalid("timeout_ms must be between 1 and 600000");
        if (args.contains("background") && !args["background"].is_boolean())
            return invalid("background must be a boolean");
        if (stop.stop_requested()) return cancelled();
        const auto background = args.value("background", false);
        auto id = jobs->start({.arguments = {"/bin/sh", "-c", *command}});
        if (!id) return from_liteapp(id.error());
        std::optional<liteapp::process::Jobs::ForegroundWait> wait_guard;
        if (!background) wait_guard.emplace(*jobs);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(*timeout);
        std::string output;
        std::uint64_t offset = 0;
        bool truncated = false;
        liteapp::process::JobOutput page;
        for (;;) {
            const auto now = std::chrono::steady_clock::now();
            const auto wait = background || now >= deadline
                                  ? std::chrono::milliseconds(0)
                                  : std::min(std::chrono::milliseconds(100),
                                             std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now));
            auto result = jobs->read_output(*id, {.offset = offset, .wait = wait}, stop);
            if (!result) {
                auto stopped = jobs->stop(*id);
                if (!stopped && stopped.error().code != "closed")
                    return invalid(result.error().message + "; failed to stop job: " + stopped.error().message);
                return from_liteapp(result.error());
            }
            page = std::move(*result);
            offset = page.next_offset;
            const auto room = workspace.options().limits.max_command_output -
                              std::min(workspace.options().limits.max_command_output, output.size());
            output.append(page.text, 0, room);
            truncated = truncated || page.text.size() > room;
            if (background || (wait_guard && wait_guard->yielded()) ||
                (page.job.exit_code && offset == page.job.log_bytes) || std::chrono::steady_clock::now() >= deadline)
                break;
        }
        auto json = job_json(page);
        json["output"] = std::move(output);
        if (truncated) json["truncated"] = true;
        if (!background && page.job.running()) {
            if (wait_guard && wait_guard->yielded())
                json["backgrounded"] = true;
            else
                json["timed_out"] = true;
        }
        return json.dump(-1, ' ', false, Json::error_handler_t::replace);
    }

    auto job_output(const Json& args, std::stop_token stop) const -> Result<ToolOutput> {
        if (!args.contains("job_id") || args["job_id"].is_null()) {
            if (stop.stop_requested()) return cancelled();
            auto result = jobs->list();
            if (!result) return from_liteapp(result.error());
            auto json = Json::array();
            for (const auto& job : *result) json.push_back(job_json(job, "", 0));
            return ToolOutput{json.dump(-1, ' ', false, Json::error_handler_t::replace)};
        }
        auto id = job_id(args);
        auto offset = size_argument(args, "offset", 0);
        auto wait = size_argument(args, "wait_ms", 0);
        if (!id) return std::unexpected(id.error());
        if (!offset) return std::unexpected(offset.error());
        if (!wait) return std::unexpected(wait.error());
        if (*wait > 300000) return invalid("wait_ms must not exceed 300000");
        auto result = jobs->read_output(
            *id, {.offset = static_cast<std::uint64_t>(*offset), .wait = std::chrono::milliseconds(*wait)}, stop);
        if (!result) return from_liteapp(result.error());
        return ToolOutput{job_json(*result).dump(-1, ' ', false, Json::error_handler_t::replace)};
    }

    auto job_stop(const Json& args, std::stop_token stop) const -> Result<ToolOutput> {
        if (stop.stop_requested()) return cancelled();
        auto id = job_id(args);
        if (!id) return std::unexpected(id.error());
        if (auto result = jobs->stop(*id); !result) return from_liteapp(result.error());
        return ToolOutput{"job stopped"};
    }
};

} // namespace

auto open_workspace_tools(const std::filesystem::path& root, WorkspaceOptions options) -> Result<SessionTools> {
    auto config = default_agent_config();
    if (!config) return std::unexpected(config.error());
    return open_workspace_tools(root, *config, options);
}

auto replace_unique(std::string_view content, std::string_view old_text, std::string_view new_text,
                    std::string_view path) -> Result<std::string> {
    if (old_text.empty()) return invalid("old_text must be nonempty");
    const auto pos = content.find(old_text);
    const auto suffix = path.empty() ? std::string{} : " in " + std::string(path);
    if (pos == std::string_view::npos) return invalid("old_text not found" + suffix);
    if (content.find(old_text, pos + 1) != std::string_view::npos)
        return invalid("old_text matches multiple locations" + suffix + "; include more context");
    std::string updated;
    updated.reserve(content.size() - old_text.size() + new_text.size());
    updated.append(content, 0, pos);
    updated.append(new_text);
    updated.append(content, pos + old_text.size(), std::string_view::npos);
    return updated;
}

auto open_workspace_tools(const std::filesystem::path& root, const AgentConfig& config, WorkspaceOptions options,
                          net::McpServers servers) -> Result<SessionTools> {
    const auto open_root = [&](std::size_t max_file_bytes) {
        return Workspace::open(root, {.limits = {.max_file_bytes = max_file_bytes,
                                                 .max_directory_entries = options.max_directory_entries,
                                                 .max_command_output = options.max_command_output,
                                                 .command_timeout = options.command_timeout},
                                      .temporary_prefix = TEMPORARY_PREFIX});
    };
    auto workspace = open_root(options.max_file_bytes);
    if (!workspace) return from_liteapp(workspace.error());
    auto edit_workspace = open_root(std::max(options.max_file_bytes, options.max_edit_file_bytes));
    if (!edit_workspace) return from_liteapp(edit_workspace.error());
    std::shared_ptr<liteapp::process::Jobs> jobs;
    if (std::ranges::any_of(config.tools, [](const ToolRegistration& tool) {
            return tool.handler == "run_command" || tool.handler == "job_output" || tool.handler == "job_stop";
        })) {
        auto opened = liteapp::process::Jobs::open(root, options.job_options);
        if (!opened) return from_liteapp(opened.error());
        jobs = std::shared_ptr<liteapp::process::Jobs>(std::move(*opened));
    }
    auto tools = std::make_shared<const Tools>(Tools{std::move(*workspace), std::move(*edit_workspace), jobs});
    const std::vector<Tool> fixed{
        {{.name = "read_file"},
         Capability::READ,
         [tools](const Json& args, std::stop_token stop) { return tools->read(args, stop); }},
        {{.name = "list_files"},
         Capability::READ,
         [tools](const Json& args, std::stop_token stop) { return tools->list(args, stop); }},
        {{.name = "write_file"},
         Capability::WRITE,
         [tools](const Json& args, std::stop_token stop) { return tools->write(args, stop); }},
        {{.name = "edit_file"},
         Capability::WRITE,
         [tools](const Json& args, std::stop_token stop) { return tools->edit(args, stop); }},
        {{.name = "make_directory"},
         Capability::WRITE,
         [tools](const Json& args, std::stop_token stop) { return tools->make_directory(args, stop); }},
        {.spec = {.name = "run_command"},
         .capability = Capability::EXECUTE,
         .invoke = [tools](const Json& args, std::stop_token stop) { return tools->run(args, stop); }},
        {.spec = {.name = "job_output"},
         .capability = Capability::EXECUTE,
         .invoke = [tools](const Json& args, std::stop_token stop) { return tools->job_output(args, stop); },
         .skip_approval = true},
        {.spec = {.name = "job_stop"},
         .capability = Capability::EXECUTE,
         .invoke = [tools](const Json& args, std::stop_token stop) { return tools->job_stop(args, stop); },
         .skip_approval = true},
    };
    if (servers.empty()) servers = net::mcp_servers(config.mcp_servers);
    auto handlers = web_tool_handlers({.servers = std::move(servers)});
    for (const auto& tool : fixed) handlers.push_back(fixed_handler(tool));
    auto configured = configure_tools(config, handlers);
    if (!configured) return std::unexpected(configured.error());
    return SessionTools{std::move(*configured), std::move(jobs)};
}

auto workspace_tools(const std::filesystem::path& root, WorkspaceOptions options) -> Result<std::vector<Tool>> {
    auto opened = open_workspace_tools(root, options);
    if (!opened) return std::unexpected(opened.error());
    return std::move(opened->tools);
}

auto workspace_tools(const std::filesystem::path& root, const AgentConfig& config, WorkspaceOptions options,
                     net::McpServers servers) -> Result<std::vector<Tool>> {
    auto opened = open_workspace_tools(root, config, options, std::move(servers));
    if (!opened) return std::unexpected(opened.error());
    return std::move(opened->tools);
}

} // namespace kidi::agent::tools
