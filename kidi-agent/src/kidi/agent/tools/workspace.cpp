#include "kidi/agent/tools/workspace.h"

#include "kidi/agent/tools/arguments.h"
#include "kidi/agent/tools/web.h"

#include <liteapp/workspace/workspace.h>
#include <liteapp/workspace/jobs.h>

#include <algorithm>
#include <atomic>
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


// The JSON tool handlers; files and commands go through the shared liteapp workspace.
struct Tools {
    struct Control {
        std::atomic<bool> running{false};
        std::atomic<bool> background{false};
    };
    Workspace workspace;
    std::unique_ptr<liteapp::workspace::Jobs> jobs;
    std::shared_ptr<Control> control;

    auto job_json(const liteapp::workspace::JobOutput& result) const -> Json {
        return {{"job_id", result.id},
                {"command", result.arguments.size() == 3 && result.arguments[0] == "/bin/sh" ? Json(result.arguments[2])
                                                                                             : Json(result.arguments)},
                {"output", result.output},
                {"next_offset", result.next_offset},
                {"total_bytes", result.total_bytes},
                {"log_path", result.log_path.string()},
                {"running", !result.exit_code.has_value()},
                {"exit_code", result.exit_code ? Json(*result.exit_code) : Json(nullptr)}};
    }

    auto job_id(const Json& args) const -> Result<std::int64_t> {
        auto value = size_argument(args, "job_id", 0);
        if (!value) return std::unexpected(value.error());
        if (!*value || *value > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
            return invalid("job_id must be a positive integer");
        return static_cast<std::int64_t>(*value);
    }

    auto read(const Json& args, std::stop_token stop) const -> Result<std::string> {
        auto path = string_argument(args, "path");
        if (!path) return std::unexpected(path.error());
        const auto limit = workspace.options().limits.max_file_bytes;
        const auto offset = size_argument(args, "offset", 0);
        const auto max_bytes = size_argument(args, "max_bytes", std::min<std::size_t>(4096, limit));
        if (!offset) return std::unexpected(offset.error());
        if (!max_bytes) return std::unexpected(max_bytes.error());
        auto page = workspace.read_page(*path, *offset, *max_bytes, stop);
        if (!page) return from_liteapp(page.error());
        if (!*offset && !page->next_offset) return std::move(page->content);
        return Json{{"content", std::move(page->content)},
                    {"offset", page->offset},
                    {"next_offset", page->next_offset ? Json(*page->next_offset) : Json(nullptr)},
                    {"total_bytes", page->total_bytes}}.dump();
    }

    auto list(const Json& args, std::stop_token stop) const -> Result<std::string> {
        if (stop.stop_requested()) return std::unexpected(Error{ErrorCode::RUNTIME, "cancelled"});
        auto path = string_argument(args, "path");
        if (!path) return std::unexpected(path.error());
        if (path->empty()) return invalid("expected a nonempty relative workspace path");
        auto entries = workspace.list(*path);
        if (!entries) return from_liteapp(entries.error());
        std::vector<std::string> names;
        for (auto& entry : *entries) names.push_back(std::move(entry.name));
        std::ranges::sort(names);
        return Json(names).dump(-1, ' ', false, Json::error_handler_t::replace);
    }

    auto write(const Json& args, std::stop_token stop) const -> Result<std::string> {
        auto path = string_argument(args, "path");
        auto content = string_argument(args, "content");
        if (!path) return std::unexpected(path.error());
        if (!content) return std::unexpected(content.error());
        auto written = workspace.write(*path, *content, std::nullopt, stop);
        if (!written) return from_liteapp(written.error());
        return Json{{"written_bytes", content->size()}}.dump();
    }

    auto make_directory(const Json& args, std::stop_token stop) const -> Result<std::string> {
        if (stop.stop_requested()) return std::unexpected(Error{ErrorCode::RUNTIME, "cancelled"});
        auto path = string_argument(args, "path");
        if (!path) return std::unexpected(path.error());
        if (auto made = workspace.make_directory(*path); !made) return from_liteapp(made.error());
        return std::string("directory created");
    }

    auto run(const Json& args, std::stop_token stop) const -> Result<std::string> {
        auto command = string_argument(args, "command");
        if (!command) return std::unexpected(command.error());
        if (command->empty() || command->find('\0') != std::string::npos)
            return invalid("command must be nonempty text");
        auto timeout = size_argument(args, "timeout_ms", workspace.options().limits.command_timeout.count());
        if (!timeout) return std::unexpected(timeout.error());
        if (!*timeout || *timeout > 600000) return invalid("timeout_ms must be between 1 and 600000");
        for (const auto* key : {"background", "interactive"})
            if (args.contains(key) && !args[key].is_boolean()) return invalid(std::string(key) + " must be a boolean");
        if (stop.stop_requested()) return cancelled();
        const auto background = args.value("background", false);
        auto id = jobs->start({"/bin/sh", "-c", *command}, args.value("interactive", false));
        if (!id) return from_liteapp(id.error());
        control->background = false;
        control->running = !background;
        struct Clear {
            std::shared_ptr<Control> control;
            ~Clear() { control->running = false; }
        } clear{control};
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(*timeout);
        std::string output;
        std::uint64_t offset = 0;
        bool truncated = false;
        liteapp::workspace::JobOutput page;
        for (;;) {
            const auto now = std::chrono::steady_clock::now();
            const auto wait = background || now >= deadline
                                  ? std::chrono::milliseconds(0)
                                  : std::min(std::chrono::milliseconds(100),
                                             std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now));
            auto result = jobs->output(*id, offset, 4096, wait, stop);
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
            output.append(page.output, 0, room);
            truncated = truncated || page.output.size() > room;
            if (background || control->background || (page.exit_code && offset == page.total_bytes) ||
                std::chrono::steady_clock::now() >= deadline)
                break;
        }
        auto json = job_json(page);
        json["output"] = std::move(output);
        if (truncated) json["truncated"] = true;
        if (!background && !page.exit_code) {
            if (control->background)
                json["backgrounded"] = true;
            else
                json["timed_out"] = true;
        }
        return json.dump(-1, ' ', false, Json::error_handler_t::replace);
    }

    auto job_output(const Json& args, std::stop_token stop) const -> Result<std::string> {
        auto id = job_id(args);
        auto offset = size_argument(args, "offset", 0);
        auto wait = size_argument(args, "wait_ms", 0);
        if (!id) return std::unexpected(id.error());
        if (!offset) return std::unexpected(offset.error());
        if (!wait) return std::unexpected(wait.error());
        if (*wait > 300000) return invalid("wait_ms must not exceed 300000");
        auto result = jobs->output(*id, *offset, 4096, std::chrono::milliseconds(*wait), stop);
        if (!result) return from_liteapp(result.error());
        return job_json(*result).dump(-1, ' ', false, Json::error_handler_t::replace);
    }

    auto job_input(const Json& args, std::stop_token stop) const -> Result<std::string> {
        if (stop.stop_requested()) return cancelled();
        auto id = job_id(args);
        auto text = string_argument(args, "text");
        if (!id) return std::unexpected(id.error());
        if (!text) return std::unexpected(text.error());
        if (auto result = jobs->input(*id, *text); !result) return from_liteapp(result.error());
        return std::string("input sent");
    }

    auto job_stop(const Json& args, std::stop_token stop) const -> Result<std::string> {
        if (stop.stop_requested()) return cancelled();
        auto id = job_id(args);
        if (!id) return std::unexpected(id.error());
        if (auto result = jobs->stop(*id); !result) return from_liteapp(result.error());
        return std::string("job stopped");
    }

    auto job_list(std::stop_token stop) const -> Result<std::string> {
        if (stop.stop_requested()) return cancelled();
        auto result = jobs->list();
        if (!result) return from_liteapp(result.error());
        auto json = Json::array();
        for (const auto& job : *result) json.push_back(job_json(job));
        return json.dump(-1, ' ', false, Json::error_handler_t::replace);
    }
};

} // namespace

auto workspace_tools(const std::filesystem::path& root, WorkspaceOptions options) -> Result<std::vector<Tool>> {
    auto config = default_agent_config();
    if (!config) return std::unexpected(config.error());
    return workspace_tools(root, *config, options);
}

auto workspace_tools(const std::filesystem::path& root, const AgentConfig& config, WorkspaceOptions options,
                     net::McpServers servers) -> Result<std::vector<Tool>> {
    auto workspace = Workspace::open(root, {.limits = {.max_file_bytes = options.max_file_bytes,
                                                       .max_directory_entries = options.max_directory_entries,
                                                       .max_command_output = options.max_command_output,
                                                       .command_timeout = options.command_timeout},
                                            .temporary_prefix = TEMPORARY_PREFIX});
    if (!workspace) return from_liteapp(workspace.error());
    std::unique_ptr<liteapp::workspace::Jobs> jobs;
    if (std::ranges::any_of(config.tools, [](const ToolRegistration& tool) {
            return tool.handler == "run_command" || tool.handler == "job_output" || tool.handler == "job_input" ||
                   tool.handler == "job_stop" || tool.handler == "job_list";
        })) {
        auto opened = liteapp::workspace::Jobs::open(root);
        if (!opened) return from_liteapp(opened.error());
        jobs = std::move(*opened);
    }
    auto tools = std::make_shared<const Tools>(
        Tools{std::move(*workspace), std::move(jobs), std::make_shared<Tools::Control>()});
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
        {{.name = "make_directory"},
         Capability::WRITE,
         [tools](const Json& args, std::stop_token stop) { return tools->make_directory(args, stop); }},
        {.spec = {.name = "run_command"},
         .capability = Capability::EXECUTE,
         .invoke = [tools](const Json& args, std::stop_token stop) { return tools->run(args, stop); },
         .close = [tools] { tools->jobs->close_all(); },
         .background =
             [tools] {
                 if (!tools->control->running) return false;
                 tools->control->background = true;
                 return true;
             }},
        {.spec = {.name = "job_output"},
         .capability = Capability::EXECUTE,
         .invoke = [tools](const Json& args, std::stop_token stop) { return tools->job_output(args, stop); },
         .close = [tools] { tools->jobs->close_all(); }},
        {.spec = {.name = "job_input"},
         .capability = Capability::EXECUTE,
         .invoke = [tools](const Json& args, std::stop_token stop) { return tools->job_input(args, stop); },
         .close = [tools] { tools->jobs->close_all(); }},
        {.spec = {.name = "job_stop"},
         .capability = Capability::EXECUTE,
         .invoke = [tools](const Json& args, std::stop_token stop) { return tools->job_stop(args, stop); },
         .close = [tools] { tools->jobs->close_all(); }},
        {.spec = {.name = "job_list"},
         .capability = Capability::EXECUTE,
         .invoke = [tools](const Json&, std::stop_token stop) { return tools->job_list(stop); },
         .close = [tools] { tools->jobs->close_all(); }},
    };
    if (servers.empty()) servers = net::mcp_servers(config.mcp_servers);
    auto handlers = web_tool_handlers({.servers = std::move(servers)});
    for (const auto& tool : fixed) handlers.push_back(fixed_handler(tool));
    return configure_tools(config, handlers);
}

} // namespace kidi::agent::tools
