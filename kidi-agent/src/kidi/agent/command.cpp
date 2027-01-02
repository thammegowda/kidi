#include "kidi/agent/command.h"
#include "kidi/agent/chat/client.h"
#include "kidi/agent/session.h"
#include "kidi/agent/net/sign_in.h"
#include "kidi/agent/ui/terminal.h"
#include "kidi/agent/transcript.h"
#include "kidi/agent/tools/workspace.h"
#include "kidi/checkpoint/packages.h"
#if defined(KIDI_AGENT_WEB)
#include "kidi/agent/ui/web.h"
#endif

#include <algorithm>
#include <iostream>
#include <iomanip>
#include <liteapp/process/child_groups.h>
#include <mutex>
#include <sstream>
#include <set>
#include <stop_token>
#include <thread>

namespace kidi::agent {

using ui::InputState;
using ui::Terminal;
using ui::terminal_text;
using ui::TerminalTone;

auto configure_parser(cli::ArgumentParser& parser, bool managed) -> void {
    if (managed) {
        parser.description(
            "Local agent for chat and workspace tasks. Starts or reuses a localhost background Kidi inference server.");
        parser.add_argument("-m", "--model")
            .default_value(std::string{})
            .help("local directory or @owner/model (default: Gemma 4 E2B)");
    } else {
        parser.description("Local agent for chat and workspace tasks. Connects to an existing Kidi server over HTTP.");
        parser.add_argument("--base-url").dest("base_url").default_value(std::string("http://127.0.0.1:18097/v1"));
    }
    parser.add_argument("-w", "--workspace").default_value(std::filesystem::path("."));
    parser.add_argument("--config")
        .default_value(std::filesystem::path{})
        .help("trusted agent YAML (default: embedded agent.yaml; never auto-loaded from the workspace)");
    parser.add_argument("--system")
        .default_value(std::string{})
        .help("replaces the config's prompts.system (prompts.tools is still appended when tools are offered)");
    parser.add_argument("-p", "--prompt").default_value(std::string{}).help("one-shot task; otherwise interactive");
    parser.add_argument("--color").default_value(std::string("auto")).choices({"auto", "always", "never"});
    parser.add_argument("--no-save")
        .dest("no_save")
        .action(cli::Action::STORE_TRUE)
        .help("do not save a local workspace-scoped JSONL transcript or write the MCP tool-list cache");
    parser.add_argument("--permissions")
        .default_value(std::string("ask"))
        .choices({"none", "read-only", "ask", "workspace-write", "full-access"})
        .help(
            "none: plain chat without tools; read-only: read files only; ask: ask before writes, commands and web "
            "requests (default); workspace-write: allow writes but ask before commands and web requests; "
            "full-access: allow all");
    parser.add_argument("--max-steps").dest("max_steps").default_value<std::size_t>(64);
    parser.add_argument("--max-tool-calls").dest("max_tool_calls").default_value<std::size_t>(256);
    parser.add_argument("--max-tokens")
        .dest("max_tokens")
        .default_value<std::size_t>(16384)
        .help("token limit for one model reply, including reasoning and tool arguments");
    const auto efforts = checkpoint::package_reasoning_efforts();
    std::vector<std::string_view> effort_choices(efforts.begin(), efforts.end());
    parser.add_argument("--reasoning-effort")
        .dest("reasoning_effort")
        .default_value(std::string{})
        .choices(effort_choices)
        .help("thinking effort for model replies (default: first label in packages.jsonl)");
    parser.add_argument("--temperature")
        .default_value<double>(-1)
        .help("sampling temperature; 0 is greedy (default: the agent config's sampling.temperature)");
    parser.add_argument("--timeout-ms")
        .dest("timeout_ms")
        .default_value<std::int64_t>(120000)
        .help("abort a model request after this long without any response bytes");
    parser.add_argument("--web")
        .action(cli::Action::STORE_TRUE)
        .help("open the agent in a local web UI with a file tree, editor, diffs and terminal");
    parser.add_argument("--port")
        .default_value<std::int32_t>(0)
        .help("loopback port for --web (default: any free port)");
    parser.add_argument("--web-assets")
        .dest("web_assets")
        .default_value(std::filesystem::path{})
        .help("serve the --web UI live from a checkout's kidi-agent/web, per its assets.txt (UI edits need a reload)");
}

auto agent_command(const cli::Namespace& arguments, ProviderFactory create_provider, SpeechFactory create_speech,
                   ManagedRuntime runtime) -> int {
    // One-shot runs keep default signal handling; make a Ctrl-C or SIGTERM there stop jobs and MCP servers too.
    liteapp::process::kill_child_groups_on_fatal_signals();
    const auto& config_path = arguments.get<std::filesystem::path>("config");
    auto config = config_path.empty() ? default_agent_config() : load_agent_config(config_path);
    if (!config) {
        std::cerr << "kidi-agent: " << terminal_text(config.error().message) << '\n';
        return 1;
    }
    const bool managed = static_cast<bool>(runtime.create_provider);
    const bool save_enabled = !arguments.get<bool>("no_save");
    const auto settings_path = default_settings_path();
    const auto default_threads = arguments.contains("threads") ? arguments.get<std::int32_t>("threads") : 0;
    const auto defaults = default_agent_settings(*config, default_threads);
    AgentSettings persisted = defaults;
    if (auto loaded = load_user_settings(settings_path); !loaded) {
        std::cerr << "kidi-agent: warning: ignoring " << settings_path.string() << ": "
                  << terminal_text(loaded.error().message) << '\n';
    } else if (!loaded->empty()) {
        if (auto applied = apply_settings_patch(persisted, *loaded, defaults, config->models); !applied) {
            std::cerr << "kidi-agent: warning: ignoring invalid user settings in " << settings_path.string() << ": "
                      << terminal_text(applied.error().message) << '\n';
            persisted = defaults;
        }
    }

    AgentSettings active = persisted;
    // Explicit CLI flags override persisted user settings for this invocation without mutating settings.json.
    if (arguments.is_provided("model")) active.runtime.model = arguments.get<std::string>("model");
    if (arguments.contains("backend") && arguments.is_provided("backend"))
        active.runtime.backend = arguments.get<std::string>("backend");
    if (arguments.contains("precision") && arguments.is_provided("precision"))
        active.runtime.precision = arguments.get<std::string>("precision");
    if (arguments.contains("kv_cache_precision") && arguments.is_provided("kv_cache_precision"))
        active.runtime.kv_cache_precision = arguments.get<std::string>("kv_cache_precision");
    if (arguments.contains("context_size") && arguments.is_provided("context_size"))
        active.runtime.context_size = arguments.get<std::size_t>("context_size");
    if (arguments.contains("threads") && arguments.is_provided("threads"))
        active.runtime.threads = arguments.get<std::int32_t>("threads");
    if (arguments.contains("mtp") && arguments.is_provided("mtp")) {
        active.runtime.mtp = arguments.get<bool>("mtp");
        if (active.runtime.mtp) active.runtime.prompt_lookup = false;
    }
    if (arguments.contains("prompt_lookup") && arguments.is_provided("prompt_lookup")) {
        active.runtime.prompt_lookup = arguments.get<bool>("prompt_lookup");
        if (active.runtime.prompt_lookup) active.runtime.mtp = false;
    }
    if (arguments.contains("mtp") && arguments.contains("prompt_lookup") && arguments.is_provided("mtp") &&
        arguments.is_provided("prompt_lookup") && arguments.get<bool>("mtp") && arguments.get<bool>("prompt_lookup")) {
        std::cerr << "kidi-agent: --mtp and --prompt-lookup are mutually exclusive\n";
        return 1;
    }
    if (arguments.contains("draft_tokens") && arguments.is_provided("draft_tokens"))
        active.runtime.draft_tokens = arguments.get<std::size_t>("draft_tokens");
    if (arguments.is_provided("permissions")) active.permissions = arguments.get<std::string>("permissions");
    if (arguments.is_provided("reasoning_effort")) {
        active.reasoning_effort = arguments.get<std::string>("reasoning_effort");
        active.reasoning_effort_overridden = true;
    }
    if (arguments.is_provided("temperature")) {
        const auto temperature = arguments.get<double>("temperature");
        if (temperature < 0 || temperature > 2) {
            std::cerr << "kidi-agent: --temperature must be in [0, 2]\n";
            return 1;
        }
        active.temperature = static_cast<float>(temperature);
    }
    if (arguments.is_provided("max_tokens")) active.max_tokens = arguments.get<std::size_t>("max_tokens");
    if (arguments.is_provided("system")) {
        if (const auto& system = arguments.get<std::string>("system"); !system.empty()) active.system_prompt = system;
    }
    if (auto valid = validate_settings(active, defaults, config->models); !valid) {
        std::cerr << "kidi-agent: " << terminal_text(valid.error().message) << '\n';
        return 1;
    }

    const auto timeout_ms = arguments.get<std::int64_t>("timeout_ms");
    if (timeout_ms <= 0) {
        std::cerr << "kidi-agent: positive --max-tokens and --timeout-ms are required\n";
        return 1;
    }
    const auto base_url = arguments.contains("base_url") ? arguments.get<std::string>("base_url") : std::string{};
    const auto build_chat = [&](const AgentSettings& s) -> chat::ChatClientOptions {
        chat::ChatClientOptions opts{
            .model =
                managed ? s.runtime.model : (s.runtime.model.empty() ? std::string("kidi-local") : s.runtime.model),
            .max_tokens = s.max_tokens,
            .temperature = s.temperature,
            .top_p = config->sampling.top_p,
            .top_k = config->sampling.top_k,
            .reasoning_effort = effective_reasoning_effort(s, defaults, config->models),
            .timeout = std::chrono::milliseconds(timeout_ms),
        };
        if (!base_url.empty()) opts.base_url = base_url;
        return opts;
    };
    const auto build_config = [&](const AgentSettings& s) -> AgentConfig {
        AgentConfig effective = *config;
        effective.system_prompt = s.system_prompt;
        for (auto& [name, server] : effective.mcp_servers) {
            if (const auto found = s.mcp_enabled.find(name); found != s.mcp_enabled.end())
                server.enabled = found->second;
        }
        std::erase_if(effective.tools, [&](const ToolRegistration& tool) {
            if (!tool.config.is_object() || !tool.config.contains("server") || !tool.config["server"].is_string())
                return false;
            const auto name = tool.config["server"].get<std::string>();
            const auto found = effective.mcp_servers.find(name);
            return found != effective.mcp_servers.end() && !found->second.enabled;
        });
        return effective;
    };

    const auto workspace_path = arguments.get<std::filesystem::path>("workspace");
    struct ToolBundle {
        std::function<Result<SessionTools>()> make_tools;
        net::ToolDiscovery discover_tools;
        std::string system_prompt;
    };
    const auto build_tools = [&](const AgentSettings& s, const Permissions& perms) -> Result<ToolBundle> {
        auto effective = build_config(s);
        auto servers = net::mcp_servers(effective.mcp_servers);
        auto make_tools = [workspace_path, effective, servers]() -> Result<SessionTools> {
            return tools::open_workspace_tools(workspace_path, effective, {}, servers);
        };
        auto probe_tools = make_tools();
        if (!probe_tools) return std::unexpected(probe_tools.error());
        const bool has_offered_tools = std::ranges::any_of(probe_tools->tools, [&](const Tool& tool) {
            return perms.access(tool.capability) != Access::DENY;
        });
        std::string system_prompt = effective.system_prompt;
        if (!effective.tools_prompt.empty() && has_offered_tools) {
            if (!system_prompt.ends_with('\n')) system_prompt += '\n';
            system_prompt += effective.tools_prompt;
        }
        // Listing a server's tools is itself a request, so --permissions none never contacts MCP servers.
        const bool allow_network = perms.network != Access::DENY;
        const bool allow_execute = perms.execute != Access::DENY;
        auto discover_tools = (!allow_network && !allow_execute)
                                  ? net::ToolDiscovery{}
                                  : net::mcp_tool_discovery(effective.mcp_servers, servers,
                                                            {.workspace = workspace_path,
                                                             .allow_network = allow_network,
                                                             .allow_execute = allow_execute,
                                                             .save_cache = save_enabled});
        return ToolBundle{std::move(make_tools), std::move(discover_tools), std::move(system_prompt)};
    };

    auto perms = permissions_for_mode(active.permissions);
    if (!perms) {
        std::cerr << "kidi-agent: " << terminal_text(perms.error().message) << '\n';
        return 1;
    }
    auto bundle = build_tools(active, *perms);
    if (!bundle) {
        std::cerr << "kidi-agent: " << terminal_text(bundle.error().message) << '\n';
        return 1;
    }

    const auto merge_models = [config_models = config->models, list_fn = runtime.list_models]() {
        const auto discovered = list_fn ? list_fn() : std::vector<ModelChoice>{};
        std::vector<ModelChoice> out;
        std::set<std::string> seen;
        for (const auto& profile : config_models) {
            const auto found = std::ranges::find(discovered, profile.id, &ModelChoice::id);
            ModelChoice choice{
                .id = profile.id,
                .group = profile.family.empty() ? (found != discovered.end() ? found->group : std::string("chat"))
                                                : profile.family,
                .cached = found != discovered.end() && found->cached,
                .name = profile.name,
                .description = profile.description,
                .precisions = profile.precisions,
                .kv_cache_precisions = profile.kv_cache_precisions,
                .default_precision = profile.default_precision,
                .default_kv_cache_precision = profile.default_kv_cache_precision,
                .reasoning_efforts = model_reasoning_efforts(profile.id, config_models),
                .supports_mtp = profile.supports_mtp,
                .supports_vision = profile.supports_vision,
            };
            seen.insert(choice.id);
            out.push_back(std::move(choice));
        }
        for (const auto& entry : discovered) {
            if (seen.insert(entry.id).second) out.push_back(entry);
        }
        return out;
    };
    runtime.list_models = merge_models;

    auto runtime_state = std::make_shared<RuntimeSettings>(active.runtime);
    auto live_settings = std::make_shared<AgentSettings>(active);
    auto pending_restart = std::make_shared<bool>(arguments.contains("restart") && arguments.get<bool>("restart"));
    ProviderFactory provider_factory =
        managed ? ProviderFactory([runtime_state, pending_restart,
                                   fn = std::move(runtime.create_provider)](chat::ChatClientOptions chat) {
                      const bool do_restart = std::exchange(*pending_restart, false);
                      return fn(std::move(chat), *runtime_state, do_restart);
                  })
                : std::move(create_provider);

    RunOptions options{.permissions = *perms,
                       .max_model_calls = arguments.get<std::size_t>("max_steps"),
                       .max_tool_calls = arguments.get<std::size_t>("max_tool_calls"),
                       .continue_prompt = config->continue_prompt,
                       .compact_prompt = config->compact_prompt};
    const auto& prompt = arguments.get<std::string>("prompt");
    const bool interactive = prompt.empty();
    SessionOptions session_options{.chat = build_chat(active),
                                   .run = std::move(options),
                                   .make_tools = std::move(bundle->make_tools),
                                   .system_prompt = std::move(bundle->system_prompt),
                                   .workspace = workspace_path,
                                   .mode = active.permissions,
                                   .save = save_enabled,
                                   .announce_transcript = interactive,
                                   .allow_subagents = active.permissions != "none",
                                   .create_provider = std::move(provider_factory),
                                   .discover_tools = std::move(bundle->discover_tools)};
#if defined(KIDI_AGENT_WEB)
    if (arguments.get<bool>("web")) {
        if (!interactive) {
            std::cerr << "kidi-agent: --web and --prompt cannot be combined\n";
            return 1;
        }
        ui::WebController controller{
            .managed = managed,
            .save_enabled = save_enabled,
            .settings_path = settings_path,
            .defaults = defaults,
            .persisted = persisted,
            .active = active,
            .model_profiles = config->models,
        };
        for (const auto& [name, server] : config->mcp_servers) {
            std::string target;
            if (!server.url.empty()) {
                target = server.url;
            } else {
                for (std::size_t i = 0; i < server.command.size(); ++i) {
                    if (i) target += ' ';
                    target += server.command[i];
                }
            }
            controller.mcp_servers.push_back({
                .name = name,
                .transport = server.url.empty() ? "stdio" : "http",
                .target = std::move(target),
                .default_enabled = server.enabled,
            });
        }
        controller.list_models = runtime.list_models;
        controller.server_status = runtime.server_status;
        if (runtime.stop_server)
            controller.stop_server = [stop = runtime.stop_server, build_chat,
                                      live_settings](AgentSession& live_session) -> Result<void> {
                if (auto stopped = stop(); !stopped) return stopped;
                return live_session.update_chat(build_chat(*live_settings), true);
            };
        controller.apply_settings = [&, runtime_state, live_settings](AgentSession& live_session, SessionOptions& opts,
                                                                      const AgentSettings& next,
                                                                      bool reload_provider,
                                                                      bool connect_now) -> Result<void> {
            const auto& previous = *live_settings;
            const bool tools_changed =
                next.permissions != previous.permissions || next.mcp_enabled != previous.mcp_enabled;
            const bool prompt_changed = next.system_prompt != previous.system_prompt;
            ToolBundle next_bundle;
            auto next_permissions = opts.run.permissions;
            if (tools_changed || prompt_changed) {
                auto permissions = permissions_for_mode(next.permissions);
                if (!permissions) return std::unexpected(permissions.error());
                next_permissions = *permissions;
                auto built = build_tools(next, next_permissions);
                if (!built) return std::unexpected(built.error());
                next_bundle = std::move(*built);
            }
            const auto next_chat = build_chat(next);
            const auto prev_runtime = *runtime_state;
            *runtime_state = next.runtime;
            if (auto updated = live_session.update_chat(next_chat, reload_provider); !updated) {
                *runtime_state = prev_runtime;
                return updated;
            }
            if (connect_now) {
                if (auto connected = live_session.connect(); !connected) {
                    *runtime_state = prev_runtime;
                    (void)live_session.update_chat(opts.chat, true);
                    return connected;
                }
            }
            if (tools_changed) {
                live_session.update_permissions(next.permissions, next_permissions);
                live_session.update_tools(next_bundle.make_tools, next_bundle.discover_tools);
            }
            if (tools_changed || prompt_changed) live_session.set_system_prompt(next_bundle.system_prompt);
            opts.chat = next_chat;
            opts.mode = next.permissions;
            opts.run.permissions = next_permissions;
            opts.allow_subagents = next.permissions != "none";
            if (tools_changed) {
                opts.make_tools = std::move(next_bundle.make_tools);
                opts.discover_tools = std::move(next_bundle.discover_tools);
            }
            if (tools_changed || prompt_changed) opts.system_prompt = std::move(next_bundle.system_prompt);
            *live_settings = next;
            return {};
        };
        controller.reload_server = [managed, pending_restart](AgentSession& live_session) -> Result<void> {
            if (!managed)
                return std::unexpected(
                    Error{ErrorCode::UNSUPPORTED, "connected to an external server; reload requires managed mode"});
            *pending_restart = true;
            if (auto connected = live_session.connect(); !connected) {
                *pending_restart = false;
                return connected;
            }
            return {};
        };
        auto speech = create_speech ? create_speech(config->speech) : Speech{};
        return ui::web_agent(std::move(session_options), std::move(speech), arguments.get<std::int32_t>("port"),
                             arguments.get<std::filesystem::path>("web_assets"), std::move(controller));
    }
#else
    static_cast<void>(create_speech);
    if (arguments.get<bool>("web")) {
        std::cerr << "kidi-agent: this build has no web UI; use the kidi CLI (kidi agent --web)\n";
        return 1;
    }
#endif
    Terminal terminal(arguments.get<std::string>("color"));
    bool input_closed = false;
    std::unique_ptr<AgentSession> session;
    SessionView view;
    if (interactive && terminal.interactive())
        view.stream = [&](std::string_view text, bool thinking) { terminal.stream(text, thinking); };
    view.busy = [&](std::string_view phase, bool tool) { terminal.activity(phase, tool); };
    view.idle = [&](bool failed) {
        terminal.end_stream();
        terminal.finish_activity(failed);
    };
    view.reply = [&](const Message& reply, bool streamed_reasoning, bool streamed_content) {
        if (!streamed_reasoning) terminal.thinking(reply.reasoning_content);
        if (!streamed_content && !reply.tool_calls.empty() && !reply.content.empty())
            terminal.write(terminal_text(reply.content) + "\n", TerminalTone::ASSISTANT);
    };
    view.notice = [&](std::string_view text, Notice kind) {
        static constexpr TerminalTone TONES[] = {TerminalTone::DEFAULT, TerminalTone::CONTEXT, TerminalTone::SESSION,
                                                 TerminalTone::WARNING, TerminalTone::ERROR};
        terminal.write(std::string(text) + "\n", TONES[static_cast<int>(kind)]);
    };
    view.event = [&](const Event& event) {
        if (event.kind == EventKind::TOOL_START) {
            const auto arguments = Json::parse(event.detail, nullptr, false);
            if (arguments.is_object())
                terminal.tool(event.tool_name, arguments);
            else
                terminal.write("[tool] " + terminal_text(event.tool_name) + "\n" + terminal_text(event.detail) + "\n",
                               TerminalTone::TOOL);
        }
        if (event.kind == EventKind::TOOL_FINISH && event.is_error) {
            const auto error = Json::parse(event.detail, nullptr, false);
            const auto text = error.is_object() && error.contains("error") && error["error"].is_string()
                                  ? error["error"].get<std::string>()
                                  : event.detail;
            terminal.write("[tool error] " + terminal_text(text) + "\n", TerminalTone::ERROR);
        }
        if (event.kind == EventKind::COMPACT_START)
            terminal.write("[context] Compacting conversation...\n", TerminalTone::CONTEXT);
        if (event.kind == EventKind::COMPACT_FINISH)
            terminal.write("[context] " + terminal_text(event.detail) + "\n", TerminalTone::CONTEXT);
        if (event.kind == EventKind::REPETITION_RETRY)
            terminal.write("[agent] " + terminal_text(event.detail) + "; retrying...\n", TerminalTone::WARNING);
    };
    std::mutex status_mutex;
    std::string session_status, session_phase, server_summary;
    const auto format_server = [](const Json& status) {
        std::ostringstream text;
        text << "server " << status.value("state", std::string("unknown"));
        if (status.value("state", std::string{}) == "running")
            text << " PID " << status["pid"] << " | RAM " << std::fixed << std::setprecision(2)
                 << status["ram_bytes"].get<double>() / (1024 * 1024 * 1024) << " GiB | CPU " << std::setprecision(0)
                 << status["cpu_percent"].get<double>() << '%';
        return text.str();
    };
    // Fixed-width fields first; the phase precedes server details so live activity survives right-edge truncation.
    const auto show_status = [&](const SessionStatus& status, std::string_view phase) {
        std::ostringstream text;
        text << std::filesystem::path(status.model).filename().string() << " | ctx " << std::fixed
             << std::setprecision(1);
        const auto& context = status.context;
        if (context && context->context_tokens)
            text << std::setw(5) << 100.0 * context->prompt_tokens / context->context_tokens << "% "
                 << std::setw(static_cast<int>(std::to_string(context->context_tokens).size()))
                 << context->prompt_tokens << '/' << context->context_tokens;
        else
            text << "   --";
        text << " | ";
        if (!status.speed)
            text << "    -- tok/s";
        else if (status.speed->decode_only)
            text << std::setw(6) << status.speed->tokens_per_second << " tok/s | prefill " << std::setw(5)
                 << status.speed->prefill_seconds << 's';
        else
            text << std::setw(6) << status.speed->tokens_per_second << " tok/s req";
        const std::lock_guard lock(status_mutex);
        session_status = text.str();
        session_phase = phase;
        terminal.status(session_status, session_phase, server_summary);
    };
    if (interactive) view.status = show_status;
    if (interactive)
        view.approve = [&](const ToolSpec& spec, const ToolCall& call, bool unsandboxed) -> Result<Approval> {
            terminal.write("Approval required: " + terminal_text(spec.name) + "\n", TerminalTone::WARNING);
            // Approval must expose every argument, even when the activity preview was abbreviated.
            terminal.tool(spec.name, call.arguments, true);
            terminal.write("Allow once [y], allow ANY arguments to this tool for this session [a], deny [N].\n",
                           TerminalTone::DIM);
            if (unsandboxed)
                terminal.write("Shell commands are not sandboxed; session approval permits any command as your user.\n",
                               TerminalTone::WARNING);
            for (;;) {
                auto response = terminal.read("Approve? [y/a/N] ", false);
                if (!response) return std::unexpected(response.error());
                if (response->state == InputState::INTERRUPTED)
                    return std::unexpected(Error{ErrorCode::RUNTIME, "approval cancelled"});
                if (response->state == InputState::END) {
                    input_closed = true;
                    return std::unexpected(Error{ErrorCode::IO, "cannot read approval: end of input"});
                }
                if (response->text == "y" || response->text == "yes") return Approval::ONCE;
                if (response->text == "a" || response->text == "always") return Approval::SESSION;
                if (response->text.empty() || response->text == "n" || response->text == "no") return Approval::DENY;
                terminal.write("Choose y, a or n; empty input denies.\n", TerminalTone::WARNING);
            }
        };
    if (interactive)
        view.setup = [&](const ToolSpec& spec, const ToolSetup& setup,
                         const std::string& reason) -> Result<std::optional<BrowserSignIn>> {
            terminal.write(terminal_text(spec.name) + " needs " + terminal_text(setup.service) + ": " +
                               terminal_text(reason) + ".\n",
                           TerminalTone::WARNING);
            for (;;) {
                auto response = terminal.read("Connect " + terminal_text(setup.service) + " now? It opens a browser "
                                              "sign-in. [Y/n] ",
                                              false);
                if (!response) return std::unexpected(response.error());
                if (response->state == InputState::INTERRUPTED)
                    return std::unexpected(Error{ErrorCode::RUNTIME, "setup cancelled"});
                if (response->state == InputState::END) {
                    input_closed = true;
                    return std::unexpected(Error{ErrorCode::IO, "cannot read the answer: end of input"});
                }
                if (response->text == "n" || response->text == "no") return std::optional<BrowserSignIn>{};
                if (response->text.empty() || response->text == "y" || response->text == "yes") break;
                terminal.write("Choose y or n.\n", TerminalTone::WARNING);
            }
            auto sign_in = net::loopback_sign_in([&, service = setup.service](const std::string& url, int port) {
                terminal.write("Sign in to " + terminal_text(service) + " in your browser:\n  " + url + "\n");
                if (!net::open_in_browser(url))
                    terminal.write("If that browser runs on another computer, forward port " + std::to_string(port) +
                                       " first (ssh -L " + std::to_string(port) + ":127.0.0.1:" +
                                       std::to_string(port) + " <this host>), or use kidi agent --web.\n",
                                   TerminalTone::DIM);
                terminal.write("Waiting for the sign-in (Ctrl-C cancels)...\n", TerminalTone::DIM);
            });
            if (!sign_in) return std::unexpected(sign_in.error());
            return std::optional<BrowserSignIn>(std::move(*sign_in));
        };
    session = std::make_unique<AgentSession>(std::move(session_options), std::move(view));
    const auto run = [&](std::string task) -> int {
        auto result = session->run(std::move(task));
        if (!result) return 1;
        if (!session->streamed_answer()) terminal.answer(result->text);
        return 0;
    };
    if (!interactive) return run(prompt);
    std::jthread server_poll;
    if (terminal.interactive() && runtime.server_status)
        server_poll = std::jthread([&](std::stop_token stop) {
            while (!stop.stop_requested()) {
                auto status = runtime.server_status();
                {
                    const std::lock_guard lock(status_mutex);
                    server_summary = status ? format_server(*status) : "server status error: " + status.error().message;
                    terminal.status(session_status, session_phase, server_summary);
                }
                for (int i = 0; i < 20 && !stop.stop_requested(); ++i)
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
    const auto interactive_loop = [&]() -> int {
        terminal.write("Kidi Agent (native; " + session->mode() +
                           "). /help for commands. Ctrl-C cancels; Ctrl-D exits.\n",
                       TerminalTone::TOOL);
        show_status(session->status(), "Ready");
        for (;;) {
            auto input = terminal.read("> ");
            if (!input) {
                terminal.write("kidi-agent: " + terminal_text(input.error().message) + "\n", TerminalTone::ERROR);
                return 1;
            }
            if (input->state == InputState::END) break;
            if (input->state == InputState::INTERRUPTED) continue;
            auto line = std::move(input->text);
            if (line == "/exit") break;
            if (line == "/help") {
                terminal.write(
                    "/exit                 Quit\n"
                    "/reset                Clear conversation (keep session approvals)\n"
                    "/settings             Show active settings and saved overrides\n"
                    "/model [MODEL]        List/pick a model or switch live\n"
                    "/set KEY VALUE        Change and save a setting (e.g. precision, kv-cache, effort, temp, "
                    "mcp.playwright)\n"
                    "/reload               Apply pending runtime settings or restart background server\n"
                    "/server-stop          Stop shared inference server (affects other sessions)\n"
                    "/reset-settings [KEY] Restore one setting or all settings to defaults\n"
                    "/permissions [MODE|reset]\n"
                    "                      Show mode/approvals, reset approvals, or switch permission mode\n"
                    "/context              Show exact prompt and context token counts\n"
                    "/compact              Summarize older history (keep session approvals)\n"
                    "/jobs                 List jobs\n"
                    "/job-stop ID          Stop a job\n"
                    "Ctrl-B backgrounds a running command; Ctrl-C cancels. Arrows edit and recall tasks;\n"
                    "Alt-Enter or Ctrl-J adds a line; Tab completes commands.\n"
                    "Scroll, select and copy the transcript with your terminal.\n",
                    TerminalTone::DIM);
                continue;
            }
            const auto apply_live = [&](const AgentSettings& next, bool reload_provider,
                                        bool connect_now) -> Result<void> {
                const bool tools_changed =
                    next.permissions != active.permissions || next.mcp_enabled != active.mcp_enabled;
                const bool prompt_changed = next.system_prompt != active.system_prompt;
                ToolBundle next_bundle;
                Permissions next_permissions;
                if (tools_changed || prompt_changed) {
                    auto next_perms = permissions_for_mode(next.permissions);
                    if (!next_perms) return std::unexpected(next_perms.error());
                    next_permissions = *next_perms;
                    auto built = build_tools(next, *next_perms);
                    if (!built) return std::unexpected(built.error());
                    next_bundle = std::move(*built);
                }
                if (tools_changed) {
                    session->update_permissions(next.permissions, next_permissions);
                    session->update_tools(std::move(next_bundle.make_tools), std::move(next_bundle.discover_tools));
                }
                if (tools_changed || prompt_changed) session->set_system_prompt(std::move(next_bundle.system_prompt));
                const auto prev_runtime = *runtime_state;
                *runtime_state = next.runtime;
                if (auto updated = session->update_chat(build_chat(next), reload_provider); !updated) {
                    *runtime_state = prev_runtime;
                    return updated;
                }
                if (connect_now) {
                    if (auto connected = session->connect(); !connected) {
                        *runtime_state = prev_runtime;
                        (void)session->update_chat(build_chat(active), true);
                        return connected;
                    }
                }
                active = next;
                return {};
            };
            const auto persist_settings = [&]() {
                if (!save_enabled) return;
                if (auto saved = save_user_settings(persisted, defaults, settings_path, config->models); !saved)
                    terminal.write("Warning: could not save settings: " + terminal_text(saved.error().message) + "\n",
                                   TerminalTone::WARNING);
            };
            if (line == "/settings") {
                terminal.write(format_settings(active, defaults, save_enabled ? settings_path : std::filesystem::path{},
                                               effective_reasoning_effort(active, defaults, config->models)),
                               TerminalTone::CONTEXT);
                continue;
            }
            if (line == "/server-stop") {
                if (!runtime.stop_server) {
                    terminal.write("External server: stopping it is not supported.\n", TerminalTone::WARNING);
                    continue;
                }
                terminal.write("This stops inference for all sessions using this server.\n", TerminalTone::WARNING);
                if (auto stopped = runtime.stop_server(); !stopped)
                    terminal.write("Stop failed: " + stopped.error().message + "\n", TerminalTone::ERROR);
                else {
                    (void)session->update_chat(build_chat(active), true);
                    terminal.write("Server stopped. Restart requires confirmation.\n", TerminalTone::SESSION);
                    show_status(session->status(), "Server stopped");
                }
                continue;
            }
            if (line == "/reload") {
                if (!managed) {
                    terminal.write("Connected to an external server; /reload applies only to managed servers.\n",
                                   TerminalTone::WARNING);
                    continue;
                }
                *pending_restart = true;
                if (auto connected = session->connect(); !connected) {
                    *pending_restart = false;
                    terminal.write("Reload failed: " + terminal_text(connected.error().message) + "\n",
                                   TerminalTone::ERROR);
                } else {
                    terminal.write("Background server reloaded (" + terminal_text(session->status().model) + ").\n",
                                   TerminalTone::SESSION);
                }
                continue;
            }
            if (line == "/model" || line.starts_with("/model ")) {
                std::string chosen = line.size() > 7 ? line.substr(7) : std::string{};
                while (!chosen.empty() && chosen.front() == ' ') chosen.erase(chosen.begin());
                if (chosen.empty()) {
                    const auto models = runtime.list_models ? runtime.list_models() : std::vector<ModelChoice>{};
                    const auto current_model = session->status().model;
                    terminal.write("Current model: " +
                                       terminal_text(current_model.empty() ? "default (Gemma 4 E2B)" : current_model) +
                                       "\n",
                                   TerminalTone::CONTEXT);
                    for (std::size_t i = 0; i < models.size(); ++i) {
                        const bool is_cur = models[i].id == active.runtime.model || models[i].id == current_model;
                        terminal.write((is_cur ? "* " : "  ") + std::to_string(i + 1) + ". " +
                                           terminal_text(models[i].id) + (models[i].cached ? "  [cached]" : "") + "\n",
                                       TerminalTone::CONTEXT);
                    }
                    auto pick = terminal.read("Model number, @owner/model, path, or Enter to cancel: ", false);
                    if (!pick || pick->state != InputState::LINE || pick->text.empty()) continue;
                    chosen = pick->text;
                    std::size_t index = 0;
                    const bool numeric =
                        !chosen.empty() && chosen.size() <= 9 &&
                        std::ranges::all_of(chosen, [](unsigned char c) { return c >= '0' && c <= '9'; });
                    if (numeric) {
                        index = static_cast<std::size_t>(std::stoul(chosen));
                        if (index >= 1 && index <= models.size()) chosen = models[index - 1].id;
                    }
                }
                AgentSettings next = active;
                bool runtime_changed = false;
                if (auto res = set_setting(next, defaults, "model", chosen, &runtime_changed, config->models); !res) {
                    terminal.write(terminal_text(res.error().message) + "\n", TerminalTone::ERROR);
                    continue;
                }
                auto next_persisted = persisted;
                if (auto res = set_setting(next_persisted, defaults, "model", chosen, nullptr, config->models); !res) {
                    terminal.write(terminal_text(res.error().message) + "\n", TerminalTone::ERROR);
                    continue;
                }
                if (auto applied = apply_live(next, true, managed); !applied) {
                    terminal.write("Failed to switch model: " + terminal_text(applied.error().message) + "\n",
                                   TerminalTone::ERROR);
                    continue;
                }
                persisted = std::move(next_persisted);
                persist_settings();
                terminal.write("Switched model to " +
                                   terminal_text(session->status().model.empty() ? chosen : session->status().model) +
                                   (save_enabled ? " (saved).\n" : " (session only).\n"),
                               TerminalTone::SESSION);
                continue;
            }
            if (line == "/set" || line.starts_with("/set ")) {
                const auto rest = line.size() > 5 ? std::string_view(line).substr(5) : std::string_view{};
                const auto sep = rest.find(' ');
                if (sep == std::string_view::npos) {
                    terminal.write("Usage: /set <key> <value>  (run /settings to see keys)\n", TerminalTone::WARNING);
                    continue;
                }
                const auto key = rest.substr(0, sep);
                const auto value = rest.substr(sep + 1);
                AgentSettings next = active;
                bool runtime_changed = false;
                if (auto res = set_setting(next, defaults, key, value, &runtime_changed, config->models); !res) {
                    terminal.write(terminal_text(res.error().message) + "\n", TerminalTone::ERROR);
                    continue;
                }
                auto next_persisted = persisted;
                if (auto res = set_setting(next_persisted, defaults, key, value, nullptr, config->models); !res) {
                    terminal.write(terminal_text(res.error().message) + "\n", TerminalTone::ERROR);
                    continue;
                }
                if (auto applied = apply_live(next, runtime_changed, false); !applied) {
                    terminal.write(terminal_text(applied.error().message) + "\n", TerminalTone::ERROR);
                    continue;
                }
                persisted = std::move(next_persisted);
                persist_settings();
                std::string note = save_enabled ? "Saved " : "Set ";
                note += terminal_text(key) + "=" + terminal_text(value);
                if (runtime_changed && managed) note += " (applies on next turn, or run /reload now)";
                terminal.write(note + ".\n", TerminalTone::SESSION);
                continue;
            }
            if (line == "/reset-settings" || line.starts_with("/reset-settings ")) {
                const auto key = line.size() > 16 ? std::string_view(line).substr(16) : std::string_view{};
                AgentSettings next = active;
                bool runtime_changed = false;
                if (auto res = reset_setting(next, defaults, key, &runtime_changed, config->models); !res) {
                    terminal.write(terminal_text(res.error().message) + "\n", TerminalTone::ERROR);
                    continue;
                }
                auto next_persisted = persisted;
                if (auto res = reset_setting(next_persisted, defaults, key, nullptr, config->models); !res) {
                    terminal.write(terminal_text(res.error().message) + "\n", TerminalTone::ERROR);
                    continue;
                }
                if (auto applied = apply_live(next, runtime_changed, false); !applied) {
                    terminal.write(terminal_text(applied.error().message) + "\n", TerminalTone::ERROR);
                    continue;
                }
                persisted = std::move(next_persisted);
                persist_settings();
                std::string msg = key.empty() ? "Restored all settings to defaults" : ("Restored " + terminal_text(key));
                if (runtime_changed && managed) msg += " (applies on next turn, or run /reload now)";
                terminal.write(msg + ".\n", TerminalTone::SESSION);
                continue;
            }
            if (line == "/jobs" || line.starts_with("/job-stop ")) {
                const bool list = line == "/jobs";
                auto session_jobs = session->jobs();
                if (!session_jobs) {
                    terminal.write(list ? "No jobs.\n" : "No jobs running.\n", TerminalTone::CONTEXT);
                    continue;
                }
                if (list) {
                    auto listed = session_jobs->list();
                    if (!listed) {
                        terminal.write(terminal_text(listed.error().message) + "\n", TerminalTone::ERROR);
                        continue;
                    }
                    if (listed->empty()) {
                        terminal.write("No jobs.\n", TerminalTone::CONTEXT);
                        continue;
                    }
                    for (const auto& job : *listed) {
                        const auto cmd = job.arguments.size() == 3 && job.arguments[0] == "/bin/sh"
                                             ? job.arguments[2]
                                             : (job.arguments.empty() ? std::string{} : job.arguments.front());
                        const auto status =
                            job.exit_code ? "exited(" + std::to_string(*job.exit_code) + ")" : "running";
                        terminal.write("#" + std::to_string(job.id) + " [" + status + "] " + terminal_text(cmd) + "\n",
                                       TerminalTone::CONTEXT);
                    }
                } else {
                    const auto id = Json::parse(line.substr(10), nullptr, false);
                    if (!id.is_number_unsigned() || id == 0) {
                        terminal.write("Usage: /job-stop ID\n", TerminalTone::WARNING);
                        continue;
                    }
                    auto stopped = session_jobs->stop(id.get<std::int64_t>());
                    if (stopped)
                        terminal.write("job stopped\n", TerminalTone::CONTEXT);
                    else
                        terminal.write(terminal_text(stopped.error().message) + "\n", TerminalTone::ERROR);
                }
                continue;
            }
            if (line == "/compact") {
                if (!session->compact() && session->failed()) return 1;
                continue;
            }
            if (line == "/context") {
                auto usage = session->context();
                if (usage)
                    terminal.write(std::to_string(usage->prompt_tokens) + " / " +
                                       std::to_string(usage->context_tokens) +
                                       " context tokens (including system prompt and tool schemas)\n",
                                   TerminalTone::CONTEXT);
                else if (session->failed())
                    return 1;
                continue;
            }
            if (line == "/permissions" || line.starts_with("/permissions ")) {
                const auto arg = line.size() > 13 ? std::string_view(line).substr(13) : std::string_view{};
                if (arg == "reset") {
                    session->revoke_grants();
                } else if (!arg.empty()) {
                    AgentSettings next = active;
                    if (auto res = set_setting(next, defaults, "permissions", arg, nullptr, config->models); !res) {
                        terminal.write(terminal_text(res.error().message) + "\n", TerminalTone::ERROR);
                        continue;
                    }
                    if (auto applied = apply_live(next, false, false); !applied) {
                        terminal.write(terminal_text(applied.error().message) + "\n", TerminalTone::ERROR);
                        continue;
                    }
                    (void)set_setting(persisted, defaults, "permissions", arg, nullptr, config->models);
                    persist_settings();
                }
                auto result = "Permission mode: " + session->mode() + "\nSession-approved tools:";
                for (const auto& name : session->grants()) result += ' ' + terminal_text(name);
                if (session->grants().empty()) result += " none";
                terminal.write(result + "\n", TerminalTone::CONTEXT);
                continue;
            }
            if (line == "/reset") {
                if (!session->reset()) return 1;
                terminal.write("Conversation cleared; session approvals unchanged.\n", TerminalTone::CONTEXT);
                continue;
            }
            if (line.empty()) continue;
            if (runtime.server_status) {
                const auto status = runtime.server_status();
                if (!status) {
                    terminal.write(status.error().message + "\n", TerminalTone::ERROR);
                    continue;
                }
                const auto state = status->value("state", std::string{});
                if (state == "stopped" || state == "unresponsive") {
                    auto answer = terminal.read("Inference server is unavailable. Restart it? [y/N] ", false);
                    if (!answer) return 1;
                    if (answer->state != InputState::LINE || (answer->text != "y" && answer->text != "yes")) continue;
                    *pending_restart = true;
                    if (auto connected = session->connect(); !connected) {
                        *pending_restart = false;
                        terminal.write("Restart failed: " + connected.error().message + "\n", TerminalTone::ERROR);
                        continue;
                    }
                }
            }
            // A failed turn keeps the session; only an unavailable model or transcript ends it.
            if (run(std::move(line)) && session->failed()) return 1;
            if (input_closed) break;
        }
        return 0;
    };
    return terminal.run_interactive(
        interactive_loop, [&] { session->cancel(); }, [&] { return session->background(); });
}

} // namespace kidi::agent
