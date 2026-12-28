#include "kidi/agent/session.h"

#include "kidi/agent/tools/arguments.h"
#include "kidi/agent/ui/terminal.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <map>
#include <mutex>
#include <stop_token>
#include <thread>
#include <utility>

namespace kidi::agent {
namespace {

auto invalid(std::string message) -> std::unexpected<Error> {
    return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, std::move(message)});
}

// Drops a trailing tool exchange that a crash or cancellation left without all of its results.
auto drop_incomplete_tools(std::vector<Message>& history) -> void {
    for (auto index = history.size(); index > 0; --index) {
        const auto& message = history[index - 1];
        if (message.role != Role::ASSISTANT || message.tool_calls.empty()) continue;
        std::set<std::string> pending;
        for (const auto& call : message.tool_calls) pending.insert(call.id);
        for (auto later = index; later < history.size(); ++later)
            if (history[later].role == Role::TOOL) pending.erase(history[later].tool_call_id);
        if (!pending.empty()) history.resize(index - 1);
        return;
    }
}

constexpr std::size_t MAX_RUNNING_SUBAGENTS = 2;

class Subagents {
public:
    explicit Subagents(SessionOptions parent_options) : parent_options_(std::move(parent_options)) {}
    ~Subagents() { shutdown(); }

    auto run(const Json& args, std::stop_token parent_stop) -> Result<ToolOutput> {
        auto prompt = tools::string_argument(args, "prompt");
        if (!prompt) return std::unexpected(prompt.error());
        if (prompt->find_first_not_of(" \t\r\n") == std::string::npos) return invalid("prompt must be nonempty text");
        for (const auto* key : {"background", "read_only"})
            if (args.contains(key) && !args[key].is_boolean()) return invalid(std::string(key) + " must be a boolean");
        if (parent_stop.stop_requested()) return cancelled();
        const bool background = args.value("background", false);
        const bool read_only = args.value("read_only", false);

        std::shared_ptr<Child> child;
        std::int64_t id = 0;
        {
            const std::lock_guard lock(mutex_);
            if (closing_) return failure(ErrorCode::RUNTIME, "session is closing");
            std::size_t running = 0;
            for (const auto& [cid, entry] : children_) {
                (void)cid;
                if (entry->status == Status::RUNNING) ++running;
            }
            if (running >= MAX_RUNNING_SUBAGENTS)
                return failure(ErrorCode::RUNTIME, "subagent limit reached (at most " +
                                                       std::to_string(MAX_RUNNING_SUBAGENTS) + " running children)");
            id = ++next_id_;
            child = std::make_shared<Child>();
            child->id = id;
            child->prompt = *prompt;
            children_.emplace(id, child);
        }

        SessionOptions child_options = parent_options_;
        child_options.tools.clear();
        child_options.save = false;
        child_options.announce_transcript = false;
        child_options.allow_subagents = false; // depth 1: children cannot spawn subagents
        // Child sessions cannot prompt the user: map ASK -> DENY (and read_only denies writes/execute/network).
        const auto no_ask = [](Access access) { return access == Access::ASK ? Access::DENY : access; };
        child_options.run.permissions.read = no_ask(child_options.run.permissions.read);
        child_options.run.permissions.write = read_only ? Access::DENY : no_ask(child_options.run.permissions.write);
        child_options.run.permissions.execute =
            read_only ? Access::DENY : no_ask(child_options.run.permissions.execute);
        child_options.run.permissions.network =
            read_only ? Access::DENY : no_ask(child_options.run.permissions.network);
        child_options.run.permissions.custom = read_only ? Access::DENY : no_ask(child_options.run.permissions.custom);
        if (child_options.run.permissions.execute == Access::DENY &&
            child_options.run.permissions.network == Access::DENY)
            child_options.discover_tools = {};

        auto session = std::make_shared<AgentSession>(std::move(child_options), SessionView{});
        {
            const std::lock_guard lock(mutex_);
            child->session = session;
            if (closing_) session->cancel();
        }
        child->worker = std::jthread([this, child, session = std::move(session), task = *prompt] {
            auto result = session->run(task);
            // Release session (and its Jobs / stdio MCP processes) as soon as the child finishes.
            {
                const std::lock_guard lock(mutex_);
                child->session.reset();
                if (result) {
                    child->status = Status::DONE;
                    child->reply = std::move(result->text);
                } else {
                    child->status = Status::FAILED;
                    child->error = result.error().message;
                }
            }
            changed_.notify_all();
        });

        if (background) return ToolOutput{Json{{"agent_id", id}, {"status", "running"}}.dump()};

        std::stop_callback link(parent_stop, [&] {
            cancel_child(id);
            changed_.notify_all();
        });
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return child->status != Status::RUNNING || parent_stop.stop_requested(); });
        if (parent_stop.stop_requested() && child->status == Status::RUNNING) return cancelled();
        return ToolOutput{child_json(*child).dump(-1, ' ', false, Json::error_handler_t::replace)};
    }

    auto read(const Json& args, std::stop_token parent_stop) -> Result<ToolOutput> {
        if (!args.contains("agent_id") || args["agent_id"].is_null()) {
            if (parent_stop.stop_requested()) return cancelled();
            const std::lock_guard lock(mutex_);
            auto list = Json::array();
            for (const auto& [id, child] : children_) {
                (void)id;
                list.push_back(child_json(*child));
            }
            return ToolOutput{list.dump(-1, ' ', false, Json::error_handler_t::replace)};
        }
        auto id_val = tools::size_argument(args, "agent_id", 0);
        auto wait_val = tools::size_argument(args, "wait_ms", 0);
        if (!id_val) return std::unexpected(id_val.error());
        if (!wait_val) return std::unexpected(wait_val.error());
        if (!*id_val || *id_val > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
            return invalid("agent_id must be a positive integer");
        if (*wait_val > 300000) return invalid("wait_ms must not exceed 300000");
        const auto id = static_cast<std::int64_t>(*id_val);

        std::stop_callback wake(parent_stop, [&] { changed_.notify_all(); });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(*wait_val);
        std::unique_lock lock(mutex_);
        const auto found = children_.find(id);
        if (found == children_.end()) return invalid("unknown child agent_id");
        auto child = found->second;
        if (*wait_val > 0) {
            changed_.wait_until(lock, deadline,
                                [&] { return child->status != Status::RUNNING || parent_stop.stop_requested(); });
        }
        if (parent_stop.stop_requested() && child->status == Status::RUNNING) return cancelled();
        return ToolOutput{child_json(*child).dump(-1, ' ', false, Json::error_handler_t::replace)};
    }

    auto stop(const Json& args, std::stop_token parent_stop) -> Result<ToolOutput> {
        if (parent_stop.stop_requested()) return cancelled();
        auto id_val = tools::size_argument(args, "agent_id", 0);
        if (!id_val) return std::unexpected(id_val.error());
        if (!*id_val || *id_val > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
            return invalid("agent_id must be a positive integer");
        const auto id = static_cast<std::int64_t>(*id_val);

        std::shared_ptr<Child> child;
        std::shared_ptr<AgentSession> session;
        {
            const std::lock_guard lock(mutex_);
            const auto found = children_.find(id);
            if (found == children_.end()) return invalid("unknown child agent_id (agent_stop only stops descendants)");
            child = found->second;
            if (child->status != Status::RUNNING) return invalid("child agent is not running");
            session = child->session;
        }
        if (session) session->cancel();
        if (child->worker.joinable()) child->worker.join();
        return ToolOutput{"agent stopped"};
    }

    auto cancel_all() -> void {
        std::vector<std::shared_ptr<AgentSession>> active;
        {
            const std::lock_guard lock(mutex_);
            for (const auto& [id, child] : children_) {
                (void)id;
                if (child->session) active.push_back(child->session);
            }
        }
        for (const auto& session : active) session->cancel();
        changed_.notify_all();
    }

    auto shutdown() -> void {
        std::vector<std::shared_ptr<Child>> all;
        {
            const std::lock_guard lock(mutex_);
            closing_ = true;
            for (const auto& [id, child] : children_) {
                (void)id;
                all.push_back(child);
            }
        }
        cancel_all();
        for (const auto& child : all) {
            if (child->worker.joinable()) child->worker.join();
        }
    }

private:
    enum class Status { RUNNING, DONE, FAILED };

    struct Child {
        std::int64_t id = 0;
        std::string prompt;
        Status status = Status::RUNNING;
        std::string reply;
        std::string error;
        std::shared_ptr<AgentSession> session;
        std::jthread worker;
    };

    static auto status_name(Status status) -> const char* {
        return status == Status::RUNNING ? "running" : status == Status::DONE ? "done" : "failed";
    }

    static auto child_json(const Child& child) -> Json {
        Json json{{"agent_id", child.id}, {"status", status_name(child.status)}};
        if (child.status == Status::DONE) json["reply"] = child.reply;
        if (child.status == Status::FAILED) json["error"] = child.error;
        return json;
    }

    auto cancel_child(std::int64_t id) -> void {
        std::shared_ptr<AgentSession> session;
        {
            const std::lock_guard lock(mutex_);
            if (const auto found = children_.find(id); found != children_.end()) session = found->second->session;
        }
        if (session) session->cancel();
    }

    SessionOptions parent_options_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::map<std::int64_t, std::shared_ptr<Child>> children_;
    std::int64_t next_id_ = 0;
    bool closing_ = false;
};

auto subagent_tools(std::weak_ptr<Subagents> weak) -> std::vector<Tool> {
    const auto with_manager = [weak](auto&& fn) -> Result<ToolOutput> {
        auto manager = weak.lock();
        if (!manager) return failure(ErrorCode::RUNTIME, "session is closed");
        return fn(*manager);
    };
    return {
        {.spec = {.name = "agent_run",
                  .description =
                      "Run a child subagent on a focused subtask in its own context. Child agents never prompt "
                      "(ASK permissions become DENY) and cannot spawn further subagents.",
                  .parameters =
                      {{"type", "object"},
                       {"properties",
                        {{"prompt", {{"type", "string"}, {"description", "Task for the child subagent."}}},
                         {"background",
                          {{"type", "boolean"}, {"description", "Return agent_id immediately while the child runs."}}},
                         {"read_only",
                          {{"type", "boolean"}, {"description", "Restrict the child to read-only file access."}}}}},
                       {"required", Json::array({"prompt"})},
                       {"additionalProperties", false}}},
         .capability = Capability::READ,
         .invoke = [with_manager](
                       const Json& args,
                       std::stop_token stop) { return with_manager([&](Subagents& m) { return m.run(args, stop); }); }},
        {.spec = {.name = "agent_read",
                  .description =
                      "Read a child subagent's status and final reply (waiting up to wait_ms). Omit agent_id to list "
                      "this session's child subagents.",
                  .parameters = {{"type", "object"},
                                 {"properties",
                                  {{"agent_id", {{"type", "integer"}, {"minimum", 1}}},
                                   {"wait_ms", {{"type", "integer"}, {"minimum", 0}, {"maximum", 300000}}}}},
                                 {"additionalProperties", false}}},
         .capability = Capability::READ,
         .invoke =
             [with_manager](const Json& args, std::stop_token stop) {
                 return with_manager([&](Subagents& m) { return m.read(args, stop); });
             }},
        {.spec = {.name = "agent_stop",
                  .description = "Stop a running child subagent (descendants only) and its jobs.",
                  .parameters = {{"type", "object"},
                                 {"properties", {{"agent_id", {{"type", "integer"}, {"minimum", 1}}}}},
                                 {"required", Json::array({"agent_id"})},
                                 {"additionalProperties", false}}},
         .capability = Capability::READ,
         .invoke =
             [with_manager](const Json& args, std::stop_token stop) {
                 return with_manager([&](Subagents& m) { return m.stop(args, stop); });
             }},
    };
}

} // namespace

struct AgentSession::Impl {
    SessionOptions options;
    SessionView view;
    std::vector<Message> history;
    Result<Provider> provider = std::unexpected(Error{ErrorCode::RUNTIME, "model not started"});
    bool provider_started = false;
    std::optional<Transcript> transcript;
    std::optional<Error> transcript_error;
    std::set<std::string> session_grants;
    bool tools_ready = false;
    bool discovered = false; // options.discover_tools ran for this conversation
    std::shared_ptr<liteapp::process::Jobs> jobs;
    std::shared_ptr<Subagents> subagents;
    std::optional<ContextUsage> context;
    std::optional<Speed> speed;
    std::string model;
    bool streamed_content = false, streamed_reasoning = false;
    std::mutex stop_mutex;
    std::stop_source stop;
    Callbacks callbacks;

    auto notice(std::string_view text, Notice kind) const -> void {
        if (view.notice) view.notice(text, kind);
    }
    auto busy(std::string_view phase, bool tool = false) const -> void {
        if (view.busy) view.busy(phase, tool);
    }
    auto idle(bool failed) const -> void {
        if (view.idle) view.idle(failed);
    }
    auto show_status(std::string_view phase) const -> void {
        if (view.status) view.status({model, context, speed}, phase);
    }
    auto error(const Error& value) const -> void {
        notice("kidi-agent: " + ui::terminal_text(value.message), Notice::ERROR);
    }

    auto current_stop() -> std::stop_source {
        const std::lock_guard lock(stop_mutex);
        return stop;
    }
    auto request_stop() -> void {
        current_stop().request_stop();
        std::shared_ptr<Subagents> children;
        {
            const std::lock_guard lock(stop_mutex);
            children = subagents;
        }
        if (children) children->cancel_all();
    }

    // Re-arms cancellation when a request ends, so Stop pressed while the model was still starting is not lost.
    struct Rearm {
        Impl& state;
        ~Rearm() {
            const std::lock_guard lock(state.stop_mutex);
            state.stop = std::stop_source{};
        }
    };

    auto save(Json record) -> void {
        if (!transcript || transcript_error) return;
        auto result = transcript->append(std::move(record));
        if (!result) {
            transcript_error = result.error();
            request_stop();
        }
    }

    auto visible_specs() const -> std::vector<ToolSpec> {
        std::vector<ToolSpec> specs;
        for (const auto& tool : options.tools)
            if (options.run.permissions.access(tool.capability) != Access::DENY) specs.push_back(tool.spec);
        return specs;
    }

    // Tell the user up front when the context cannot hold real work, instead of compacting constantly.
    auto check_context() -> void {
        constexpr std::size_t RECOMMENDED = 32768;
        if (!provider->context) return;
        auto usage = provider->context(std::span(history).first(1), visible_specs(), {});
        if (!usage || usage->context_tokens >= RECOMMENDED) return;
        notice("[context] warning: " + std::to_string(usage->context_tokens) +
                   "-token context; the system prompt and tools already use " + std::to_string(usage->prompt_tokens) +
                   ". Long tasks will compact often. Omit --context-size to size it from free memory, or use " +
                   std::to_string(RECOMMENDED) + " or more.",
               Notice::WARNING);
    }

    auto build_provider(chat::ChatClientOptions chat, bool show_busy) -> Result<Provider> {
        chat.on_progress = [this](std::string_view phase, std::size_t bytes) {
            busy(std::string(phase) + " (" + std::to_string(bytes) + " bytes generated)");
        };
        if (view.tool_delta)
            chat.on_tool_delta = [this](std::size_t index, std::string_view name, std::string_view text) {
                view.tool_delta(index, name, text);
            };
        if (view.stream)
            chat.on_delta = [this](std::string_view text, bool thinking) {
                auto& seen = thinking ? streamed_reasoning : streamed_content;
                if (!seen) {
                    busy(thinking ? "Thinking" : "Answering");
                    seen = true;
                }
                view.stream(text, thinking);
            };
        if (show_busy) busy("Starting model");
        auto built = options.create_provider(std::move(chat));
        if (show_busy) idle(!built);
        if (!built) return std::unexpected(built.error());
        auto complete = std::move(built->complete);
        built->complete = [this, complete = std::move(complete)](auto messages, auto specs,
                                                                 std::stop_token token) -> Result<Message> {
            const auto started = std::chrono::steady_clock::now();
            streamed_content = streamed_reasoning = false;
            auto reply = complete(messages, specs, token);
            idle(!reply);
            const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            speed.reset();
            if (!reply) return reply;
            if (reply->usage) {
                const auto& usage = *reply->usage;
                if (usage.decode_ms > 0)
                    speed = Speed{usage.completion_tokens * 1000.0 / usage.decode_ms, usage.prefill_ms / 1000.0, true};
                else if (seconds > 0)
                    speed = Speed{usage.completion_tokens / seconds};
                if (context) context->prompt_tokens = usage.prompt_tokens + usage.completion_tokens;
            }
            save(transcript_message(*reply));
            if (transcript_error) return std::unexpected(*transcript_error);
            if (view.reply) view.reply(*reply, streamed_reasoning, streamed_content);
            return reply;
        };
        if (built->context) {
            auto inspect = std::move(built->context);
            built->context = [this, inspect = std::move(inspect)](auto messages, auto specs,
                                                                  std::stop_token token) -> Result<ContextUsage> {
                busy("Checking context");
                auto usage = inspect(messages, specs, token);
                idle(!usage);
                if (usage) context = *usage;
                return usage;
            };
        }
        return built;
    }

    auto start_provider() -> bool {
        if (provider_started) return static_cast<bool>(provider);
        provider_started = true;
        provider = build_provider(options.chat, true);
        if (!provider) return false;
        if (!provider->model.empty()) model = provider->model;
        check_context();
        return true;
    }

    // Starts tools, the model and the transcript for the next request; fails once the session cannot continue.
    auto prepare() -> Result<void> {
        if (!tools_ready) {
            if (options.make_tools) {
                auto built = options.make_tools();
                if (!built) {
                    error(built.error());
                    return std::unexpected(built.error());
                }
                options.tools = std::move(built->tools);
                const std::lock_guard lock(stop_mutex);
                jobs = std::move(built->jobs);
            }
            // Children get this session's tools, so with no tools (plain chat) there is nothing to delegate.
            if (options.allow_subagents && !options.tools.empty() && options.run.permissions.read != Access::DENY) {
                auto manager = std::make_shared<Subagents>(options);
                {
                    const std::lock_guard lock(stop_mutex);
                    subagents = manager;
                }
                for (auto& tool : subagent_tools(manager)) {
                    const bool exists = std::ranges::any_of(
                        options.tools, [&](const Tool& existing) { return existing.spec.name == tool.spec.name; });
                    if (!exists) options.tools.push_back(std::move(tool));
                }
            }
            tools_ready = true;
        }
        if (!start_provider()) {
            error(provider.error());
            return std::unexpected(provider.error());
        }
        if (!transcript_error && !transcript && options.save) {
            auto opened = Transcript::open(options.workspace, model);
            if (!opened) {
                transcript_error = opened.error();
                notice("kidi-agent: " + ui::terminal_text(opened.error().message) + " (use --no-save to opt out)",
                       Notice::ERROR);
                return std::unexpected(opened.error());
            }
            transcript.emplace(std::move(*opened));
            save(transcript_message(history.front()));
            if (options.announce_transcript)
                notice("[session] " + ui::terminal_text(transcript->path().string()), Notice::SESSION);
        }
        if (transcript_error) {
            error(*transcript_error);
            return std::unexpected(*transcript_error);
        }
        return {};
    }

    auto approve(const ToolSpec& spec, const ToolCall& call) -> Result<bool> {
        if (session_grants.contains(spec.name)) return true;
        const auto tool =
            std::ranges::find_if(options.tools, [&](const Tool& item) { return item.spec.name == spec.name; });
        const bool unsandboxed = tool != options.tools.end() && tool->capability == Capability::EXECUTE;
        auto decision = view.approve(spec, call, unsandboxed);
        if (!decision) {
            request_stop();
            return std::unexpected(decision.error());
        }
        if (*decision == Approval::SESSION) {
            session_grants.insert(spec.name);
            notice("Session approval granted for " + ui::terminal_text(spec.name) + ". /permissions reset revokes it.",
                   Notice::SESSION);
        }
        return *decision != Approval::DENY;
    }

    auto observe(const Event& event) -> void {
        // A finished phase is closed before the view reports it, so its timing lands on the right line.
        if (event.kind == EventKind::TOOL_FINISH) idle(event.is_error);
        if (event.kind == EventKind::COMPACT_FINISH) idle(false);
        if (event.kind == EventKind::COMPACT_START) busy("Compacting");
        if (event.kind == EventKind::MODEL_START) show_status("Generating");
        if (view.event) view.event(event);
        if (event.kind == EventKind::MODEL_START)
            busy(context ? "Processing " + std::to_string(context->prompt_tokens) + " prompt tokens"
                         : "Waiting for model");
        if (event.kind == EventKind::TOOL_START) {
            show_status("Working");
            busy(event.tool_name, true);
            const auto arguments = Json::parse(event.detail, nullptr, false);
            save({{"type", "tool_start"},
                  {"name", event.tool_name},
                  {"id", event.call_id},
                  {"arguments", arguments.is_discarded() ? Json(event.detail) : arguments}});
        }
        if (event.kind == EventKind::TOOL_FINISH)
            save(transcript_message({.role = Role::TOOL, .content = event.detail, .tool_call_id = event.call_id}));
        if (event.kind == EventKind::ATTACHMENT)
            save(transcript_message(
                {.role = Role::USER, .content = event.detail, .images = event.images, .attachment = true}));
        if (event.kind == EventKind::COMPACT_FINISH) {
            Json checkpoint{{"type", "compact"}, {"messages", Json::array()}};
            for (const auto& message : history) checkpoint["messages"].push_back(transcript_message(message));
            save(std::move(checkpoint));
        }
    }
};

AgentSession::AgentSession(SessionOptions options, SessionView view) : impl_(std::make_unique<Impl>()) {
    auto& state = *impl_;
    state.options = std::move(options);
    state.view = std::move(view);
    state.model = state.options.chat.model.empty() ? "local model" : state.options.chat.model;
    state.history.push_back({.role = Role::SYSTEM, .content = state.options.system_prompt});
    if (state.view.approve)
        state.callbacks.approve = [&state](const ToolSpec& spec, const ToolCall& call) {
            return state.approve(spec, call);
        };
    if (state.view.setup) state.callbacks.setup = state.view.setup;
    state.callbacks.observe = [&state](const Event& event) { state.observe(event); };
}

AgentSession::~AgentSession() {
    if (impl_ && impl_->subagents) impl_->subagents->shutdown();
}

auto AgentSession::run(std::string task, std::vector<std::string> images) -> Result<TurnResult> {
    auto& state = *impl_;
    const Impl::Rearm rearm{state};
    if (auto ready = state.prepare(); !ready) return std::unexpected(ready.error());
    if (!state.discovered && state.options.discover_tools) {
        state.discovered = true;
        net::DiscoveryPrompts prompts{
            .setup = state.view.setup,
            .notice = [&state](const std::string& text) { state.notice(ui::terminal_text(text), Notice::INFO); }};
        std::vector<std::string> names;
        for (const auto& tool : state.options.tools) names.push_back(tool.spec.name);
        for (auto& tool : state.options.discover_tools(prompts, names, state.current_stop().get_token()))
            state.options.tools.push_back(std::move(tool));
    }
    Message user{.role = Role::USER, .content = std::move(task), .images = std::move(images)};
    // A model without vision rejects images on every later request, so refuse them before they enter the history.
    if (!user.images.empty() && state.provider->context) {
        auto request = state.history;
        request.push_back(user);
        if (auto usage = state.provider->context(request, state.visible_specs(), state.current_stop().get_token());
            !usage) {
            state.idle(true);
            state.error(usage.error());
            state.show_status("Ready");
            return std::unexpected(usage.error());
        }
    }
    state.save(transcript_message(user));
    if (state.transcript_error) {
        state.error(*state.transcript_error);
        return std::unexpected(*state.transcript_error);
    }
    auto result = run_turn(*state.provider, state.options.tools, state.history, std::move(user), state.options.run,
                           state.callbacks, state.current_stop().get_token());
    if (state.transcript_error) result = std::unexpected(*state.transcript_error);
    if (!result) {
        state.idle(true);
        state.save({{"type", "error"}, {"message", result.error().message}});
        if (state.transcript_error) result = std::unexpected(*state.transcript_error);
        state.error(result.error());
        state.show_status("Stopped");
        return result;
    }
    state.show_status("Ready");
    return result;
}

auto AgentSession::compact() -> Result<void> {
    auto& state = *impl_;
    const Impl::Rearm rearm{state};
    if (auto ready = state.prepare(); !ready) return ready;
    auto result = compact_history(*state.provider, state.visible_specs(), state.history, state.options.run,
                                  state.callbacks, state.current_stop().get_token());
    state.idle(!result);
    if (result && !state.transcript_error) {
        state.show_status("Ready");
        return result;
    }
    if (state.transcript_error) result = std::unexpected(*state.transcript_error);
    state.error(result.error());
    return result;
}

auto AgentSession::context() -> Result<ContextUsage> {
    auto& state = *impl_;
    const Impl::Rearm rearm{state};
    if (auto ready = state.prepare(); !ready) return std::unexpected(ready.error());
    if (!state.provider->context) {
        state.notice("kidi-agent: provider does not support context inspection", Notice::ERROR);
        return invalid("provider does not support context inspection");
    }
    auto usage = state.provider->context(state.history, state.visible_specs(), state.current_stop().get_token());
    if (!usage) {
        state.error(usage.error());
        return usage;
    }
    state.show_status("Ready");
    return usage;
}

auto AgentSession::reset() -> Result<void> {
    auto& state = *impl_;
    state.history.resize(1);
    state.save({{"type", "reset"}});
    if (state.transcript_error) {
        state.error(*state.transcript_error);
        return std::unexpected(*state.transcript_error);
    }
    state.context.reset();
    state.speed.reset();
    return {};
}

auto AgentSession::resume(const std::filesystem::path& path) -> Result<void> {
    auto& state = *impl_;
    auto directory = sessions_directory(state.options.workspace);
    if (!directory) return std::unexpected(directory.error());
    std::error_code error;
    const auto canonical = std::filesystem::weakly_canonical(path, error);
    if (error || canonical.parent_path() != std::filesystem::weakly_canonical(*directory, error) ||
        canonical.extension() != ".jsonl")
        return invalid("not a saved conversation of this workspace");
    std::vector<Json> records;
    if (auto read = Transcript::read(canonical, records); !read) return std::unexpected(read.error());
    std::vector<Message> history{state.history.front()};
    for (const auto& record : records) {
        const auto type = record.value("type", "");
        if (type == "reset") history.resize(1);
        if (type == "compact" && record.contains("messages") && record["messages"].is_array()) {
            history.resize(1);
            for (const auto& item : record["messages"]) {
                auto message = message_from_record(item);
                if (message && message->role != Role::SYSTEM) history.push_back(std::move(*message));
            }
        }
        if (type != "message") continue;
        auto message = message_from_record(record);
        if (!message) return std::unexpected(message.error());
        if (message->role != Role::SYSTEM) history.push_back(std::move(*message));
    }
    drop_incomplete_tools(history);
    if (state.options.save) {
        auto reopened = Transcript::reopen(canonical);
        if (!reopened) return std::unexpected(reopened.error());
        state.transcript.emplace(std::move(*reopened));
        state.transcript_error.reset();
    }
    state.history = std::move(history);
    state.context.reset();
    state.speed.reset();
    return {};
}

auto AgentSession::cancel() -> void { impl_->request_stop(); }
auto AgentSession::background() -> bool {
    auto session_jobs = jobs();
    return session_jobs && session_jobs->yield_foreground();
}
auto AgentSession::jobs() const -> std::shared_ptr<liteapp::process::Jobs> {
    const std::lock_guard lock(impl_->stop_mutex);
    return impl_->jobs;
}
auto AgentSession::history() const -> const std::vector<Message>& { return impl_->history; }
auto AgentSession::status() const -> SessionStatus { return {impl_->model, impl_->context, impl_->speed}; }
auto AgentSession::grants() const -> const std::set<std::string>& { return impl_->session_grants; }
auto AgentSession::revoke_grants() -> void { impl_->session_grants.clear(); }
auto AgentSession::set_system_prompt(std::string prompt) -> void {
    impl_->options.system_prompt = prompt;
    impl_->history.front().content = std::move(prompt);
}

auto AgentSession::update_chat(chat::ChatClientOptions chat, bool reload_provider) -> Result<void> {
    auto& state = *impl_;
    if (reload_provider) {
        state.options.chat = std::move(chat);
        if (!state.options.chat.model.empty()) state.model = state.options.chat.model;
        state.provider = std::unexpected(Error{ErrorCode::RUNTIME, "provider not connected"});
        state.provider_started = false;
        state.context.reset();
        state.speed.reset();
        state.show_status("Ready");
        return {};
    }
    if (state.provider_started && state.provider) {
        auto rebuilt = state.build_provider(chat, false);
        if (!rebuilt) return std::unexpected(rebuilt.error());
        state.options.chat = std::move(chat);
        if (!rebuilt->model.empty()) state.model = rebuilt->model;
        state.provider = std::move(rebuilt);
        return {};
    }
    state.options.chat = std::move(chat);
    if (!state.options.chat.model.empty()) state.model = state.options.chat.model;
    return {};
}

auto AgentSession::connect() -> Result<void> {
    auto& state = *impl_;
    state.provider = std::unexpected(Error{ErrorCode::RUNTIME, "provider not connected"});
    state.provider_started = false;
    state.context.reset();
    state.speed.reset();
    auto built = state.build_provider(state.options.chat, true);
    if (!built) return std::unexpected(built.error());
    state.provider = std::move(built);
    state.provider_started = true;
    if (!state.provider->model.empty()) state.model = state.provider->model;
    state.check_context();
    state.show_status("Ready");
    return {};
}

auto AgentSession::update_permissions(std::string mode, Permissions permissions) -> void {
    impl_->options.mode = std::move(mode);
    impl_->options.run.permissions = permissions;
    impl_->options.allow_subagents = impl_->options.mode != "none";
}

auto AgentSession::update_tools(std::function<Result<SessionTools>()> make_tools, net::ToolDiscovery discover_tools)
    -> void {
    auto& state = *impl_;
    state.options.make_tools = std::move(make_tools);
    state.options.discover_tools = std::move(discover_tools);
    state.options.tools.clear();
    state.tools_ready = false;
    state.discovered = false;
    if (state.subagents) {
        state.subagents->shutdown();
        const std::lock_guard lock(state.stop_mutex);
        state.subagents.reset();
    }
}

auto AgentSession::mode() const -> const std::string& { return impl_->options.mode; }
auto AgentSession::tools() const -> const std::vector<Tool>& { return impl_->options.tools; }
auto AgentSession::failed() const -> bool {
    return (impl_->provider_started && !impl_->provider) || impl_->transcript_error.has_value();
}
auto AgentSession::streamed_answer() const -> bool { return impl_->streamed_content; }
auto AgentSession::transcript_path() const -> std::optional<std::filesystem::path> {
    if (!impl_->transcript) return std::nullopt;
    return impl_->transcript->path();
}

auto sessions_directory(const std::filesystem::path& workspace) -> Result<std::filesystem::path> {
    return Transcript::directory(workspace);
}

auto list_sessions(const std::filesystem::path& workspace) -> Result<std::vector<SessionSummary>> {
    auto directory = sessions_directory(workspace);
    if (!directory) return std::unexpected(directory.error());
    std::vector<SessionSummary> sessions;
    std::error_code error;
    if (!std::filesystem::is_directory(*directory, error)) return sessions;
    for (const auto& entry : std::filesystem::directory_iterator(*directory, error)) {
        if (entry.path().extension() != ".jsonl" || !entry.is_regular_file(error)) continue;
        std::vector<Json> records;
        if (!Transcript::read(entry.path(), records)) continue;
        SessionSummary summary{.path = entry.path()};
        for (const auto& record : records) {
            if (!summary.time_ns) summary.time_ns = record.value("time_ns", std::int64_t{0});
            if (record.value("type", "") != "message") continue;
            const auto role = record.value("role", "");
            if (role == "user" || role == "assistant") ++summary.messages;
            if (role == "user" && summary.title.empty()) summary.title = record.value("content", "");
        }
        if (summary.messages) sessions.push_back(std::move(summary));
    }
    std::ranges::sort(sessions, std::ranges::greater{}, &SessionSummary::time_ns);
    return sessions;
}

} // namespace kidi::agent
