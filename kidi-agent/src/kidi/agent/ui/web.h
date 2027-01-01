#pragma once

#include "kidi/agent/session.h"
#include "kidi/agent/settings.h"
#include "kidi/agent/speech.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kidi::agent::ui {

struct McpServerInfo {
    std::string name;
    std::string transport; // "stdio" or "http"
    std::string target;    // command line or URL
    bool default_enabled = true;
};

// Optional live-settings and managed-server bridge passed from `agent_command` into `web_agent`.
struct WebController {
    bool managed = false;
    bool save_enabled = true;
    std::filesystem::path settings_path;
    AgentSettings defaults;
    AgentSettings persisted;
    AgentSettings active;
    std::vector<ModelProfile> model_profiles;
    std::vector<McpServerInfo> mcp_servers;
    std::function<Result<void>(AgentSession&, SessionOptions&, const AgentSettings& next, bool reload_provider,
                               bool connect_now)>
        apply_settings;
    std::function<Result<void>(AgentSession&)> reload_server;
    std::function<std::vector<ModelChoice>()> list_models;
    std::function<Result<Json>()> server_status;
    std::function<Result<void>(AgentSession&)> stop_server;
};

// Serves the agent's web UI on a loopback port until interrupted. Returns the process exit status.
// A non-empty assets_directory serves the UI live from disk instead of the embedded copy.
auto web_agent(SessionOptions options, Speech speech, std::int32_t port,
               const std::filesystem::path& assets_directory = {}, WebController controller = {}) -> int;

// In-process Web UI RPC service handle for testing all WebAgent methods without opening a socket.
class WebService {
public:
    WebService();
    ~WebService();
    WebService(WebService&&) noexcept;
    auto operator=(WebService&&) noexcept -> WebService&;

    auto call(std::string_view method, nlohmann::json payload = nlohmann::json::object()) -> Result<nlohmann::json>;
    auto subscribe() -> Result<void>;
    auto take_events() -> std::vector<std::pair<std::string, nlohmann::json>>;

private:
    friend auto create_web_service(SessionOptions, Speech, WebController) -> Result<WebService>;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

auto create_web_service(SessionOptions options, Speech speech = {}, WebController controller = {}) -> Result<WebService>;

} // namespace kidi::agent::ui
