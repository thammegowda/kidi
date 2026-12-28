#pragma once

#include "kidi/agent/agent.h"
#include "kidi/agent/speech.h"

#include <filesystem>
#include <map>
#include <string_view>

namespace kidi::agent {

struct ToolRegistration {
    std::string handler;
    ToolSpec spec;
    Json config = Json::object(); // the entry's optional `config` mapping, interpreted by its handler
};

// An agent.yaml `mcp_servers` entry: either a remote Streamable HTTP server (`url`) or a local stdio server
// (`command`).
struct McpServerConfig {
    std::string name; // what users call it, such as "TinyFish" or "Playwright"; the key when unset
    std::string url;  // remote Streamable HTTP MCP endpoint (mutually exclusive with command)
    // The server's tools the agent may use, by exact name (`include: [a, b]`), or all of them (`include: all`).
    // Without include, the server only backs built-in tools such as web_search.
    std::vector<std::string> include;
    bool include_all = false;
    bool enabled = true;
    // Local stdio MCP argv (mutually exclusive with url). "{temp_dir}" expands to a private per-session temp dir.
    std::vector<std::string> command;
};

struct ModelProfile {
    std::string id;          // e.g. "@thinkingmachines/Inkling-2-Mini"
    std::string name;        // display name, defaults to id
    std::string family;      // e.g. "inkling2", "gemma4", "qwen3_5"
    std::string description;
    std::vector<std::string> precisions;
    std::vector<std::string> kv_cache_precisions;
    std::string default_precision;
    std::string default_kv_cache_precision;
    bool supports_mtp = false;
    bool supports_vision = false;
};

struct AgentConfig {
    std::string system_prompt;
    std::string tools_prompt; // appended to the system prompt when tools are offered
    std::string continue_prompt;
    std::string compact_prompt;
    // temperature 0 is greedy; summaries are always greedy.
    struct Sampling {
        float temperature = 0, top_p = 1;
        std::size_t top_k = 0;
    } sampling;
    // Sent as the request's reasoning_effort when nonempty; summaries always use "none".
    std::string reasoning_effort;
    SpeechConfig speech;
    std::vector<ModelProfile> models;
    std::map<std::string, McpServerConfig, std::less<>> mcp_servers;
    std::vector<ToolRegistration> tools;
};

auto parse_agent_config(std::string_view yaml) -> Result<AgentConfig>;
auto load_agent_config(const std::filesystem::path& path) -> Result<AgentConfig>;
auto default_agent_config() -> Result<AgentConfig>;

// Only listed tools are exposed. Names/schemas come from config; capabilities and code come from the host.
// These handlers take no `config`; an entry that sets one is rejected.
auto configure_tools(const AgentConfig& config, std::span<const Tool> handlers) -> Result<std::vector<Tool>>;

// A native implementation that builds one tool from its agent.yaml entry's `config` mapping (empty when unset).
struct ToolHandler {
    std::string name;
    std::function<Result<Tool>(const Json& config)> make;
};
auto configure_tools(const AgentConfig& config, std::span<const ToolHandler> handlers) -> Result<std::vector<Tool>>;
// A handler for a ready-made tool that takes no config.
auto fixed_handler(Tool tool) -> ToolHandler;

} // namespace kidi::agent
