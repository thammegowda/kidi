#pragma once

#include "kidi/agent/config.h"
#include "kidi/agent/net/mcp.h"

#include <liteapp/workspace/jobs.h>

#include <chrono>
#include <filesystem>
#include <memory>

namespace kidi::agent {

struct SessionTools {
    std::vector<Tool> tools;
    std::shared_ptr<liteapp::workspace::Jobs> jobs;
};

} // namespace kidi::agent

namespace kidi::agent::tools {

struct WorkspaceOptions {
    std::size_t max_file_bytes = 64 * 1024; // Maximum read page or file-write size.
    std::size_t max_directory_entries = 1024;
    std::size_t max_command_output = 32 * 1024;
    std::chrono::milliseconds command_timeout{120000};
    liteapp::workspace::JobOptions job_options{};
};

// Opens one session's tools and its owned Jobs handle over liteapp::workspace::Workspace.
// POSIX descriptor-relative access; no symlinks, parent traversal, absolute paths or .git entries.
// run_command runs /bin/sh in the workspace root with the user's privileges; it is not sandboxed.
// Also binds web_search and web_fetch entries, whose mcp_servers are signed in to on first use.
auto open_workspace_tools(const std::filesystem::path& root, const AgentConfig& config, WorkspaceOptions options = {},
                          net::McpServers servers = {}) -> Result<SessionTools>;
auto open_workspace_tools(const std::filesystem::path& root, WorkspaceOptions options = {}) -> Result<SessionTools>;

auto workspace_tools(const std::filesystem::path& root, WorkspaceOptions options = {}) -> Result<std::vector<Tool>>;
// `servers` are the agent's mcp_servers, shared with tool discovery; built from `config` when empty.
auto workspace_tools(const std::filesystem::path& root, const AgentConfig& config, WorkspaceOptions options = {},
                     net::McpServers servers = {}) -> Result<std::vector<Tool>>;

} // namespace kidi::agent::tools
