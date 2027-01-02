#pragma once

#include "kidi/agent/agent.h"
#include "kidi/agent/config.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kidi::agent {

struct ModelChoice {
    std::string id;          // e.g. "@thinkingmachines/Inkling-2-Mini" or local path
    std::string group;       // e.g. "inkling2", "gemma4", "qwen3_5", "cached"
    bool cached = false;
    std::string name;        // friendly display name (optional; falls back to id)
    std::string description;
    std::vector<std::string> precisions;
    std::vector<std::string> kv_cache_precisions;
    std::string default_precision;
    std::string default_kv_cache_precision;
    std::vector<std::string> reasoning_efforts;
    bool supports_mtp = false;
    bool supports_vision = false;
};

struct RuntimeSettings {
    std::string model;
    std::string backend = "auto";
    std::string precision = "auto";
    std::string kv_cache_precision = "auto";
    std::size_t context_size = 0; // 0 lets the server fit to free device memory
    std::int32_t threads = 0;     // 0 uses the default thread count
    bool mtp = false;
    bool prompt_lookup = false;
    std::size_t draft_tokens = 0; // 0 uses the mode default (7 for mtp, 3 for prompt-lookup)

    auto operator==(const RuntimeSettings&) const -> bool = default;
};

struct AgentSettings {
    RuntimeSettings runtime;
    std::string permissions = "ask";
    std::string reasoning_effort;
    bool reasoning_effort_overridden = false;
    float temperature = 0.6F;
    std::size_t max_tokens = 16384;
    std::string system_prompt;
    std::map<std::string, bool, std::less<>> mcp_enabled;

    auto operator==(const AgentSettings&) const -> bool = default;
};

/// Default client settings path: `$XDG_CACHE_HOME/kidi/agent/settings.json`, else `~/.cache/kidi/agent/settings.json`.
auto default_settings_path() -> std::filesystem::path;

/// Derives base settings from the active `AgentConfig` (`agent.yaml` or `--config`).
auto default_agent_settings(const AgentConfig& config, std::int32_t default_threads = 0) -> AgentSettings;

/// Uses the package's first effort unless an explicit override is present.
auto effective_reasoning_effort(const AgentSettings& current, const AgentSettings& defaults,
                                std::span<const ModelProfile> models) -> std::string;
auto model_reasoning_efforts(std::string_view model, std::span<const ModelProfile> models) -> std::vector<std::string>;

/// Loads sparse user overrides from JSON; returns an empty object when the file does not exist.
auto load_user_settings(const std::filesystem::path& path = default_settings_path()) -> Result<Json>;

/// Applies a JSON override patch onto `target`, validating all values. `null` restores a field from `defaults`.
auto apply_settings_patch(AgentSettings& target, const Json& patch, const AgentSettings& defaults,
                          std::span<const ModelProfile> models = {}) -> Result<void>;

/// Serializes only fields where `current` differs from `defaults`.
auto diff_settings(const AgentSettings& current, const AgentSettings& defaults) -> Json;

/// Persists sparse user overrides atomically (removes the file if empty, or writes `{}`).
auto save_user_settings(const AgentSettings& current, const AgentSettings& defaults,
                        const std::filesystem::path& path = default_settings_path(),
                        std::span<const ModelProfile> models = {}) -> Result<void>;

/// Validates `settings` as a whole (including cross-field rules such as `--mtp` + `--prompt-lookup`).
auto validate_settings(const AgentSettings& settings, const AgentSettings& defaults,
                       std::span<const ModelProfile> models = {}) -> Result<void>;

/// Parses and applies one `key = value` update (accepting CLI aliases like `kv-cache`, `effort`, `temp`, `mcp.<id>`).
/// Sets `runtime_changed` when the updated key requires rebinding the inference server.
auto set_setting(AgentSettings& target, const AgentSettings& defaults, std::string_view key, std::string_view value,
                 bool* runtime_changed = nullptr, std::span<const ModelProfile> models = {}) -> Result<void>;

/// Restores one key (or all keys when `key` is empty) to `defaults`.
auto reset_setting(AgentSettings& target, const AgentSettings& defaults, std::string_view key = {},
                   bool* runtime_changed = nullptr, std::span<const ModelProfile> models = {}) -> Result<void>;

/// Maps a permission mode (`none`, `read-only`, `ask`, `workspace-write`, `full-access`) to `Permissions`.
auto permissions_for_mode(std::string_view mode) -> Result<Permissions>;

/// Serializes all fields of `settings` into a JSON object (for Web UI RPCs and diagnostics).
auto settings_to_json(const AgentSettings& settings) -> Json;

/// Valid choice lists for constrained settings fields (precision, kv_cache_precision, permissions, reasoning_effort, backend).
auto settings_choices_json() -> Json;

/// Formats a human-readable summary of `current` vs `defaults` (marking overridden entries with `*`).
auto format_settings(const AgentSettings& current, const AgentSettings& defaults,
                     const std::filesystem::path& path = {}, std::string_view effective_reasoning = {}) -> std::string;

} // namespace kidi::agent
