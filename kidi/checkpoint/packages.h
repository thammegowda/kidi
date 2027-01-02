#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kidi::checkpoint {

struct PackageSpec {
    std::string model_type;
    std::string type;
    std::string task;
    std::string model_key;
    std::string fallback;
    std::string metal_match, metal_precision;
    std::string vision_placeholder, vision_prefix, vision_suffix;
    std::vector<std::string> aliases;
    std::vector<std::string> requires_keys;
    std::vector<std::string> copy_keys;
    std::vector<std::string> files;
    std::vector<std::string> sidecars;
    std::vector<std::string> stop_tokens;
    std::vector<std::string> examples;
    std::vector<std::string> reasoning_efforts;

    auto default_reasoning_effort() const -> std::string_view {
        return reasoning_efforts.empty() ? std::string_view{} : reasoning_efforts.front();
    }
};

/// The embedded package registry, parsed once and shared by checkpoint loading and the standalone agent.
auto package_specs() -> std::span<const PackageSpec>;
auto find_package_spec(std::string_view type) -> const PackageSpec*;
/// Registered labels for a model type, alias or package ID; with no model, the union across chat packages.
auto package_reasoning_efforts(std::string_view model = {}) -> std::vector<std::string>;
/// Resolves the first label as default and the native spelling of none/off; leaves unrecognized effort for validation.
auto normalize_reasoning_effort(std::span<const std::string> efforts, std::string_view effort) -> std::string;

} // namespace kidi::checkpoint
