#include "kidi/checkpoint/packages.h"
#include "packages_jsonl.h"

#include <algorithm>
#include <filesystem>
#include <sstream>
#include <yaml-cpp/yaml.h>

namespace kidi::checkpoint {
namespace {

auto string_list(const YAML::Node& node) -> std::vector<std::string> {
    std::vector<std::string> out;
    if (node && node.IsSequence())
        for (const auto& entry : node)
            if (entry.IsScalar()) out.push_back(entry.as<std::string>());
    return out;
}

} // namespace

auto package_specs() -> std::span<const PackageSpec> {
    static const std::vector<PackageSpec> specs = [] {
        std::vector<PackageSpec> parsed;
        std::istringstream stream{std::string(KIDI_PACKAGE_SPECS_JSONL)};
        for (std::string line; std::getline(stream, line);) {
            if (line.empty() || line.find_first_not_of(" \t\r") == std::string::npos) continue;
            const auto node = YAML::Load(line);
            PackageSpec spec;
            spec.model_type = node["model_type"].as<std::string>();
            spec.type = node["type"] ? node["type"].as<std::string>() : spec.model_type;
            if (node["task"]) spec.task = node["task"].as<std::string>();
            if (node["model_key"]) spec.model_key = node["model_key"].as<std::string>();
            if (node["fallback"]) spec.fallback = node["fallback"].as<std::string>();
            if (const auto vision = node["vision_tokens"]; vision && vision.IsMap()) {
                spec.vision_placeholder = vision["placeholder"].as<std::string>("");
                spec.vision_prefix = vision["prefix"].as<std::string>("");
                spec.vision_suffix = vision["suffix"].as<std::string>("");
            }
            if (const auto metal = node["metal_precision"]; metal && metal.IsMap()) {
                spec.metal_match = metal["name"].as<std::string>();
                spec.metal_precision = metal["precision"].as<std::string>();
            }
            spec.aliases = string_list(node["aliases"]);
            spec.requires_keys = string_list(node["requires"]);
            spec.copy_keys = string_list(node["copy"]);
            spec.files = string_list(node["files"]);
            spec.sidecars = string_list(node["sidecars"]);
            spec.stop_tokens = string_list(node["stop_tokens"]);
            spec.examples = string_list(node["examples"]);
            spec.reasoning_efforts = string_list(node["reasoning_efforts"]);
            parsed.push_back(std::move(spec));
        }
        return parsed;
    }();
    return specs;
}

auto find_package_spec(std::string_view type) -> const PackageSpec* {
    for (const auto& spec : package_specs())
        if (spec.model_type == type) return &spec;
    for (const auto& spec : package_specs())
        if (spec.type == type || std::ranges::contains(spec.aliases, type)) return &spec;
    return nullptr;
}

auto package_reasoning_efforts(std::string_view model) -> std::vector<std::string> {
    if (model.empty()) {
        std::vector<std::string> efforts;
        for (const auto& package : package_specs())
            for (const auto& effort : package.reasoning_efforts)
                if (!std::ranges::contains(efforts, effort)) efforts.push_back(effort);
        return efforts;
    }
    if (const auto* spec = find_package_spec(model)) return spec->reasoning_efforts;
    for (const auto& package : package_specs())
        if (std::ranges::contains(package.examples, model)) return package.reasoning_efforts;
    if (!model.starts_with('@')) {
        const auto path = std::filesystem::path(model).lexically_normal();
        const auto name = path.has_filename() ? path.filename().string() : path.parent_path().filename().string();
        for (const auto& package : package_specs())
            for (const auto& example : package.examples)
                if (std::filesystem::path(example).filename() == name) return package.reasoning_efforts;
    }
    return {};
}

auto normalize_reasoning_effort(std::span<const std::string> efforts, std::string_view effort) -> std::string {
    if (effort.empty()) return efforts.empty() ? std::string{} : efforts.front();
    if (effort == "none" && !std::ranges::contains(efforts, effort) && std::ranges::contains(efforts, "off"))
        return "off";
    if (effort == "off" && !std::ranges::contains(efforts, effort) && std::ranges::contains(efforts, "none"))
        return "none";
    return std::string(effort);
}

} // namespace kidi::checkpoint
