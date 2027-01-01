#pragma once
// Normalizes checkpoint manifests and lists the files needed to download a model package.

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>
#include <yaml-cpp/yaml.h>

#include "kidi/checkpoint/packages.h"
#include "kidi/core/error.h"

namespace kidi::checkpoint {

struct PackageExample {
    std::string type;
    std::string task;
    std::vector<std::string> examples;
};

auto load_config(const std::filesystem::path& path) -> Result<YAML::Node>;
auto hub_files(const YAML::Node& document, bool all_weights = false) -> Result<std::vector<std::string>>;
auto is_weight_file(std::string_view name) -> bool;
auto native_qat(const YAML::Node& model_config) -> bool;
/// Precision `auto` selects on Metal for a model path or Hub ID, from its packages.jsonl entry; empty for the default.
auto metal_precision(std::string_view model) -> std::string;
auto package_examples(std::string_view task = {}) -> std::vector<PackageExample>;

} // namespace kidi::checkpoint