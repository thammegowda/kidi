#pragma once

#include <memory>
#include <optional>
#include <span>
#include <string_view>

#include <yaml-cpp/yaml.h>

#include "kidi/model/model.h"

namespace kidi::model {

enum class Task {
    TRANSLATION,
    TEXT_GENERATION,
    SPEECH_RECOGNITION,
    TTS,
};

struct CreateOptions {
    tensor::Device device = tensor::Device::cpu();
    std::optional<tensor::DType> parameter_dtype;
};

/// Image input of a multimodal language model. As in the HF processors, the chat template renders one `placeholder`
/// token per image, which generation expands to `prefix + placeholder x tokens + suffix`; the vision tower's soft
/// tokens replace the placeholder embeddings.
struct VisionDescriptor {
    std::string_view placeholder, prefix, suffix;
    auto (*validate_config)(const YAML::Node& vision_config) -> Result<void>;
    /// `config` is the full generator config (`model`, `vision`, ...).
    auto (*create)(const YAML::Node& config) -> Result<std::shared_ptr<VisionModel>>;
    /// Soft tokens an encoded image expands to, without running the tower.
    auto (*tokens)(const YAML::Node& vision_config, std::span<const std::uint8_t> encoded,
                   const VisionModel::ImageRequest& request) -> Result<std::size_t>;
};

struct Descriptor {
    std::string_view type;
    std::span<const Task> tasks;
    ModelKind kind;
    auto (*validate_config)(const YAML::Node& config) -> Result<void>;
    auto (*create)(const YAML::Node& config) -> Result<std::shared_ptr<Model>> = nullptr;
    const VisionDescriptor* vision = nullptr;
};

auto task_name(Task task) -> std::string_view;
auto registered_models() -> std::span<const Descriptor>;
auto find_model(std::string_view type) -> const Descriptor*;
auto supports_task(std::string_view type, Task task) -> bool;
auto validate_model_config(const YAML::Node& config) -> Result<void>;
auto create_model(const YAML::Node& config, CreateOptions options = {}) -> Result<std::shared_ptr<Model>>;
/// The vision descriptor when the generator config has a `vision` section its model type supports, else null.
auto find_vision(const YAML::Node& config) -> const VisionDescriptor*;

template <typename TaskInterface>
auto create_model_as(const YAML::Node& config, CreateOptions options = {}) -> Result<std::shared_ptr<TaskInterface>> {
    auto created = create_model(config, options);
    if (!created) return std::unexpected(std::move(created.error()));
    auto typed = std::dynamic_pointer_cast<TaskInterface>(*created);
    if (!typed)
        return std::unexpected(
            Error{ErrorCode::INVALID_MANIFEST, "model type does not implement the requested task interface"});
    return typed;
}

} // namespace kidi::model
