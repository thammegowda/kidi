#pragma once

#include "kidi/core/precision.h"
#include "kidi/model/gemma4/image.h"
#include "kidi/model/model.h"
#include <functional>
#include <yaml-cpp/yaml.h>

namespace kidi::model {
KIDI_MODULE(Gemma4Vision);
class Gemma4VisionImpl : public VisionModel {
public:
    using BlockObserver = std::function<void(std::size_t, const tensor::Tensor&)>;
    using StageObserver = std::function<void(std::size_t, std::string_view, const tensor::Tensor&)>;

    Gemma4VisionImpl(const YAML::Node& config, std::int32_t text_width, bool quantized);
    /// Projects to `model_config`'s hidden size, with its quantization.
    Gemma4VisionImpl(const YAML::Node& config, const YAML::Node& model_config);
    ~Gemma4VisionImpl() override;
    static auto validate_config(const YAML::Node& config) -> Result<void>;
    /// Soft tokens `encode_image` would return for an image.
    static auto image_tokens(const YAML::Node& config, std::span<const std::uint8_t> encoded,
                             const ImageRequest& request) -> Result<std::size_t>;
    auto state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> override;
    auto set_precision(core::InferencePrecision precision) noexcept -> void override;
    auto release_workspaces() -> void override;
    auto encode_image(std::span<const std::uint8_t> encoded, const ImageRequest& request)
        -> Result<EmbeddingSpan> override;
    auto forward(const image::Gemma4Image& image) -> Result<tensor::Tensor>;
    auto forward(const image::Gemma4Image& image, const BlockObserver& observer) -> Result<tensor::Tensor>;
    auto forward(const image::Gemma4Image& image, const BlockObserver& block_observer,
                 const StageObserver& stage_observer, std::size_t stage_layers) -> Result<tensor::Tensor>;

private:
    struct State;
    std::unique_ptr<State> impl_;
};
} // namespace kidi::model