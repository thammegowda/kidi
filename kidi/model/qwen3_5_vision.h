#pragma once

#include "kidi/image/qwen3_5.h"
#include "kidi/model/model.h"

#include <memory>

#include <yaml-cpp/yaml.h>

namespace kidi::model {

/// Qwen3.5 vision tower (`model.visual.*`): Conv3d patch embedding, interpolated learned positions, 2D rotary ViT
/// blocks with per-frame attention, and a 2x2 patch merger into the text hidden size.
/// Preprocessing limits for `vision_config`; `request.tokens` caps merged soft tokens per image.
auto qwen3_5_image_options(const YAML::Node& config, const VisionModel::ImageRequest& request)
    -> image::Qwen3_5ImageOptions;

KIDI_MODULE(Qwen3_5Vision);
class Qwen3_5VisionImpl : public VisionModel {
public:
    /// `config` is the checkpoint `vision_config`.
    explicit Qwen3_5VisionImpl(const YAML::Node& config);
    ~Qwen3_5VisionImpl() override;
    static auto validate_config(const YAML::Node& config) -> Result<void>;

    auto state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> override;
    auto output_dim() const noexcept -> std::int32_t override;
    auto release_workspaces() -> void override;
    auto encode_image(std::span<const std::uint8_t> encoded, const ImageRequest& request)
        -> Result<EmbeddingSpan> override;
    /// Returns merged soft tokens shaped [1, grid_t * grid_h * grid_w / merge^2, output_dim].
    auto forward(const image::Qwen3_5Image& image) -> Result<tensor::Tensor>;

private:
    struct State;
    std::unique_ptr<State> impl_;
    YAML::Node config_;
};

} // namespace kidi::model
