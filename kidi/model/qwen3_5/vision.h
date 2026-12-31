#pragma once

#include "kidi/model/qwen3_5/image.h"
#include "kidi/model/model.h"

#include <memory>

#include <yaml-cpp/yaml.h>

namespace kidi::model {

/// Preprocessing limits for `vision_config`; `request.tokens` caps merged soft tokens per image.
auto qwen3_5_image_options(const YAML::Node& config, const VisionModel::ImageRequest& request)
    -> image::Qwen3_5ImageOptions;

/// Qwen3.5 vision tower (`model.visual.*`): Conv3d patch embedding, interpolated learned positions, 2D rotary ViT
/// blocks with per-frame attention, and a 2x2 patch merger into the text hidden size.
KIDI_MODULE(Qwen3_5Vision);
class Qwen3_5VisionImpl : public VisionModel {
public:
    /// `config` is the checkpoint `vision_config`.
    explicit Qwen3_5VisionImpl(const YAML::Node& config);
    ~Qwen3_5VisionImpl() override;
    static auto validate_config(const YAML::Node& config) -> Result<void>;
    /// Soft tokens `encode_image` would return for an image.
    static auto image_tokens(const YAML::Node& config, std::span<const std::uint8_t> encoded,
                             const ImageRequest& request) -> Result<std::size_t>;

    auto state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> override;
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
