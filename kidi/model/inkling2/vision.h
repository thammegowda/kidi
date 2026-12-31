#pragma once

#include "kidi/model/inkling2/image.h"
#include "kidi/model/model.h"

#include <memory>

#include <yaml-cpp/yaml.h>

namespace kidi::model {

/// Preprocessing limits for `vision_config`; `request.tokens` caps soft tokens per image.
auto inkling2_image_options(const YAML::Node& config, const VisionModel::ImageRequest& request)
    -> image::Inkling2ImageOptions;

/// Inkling-2 vision tower (`model.visual.*`): linear patch embedding with interpolated learned positions, a class
/// token, layer-scaled pre-norm ViT blocks with axial 2D rotary attention, and a 2x2 patch merger projecting into
/// the text hidden size. One soft token per 40x40 pixel block, at native resolution.
KIDI_MODULE(Inkling2Vision);
class Inkling2VisionImpl : public VisionModel {
public:
    /// `config` is the checkpoint `vision_config`.
    explicit Inkling2VisionImpl(const YAML::Node& config);
    ~Inkling2VisionImpl() override;
    static auto validate_config(const YAML::Node& config) -> Result<void>;
    /// Soft tokens `encode_image` would return for an image.
    static auto image_tokens(const YAML::Node& config, std::span<const std::uint8_t> encoded,
                             const ImageRequest& request) -> Result<std::size_t>;

    auto state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> override;
    auto set_checkpoint(const checkpoint::Weights& weights) -> Result<void> override;
    auto release_workspaces() -> void override;
    auto encode_image(std::span<const std::uint8_t> encoded, const ImageRequest& request)
        -> Result<EmbeddingSpan> override;
    /// Returns soft tokens shaped [1, rows * columns, output_dim].
    auto forward(const image::Inkling2Image& image) -> Result<tensor::Tensor>;

private:
    struct State;
    std::unique_ptr<State> impl_;
    YAML::Node config_;
};

} // namespace kidi::model
