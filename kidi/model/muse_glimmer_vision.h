#pragma once

#include "kidi/model/model.h"
#include <memory>
#include <yaml-cpp/yaml.h>

namespace kidi::model {

KIDI_MODULE(MuseGlimmerVision);
class MuseGlimmerVisionImpl : public VisionModel {
public:
    explicit MuseGlimmerVisionImpl(const YAML::Node& config);
    ~MuseGlimmerVisionImpl() override;
    static auto validate_config(const YAML::Node& config) -> Result<void>;
    static auto tokens(const YAML::Node& config, std::span<const std::uint8_t> encoded,
                       const ImageRequest& request) -> Result<std::size_t>;
    auto state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> override;
    auto release_workspaces() -> void override;
    auto encode_image(std::span<const std::uint8_t> encoded,
                      const ImageRequest& request) -> Result<EmbeddingSpan> override;

private:
    struct State;
    std::unique_ptr<State> impl_;
    YAML::Node config_;
};

} // namespace kidi::model
