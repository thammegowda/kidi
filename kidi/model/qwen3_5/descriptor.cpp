#include "kidi/model/qwen3_5/image.h"
#include "kidi/model/qwen3_5/model.h"
#include "kidi/model/qwen3_5/vision.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {

constexpr VisionDescriptor VISION{
    Qwen3_5VisionImpl::validate_config,
    construct_vision<[](const YAML::Node& vision, const YAML::Node&) -> std::shared_ptr<VisionModel> {
        return Qwen3_5Vision(vision).ptr();
    }>,
    [](const YAML::Node& config, std::span<const std::uint8_t> encoded, const VisionModel::ImageRequest& request) {
        return image::qwen3_5_image_tokens(encoded, qwen3_5_image_options(config, request));
    }};

constexpr std::array DESCRIPTORS{
    Descriptor{
        .type = "qwen3_5",
        .tasks = GENERATION_TASKS,
        .kind = ModelKind::CAUSAL_LM,
        .validate_config = Qwen3_5Impl::validate_config,
        .create = construct_model<Qwen3_5, Qwen3_5Impl::create>,
        .vision = &VISION,
    },
};

} // namespace

auto qwen3_5_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
