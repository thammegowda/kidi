#include "kidi/model/inkling2/image.h"
#include "kidi/model/inkling2/model.h"
#include "kidi/model/inkling2/vision.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {

const VisionDescriptor VISION{
    Inkling2VisionImpl::validate_config,
    construct_vision<[](const YAML::Node& vision, const YAML::Node&) -> std::shared_ptr<VisionModel> {
        return Inkling2Vision(vision).ptr();
    }>,
    [](const YAML::Node& config, std::span<const std::uint8_t> encoded, const VisionModel::ImageRequest& request) {
        return image::inkling2_image_tokens(encoded, inkling2_image_options(config, request));
    }};

const std::array DESCRIPTORS{
    Descriptor{"inkling2", GENERATION_TASKS, ModelKind::CAUSAL_LM, Inkling2Impl::validate_config,
               construct_model<Inkling2, Inkling2Impl::create>, &VISION},
};

} // namespace

auto inkling2_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
