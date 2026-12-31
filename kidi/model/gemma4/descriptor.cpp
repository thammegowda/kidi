#include "kidi/checkpoint/config.h"
#include "kidi/model/gemma4/assistant.h"
#include "kidi/model/gemma4/image.h"
#include "kidi/model/gemma4/model.h"
#include "kidi/model/gemma4/vision.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {

const VisionDescriptor VISION{
    Gemma4VisionImpl::validate_config,
    construct_vision<[](const YAML::Node& vision, const YAML::Node& model) -> std::shared_ptr<VisionModel> {
        return Gemma4Vision(vision, model["hidden_size"].as<std::int32_t>(), checkpoint::native_qat(model)).ptr();
    }>,
    [](const YAML::Node&, std::span<const std::uint8_t> encoded,
       const VisionModel::ImageRequest& request) -> Result<std::size_t> {
        return image::gemma4_image_tokens(encoded, request.tokens,
                                          request.max_pixels ? request.max_pixels : image::MAX_RESIZED_PIXELS);
    }};

const std::array DESCRIPTORS{
    Descriptor{"gemma4", GENERATION_TASKS, ModelKind::CAUSAL_LM, Gemma4Impl::validate_config,
               construct_model<Gemma4, Gemma4Impl::create>, &VISION},
    Descriptor{"gemma4_assistant", NO_TASKS, ModelKind::DRAFT_LM,
               static_cast<Result<void> (*)(const YAML::Node&)>(Gemma4AssistantImpl::validate_config), nullptr},
};

} // namespace

auto gemma4_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
