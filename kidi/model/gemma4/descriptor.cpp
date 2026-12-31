#include "kidi/checkpoint/config.h"
#include "kidi/model/gemma4/assistant.h"
#include "kidi/model/gemma4/image.h"
#include "kidi/model/gemma4/model.h"
#include "kidi/model/gemma4/tool_format.h"
#include "kidi/model/gemma4/vision.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {

constexpr VisionDescriptor VISION{
    Gemma4VisionImpl::validate_config,
    construct_vision<[](const YAML::Node& vision, const YAML::Node& model) -> std::shared_ptr<VisionModel> {
        return Gemma4Vision(vision, model["hidden_size"].as<std::int32_t>(), checkpoint::native_qat(model)).ptr();
    }>,
    [](const YAML::Node&, std::span<const std::uint8_t> encoded,
       const VisionModel::ImageRequest& request) -> Result<std::size_t> {
        return image::gemma4_image_tokens(encoded, request.tokens,
                                          request.max_pixels ? request.max_pixels : image::MAX_RESIZED_PIXELS);
    }};

auto create_draft(const YAML::Node& config, const YAML::Node& target) -> Result<std::shared_ptr<DraftLanguageModel>> {
    auto created = Gemma4AssistantImpl::create(config, target);
    if (!created) return std::unexpected(std::move(created.error()));
    return std::shared_ptr<DraftLanguageModel>(created->ptr());
}

constexpr std::array DESCRIPTORS{
    Descriptor{
        .type = "gemma4",
        .tasks = GENERATION_TASKS,
        .kind = ModelKind::CAUSAL_LM,
        .validate_config = Gemma4Impl::validate_config,
        .create = construct_model<Gemma4, Gemma4Impl::create>,
        .vision = &VISION,
        .tool_format = gemma4_tool_format,
        .hnsw_weight = "model.language_model.embed_tokens.weight",
    },
    Descriptor{
        .type = "gemma4_assistant",
        .tasks = NO_TASKS,
        .kind = ModelKind::DRAFT_LM,
        .validate_config = static_cast<Result<void> (*)(const YAML::Node&)>(Gemma4AssistantImpl::validate_config),
        .create_draft = create_draft,
    },
};

} // namespace

auto gemma4_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
