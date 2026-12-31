#include "kidi/model/gemma4/assistant.h"
#include "kidi/model/gemma4/model.h"
#include "kidi/model/gemma4/tool_format.h"
#include "kidi/model/gemma4/vision.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {

constexpr std::array DESCRIPTORS{
    Descriptor{
        .type = "gemma4",
        .tasks = GENERATION_TASKS,
        .kind = ModelKind::CAUSAL_LM,
        .validate_config = Gemma4Impl::validate_config,
        .create = create<Gemma4Impl, Model>,
        .vision = &VISION<Gemma4VisionImpl>,
        .tool_format = gemma4_tool_format,
        .hnsw_weight = "model.language_model.embed_tokens.weight",
    },
    Descriptor{
        .type = "gemma4_assistant",
        .tasks = NO_TASKS,
        .kind = ModelKind::DRAFT_LM,
        .validate_config = static_cast<Result<void> (*)(const YAML::Node&)>(Gemma4AssistantImpl::validate_config),
        .create_draft = create<Gemma4AssistantImpl, DraftLanguageModel>,
    },
};

} // namespace

auto gemma4_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
