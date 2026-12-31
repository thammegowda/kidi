#include "kidi/model/qwen3_5/model.h"
#include "kidi/model/qwen3_5/vision.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {

constexpr std::array DESCRIPTORS{
    Descriptor{
        .type = "qwen3_5",
        .tasks = GENERATION_TASKS,
        .kind = ModelKind::CAUSAL_LM,
        .validate_config = Qwen3_5Impl::validate_config,
        .create = create<Qwen3_5Impl, Model>,
        .vision = &VISION<Qwen3_5VisionImpl>,
    },
};

} // namespace

auto qwen3_5_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
