#include "kidi/model/qwen4/model.h"
#include "kidi/model/qwen3_5/vision.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {
constexpr std::array DESCRIPTORS{
    Descriptor{
        .type = "qwen4_moe",
        .tasks = GENERATION_TASKS,
        .kind = ModelKind::CAUSAL_LM,
        .validate_config = Qwen4Impl::validate_config,
        .create = create<Qwen4Impl, Model>,
        .vision = &VISION<Qwen3_5VisionImpl>,
    },
};
}
auto qwen4_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }
} // namespace kidi::model
