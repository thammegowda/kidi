#include "kidi/model/kokoro/model.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {

constexpr std::array DESCRIPTORS{
    Descriptor{
        .type = "kokoro",
        .tasks = TTS_TASKS,
        .kind = ModelKind::SPEECH_SYNTHESIS,
        .validate_config = KokoroImpl::validate_config,
        .load_speech = load_speech<static_cast<Result<Kokoro> (*)(YAML::Node, tensor::Device)>(KokoroImpl::load)>,
        .prefers_cpu = true,
    },
};

} // namespace

auto kokoro_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
