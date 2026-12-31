#include "kidi/model/omnivoice/model.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {

constexpr std::array DESCRIPTORS{
    Descriptor{
        .type = "omnivoice",
        .tasks = TTS_TASKS,
        .kind = ModelKind::SPEECH_SYNTHESIS,
        .validate_config = OmniVoiceImpl::validate_config,
        .load_speech = load_speech<OmniVoiceImpl::load>,
        .npu_synthesis = true,
    },
};

} // namespace

auto omnivoice_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
