#include "kidi/model/omnivoice/model.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {

const std::array DESCRIPTORS{
    Descriptor{"omnivoice", TTS_TASKS, ModelKind::SPEECH_SYNTHESIS, OmniVoiceImpl::validate_config, nullptr},
};

} // namespace

auto omnivoice_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
