#include "kidi/model/registry.h"
#include "kidi/model/whisper/model.h"

namespace kidi::model {
namespace {

const std::array DESCRIPTORS{
    Descriptor{"whisper", RECOGNITION_TASKS, ModelKind::SPEECH_RECOGNITION_LM, WhisperImpl::validate_config,
               construct_model<Whisper, WhisperImpl::create>},
};

} // namespace

auto whisper_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
