#include "kidi/model/kokoro/model.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {

const std::array DESCRIPTORS{
    Descriptor{"kokoro", TTS_TASKS, ModelKind::SPEECH_SYNTHESIS, KokoroImpl::validate_config, nullptr},
};

} // namespace

auto kokoro_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
