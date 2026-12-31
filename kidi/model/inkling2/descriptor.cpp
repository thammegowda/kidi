#include "kidi/model/inkling2/model.h"
#include "kidi/model/inkling2/tool_format.h"
#include "kidi/model/inkling2/vision.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {

/// VQ experts, and INT8 projections for the CPU, are converted once and cached beside the checkpoint.
auto preparation(const YAML::Node& config, const PreparationRequest& request) -> Result<checkpoint::PreparationHook> {
    const bool vq = request.precision == core::InferencePrecision::VQ3D_COMPACT;
    const bool int8 = request.device.kind == tensor::DeviceKind::CPU &&
                      request.precision == core::InferencePrecision::CHECKPOINT &&
                      (request.weight_bits == 0 || request.weight_bits == 8);
    if (!vq && !int8) return nullptr;
    const auto weights = checkpoint::Weights::load(config["weights_file"].as<std::string>());
    if (!weights) return std::unexpected(weights.error());
    if (weights->contains("kidi.vq.version") || (int8 && weights->contains("kidi.cpu.version"))) return nullptr;
    return vq ? Inkling2Impl::vq_preparation : Inkling2Impl::int8_preparation;
}

constexpr std::array DESCRIPTORS{
    Descriptor{
        .type = "inkling2",
        .tasks = GENERATION_TASKS,
        .kind = ModelKind::CAUSAL_LM,
        .validate_config = Inkling2Impl::validate_config,
        .create = create<Inkling2Impl, Model>,
        .vision = &VISION<Inkling2VisionImpl>,
        .preparation = preparation,
        .tool_format = inkling2_tool_format,
    },
};

} // namespace

auto inkling2_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
