#include "kidi/model/inkling2/image.h"
#include "kidi/model/inkling2/model.h"
#include "kidi/model/inkling2/tool_format.h"
#include "kidi/model/inkling2/vision.h"
#include "kidi/model/registry.h"

namespace kidi::model {
namespace {

constexpr VisionDescriptor VISION{
    Inkling2VisionImpl::validate_config,
    construct_vision<[](const YAML::Node& vision, const YAML::Node&) -> std::shared_ptr<VisionModel> {
        return Inkling2Vision(vision).ptr();
    }>,
    [](const YAML::Node& config, std::span<const std::uint8_t> encoded, const VisionModel::ImageRequest& request) {
        return image::inkling2_image_tokens(encoded, inkling2_image_options(config, request));
    }};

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
        .create = construct_model<Inkling2, Inkling2Impl::create>,
        .vision = &VISION,
        .preparation = preparation,
        .tool_format = inkling2_tool_format,
    },
};

} // namespace

auto inkling2_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
