#include "kidi/model/registry.h"
#include "kidi/model/whisper/model.h"

namespace kidi::model {
namespace {

auto parameter_dtype(const checkpoint::Weights& weights) -> Result<tensor::DType> {
    const auto weight = weights.tensor("model.encoder.layers.0.fc1.weight");
    if (!weight) return std::unexpected(weight.error());
    return weight->dtype();
}

/// GGML and half-precision checkpoints run as INT8.
auto preparation(const YAML::Node& config, const PreparationRequest&) -> Result<checkpoint::PreparationHook> {
    if (config["weights_format"].as<std::string>("") != "ggml") {
        const auto weights = checkpoint::Weights::load(config["weights_file"].as<std::string>());
        if (!weights) return std::unexpected(weights.error());
        const auto dtype = parameter_dtype(*weights);
        if (!dtype) return std::unexpected(dtype.error());
        if (*dtype != tensor::DType::F16 && *dtype != tensor::DType::BF16) return nullptr;
    }
    return WhisperImpl::int8_preparation;
}

constexpr std::array DESCRIPTORS{
    Descriptor{
        .type = "whisper",
        .tasks = RECOGNITION_TASKS,
        .kind = ModelKind::SPEECH_RECOGNITION_LM,
        .validate_config = WhisperImpl::validate_config,
        .create = construct_model<Whisper, WhisperImpl::create>,
        .parameter_dtype = parameter_dtype,
        .preparation = preparation,
    },
};

} // namespace

auto whisper_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
