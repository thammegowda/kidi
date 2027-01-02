#pragma once

#include "kidi/model/qwen3_5/model.h"
#include "kidi/model/qwen4/layers.h"

#include <optional>

namespace kidi::model {

struct Qwen4State : Qwen3_5State {
    RotaryTables groups; // token-indexer group positions for this capacity and these images
    std::size_t group_capacity = 0, group_images = 0;
};

/// Qwen4 MoE text decoder (`qwen4_moe`): Qwen3.5's token mixers between hyper-connected residual streams, with routed
/// NVFP4 experts, one hashed n-gram layer and budgeted full attention. Requires CUDA. Q8 packs the dense projections;
/// experts keep their 4-bit checkpoint weights, which INT8 would only store in twice the space. Native checkpoint and Q8
/// default to INT8 KV; explicit BF16 precision keeps BF16 KV by default.
KIDI_MODULE(Qwen4);
class Qwen4Impl : public Qwen3_5Impl {
public:
    explicit Qwen4Impl(const YAML::Node& config);
    static auto validate_config(const YAML::Node& config) -> Result<void>;

    auto state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> override;
    auto kv_cache_dtype(std::size_t capacity) const -> Result<tensor::DType> override;
    auto create_state(std::size_t capacity) -> Result<std::unique_ptr<LanguageModelState>> override;
    auto supports_weight_format(ops::WeightFormat) const noexcept -> bool override { return false; }

private:
    auto set_model_precision(core::InferencePrecision precision) noexcept -> void override { precision_ = precision; }
    auto load_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization) -> Result<void> override;
    auto decode(tensor::Tensor embeddings, const tensor::Tensor& tokens, std::span<layers::Qwen3_5LayerState> layers,
                const layers::Qwen3_5Step& step, Rows rows) -> tensor::Tensor override;
    auto can_capture(const Qwen3_5State& state, std::size_t length) const -> bool override;
    auto keeps_precision(std::string_view projection) const -> bool override;
    auto block(std::size_t layer) const -> layers::Qwen4BlockImpl&;

    layers::Qwen4Shape qwen4_;
    layers::HyperConnection output_streams_;
    tensor::Tensor ones_;
    bool host_ngrams_ = false;
    core::InferencePrecision precision_ = core::InferencePrecision::CHECKPOINT;
    std::optional<tensor::DType> logged_kv_cache_;
};

} // namespace kidi::model
