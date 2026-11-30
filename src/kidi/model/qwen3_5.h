#pragma once

#include <memory>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "kidi/layers/qwen3_5.h"
#include "kidi/model/model.h"
#include "kidi/model/qwen_utils.h"

namespace kidi::model {

struct Qwen3_5State : LanguageModelState {
    struct RewindPoint {
        std::size_t position = 0;
        std::vector<tensor::Tensor> states;
    };

    std::vector<layers::Qwen3_5LayerState> layers;
    std::size_t position = 0, capacity = 0;
    /// Linear-attention states saved at marked prompt boundaries so multi-turn chats can resume across tail edits.
    std::vector<RewindPoint> rewind_points;
    /// Vision soft tokens replacing placeholder embeddings; their grids drive M-RoPE positions.
    std::vector<EmbeddingSpan> images;

    auto sequence_position() const noexcept -> std::size_t override { return position; }
    auto sequence_capacity() const noexcept -> std::size_t override { return capacity; }
    auto cache_bytes() const noexcept -> std::size_t override;
    auto attach_embeddings(std::vector<EmbeddingSpan> spans) -> Result<void> override;
};

/// Qwen3.5 text decoder (`qwen3_5`): Gated DeltaNet linear-attention layers interleaved with gated full
/// attention. Runs on CPU, CUDA and Metal; on accelerators, load-time Q4/Q8 replaces projection weights with packed
/// device weights. Vision soft tokens arrive as attached embedding spans; linear-attention states make rewind possible
/// only to 0 or a marked point.
KIDI_MODULE(Qwen3_5);
class Qwen3_5Impl : public CausalLanguageModel {
public:
    explicit Qwen3_5Impl(const YAML::Node& config);
    static auto validate_config(const YAML::Node& config) -> Result<void>;
    static auto create(const YAML::Node& config) -> Result<Qwen3_5>;

    auto state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> override;
    auto set_checkpoint(const checkpoint::Weights& weights) -> Result<void> override;
    auto set_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization) -> Result<void> override;
    auto hidden_size() const noexcept -> std::int32_t override { return hidden_; }
    auto vocabulary_size() const noexcept -> std::int32_t override { return vocabulary_; }
    auto max_positions() const noexcept -> std::size_t override { return max_positions_; }
    auto set_kv_cache_precision(core::KVCachePrecision precision) noexcept -> void override {
        kv_cache_precision_ = precision;
    }
    auto kv_cache_dtype(std::size_t capacity) const -> Result<tensor::DType> override;
    auto supports_state_recycling() const noexcept -> bool override { return true; }
    auto create_state(std::size_t capacity) -> Result<std::unique_ptr<LanguageModelState>> override;
    auto grow_state(LanguageModelState& state, std::size_t capacity) -> Result<void> override;
    auto rewind(LanguageModelState& state, std::size_t position) -> Result<void> override;
    auto mark_rewind_point(LanguageModelState& state) -> Result<void> override;
    auto rewind_floor(const LanguageModelState& state, std::size_t position) const -> std::size_t override;
    auto supports_sparse_rewind() const noexcept -> bool override { return true; }
    auto prefill(std::span<const std::int32_t> tokens, LanguageModelState& state) -> Result<void> override;
    auto forward(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_logits = false,
                 tensor::Tensor* hidden = nullptr) -> Result<tensor::Tensor> override;

private:
    auto run(std::span<const std::int32_t> tokens, Qwen3_5State& state, bool head, bool all_logits,
             tensor::Tensor* hidden) -> tensor::Tensor;
    auto linear_states(Qwen3_5State& state) const -> std::vector<tensor::Tensor*>;

    std::int32_t hidden_, vocabulary_, padded_vocabulary_, layer_count_, key_value_heads_, head_width_;
    std::int32_t rotary_width_;
    std::size_t max_positions_;
    float rope_theta_;
    QwenMRope mrope_;
    layers::Qwen3_5Shape shape_;
    tensor::DType parameter_dtype_;
    layers::TokenEmbedding tokens_;
    ModuleList<layers::Qwen3_5BlockImpl> blocks_;
    layers::RmsNorm norm_;
    layers::Linear lm_head_;
    std::unique_ptr<ops::Context> context_;
    core::KVCachePrecision kv_cache_precision_ = core::KVCachePrecision::AUTO;
};

} // namespace kidi::model
