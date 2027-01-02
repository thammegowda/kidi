#pragma once

#include <memory>
#include <vector>

#include <yaml-cpp/yaml.h>

#include "kidi/model/qwen3_5/layers.h"
#include "kidi/model/model.h"
#include "kidi/model/decoder.h"

namespace kidi::model {

auto qwen3_5_shape(const YAML::Node& config) -> layers::Qwen3_5Shape;
auto qwen3_5_linear_layer(const YAML::Node& config, std::int32_t layer) -> bool;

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

/// Identifies the per-layer decode layout, excluding the capacity-dependent cache row count.
auto qwen3_5_state_layout(const Qwen3_5State& state) -> std::string;

/// Qwen3.5 text decoder (`qwen3_5`): Gated DeltaNet linear-attention layers interleaved with gated full
/// attention. Runs on CPU, CUDA and Metal; on accelerators, load-time Q4/Q8 replaces projection weights with packed
/// device weights. Vision soft tokens arrive as attached embedding spans; linear-attention states make rewind possible
/// only to 0 or a marked point.
KIDI_MODULE(Qwen3_5);
class Qwen3_5Impl : public CausalLanguageModel {
public:
    explicit Qwen3_5Impl(const YAML::Node& config);
    static auto validate_config(const YAML::Node& config) -> Result<void>;

    auto state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> override;
    auto kv_cache_dtype(std::size_t capacity) const -> Result<tensor::DType> override;
    auto create_state(std::size_t capacity) -> Result<std::unique_ptr<LanguageModelState>> override;
    auto grow_state(LanguageModelState& state, std::size_t capacity) -> Result<void> override;
    auto rewind(LanguageModelState& state, std::size_t position) -> Result<void> override;
    auto mark_rewind_point(LanguageModelState& state) -> Result<void> override;
    auto rewind_floor(const LanguageModelState& state, std::size_t position) const -> std::size_t override;
    auto supports_sparse_rewind() const noexcept -> bool override { return true; }
    auto prefill(std::span<const std::int32_t> tokens, LanguageModelState& state) -> Result<void> override;
    auto forward(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_logits = false,
                 tensor::Tensor* hidden = nullptr) -> Result<tensor::Tensor> override;
    /// On CUDA, decodes all requests in one step; elsewhere one after another.
    auto select_batch_tokens(std::span<const std::int32_t> tokens, std::span<LanguageModelState* const> states)
        -> Result<tensor::Tensor> override;
    auto select_token(std::span<const std::int32_t> tokens, LanguageModelState& state, bool all_tokens = false,
                      tensor::Tensor* hidden = nullptr) -> Result<tensor::Tensor> override;
    auto supports_device_tokens() const -> bool override;
    auto forward_device_token(const tensor::Tensor& token, LanguageModelState& state)
        -> Result<tensor::Tensor> override;
    auto prefill_chunk_size(std::size_t requested) const -> std::size_t override;
    auto supports_weight_format(ops::WeightFormat) const noexcept -> bool override { return true; }

protected:
    using Blocks = ModuleList<layers::Qwen3_5MixerBlock>;
    /// For models that share everything but the blocks and the final normalization.
    Qwen3_5Impl(const YAML::Node& config, Blocks blocks, std::size_t max_device_step);

    auto load_checkpoint(const checkpoint::Weights& weights, RuntimeQuantization quantization) -> Result<void> override;
    /// Allocates the per-layer caches of an empty state.
    auto allocate(Qwen3_5State& state, std::size_t capacity) -> void;
    enum class Rows { NONE, LAST, ALL };
    /// Runs the blocks over [1, tokens, hidden] embeddings and returns the requested normalized rows for the output
    /// head. `tokens` (I32 [tokens]) are the embedded tokens. On CUDA this may run inside a captured step, so it must
    /// not depend on host values other than shapes, unless can_capture rejects the step.
    virtual auto decode(tensor::Tensor embeddings, const tensor::Tensor& tokens,
                        std::span<layers::Qwen3_5LayerState> layers, const layers::Qwen3_5Step& step, Rows rows)
        -> tensor::Tensor;
    /// Whether a step ending at `length` tokens depends only on its operands.
    virtual auto can_capture(const Qwen3_5State& state, std::size_t length) const -> bool;
    /// Projections that stay in checkpoint precision when the model is quantized at load time.
    virtual auto keeps_precision(std::string_view) const -> bool { return false; }

    MRope mrope_;
    layers::Qwen3_5Shape shape_;
    float rope_theta_;
    Blocks blocks_;
    std::unique_ptr<ops::Context> context_;

private:
    auto run(std::span<const std::int32_t> tokens, Qwen3_5State& state, bool head, bool all_logits,
             tensor::Tensor* hidden) -> tensor::Tensor;
    auto linear_states(Qwen3_5State& state) const -> std::vector<tensor::Tensor*>;
    auto can_batch(std::span<Qwen3_5State* const> states) const -> bool;
    enum class StepOutput { NONE, LOGITS, ALL_LOGITS, HOST_TOKEN, DEVICE_TOKEN };
    /// One CUDA step over host `tokens`, or over `chained`, a token the previous step left on the device.
    auto device_step(std::span<const std::int32_t> tokens, const tensor::Tensor* chained, Qwen3_5State& state,
                     StepOutput output, tensor::Tensor* hidden) -> tensor::Tensor;
    auto device_steps(std::span<const std::int32_t> tokens, Qwen3_5State& state, StepOutput output,
                      tensor::Tensor* hidden) -> tensor::Tensor;

    std::int32_t padded_vocabulary_, layer_count_, key_value_heads_, head_width_;
    std::int32_t rotary_width_;
    std::size_t max_device_step_;
    tensor::DType parameter_dtype_;
    layers::TokenEmbedding tokens_;
    layers::RmsNorm norm_{nullptr};
    layers::Linear lm_head_;
    std::unique_ptr<LanguageModelState> padding_; // absorbs the unused rows of a batched step
};

} // namespace kidi::model
