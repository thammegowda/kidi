#pragma once

#include "kidi/layers/qwen3.h"

namespace kidi::layers {

struct Qwen3_5Shape {
    QwenShape common;
    std::int32_t rotary_width;
    std::int32_t linear_key_heads;
    std::int32_t linear_value_heads;
    std::int32_t linear_key_width;
    std::int32_t linear_value_width;
    std::int32_t convolution_kernel;
};

/// Per-layer request state: a KV cache for full attention, or the convolution history
/// (F32 [kernel - 1, channels]) and recurrent matrix (F32 [value_heads, key_width, value_width]) for linear attention.
struct Qwen3_5LayerState {
    KeyValue cache;
    Tensor convolution, recurrent;
};

/// Inputs shared by the full-attention layers of one step.
struct Qwen3_5Step {
    std::size_t position;
    const Tensor* mask;   // F32 [1, 1, tokens, position + tokens], or undefined to attend by `positions`
    const Tensor* cosine; // F32 [1, tokens, 1, rotary_width / 2]
    const Tensor* sine;
    const Tensor* positions; // I32 [tokens] sequence positions
};

/// Gated DeltaNet mixer. `in_proj` fuses the checkpoint's qkv, z, b and a projections.
KIDI_MODULE(Qwen3_5GatedDeltaNet);
class Qwen3_5GatedDeltaNetImpl : public Module {
public:
    explicit Qwen3_5GatedDeltaNetImpl(Qwen3_5Shape shape);
    auto forward(ops::Context& context, const Tensor& input, Qwen3_5LayerState& state) const -> Tensor;

private:
    Linear input_, output_;
    RmsNorm norm_;
    Tensor convolution_, a_log_, dt_bias_;
    std::int32_t key_heads_, value_heads_, key_width_, value_width_, convolution_width_, value_dim_;
};

/// Full attention with a sigmoid output gate, zero-centered q/k norms and partial rotary embedding.
/// `qkv_proj` fuses the checkpoint's q (query and gate interleaved per head), k and v projections.
KIDI_MODULE(Qwen3_5Attention);
class Qwen3_5AttentionImpl : public Module {
public:
    explicit Qwen3_5AttentionImpl(Qwen3_5Shape shape);
    auto forward(ops::Context& context, const Tensor& input, Qwen3_5LayerState& state, const Qwen3_5Step& step) const
        -> Tensor;

private:
    auto rotate(ops::Context& context, const Tensor& input, const Qwen3_5Step& step) const -> Tensor;

    Linear qkv_, output_;
    RmsNorm query_norm_, key_norm_;
    std::int32_t heads_, key_value_heads_, head_width_, rotary_width_;
};

KIDI_MODULE(Qwen3_5Block);
class Qwen3_5BlockImpl : public Module {
public:
    Qwen3_5BlockImpl(Qwen3_5Shape shape, bool linear);
    auto linear() const noexcept -> bool { return linear_.ptr() != nullptr; }
    auto forward(ops::Context& context, Tensor input, Qwen3_5LayerState& state, const Qwen3_5Step& step) const
        -> Tensor;

private:
    Qwen3_5GatedDeltaNet linear_{nullptr};
    Qwen3_5Attention attention_{nullptr};
    GatedFeedForward feed_forward_;
    RmsNorm input_norm_, post_attention_norm_;
};

} // namespace kidi::layers
