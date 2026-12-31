#pragma once

#include "kidi/layers/decoder.h"

#include <cstdint>

namespace kidi::layers {

struct Qwen3AttentionSegment {
    std::size_t offset;
    std::size_t length;
    const Tensor* mask;
    const Tensor* cosine;
    const Tensor* sine;
};

KIDI_MODULE(Qwen3Attention);
class Qwen3AttentionImpl : public Module {
public:
    explicit Qwen3AttentionImpl(DecoderShape shape);
    auto forward(ops::Context& context, const Tensor& input, const Tensor& mask, const Tensor& cosine,
                 const Tensor& sine) const -> Tensor;
    auto forward(ops::Context& context, const Tensor& input, std::span<const Qwen3AttentionSegment> segments) const
        -> Tensor;

private:
    Linear qkv_, output_;
    RmsNorm query_norm_, key_norm_;
    std::int32_t heads_, key_value_heads_, head_width_, query_width_, key_value_width_;
};

KIDI_MODULE(Qwen3Block);
class Qwen3BlockImpl : public Module {
public:
    explicit Qwen3BlockImpl(DecoderShape shape);
    auto forward(ops::Context& context, Tensor input, const Tensor& mask, const Tensor& cosine, const Tensor& sine,
                 bool consume_input = false) const -> Tensor;
    auto forward(ops::Context& context, Tensor input, std::span<const Qwen3AttentionSegment> segments,
                 bool consume_input = false) const -> Tensor;

private:
    Qwen3Attention attention_;
    GatedFeedForward feed_forward_;
    RmsNorm input_norm_, post_attention_norm_;
};

} // namespace kidi::layers
