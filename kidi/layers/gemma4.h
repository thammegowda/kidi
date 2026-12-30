#pragma once

#include "kidi/layers/transformer.h"

namespace kidi::layers {
KIDI_MODULE(RmsNorm);
class RmsNormImpl : public Module {
public:
    RmsNormImpl(std::int32_t width, float epsilon, bool learned = true, bool quantized = false);
    auto forward(ops::Context& context, const Tensor& input) const -> Tensor;
    /// This normalization as a projection prologue, so a following projection can fuse it.
    auto prologue() const -> ops::ProjectionPrologue;
    auto forward_rotary(ops::Context& context, const Tensor& input, const Tensor& cosine, const Tensor& sine) const
        -> Tensor;
    auto forward_rotary_slice(ops::Context& context, const Tensor& input, const Tensor& cosine, const Tensor& sine,
                              std::int64_t heads, std::int64_t width, std::int64_t channel_offset,
                              std::int64_t sequence_offset, std::int64_t sequence_length) const -> Tensor;
    auto forward_axial_rotary(ops::Context& context, const Tensor& input, const Tensor& cosine,
                              const Tensor& sine) const -> Tensor;

    auto forward_residual(ops::Context& context, const Tensor& input, const Tensor& residual,
                          const Tensor& output_scale = {}) const -> Tensor;

private:
    auto weight() const -> const Tensor&;

    Tensor weight_;
    std::optional<QuantizedState> qstate_;
    tensor::Device target_device_;
    float epsilon_;
};

KIDI_MODULE(TokenEmbedding);
class TokenEmbeddingImpl : public Module {
public:
    TokenEmbeddingImpl(std::int32_t vocabulary, std::int32_t width, float scale, std::int32_t packed_bits = 0,
                       std::int32_t scale_groups = 1);
    auto forward(ops::Context& context, std::span<const std::int32_t> tokens) const -> Tensor;
    /// Embeds an I32 `[tokens]` tensor as `[1, tokens, width]`, on the device where supported.
    auto forward(ops::Context& context, const Tensor& tokens) const -> Tensor;
    auto forward_sum(ops::Context& context, const Tensor& tokens) const -> Tensor;
    /// True when the table lives outside linear memory. Lookups then gather rows on the host, so captured steps must
    /// pass the embedded rows in as step inputs instead of recording the lookup.
    auto external() const -> bool;
    auto set_unsigned_packed(bool unsigned_packed) noexcept -> void { unsigned_packed_ = unsigned_packed; }
    auto set_packed_weights(Tensor values, Tensor scales, std::int32_t bits) -> void;
    auto clear_packed_weights() -> void { packed_bits_ = 0; }

private:
    Tensor weight_;
    Tensor quantization_scale_;
    std::int32_t width_, packed_bits_;
    float scale_;
    bool unsigned_packed_ = false;
};

KIDI_MODULE(GatedFeedForward);
enum class GatedActivation { GELU, SILU };
struct GatedFeedForwardStages {
    Tensor gate, up, hidden, output;
};
class GatedFeedForwardImpl : public Module {
public:
    GatedFeedForwardImpl(std::int32_t hidden, std::int32_t intermediate, std::int32_t packed_bits = 0,
                         GatedActivation activation = GatedActivation::GELU, std::int32_t group_size = 0);
    auto forward(ops::Context& context, const Tensor& input) const -> Tensor;
    auto forward(ops::Context& context, const Tensor& input, const ops::ProjectionPrologue& prologue) const -> Tensor;
    auto forward_stages(ops::Context& context, const Tensor& input) const -> GatedFeedForwardStages;

private:
    Linear gate_up_, down_;
    GatedActivation activation_;
};

KIDI_MODULE(Gemma4Attention);
struct Gemma4AttentionSegment {
    KeyValue* cache;
    std::size_t position, length;
    const Tensor* mask;
    std::int64_t key_start = 0;
    /// When set, K/V rows are written at these I32 cache positions with `scatter_`, so the offset can change
    /// between replays of a captured step; `position` then only validates the write.
    const Tensor* index = nullptr;
    std::int64_t key_extent = 0;
    /// Compact CUDA causal-mask descriptor; window 0 selects global attention.
    const Tensor* query_positions = nullptr;
    std::int64_t attention_window = 0;
    bool unique_indices = false;
};
class Gemma4AttentionImpl : public Module {
public:
    Gemma4AttentionImpl(std::int32_t hidden, std::int32_t heads, std::int32_t key_heads, std::int32_t head_width,
                        float epsilon, bool shared, std::int32_t packed_bits = 0, std::int32_t group_size = 0);
    auto forward(ops::Context& context, const Tensor& input, KeyValue& cache, std::size_t position, const Tensor& mask,
                 const Tensor& cosine, const Tensor& sine, std::int64_t key_start = 0) const -> Tensor;
    auto forward_segments(ops::Context& context, const Tensor& input, std::span<const Gemma4AttentionSegment> segments,
                          const Tensor& cosine, const Tensor& sine, bool cache_only = false,
                          const ops::ProjectionPrologue& prologue = {}) const -> Tensor;
    auto has_cache_scales() const -> bool;
    auto cache_quantization() const -> std::array<ops::BlockwiseQuantization, 2>;

private:
    Linear query_, key_value_{nullptr}, output_;
    RmsNorm query_norm_, key_norm_{nullptr}, value_norm_{nullptr};
    Tensor key_scale_, value_scale_;
    std::int32_t heads_, key_heads_, head_width_;
};

KIDI_MODULE(Gemma4Block);
class Gemma4BlockImpl : public Module {
public:
    Gemma4BlockImpl(std::int32_t hidden, std::int32_t intermediate, std::int32_t heads, std::int32_t key_heads,
                    std::int32_t head_width, std::int32_t per_layer_width, float epsilon, bool shared,
                    std::int32_t mlp_bits = 0, std::int32_t attention_bits = 0, std::int32_t per_layer_bits = 0,
                    std::int32_t mlp_group_size = 0, std::int32_t attention_group_size = 0,
                    std::int32_t per_layer_group_size = 0);
    auto forward(ops::Context& context, const Tensor& input, const Tensor& per_layer_input, KeyValue& cache,
                 std::size_t position, const Tensor& mask, const Tensor& cosine, const Tensor& sine,
                 std::int64_t key_start = 0) const -> Tensor;
    auto forward_segments(ops::Context& context, const Tensor& input, const Tensor& per_layer_input,
                          std::span<const Gemma4AttentionSegment> segments, const Tensor& cosine, const Tensor& sine,
                          bool cache_only = false) const -> Tensor;
    auto has_cache_scales() const -> bool { return attention_->has_cache_scales(); }
    auto cache_quantization() const -> std::array<ops::BlockwiseQuantization, 2> {
        return attention_->cache_quantization();
    }

private:
    Gemma4Attention attention_;
    GatedFeedForward feed_forward_;
    RmsNorm input_norm_, attention_norm_, pre_feed_forward_norm_, post_feed_forward_norm_, per_layer_norm_{nullptr};
    Linear per_layer_gate_{nullptr}, per_layer_projection_{nullptr};
    Tensor scalar_;
};
} // namespace kidi::layers