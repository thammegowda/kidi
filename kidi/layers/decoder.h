#pragma once

#include "kidi/layers/transformer.h"

namespace kidi::layers {

/// Dimensions common to transformer decoder blocks.
struct DecoderShape {
    std::int32_t hidden;
    std::int32_t intermediate;
    std::int32_t heads;
    std::int32_t key_value_heads;
    std::int32_t head_width;
    std::int32_t packed_bits = 0;
    float epsilon;
};

KIDI_MODULE(RmsNorm);
class RmsNormImpl : public Module {
public:
    RmsNormImpl(std::int32_t width, float epsilon, bool learned = true, bool quantized = false);
    auto forward(ops::Context& context, const Tensor& input) const -> Tensor;
    auto forward_sigmoid_gate(ops::Context& context, const Tensor& input, const Tensor& gate) const -> Tensor;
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

} // namespace kidi::layers
