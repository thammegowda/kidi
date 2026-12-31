#pragma once

#include "kidi/checkpoint/weights.h"
#include "kidi/layers/decoder.h"
#include "kidi/model/model.h"

#include <array>

#include <yaml-cpp/yaml.h>

namespace kidi::model {

auto decoder_shape(const YAML::Node& config) -> layers::DecoderShape;
auto validate_decoder_config(const YAML::Node& config) -> Result<void>;

/// Projection mappings after model-specific checkpoint prefixes have been removed.
auto fused_projection_mappings(bool quantized) -> std::vector<checkpoint::StateMappingSpec>;
auto centered_norm_weight(tensor::Tensor value, std::string_view name) -> tensor::Tensor;

struct RotaryTables {
    tensor::Tensor cosine, sine;
};

/// `width` is the rotated slice width, not necessarily the full attention head width.
auto rotary_tables(float theta, std::int32_t width, std::size_t start, std::size_t length, tensor::Device device)
    -> RotaryTables;

/// Text-token (time, height, width) rotary positions of vision-language models.
using AxisPosition = std::array<std::int64_t, 3>;
struct MRope {
    std::array<std::int32_t, 3> section{}; // rotary frequencies per axis
    bool interleaved = true;               // T,H,W,T,H,W,... rather than contiguous axis sections
};
/// Positions of sequence rows [start, start + count). Text rows use (p, p, p); a span with a grid (t, h, w) places
/// its tokens on that grid starting at the span's text position and then advances text positions by max(h, w).
auto mrope_positions(std::span<const EmbeddingSpan> spans, std::size_t start, std::size_t count)
    -> std::vector<AxisPosition>;
auto mrope_tables(float theta, std::int32_t width, const MRope& mrope, std::span<const AxisPosition> positions,
                  tensor::Device device) -> RotaryTables;

} // namespace kidi::model
