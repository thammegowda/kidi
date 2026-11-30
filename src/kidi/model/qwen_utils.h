#pragma once

#include "kidi/checkpoint/weights.h"
#include "kidi/layers/qwen3.h"
#include "kidi/model/model.h"

#include <array>

#include <yaml-cpp/yaml.h>

namespace kidi::model {

auto qwen_shape(const YAML::Node& config) -> layers::QwenShape;
auto validate_qwen_config(const YAML::Node& config) -> Result<void>;

/// Projection mappings after model-specific checkpoint prefixes have been removed.
auto qwen_projection_mappings(bool quantized) -> std::vector<checkpoint::StateMappingSpec>;

struct QwenRotaryTables {
    tensor::Tensor cosine, sine;
};

/// `width` is the rotated slice width, not necessarily the full attention head width.
auto qwen_rotary_tables(float theta, std::int32_t width, std::size_t start, std::size_t length, tensor::Device device)
    -> QwenRotaryTables;

/// Text-token (time, height, width) rotary positions of Qwen vision-language models.
using QwenPosition = std::array<std::int64_t, 3>;
struct QwenMRope {
    std::array<std::int32_t, 3> section{}; // rotary frequencies per axis
    bool interleaved = true;               // T,H,W,T,H,W,... rather than contiguous axis sections
};
/// Positions of sequence rows [start, start + count). Text rows use (p, p, p); a span with a grid (t, h, w) places
/// its tokens on that grid starting at the span's text position and then advances text positions by max(h, w).
auto qwen_mrope_positions(std::span<const EmbeddingSpan> spans, std::size_t start, std::size_t count)
    -> std::vector<QwenPosition>;
auto qwen_mrope_tables(float theta, std::int32_t width, const QwenMRope& mrope, std::span<const QwenPosition> positions,
                       tensor::Device device) -> QwenRotaryTables;
auto qwen_causal_mask(std::size_t position, std::size_t length, tensor::Device device) -> tensor::Tensor;

} // namespace kidi::model
