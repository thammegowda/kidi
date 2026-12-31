#include "kidi/model/decoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "kidi/ops/context.h"

namespace kidi::model {
using ops::require;
using tensor::Tensor;

auto decoder_shape(const YAML::Node& config) -> layers::DecoderShape {
    return {
        .hidden = config["hidden_size"].as<std::int32_t>(),
        .intermediate = config["intermediate_size"].as<std::int32_t>(),
        .heads = config["num_attention_heads"].as<std::int32_t>(),
        .key_value_heads = config["num_key_value_heads"].as<std::int32_t>(),
        .head_width = config["head_dim"].as<std::int32_t>(),
        .epsilon = config["rms_norm_eps"].as<float>(),
    };
}

auto validate_decoder_config(const YAML::Node& config) -> Result<void> {
    try {
        const auto shape = decoder_shape(config);
        const auto theta = config["rope_parameters"]["rope_theta"].as<float>();
        if (config["vocab_size"].as<std::int32_t>() <= 0 || config["num_hidden_layers"].as<std::int32_t>() <= 0 ||
            config["max_position_embeddings"].as<std::int64_t>() <= 0 || shape.hidden <= 0 || shape.intermediate <= 0 ||
            shape.heads <= 0 || shape.key_value_heads <= 0 || shape.heads % shape.key_value_heads ||
            shape.head_width <= 0 || !std::isfinite(shape.epsilon) || shape.epsilon <= 0 || !std::isfinite(theta) ||
            theta <= 0)
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid decoder dimensions"});
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, error.what()});
    }
}

auto centered_norm_weight(tensor::Tensor value, std::string_view name) -> tensor::Tensor {
    if (value.dtype() != tensor::DType::F32)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "centered norm weights must be F32: " + std::string(name)});
    const auto bytes = require(value.copy_to_host());
    std::vector<float> shifted(bytes.size() / sizeof(float));
    std::memcpy(shifted.data(), bytes.data(), bytes.size());
    for (auto& entry : shifted) entry += 1.F;
    return require(tensor::Tensor::from_host({value.shape().begin(), value.shape().end()},
                                             std::span<const float>(shifted), value.device()));
}

auto fused_projection_mappings(bool quantized) -> std::vector<checkpoint::StateMappingSpec> {
    using checkpoint::StateMappingOp;
    const std::string attention_suffix = quantized ? "(weight|scale|weight_scale|bias)" : "(weight)";
    const std::string mlp_suffix = quantized ? "(weight|scale|weight_scale)" : "(weight)";
    std::vector<checkpoint::StateMappingSpec> mappings{
        {.sources = {R"(^layers\.(\d+)\.self_attn\.q_proj\.)" + attention_suffix + "$", "layers.$1.self_attn.k_proj.$2",
                     "layers.$1.self_attn.v_proj.$2"},
         .destination = "layers.$1.self_attn.qkv_proj.$2"},
        {.sources = {R"(^layers\.(\d+)\.mlp\.gate_proj\.)" + mlp_suffix + "$", "layers.$1.mlp.up_proj.$2"},
         .destination = "layers.$1.mlp.gate_up_proj.$2"},
    };
    if (quantized) {
        mappings.push_back(
            {.sources = {R"(^layers\.(\d+)\.self_attn\.q_proj\.(input_activation_scale|output_activation_scale)$)",
                         "layers.$1.self_attn.k_proj.$2", "layers.$1.self_attn.v_proj.$2"},
             .destination = "layers.$1.self_attn.qkv_proj.$2",
             .op = StateMappingOp::IDENTICAL});
        mappings.push_back(
            {.sources = {R"(^layers\.(\d+)\.mlp\.gate_proj\.(input_activation_scale|output_activation_scale)$)",
                         "layers.$1.mlp.up_proj.$2"},
             .destination = "layers.$1.mlp.gate_up_proj.$2",
             .op = StateMappingOp::IDENTICAL});
    }
    return mappings;
}

namespace {
auto checked_rotary(float theta, std::int32_t width, std::size_t start, std::size_t length) -> std::int32_t {
    if (!std::isfinite(theta) || theta <= 0 || width <= 0 || width % 2)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid rotary dimensions"});
    const auto half = width / 2;
    const auto maximum = static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
    if (!length || start > maximum || length > maximum - start || length > maximum / half ||
        length * half > std::numeric_limits<std::size_t>::max() / sizeof(float))
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid attention table dimensions"});
    return half;
}

template <typename Position>
auto build_rotary_tables(float theta, std::int32_t width, std::size_t length, tensor::Device device, Position position)
    -> RotaryTables {
    const auto half = static_cast<std::size_t>(width / 2);
    std::vector<float> cosine(length * half), sine(length * half);
    for (std::size_t index = 0; index < half; ++index) {
        const auto frequency = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(index) / width);
        for (std::size_t row = 0; row < length; ++row) {
            const auto angle = static_cast<double>(position(row, index)) * frequency;
            cosine[row * half + index] = static_cast<float>(std::cos(angle));
            sine[row * half + index] = static_cast<float>(std::sin(angle));
        }
    }
    const std::vector<std::int64_t> shape{1, static_cast<std::int64_t>(length), 1, static_cast<std::int64_t>(half)};
    return {require(Tensor::from_host(shape, std::span<const float>(cosine), device)),
            require(Tensor::from_host(shape, std::span<const float>(sine), device))};
}
} // namespace

auto rotary_tables(float theta, std::int32_t width, std::size_t start, std::size_t length, tensor::Device device)
    -> RotaryTables {
    checked_rotary(theta, width, start, length);
    return build_rotary_tables(theta, width, length, device,
                               [start](std::size_t row, std::size_t) { return start + row; });
}

auto mrope_positions(std::span<const EmbeddingSpan> spans, std::size_t start, std::size_t count)
    -> std::vector<AxisPosition> {
    std::vector<const EmbeddingSpan*> ordered;
    for (const auto& span : spans) {
        const auto [time, height, width] = span.grid;
        if (!time && !height && !width) continue;
        if (time <= 0 || height <= 0 || width <= 0 || !span.embeddings.defined() || span.embeddings.dimensions() < 2 ||
            static_cast<std::size_t>(time) * height * width != span.embeddings.size(1))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid multimodal position grid"});
        ordered.push_back(&span);
    }
    std::ranges::sort(ordered, {}, &EmbeddingSpan::position);
    std::vector<AxisPosition> positions;
    positions.reserve(count);
    for (auto row = start; row < start + count; ++row) {
        std::int64_t offset = 0;
        bool placed = false;
        for (const auto* span : ordered) {
            const auto tokens = span->embeddings.size(1);
            if (row < span->position) break;
            const auto [time, height, width] = span->grid;
            if (row < span->position + tokens) {
                const auto index = static_cast<std::int64_t>(row - span->position);
                const auto origin = static_cast<std::int64_t>(span->position) + offset;
                positions.push_back(
                    {origin + index / (height * width), origin + index / width % height, origin + index % width});
                placed = true;
                break;
            }
            offset += std::max(height, width) - static_cast<std::int64_t>(tokens);
        }
        if (!placed) {
            const auto position = static_cast<std::int64_t>(row) + offset;
            positions.push_back({position, position, position});
        }
    }
    return positions;
}

auto mrope_tables(float theta, std::int32_t width, const MRope& mrope, std::span<const AxisPosition> positions,
                  tensor::Device device) -> RotaryTables {
    if (positions.empty()) throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid M-RoPE dimensions"});
    const auto half = checked_rotary(theta, width, 0, positions.size());
    if (std::ranges::any_of(mrope.section, [](auto section) { return section < 0; }) || mrope.section[0] > half ||
        mrope.section[1] > half - mrope.section[0] || mrope.section[2] != half - mrope.section[0] - mrope.section[1])
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid M-RoPE dimensions"});
    const auto axis = [&](std::size_t index) -> std::size_t {
        if (mrope.interleaved)
            return index % 3 == 1 && index < 3U * mrope.section[1]   ? 1
                   : index % 3 == 2 && index < 3U * mrope.section[2] ? 2
                                                                     : 0;
        return index < static_cast<std::size_t>(mrope.section[0])                      ? 0
               : index < static_cast<std::size_t>(mrope.section[0] + mrope.section[1]) ? 1
                                                                                       : 2;
    };
    return build_rotary_tables(theta, width, positions.size(), device,
                               [&](std::size_t row, std::size_t index) { return positions[row][axis(index)]; });
}

} // namespace kidi::model
