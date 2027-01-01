#include "kidi/model/qwen4/layers.h"

#include "kidi/log/log.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

#include "kidi/runtime/ynn/graph.h"

namespace kidi::layers {
using ops::require;
using tensor::DType;

namespace {

auto constant(std::vector<std::int64_t> shape, float value, tensor::Device device) -> Tensor {
    const auto count = std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies{});
    const std::vector<float> values(static_cast<std::size_t>(count), value);
    return require(Tensor::from_host(std::move(shape), std::span<const float>(values), device));
}

auto floats(const Tensor& value) -> std::vector<float> {
    const auto bytes = require(value.copy_to_host());
    std::vector<float> result(bytes.size() / sizeof(float));
    std::memcpy(result.data(), bytes.data(), bytes.size());
    return result;
}

auto integers(const Tensor& value) -> std::vector<std::int64_t> {
    if (value.dtype() != DType::I64)
        throw ops::Failure({ErrorCode::INVALID_MANIFEST, "Qwen4 n-gram hash parameters must be I64"});
    const auto values = require(value.data<std::int64_t>());
    return {values.begin(), values.end()};
}

auto e4m3(int code) -> float {
    const auto exponent = code >> 3 & 15, fraction = code & 7;
    if (exponent == 15 && fraction == 7) return std::numeric_limits<float>::quiet_NaN();
    const auto magnitude =
        exponent ? std::ldexp(1.F + static_cast<float>(fraction) / 8.F, exponent - 7) : std::ldexp(fraction, -9);
    return static_cast<float>(code & 128 ? -magnitude : magnitude);
}

/// Stacks matrices `projections` of each expert, alternating their rows, into one NVFP4 bank on `device`.
auto stack_experts(const checkpoint::Weights& weights, const std::string& prefix, std::int64_t experts,
                   std::span<const std::string> projections, std::int64_t rows, std::int64_t columns,
                   tensor::Device device) -> ops::BlockScaledWeight {
    const auto parts = static_cast<std::int64_t>(projections.size());
    const auto value_bytes = columns / 2, scale_bytes = columns / 16;
    const bool tiled = columns % 64 == 0 && (parts * rows) % 64 == 0;
    auto values = require(Tensor::empty({experts, parts * rows, value_bytes}, DType::U8));
    auto scales = require(Tensor::empty({experts, parts * rows, scale_bytes}, DType::E4M3));
    std::vector<float> globals(static_cast<std::size_t>(experts));
    const auto value_target = require(values.host_bytes()), scale_target = require(scales.host_bytes());
    require(runtime::ynn::parallel_ranges(experts, 1, [&](std::size_t begin, std::size_t end) {
        for (auto expert = static_cast<std::int64_t>(begin); expert < static_cast<std::int64_t>(end); ++expert)
            for (std::int64_t part = 0; part < parts; ++part) {
                const auto name = prefix + std::to_string(expert) + "." + projections[part] + ".weight";
                const auto value = require(weights.tensor(name)), scale = require(weights.tensor(name + "_scale"));
                const auto global_tensor = require(weights.tensor(name + "_scale_2"));
                const auto global = global_tensor.dtype() == DType::F32 ? floats(global_tensor) : std::vector<float>{};
                if (value.dtype() != DType::U8 || scale.dtype() != DType::E4M3 || global.size() != 1 ||
                    !std::isfinite(global[0]) || global[0] <= 0.F ||
                    !std::ranges::equal(value.shape(), std::array{rows, value_bytes}) ||
                    !std::ranges::equal(scale.shape(), std::array{rows, scale_bytes}))
                    throw ops::Failure({ErrorCode::UNSUPPORTED, "Qwen4 requires NVFP4 experts: " + name});
                if (part && global[0] != globals[expert])
                    throw ops::Failure({ErrorCode::UNSUPPORTED, "Qwen4 gate and up scales must match: " + name});
                globals[expert] = global[0];
                const auto value_source = require(value.host_bytes()), scale_source = require(scale.host_bytes());
                for (std::int64_t row = 0; row < rows; ++row) {
                    const auto target = (expert * rows + row) * parts + part;
                    const auto source = value_source.subspan(row * value_bytes, value_bytes);
                    const auto source_scales = scale_source.subspan(row * scale_bytes, scale_bytes);
                    if (tiled) {
                        const auto begin = (target / 64) * 64 * value_bytes + (target % 64) * 16;
                        for (std::int64_t depth = 0; depth < value_bytes; depth += 16)
                            std::ranges::copy(source.subspan(depth, 16), value_target.begin() + begin + depth * 64);
                        const auto begin_scales = (target / 64) * 64 * scale_bytes + (target % 64) * 4;
                        for (std::int64_t depth = 0; depth < scale_bytes; depth += 4)
                            std::ranges::copy(source_scales.subspan(depth, 4),
                                              scale_target.begin() + begin_scales + depth * 64);
                    } else {
                        std::ranges::copy(source, value_target.begin() + target * value_bytes);
                        std::ranges::copy(source_scales, scale_target.begin() + target * scale_bytes);
                    }
                }
            }
    }));
    std::vector<float> factors(experts * 256);
    for (std::int64_t expert = 0; expert < experts; ++expert)
        for (int code = 0; code < 256; ++code) factors[expert * 256 + code] = e4m3(code) * globals[expert];
    ops::Context host;
    const auto factor_tensor = require(Tensor::from_host({experts, 256}, std::span<const float>(factors)));
    auto scale_lut = require(host.cast(factor_tensor, DType::BF16).to(device));
    return {ops::BlockScaledFormat::NVFP4,
            require(values.to(device)),
            require(scales.to(device)),
            require(Tensor::from_host({experts}, std::span<const float>(globals), device)),
            16,
            {},
            std::move(scale_lut),
            tiled};
}

} // namespace

StreamNormImpl::StreamNormImpl(const Qwen4Shape& shape, float scale)
    : epsilon_(shape.mixer.common.epsilon), scale_(scale) {
    register_parameter("weight", weight_, {std::int64_t{shape.streams} * shape.mixer.common.hidden}, DType::F32);
}

auto StreamNormImpl::forward(ops::Context& context, const Tensor& streams) const -> Tensor {
    return context.stream_norm(streams, weight_, epsilon_, scale_);
}

auto StreamNormImpl::after_add(ops::Context& context, const Tensor& streams, const Tensor& update,
                               const Tensor& shares) const -> std::array<Tensor, 2> {
    return context.stream_add_norm(streams, update, shares, weight_, epsilon_, scale_);
}

// Every use of the normalized streams divides by the stream count, so the norm does it once.
HyperConnectionImpl::HyperConnectionImpl(const Qwen4Shape& shape, bool inject)
    : norm_(shape, 1.F / static_cast<float>(shape.streams)),
      down_(shape.streams * shape.mixer.common.hidden, shape.mix_rank + (inject ? shape.streams : 0), true, false),
      up_(shape.mix_rank, shape.streams * shape.mixer.common.hidden, true, false),
      streams_(shape.streams),
      mix_rank_(shape.mix_rank),
      inject_(inject) {
    register_module("hc_norm", norm_);
    register_module(inject ? "input_mix_weight_down_inject" : "input_mix_weight_down", down_);
    register_module("input_mix_weight_up", up_);
}

auto HyperConnectionImpl::forward(ops::Context& context, const Tensor& streams) const -> Mixed {
    return mix_normalized(context, norm_->forward(context, streams));
}

auto HyperConnectionImpl::forward_after_add(ops::Context& context, const Tensor& streams, const Tensor& update,
                                            const Tensor& shares) const -> std::pair<Tensor, Mixed> {
    auto [updated, normed] = norm_->after_add(context, streams, update, shares);
    return {std::move(updated), mix_normalized(context, normed)};
}

auto HyperConnectionImpl::mix_normalized(ops::Context& context, const Tensor& normed) const -> Mixed {
    auto projected = down_->forward(context, normed);
    const auto low = context.sigmoid_multiply(projected, projected, inject_ ? mix_rank_ : 0);
    return {up_->forward_stream_mix(context, low, normed, streams_), inject_ ? std::move(projected) : Tensor{}};
}

Qwen4ExpertsImpl::Qwen4ExpertsImpl(const Qwen4Shape& shape)
    : router_(shape.mixer.common.hidden, shape.experts, true, false),
      shared_gate_(shape.mixer.common.hidden, 1, true, false),
      shared_(shape.mixer.common.hidden, shape.mixer.common.intermediate, 0, GatedActivation::SILU),
      one_(constant({1}, 1.F, device())),
      experts_(shape.experts),
      routed_(shape.routed_experts),
      width_(shape.expert_width),
      hidden_(shape.mixer.common.hidden) {
    register_module("gate", router_);
    register_module("shared_expert_gate", shared_gate_);
    register_module("shared_expert", shared_);
}

auto Qwen4ExpertsImpl::load_experts(const checkpoint::Weights& weights, const std::string& prefix) -> void {
    const std::array<std::string, 2> gate_up{"gate_proj", "up_proj"};
    const std::array<std::string, 1> down{"down_proj"};
    gate_up_ = stack_experts(weights, prefix, experts_, gate_up, width_, hidden_, device());
    down_ = stack_experts(weights, prefix, experts_, down, hidden_, width_, device());
}

auto Qwen4ExpertsImpl::forward(ops::Context& context, const Tensor& input) const -> Tensor {
    constexpr float UNCAPPED = 1e18F; // expert_silu softcaps its operands; Qwen4 does not
    const auto rows = context.reshape(input, {static_cast<std::int64_t>(input.numel()) / hidden_, hidden_});
    const auto routes = context.route_experts_softmax(router_->forward(context, rows), routed_);
    const auto activated = context.expert_silu(rows, gate_up_, routes, UNCAPPED, UNCAPPED);
    const auto routed = context.expert_linear(activated, down_, routes);
    const auto share = context.sigmoid_multiply(shared_gate_->forward(context, rows), one_);
    return context.add(routed, context.multiply(context.cast(shared_->forward(context, rows), DType::F32),
                                                context.cast(share, DType::F32)));
}

TokenIndexerImpl::TokenIndexerImpl(const Qwen4Shape& shape)
    : projection_(shape.mixer.common.hidden, (shape.index_heads + 1) * shape.index_width, true, false),
      query_norm_(shape.index_width, shape.mixer.common.epsilon),
      key_norm_(shape.index_width, shape.mixer.common.epsilon),
      mean_(constant({1, shape.index_group}, 1.F / static_cast<float>(shape.index_group), device())),
      heads_(shape.index_heads),
      width_(shape.index_width),
      group_(shape.index_group),
      budget_(shape.index_budget),
      rotary_width_(shape.mixer.rotary_width) {
    register_module("index_qk_proj", projection_);
    register_module("q_layernorm", query_norm_);
    register_module("k_layernorm", key_norm_);
}

auto TokenIndexerImpl::select(ops::Context& context, const Tensor& input, Qwen3_5LayerState& state,
                              const Qwen3_5Step& step, const model::RotaryTables* groups) const -> Tensor {
    const auto tokens = static_cast<std::int64_t>(input.size(1));
    const auto projected = projection_->forward(context, input);
    const auto query_width = std::int64_t{heads_} * width_;
    const auto key_rows = context.slice(projected, -1, query_width, width_);
    if (step.cache_rows) {
        // The batched scatter writes pairs of caches; the index keys are both halves of theirs.
        const auto stored = context.cast(key_rows, DType::BF16);
        context.scatter_kv_batched_(state.index_keys, state.index_keys, stored, stored, *step.positions,
                                    step.cache_rows);
        return {};
    }
    context.scatter_unique_(state.index_keys, key_rows, *step.positions);
    if (!groups) return {};

    const auto position = static_cast<std::int64_t>(step.position), extent = position + tokens;
    const auto rotary = [&](const Tensor& rows, const Tensor& cosine, const Tensor& sine) {
        const auto count = static_cast<std::int64_t>(rows.numel()) / width_;
        return context.reshape(context.rotary(rows, cosine, sine, rotary_width_), {count, width_});
    };
    // A group's key is the normalized mean of its tokens' keys, rotated to the group's first position.
    const auto count = extent / group_;
    const auto grouped = context.reshape(require(require(state.index_keys.select(0, 0)).narrow(0, 0, count * group_)),
                                         {count, group_, width_});
    const auto means = context.reshape(context.matmul(mean_, grouped), {1, count, 1, width_});
    const auto group_keys = rotary(key_norm_->forward(context, means), context.slice(groups->cosine, 1, 0, count),
                                   context.slice(groups->sine, 1, 0, count));
    const auto queries =
        rotary(query_norm_->forward(
                   context, context.reshape(context.cast(context.slice(projected, -1, 0, query_width), DType::F32),
                                            {1, tokens, heads_, width_})),
               *step.cosine, *step.sine);
    const auto scores = context.matmul(queries, group_keys, true);
    context.synchronize();
    const auto values = floats(scores);

    constexpr std::uint16_t HIDDEN = 0xff80; // BF16 -infinity; the visible mask is exactly zero.
    std::vector<std::uint16_t> mask(static_cast<std::size_t>(tokens * extent), HIDDEN);
    std::vector<float> totals(static_cast<std::size_t>(count));
    std::vector<std::int64_t> order(static_cast<std::size_t>(count));
    for (std::int64_t token = 0; token < tokens; ++token) {
        const auto visible = position + token + 1, complete = visible / group_;
        const auto selected = std::min<std::int64_t>(complete, budget_ / group_);
        const auto row = mask.begin() + token * extent;
        // The unfinished group is always visible and does not count towards the budget.
        std::fill(row + complete * group_, row + visible, 0);
        std::iota(order.begin(), order.begin() + complete, std::int64_t{0});
        if (selected < complete) {
            std::fill_n(totals.begin(), complete, 0.F);
            for (std::int64_t head = 0; head < heads_; ++head) {
                const auto* score = values.data() + (token * heads_ + head) * count;
                for (std::int64_t group = 0; group < complete; ++group) totals[group] += std::max(score[group], 0.F);
            }
            std::nth_element(order.begin(), order.begin() + selected, order.begin() + complete,
                             [&](auto a, auto b) { return totals[a] != totals[b] ? totals[a] > totals[b] : a < b; });
        }
        for (std::int64_t index = 0; index < selected; ++index) std::fill_n(row + order[index] * group_, group_, 0);
    }
    return require(Tensor::from_bytes({1, 1, tokens, extent}, DType::BF16, std::as_bytes(std::span(mask)),
                                      context.device()));
}

NgramMemoryImpl::NgramMemoryImpl(const Qwen4Shape& shape)
    : key_(shape.ngram_width, shape.streams * shape.mixer.common.hidden, true, false),
      value_(shape.ngram_width, shape.mixer.common.hidden, true, false),
      key_norm_(shape, 1.F),
      query_norm_(shape, 1.F),
      output_norm_(shape, 1.F),
      hash_{.size = shape.ngram_size, .eos = shape.eos, .scale = 1.F},
      streams_(shape.streams),
      hidden_(shape.mixer.common.hidden),
      width_(shape.ngram_width),
      kernel_(shape.ngram_kernel) {
    register_module("key_proj", key_);
    register_module("value_proj", value_);
    register_module("norm_key", key_norm_);
    register_module("norm_query", query_norm_);
    register_module("norm_conv", output_norm_);
}

auto NgramMemoryImpl::load_table(const checkpoint::Weights& weights, const std::string& prefix,
                                 ops::BlockScaledFormat format, bool host_table) -> void {
    if (format != ops::BlockScaledFormat::NVFP4)
        throw ops::Failure({ErrorCode::UNSUPPORTED, "Qwen4 n-grams require NVFP4 routed experts"});
    const auto source = prefix + "ple_embedding.";
    auto parameters = integers(require(weights.tensor(source + "layer_multipliers")));
    const auto sizes = integers(require(weights.tensor(source + "ngram_heads_vocab_sizes")));
    const auto offsets = integers(require(weights.tensor(source + "ngram_heads_offsets")));
    std::vector<Tensor> shards;
    std::int64_t rows = 0;
    for (int index = 0;; ++index) {
        const auto name = source + "ngram_embedding.shard_" + std::to_string(index) + ".weight";
        if (!weights.contains(name)) break;
        shards.push_back(require(weights.tensor(name)));
        if (shards.back().dtype() != DType::E4M3 || shards.back().dimensions() != 2 ||
            shards.back().size(1) != shards.front().size(1))
            throw ops::Failure({ErrorCode::UNSUPPORTED, "Qwen4 requires FP8 n-gram shards: " + name});
        rows += static_cast<std::int64_t>(shards.back().size(0));
    }
    const auto heads = static_cast<std::int64_t>(sizes.size());
    if (shards.empty() || static_cast<std::int64_t>(parameters.size()) != hash_.size || !heads ||
        heads % (hash_.size - 1) || offsets.size() != sizes.size() ||
        heads * static_cast<std::int64_t>(shards.front().size(1)) != width_)
        throw ops::Failure({ErrorCode::INVALID_MANIFEST, "invalid Qwen4 n-gram table geometry"});
    for (std::size_t head = 0; head < sizes.size(); ++head)
        if (sizes[head] <= 0 || offsets[head] < 0 || offsets[head] > rows - sizes[head])
            throw ops::Failure({ErrorCode::INVALID_MANIFEST, "Qwen4 n-gram head outside its table"});
    parameters.insert(parameters.end(), sizes.begin(), sizes.end());
    parameters.insert(parameters.end(), offsets.begin(), offsets.end());
    constexpr std::int64_t BLOCK = 16, MAX_CHUNK_BYTES = 64 << 20;
    constexpr float GLOBAL = 1.F / 6.F; // Raw FP8 values are bounded by 448 = 6 * 448 * GLOBAL.
    ops::Context host;
    const float source_scale =
        floats(host.cast(require(weights.tensor(source + "ngram_embedding.weight_scale")), DType::F32)).at(0);
    hash_.scale = source_scale * GLOBAL;
    if (!std::isfinite(hash_.scale) || hash_.scale <= 0.F)
        throw ops::Failure({ErrorCode::INVALID_MANIFEST, "invalid Qwen4 NVFP4 n-gram scale"});
    const auto width = width_ / heads;
    const auto padded_width = (width + BLOCK - 1) / BLOCK * BLOCK;
    hash_.row_width = width;
    const auto storage = host_table ? tensor::Device::cpu() : device();
    table_ = require(Tensor::empty({rows, padded_width / 2}, DType::U8, storage));
    table_scales_ = require(Tensor::empty({rows, padded_width / BLOCK}, DType::E4M3, storage));
    parameters_ = {};
    host_parameters_.clear();
    if (host_table) {
        host_parameters_ = std::move(parameters);
        for (int code = 0; code < 256; ++code) decoded_codes_[code] = e4m3(code) * hash_.scale;
    } else {
        parameters_ = require(Tensor::from_host({static_cast<std::int64_t>(parameters.size())},
                                                std::span<const std::int64_t>(parameters), device()));
    }
    log::info("Qwen4: packing n-gram shards into NVFP4 for {}", tensor::to_string(storage));
    ops::Context cuda(device());
    const auto chunk_rows = std::max(std::int64_t{1}, MAX_CHUNK_BYTES / padded_width);
    std::int64_t written = 0;
    for (const auto& shard : shards) {
        const auto shard_rows = static_cast<std::int64_t>(shard.size(0));
        for (std::int64_t begin = 0; begin < shard_rows; begin += chunk_rows) {
            const auto count = std::min(chunk_rows, shard_rows - begin);
            auto input = require(shard.narrow(0, begin, count));
            if (padded_width != width) {
                auto padded = require(Tensor::zeros({count, padded_width}, DType::E4M3));
                const auto source = require(std::as_const(input).host_bytes());
                auto dest = require(padded.host_bytes());
                for (std::int64_t row = 0; row < count; ++row)
                    std::memcpy(dest.data() + row * padded_width, source.data() + row * width, width);
                input = std::move(padded);
            }
            const auto packed = cuda.pack_weight_format(input, ops::WeightFormat::NVFP4, BLOCK, GLOBAL).block.value();
            if (host_table) {
                require(table_.copy_from_host(require(packed.values.copy_to_host()), written * (padded_width / 2)));
                require(table_scales_.copy_from_host(require(packed.scales.copy_to_host()),
                                                     written * (padded_width / BLOCK)));
            } else {
                cuda.copy_slice_(table_, packed.values, 0, written);
                cuda.copy_slice_(table_scales_, packed.scales, 0, written);
            }
            written += count;
        }
    }
    cuda.synchronize();
    log::info("Qwen4: NVFP4 n-grams use {} MiB on {}", (table_.nbytes() + table_scales_.nbytes()) >> 20,
              tensor::to_string(storage));

    const auto channels = streams_ * hidden_;
    const auto taps = floats(host.cast(require(weights.tensor(prefix + "conv1d.weight")), DType::F32));
    if (static_cast<std::int64_t>(taps.size()) != channels * kernel_)
        throw ops::Failure({ErrorCode::INVALID_MANIFEST, "invalid Qwen4 n-gram convolution"});
    const auto length = (kernel_ - 1) * hash_.size + 1;
    std::vector<float> dilated(static_cast<std::size_t>(channels * length));
    for (std::int64_t channel = 0; channel < channels; ++channel)
        for (std::int64_t tap = 0; tap < kernel_; ++tap)
            dilated[channel * length + tap * hash_.size] = taps[channel * kernel_ + tap];
    convolution_ = require(Tensor::from_host({channels, length}, std::span<const float>(dilated), device()));
}

auto NgramMemoryImpl::reset(Qwen3_5LayerState& state) const -> void {
    state.ngrams = require(Tensor::zeros({(kernel_ - 1) * hash_.size, streams_ * hidden_}, DType::F32, device()));
    state.recent = require(Tensor::zeros({hash_.size - 1}, DType::I32, device()));
}

auto NgramMemoryImpl::lookup_on_host(ops::Context& context, const Tensor& tokens, Tensor& recent) const -> Tensor {
    const auto host_tokens = require(tokens.to(tensor::Device::cpu()));
    const auto ids = require(host_tokens.data<std::int32_t>());
    auto history = require(recent.to(tensor::Device::cpu()));
    auto past = require(history.data<std::int32_t>());
    const auto count = static_cast<std::int64_t>(ids.size()), kept = hash_.size - 1;
    const auto params = std::span<const std::int64_t>(host_parameters_);
    const auto heads = (params.size() - hash_.size) / 2;
    const auto row_width = hash_.row_width, packed_width = static_cast<std::int64_t>(table_.size(1));
    const auto sizes = params.subspan(hash_.size, heads), offsets = params.last(heads);
    const auto table = require(table_.host_bytes()), scales = require(table_scales_.host_bytes());
    const auto scale_width = static_cast<std::int64_t>(table_scales_.size(1));
    constexpr std::array E2M1{0.F,  0.5F,  1.F,  1.5F,  2.F,  3.F,  4.F,  6.F,
                              -0.F, -0.5F, -1.F, -1.5F, -2.F, -3.F, -4.F, -6.F};
    std::vector<float> values(count * width_);
    require(runtime::ynn::parallel_ranges(ids.size(), 16, [&](std::size_t begin, std::size_t end) {
        for (auto token = static_cast<std::int64_t>(begin); token < static_cast<std::int64_t>(end); ++token) {
            for (std::size_t head = 0; head < heads; ++head) {
                auto hash = static_cast<std::uint64_t>(ids[token]) * static_cast<std::uint64_t>(params[0]);
                const auto lags = static_cast<std::int64_t>(head / (heads / kept) + 1);
                bool ended = false;
                for (std::int64_t lag = 1; lag <= lags; ++lag) {
                    const auto source = token - lag;
                    const auto previous = source < 0 ? past[kept + source] + hash_.eos : ids[source];
                    ended = ended || previous == hash_.eos;
                    hash ^= static_cast<std::uint64_t>(ended ? hash_.eos : previous) *
                            static_cast<std::uint64_t>(params[lag]);
                }
                const auto row = static_cast<std::int64_t>(hash % sizes[head]) + offsets[head];
                const auto codes = table.subspan(row * packed_width, packed_width);
                const auto row_scales = scales.subspan(row * scale_width, scale_width);
                auto* output = values.data() + token * width_ + head * row_width;
                for (std::int64_t start = 0; start < row_width; start += 16) {
                    const float factor = decoded_codes_[std::to_integer<unsigned char>(row_scales[start / 16])];
                    for (auto col = start; col < std::min(start + 16, row_width); ++col) {
                        const auto packed = std::to_integer<unsigned char>(codes[col / 2]);
                        output[col] = E2M1[(col % 2 ? packed >> 4 : packed) & 15] * factor;
                    }
                }
            }
        }
    }));
    for (std::int64_t slot = 0; slot < kept; ++slot) {
        const auto source = count - kept + slot;
        past[slot] = source < 0 ? past[slot + count] : ids[source] - static_cast<std::int32_t>(hash_.eos);
    }
    auto embeddings = require(Tensor::from_host({count, width_}, std::span<const float>(values), context.device()));
    require(recent.copy_from_host(std::as_bytes(std::span<const std::int32_t>(past))));
    return context.cast(embeddings, context.activation_dtype());
}

auto NgramMemoryImpl::forward(ops::Context& context, Tensor& streams, const Tensor& tokens,
                              Qwen3_5LayerState& state) const -> void {
    const auto count = static_cast<std::int64_t>(streams.size(0));
    const auto embeddings = table_.device() == tensor::Device::cpu()
                                ? lookup_on_host(context, tokens, state.recent)
                                : context.ngram_lookup(tokens, state.recent, table_, parameters_, hash_, table_scales_);
    const auto per_stream = [&](const Tensor& value) { return context.reshape(value, {count, streams_, hidden_}); };
    const auto keys = key_norm_->forward(context, per_stream(key_->forward(context, embeddings)));
    const auto queries = query_norm_->forward(context, streams);
    const auto gated = context.ngram_gate(keys, queries, value_->forward(context, embeddings));
    const auto local =
        context.causal_convolution_silu(output_norm_->forward(context, gated), convolution_, state.ngrams);
    streams = context.add(context.add(streams, gated), per_stream(local));
}

Qwen4BlockImpl::Qwen4BlockImpl(const Qwen4Shape& shape, bool linear, bool sigmoid_gate, bool ngrams)
    : Qwen3_5MixerBlock(shape.mixer, linear, sigmoid_gate),
      mixer_streams_(shape, true),
      expert_streams_(shape, true),
      experts_(shape) {
    register_module("attn_hyper_connection", mixer_streams_);
    register_module("mlp_hyper_connection", expert_streams_);
    register_module("mlp", experts_);
    if (!linear) {
        indexer_ = TokenIndexer(shape);
        register_module("indexer", indexer_);
    }
    if (ngrams) {
        ngrams_ = NgramMemory(shape);
        register_module("ple", ngrams_);
    }
}

auto Qwen4BlockImpl::PendingStreams::materialize(ops::Context& context) -> Tensor {
    return update.defined() ? context.stream_add(streams, update, shares) : std::move(streams);
}

auto Qwen4BlockImpl::forward(ops::Context& context, Tensor streams, Qwen3_5LayerState& state,
                             const Qwen3_5Step& step) const -> Tensor {
    return forward_pending(context, {.streams = std::move(streams)}, state, step).materialize(context);
}

auto Qwen4BlockImpl::forward_pending(ops::Context& context, PendingStreams pending, Qwen3_5LayerState& state,
                                     const Qwen3_5Step& step) const -> PendingStreams {
    auto [streams, mixer] =
        pending.update.defined()
            ? mixer_streams_->forward_after_add(context, pending.streams, pending.update, pending.shares)
            : std::pair{pending.streams, mixer_streams_->forward(context, pending.streams)};
    pending = {};
    auto masked = step;
    Tensor mask;
    if (indexer_) {
        mask = indexer_->select(context, mixer.input, state, step, groups_);
        if (mask.defined()) masked.mask = &mask;
    }
    auto [updated, experts] =
        expert_streams_->forward_after_add(context, streams, mix(context, mixer.input, state, masked), mixer.shares);
    return {std::move(updated), experts_->forward(context, experts.input), std::move(experts.shares)};
}

} // namespace kidi::layers
