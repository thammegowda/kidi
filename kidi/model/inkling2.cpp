#include "kidi/model/inkling2.h"
#include "kidi/checkpoint/ggml/dequantize.h"
#include "kidi/ops/cpu_kernels.h"
#include "kidi/ops/quantization.h"
#include "kidi/runtime/ynn/graph.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <span>

namespace kidi::model {
using ops::require;
using tensor::DType;
using tensor::Tensor;

namespace {
using checkpoint::ggml::detail::fp16_to_fp32;
constexpr std::string_view PREFIX = "model.llm.";
constexpr std::string_view PACKED_PREFIX = "kidi.cpu.packed.";
constexpr std::string_view Q4_PACKED_PREFIX = "kidi.q4.packed.";
constexpr std::array STREAMS{"attn", "k", "v", "mlp"};
constexpr float EPSILON = 1e-6F;
constexpr std::int32_t CONV_WIDTH = 4;
// Longer inputs run as consecutive steps of at most this many tokens. Step activations grow with its length (about
// 2.6 MB per token on CUDA), so a file-sized prompt in one step would exhaust device memory.
constexpr std::size_t MAX_STEP_TOKENS = 512;
// Ring caches keep this many rows beyond the attention window, so a request may generate this many tokens after its
// prompt while the next turn can still rewind to that prompt and reuse it. A step must also fit in these rows.
constexpr std::size_t RING_SPARE_ROWS = 4096;
static_assert(RING_SPARE_ROWS >= MAX_STEP_TOKENS);

auto ends_with_any(std::string_view name, std::span<const std::string_view> suffixes) -> bool {
    return std::ranges::any_of(suffixes, [&](std::string_view suffix) { return name.ends_with(suffix); });
}

auto q4_dense_projection(std::string_view name) -> bool {
    constexpr std::array<std::string_view, 5> SUFFIXES{"qrg_sink.weight", "wkv_dv.weight", "wk_taps.weight",
                                                       "wv_taps.weight", "wo_ud.weight"};
    return name == "unembed.weight" || ends_with_any(name, SUFFIXES);
}

auto cpu_projection(std::string_view name) -> bool {
    constexpr std::array<std::string_view, 4> SUFFIXES{"rel_logits_proj.proj_t", "down_weight", "gain_forget_weight",
                                                       "gate.weight"};
    return q4_dense_projection(name) || ends_with_any(name, SUFFIXES);
}

auto fp32_to_fp16(float value) -> std::uint16_t {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
    int exp = static_cast<int>((bits >> 23) & 0xFFU) - 127 + 15;
    std::uint32_t mant = bits & 0x7FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x800000U;
        const int shift = 14 - exp;
        const std::uint32_t half = std::uint32_t{1} << (shift - 1);
        return static_cast<std::uint16_t>(sign | ((mant + half + ((mant >> shift) & 1U)) >> shift));
    }
    if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7BFFU);
    mant += 0xFFFU + ((mant >> 13) & 1U);
    if (mant & 0x800000U) {
        mant = 0;
        if (++exp >= 31) return static_cast<std::uint16_t>(sign | 0x7BFFU);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
}

/// Packs a host BF16/F32 matrix [rows, width] into symmetric INT4 (-7..+7) with MSE outlier clipping and F16 scales.
auto pack_q4_mse(const Tensor& weight, std::int32_t group_size = 32) -> ops::PackedWeight {
    const auto rows = static_cast<std::size_t>(weight.size(0));
    const auto width = static_cast<std::size_t>(weight.size(1));
    const auto groups = width / static_cast<std::size_t>(group_size);
    auto values = require(Tensor::zeros({static_cast<std::int64_t>(rows), static_cast<std::int64_t>(width / 2)},
                                        DType::U8, tensor::Device::cpu()));
    auto scales = require(Tensor::empty({static_cast<std::int64_t>(rows), static_cast<std::int64_t>(groups)},
                                        DType::F16, tensor::Device::cpu()));
    const auto src_bytes = require(std::as_const(weight).host_bytes());
    const bool is_bf16 = weight.dtype() == DType::BF16;
    auto* packed = require(values.data<std::uint8_t>()).data();
    auto* scale_f16 = reinterpret_cast<std::uint16_t*>(require(scales.host_bytes()).data());
    constexpr std::array<float, 9> FRACS{0.70F, 0.74F, 0.78F, 0.82F, 0.86F, 0.90F, 0.94F, 0.97F, 1.00F};
    require(runtime::ynn::parallel_ranges(rows, 32, [&](std::size_t first, std::size_t last) {
        std::vector<float> buf(static_cast<std::size_t>(group_size));
        for (std::size_t row = first; row < last; ++row)
            for (std::size_t group = 0; group < groups; ++group) {
                const auto base = row * width + group * static_cast<std::size_t>(group_size);
                float amax = 0.F;
                if (is_bf16) {
                    const auto* raw = reinterpret_cast<const std::uint16_t*>(src_bytes.data()) + base;
                    for (std::int32_t c = 0; c < group_size; ++c) {
                        const float v = std::bit_cast<float>(static_cast<std::uint32_t>(raw[c]) << 16);
                        buf[static_cast<std::size_t>(c)] = v;
                        amax = std::max(amax, std::abs(v));
                    }
                } else {
                    const auto* raw = reinterpret_cast<const float*>(src_bytes.data()) + base;
                    for (std::int32_t c = 0; c < group_size; ++c) {
                        buf[static_cast<std::size_t>(c)] = raw[c];
                        amax = std::max(amax, std::abs(raw[c]));
                    }
                }
                float best_scale = amax == 0.F ? 1.F : amax / 7.F;
                if (amax > 0.F) {
                    float best_err = std::numeric_limits<float>::infinity();
                    for (float frac : FRACS) {
                        const float s = (amax * frac) / 7.F;
                        const float inv_s = 1.F / s;
                        float err = 0.F;
                        for (std::int32_t c = 0; c < group_size; ++c) {
                            const float v = buf[static_cast<std::size_t>(c)];
                            const float q = std::clamp(std::nearbyint(v * inv_s), -7.F, 7.F) * s;
                            const float d = v - q;
                            err += d * d;
                        }
                        if (err < best_err) {
                            best_err = err;
                            best_scale = s;
                        }
                    }
                }
                const std::uint16_t h = fp32_to_fp16(best_scale);
                const float eff_scale = fp16_to_fp32(h);
                scale_f16[row * groups + group] = h;
                const float inv_s = eff_scale > 0.F ? 1.F / eff_scale : 0.F;
                for (std::int32_t c = 0; c < group_size; ++c) {
                    const int q =
                        static_cast<int>(std::clamp(std::nearbyint(buf[static_cast<std::size_t>(c)] * inv_s), -7.F, 7.F));
                    const auto offset = base + static_cast<std::size_t>(c);
                    packed[offset / 2] |= static_cast<std::uint8_t>((q & 0x0F) << ((offset & 1U) * 4U));
                }
            }
    }));
    return {std::move(values), std::move(scales), {}, 4, group_size};
}

auto narrow_packed(const ops::PackedWeight& packed, std::int64_t offset, std::int64_t rows) -> ops::PackedWeight {
    return {require(packed.values.narrow(0, offset, rows)), require(packed.scales.narrow(0, offset, rows)),
            packed.zeros.defined() ? require(packed.zeros.narrow(0, offset, rows)) : Tensor{}, packed.bits,
            packed.group_size};
}

auto host_floats(const checkpoint::Weights& weights, const std::string& name) -> std::vector<float> {
    const auto value = require(weights.float32_tensor(std::string(PREFIX) + name));
    const auto data = require(value.data<float>());
    return {data.begin(), data.end()};
}

auto expert_global_scale(const checkpoint::Weights& weights, const std::string& name, const Tensor& values) -> Tensor {
    if (values.dtype() != DType::U8) return {};
    auto factors = host_floats(weights, name + "_weight_amax");
    const auto denominator = host_floats(weights, name + "_weight_outer_scale_denominator");
    if (denominator.size() != 1 || !std::isfinite(denominator.front()) || denominator.front() <= 0)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 expert scale denominator"});
    for (auto& value : factors) value /= denominator.front();
    if (!std::ranges::all_of(factors, [](float value) { return std::isfinite(value); }))
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "non-finite Inkling-2 global expert scale"});
    return require(Tensor::from_host({static_cast<std::int64_t>(values.size(0))}, std::span<const float>(factors)));
}

auto step_input(Tensor& tensor, std::span<const std::int64_t> shape, DType dtype,
                tensor::Device target = tensor::Device::cpu()) -> Tensor& {
    if (!tensor.defined() || tensor.dtype() != dtype || tensor.device() != target ||
        !std::ranges::equal(tensor.shape(), shape))
        tensor = require(Tensor::empty({shape.begin(), shape.end()}, dtype, target));
    return tensor;
}

auto retains_local_history(const Inkling2State& state, std::size_t rewind, std::int32_t window) -> bool {
    return rewind == 0 || state.local_capacity >= state.capacity || state.position <= state.local_capacity ||
           state.position - rewind <= state.local_capacity - static_cast<std::size_t>(window) + 1;
}

auto needs_image_step(const Inkling2State& state, std::size_t length, std::int32_t hidden, tensor::Device device)
    -> bool {
    return std::ranges::any_of(state.images, [&](const EmbeddingSpan& span) {
        const auto& embeddings = span.embeddings;
        return !embeddings.defined() || embeddings.dimensions() != 3 || embeddings.size(0) != 1 ||
               embeddings.size(2) != hidden || embeddings.device() != device ||
               (embeddings.size(1) && span.position < state.position + length &&
                state.position < span.position + embeddings.size(1));
    });
}

/// Metal and CUDA keep sliding-window layers in ring caches instead of full-context caches.
auto ring_caches(tensor::Device device) -> bool {
    return device.kind == tensor::DeviceKind::A_GPU || device.kind == tensor::DeviceKind::CUDA;
}
} // namespace

auto Inkling2State::cache_bytes() const noexcept -> std::size_t {
    std::size_t total = 0;
    for (const auto& visit : visits) {
        for (const auto* tensor : {&visit.key, &visit.value, &visit.key_conv, &visit.value_conv, &visit.attention_conv,
                                   &visit.mlp_conv, &visit.key_scales, &visit.value_scales})
            total += tensor->nbytes();
        for (const auto& tensor : visit.rewind_inputs)
            if (tensor.defined()) total += tensor.nbytes();
    }
    for (const auto& point : rewind_points)
        for (const auto& tensor : point.convs) total += tensor.nbytes();
    for (const auto& tensor : verify_convs) total += tensor.nbytes();
    for (const auto& tensor : draft_keys) total += tensor.nbytes();
    for (const auto& tensor : draft_values) total += tensor.nbytes();
    if (draft_markov.defined()) total += draft_markov.nbytes();
    return total;
}

auto Inkling2Impl::validate_config(const YAML::Node& config) -> Result<void> {
    try {
        if (!config.IsMap() || config["model_type"].as<std::string>() != "inkling2_loop_text")
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "expected an inkling2_loop_text configuration"});
        const auto loop = config["loop_config"];
        if (config["sconv_kernel_size"].as<std::int32_t>() != CONV_WIDTH ||
            config["n_shared_experts"].as<std::int32_t>(0) != 0 || !config["use_value_norm_no_gamma"].as<bool>() ||
            !config["attn_res_normalize_values"].as<bool>() || config["q_bias"].as<bool>() ||
            config["o_bias"].as<bool>() || (loop && loop["is_varloop"].as<bool>(false)))
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "unsupported Inkling-2 variant"});
        const auto block = config["n_layers_per_attn_res_block"].as<std::int32_t>();
        if (loop && (loop["core_start"].as<std::int32_t>() % block ||
                     loop["core_end"].as<std::int32_t>() <= loop["core_start"].as<std::int32_t>()))
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "Inkling-2 loop must start on a block boundary"});
        if (config["head_dim"].as<std::int32_t>() % 32 || config["head_dim"].as<std::int32_t>() > 256)
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Inkling-2 head width must be a multiple of 32"});
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, error.what()});
    }
}

Inkling2Impl::Inkling2Impl(const YAML::Node& config)
    : CausalLanguageModel(
          {.hidden_size = config["hidden_size"].as<std::int32_t>(),
           .vocabulary_size = config["unpadded_vocab_size"].as<std::int32_t>(config["vocab_size"].as<std::int32_t>()),
           .max_positions = config["model_max_length"].as<std::size_t>(1U << 20),
           .state_recycling = true}),
      layers_(config["num_hidden_layers"].as<std::int32_t>()),
      heads_(config["num_attention_heads"].as<std::int32_t>()),
      key_heads_(config["num_key_value_heads"].as<std::int32_t>()),
      head_width_(config["head_dim"].as<std::int32_t>()),
      padded_vocabulary_(config["vocab_size"].as<std::int32_t>()),
      experts_(config["n_routed_experts"].as<std::int32_t>()),
      experts_per_token_(config["num_experts_per_tok"].as<std::int32_t>()),
      intermediate_(config["intermediate_size"].as<std::int32_t>()),
      block_(config["n_layers_per_attn_res_block"].as<std::int32_t>()),
      window_(config["sliding_window_size"].as<std::int32_t>()),
      relative_extent_(config["rel_extent"].as<std::int32_t>()),
      core_start_(config["loop_config"] ? config["loop_config"]["core_start"].as<std::int32_t>() : layers_),
      core_end_(config["loop_config"] ? config["loop_config"]["core_end"].as<std::int32_t>() : layers_),
      passes_(config["loop_config"] ? config["loop_config"]["num_passes"].as<std::int32_t>() : 0),
      route_scale_(config["route_scale"].as<float>()),
      gate_cap_(config["mlp_gate_softcap"].as<float>()),
      up_cap_(config["mlp_up_softcap"].as<float>()),
      logit_cap_(config["final_logit_softcapping"].as<float>()),
      qk_clip_(config["qk_l2_clip_threshold"].as<float>()),
      relative_clip_(config["rel_l2_clip_threshold"].as<float>()),
      log_alpha_(config["log_scaling_alpha"].as<float>()),
      log_floor_(config["log_scaling_n_floor"].as<float>()),
      local_layers_(config["local_layer_ids"].as<std::vector<std::int32_t>>()) {
    if (device().kind != tensor::DeviceKind::CUDA && device().kind != tensor::DeviceKind::CPU &&
        device().kind != tensor::DeviceKind::A_GPU)
        throw ops::Failure({ErrorCode::UNSUPPORTED, "Inkling-2 requires a CPU, CUDA, or Metal backend"});
    context_ = make_context();
}

auto Inkling2Impl::make_context() const -> std::unique_ptr<ops::Context> {
    auto context = std::make_unique<ops::Context>(device(), false, std::nullopt, DType::BF16);
    // Room for decode, prefill chunk and one graph per batched-decode width.
    if (device().kind == tensor::DeviceKind::CUDA) context->set_replay_capacity(24);
    return context;
}

auto Inkling2Impl::create(const YAML::Node& config) -> Result<Inkling2> {
    auto valid = validate_config(config);
    if (!valid) return std::unexpected(std::move(valid.error()));
    try {
        return Inkling2(config);
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}

auto Inkling2Impl::local(std::int32_t layer) const -> bool { return std::ranges::contains(local_layers_, layer); }

auto Inkling2Impl::schedule() const -> std::vector<std::int32_t> {
    std::vector<std::int32_t> layers;
    for (std::int32_t layer = 0; layer < core_start_; ++layer) layers.push_back(layer);
    for (std::int32_t pass = 0; pass < passes_; ++pass)
        for (std::int32_t layer = core_start_; layer < core_end_; ++layer) layers.push_back(layer);
    for (std::int32_t layer = core_end_; layer < layers_; ++layer) layers.push_back(layer);
    return layers;
}

auto Inkling2Impl::weight(const std::string& name) const -> const Tensor& {
    const auto found = weights_.find(name);
    if (found == weights_.end()) throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "missing Inkling-2 weight: " + name});
    return found->second;
}

auto Inkling2Impl::project_bf16(const Tensor& input, const LinearBinding& binding) -> Tensor {
    if (binding.is_packed) {
        const auto& packed = binding.packed;
        const auto tokens = input.dimensions() == 2 ? static_cast<std::int64_t>(input.size(0)) : 0;
        const auto k = static_cast<std::int64_t>(packed.values.size(1));
        // Small projections skip the cast/quantize/cast op chain, including flattened prefill head rows.
        const auto n = static_cast<std::int64_t>(packed.values.size(0));
        if (device().kind == tensor::DeviceKind::CPU && packed.bits == 8 && tokens > 0 && n * k < (1 << 20) &&
            input.size(1) == k && packed.group_size == k && input.is_contiguous() && input.is_host_accessible() &&
            (input.dtype() == DType::BF16 || input.dtype() == DType::F32)) {
            thread_local std::vector<float> floats;
            const float* values = nullptr;
            if (input.dtype() == DType::F32) {
                values = require(input.data<float>()).data();
            } else {
                floats.resize(static_cast<std::size_t>(tokens * k));
                ops::cpu::bf16_to_f32(reinterpret_cast<const std::uint16_t*>(require(input.host_bytes()).data()),
                                      tokens * k, floats.data());
                values = floats.data();
            }
            auto output = require(Tensor::empty({tokens, n}, DType::BF16, device()));
            const auto* weight =
                reinterpret_cast<const std::int8_t*>(require(packed.values.data<std::uint8_t>()).data());
            require(ops::cpu::int8_linear(values, tokens, k, weight, require(packed.scales.data<float>()).data(), n,
                                          reinterpret_cast<std::uint16_t*>(require(output.host_bytes()).data())));
            return output;
        }
        if (!device().profile().host) {
            const auto x = input.dtype() == DType::BF16 ? input : context_->cast(input, DType::BF16);
            return context_->packed_linear(x, packed.values, packed.scales, packed.bits, packed.group_size);
        }
        const auto x = input.dtype() == DType::F32 ? input : context_->cast(input, DType::F32);
        return context_->cast(context_->packed_linear(x, packed.values, packed.scales, packed.bits, packed.group_size),
                              DType::BF16);
    }
    const bool direct_bf16 = device().kind == tensor::DeviceKind::A_GPU && binding.dense.dtype() == DType::BF16;
    const auto out =
        context_->linear(input, binding.dense, {}, true, direct_bf16 ? std::optional{DType::BF16} : std::nullopt);
    return out.dtype() == DType::BF16 ? out : context_->cast(out, DType::BF16);
}

auto Inkling2Impl::bind_runtime_weights() -> void {
    const auto opt_weight = [&](const std::string& name) -> Tensor {
        const auto found = weights_.find(name);
        return found != weights_.end() ? found->second : Tensor{};
    };
    const auto bind_linear = [&](const std::string& name) -> LinearBinding {
        LinearBinding result;
        if (const auto found = packed_.find(name); found != packed_.end()) {
            result.packed = found->second;
            result.is_packed = true;
        }
        if (const auto found = weights_.find(name); found != weights_.end()) {
            result.dense = found->second;
        } else if (!result.is_packed) {
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "missing Inkling-2 linear weight: " + name});
        }
        return result;
    };
    const auto narrow_linear = [](const LinearBinding& src, std::int64_t offset, std::int64_t rows) -> LinearBinding {
        LinearBinding out;
        if (src.is_packed) {
            out.packed = narrow_packed(src.packed, offset, rows);
            out.is_packed = true;
        }
        if (src.dense.defined()) out.dense = require(src.dense.narrow(0, offset, rows));
        return out;
    };
    embed_staging_ = {};
    runtime_ = {
        .embed = opt_weight("embed.weight"),
        .embed_norm = weight("embed_norm.weight"),
        .output_query = weight("attn_res.output_query"),
        .final_norm = weight("norm.weight"),
        .logit_cap = weight("logit_cap"),
        .inverse_logit_cap = weight("inverse_logit_cap"),
        .ones_head = weight("ones.head"),
        .unembed = bind_linear("unembed.weight"),
    };
    const auto kv = static_cast<std::int64_t>(key_heads_) * head_width_;
    const auto q_width = static_cast<std::int64_t>(heads_) * head_width_;
    layer_weights_.clear();
    layer_weights_.resize(static_cast<std::size_t>(layers_));
    for (std::int32_t layer = 0; layer < layers_; ++layer) {
        auto& lw = layer_weights_[static_cast<std::size_t>(layer)];
        const auto p = "layers." + std::to_string(layer) + ".";
        const auto ap = p + "attn.";
        lw.is_local = local(layer);
        if (lw.is_local) {
            const auto& n = weight(p + "attn_norm.weight");
            lw.attn_norms = {n, n, n};
        } else {
            lw.attn_norms = {weight(p + "q_input_norm.weight"), weight(p + "k_input_norm.weight"),
                             weight(p + "v_input_norm.weight")};
        }
        if (layer > 0) lw.attn_query = weight("attn_res.attn_queries." + std::to_string(layer - 1));
        lw.mlp_query = weight("attn_res.mlp_queries." + std::to_string(layer));
        if (layer >= core_start_ && layer < core_end_)
            lw.loop_query = opt_weight("loop_queries." + std::to_string(layer));
        lw.mlp_norm = weight(p + "mlp_norm.weight");
        lw.attn_sconv = weight(p + "attn_sconv.weight");
        lw.mlp_sconv = weight(p + "mlp_sconv.weight");
        lw.k_sconv = weight(ap + (lw.is_local ? "k_sconv.weight" : "k_sconv.static_w"));
        lw.v_sconv = weight(ap + (lw.is_local ? "v_sconv.weight" : "v_sconv.static_w"));
        lw.q_l2_clip = weight(ap + "q_l2_clip.scale");
        lw.rel_l2_clip = weight(ap + "rel_l2_clip.scale");
        lw.rel_proj_t = bind_linear(ap + "rel_logits_proj.proj_t");
        const auto& rel_mat = lw.rel_proj_t.dense.defined() ? lw.rel_proj_t.dense : lw.rel_proj_t.packed.values;
        lw.rel_extent = static_cast<std::int64_t>(rel_mat.size(0));
        lw.rel_width = static_cast<std::int64_t>(rel_mat.size(1));
        const auto r_width = static_cast<std::int64_t>(heads_) * lw.rel_width;
        lw.qrg_sink = bind_linear(ap + "qrg_sink.weight");
        lw.wq = narrow_linear(lw.qrg_sink, 0, q_width);
        lw.wr = narrow_linear(lw.qrg_sink, q_width, r_width);
        lw.wgate = narrow_linear(lw.qrg_sink, q_width + r_width, q_width);
        lw.wsink = narrow_linear(lw.qrg_sink, q_width * 2 + r_width, heads_);
        if (lw.is_local) {
            lw.wkv_dv = bind_linear(ap + "wkv_dv.weight");
            lw.wk_dv = narrow_linear(lw.wkv_dv, 0, kv);
            lw.wv_dv = narrow_linear(lw.wkv_dv, kv, kv);
        } else {
            lw.wk_taps = bind_linear(ap + "wk_taps.weight");
            lw.wv_taps = bind_linear(ap + "wv_taps.weight");
            const auto& k_mat = lw.wk_taps.is_packed ? lw.wk_taps.packed.values : lw.wk_taps.dense;
            const auto taps_rows = static_cast<std::int64_t>(k_mat.size(0)) - kv;
            lw.wk_only = narrow_linear(lw.wk_taps, 0, kv);
            lw.wtaps_k = narrow_linear(lw.wk_taps, kv, taps_rows);
            lw.wv_only = narrow_linear(lw.wv_taps, 0, kv);
            lw.wtaps_v = narrow_linear(lw.wv_taps, kv, taps_rows);
        }
        lw.wo_ud = bind_linear(ap + "wo_ud.weight");
        lw.router_gate = bind_linear(p + "mlp.gate.weight");
        lw.gate_bias_host = opt_weight(p + "mlp.gate.bias");
        lw.gate_bias_device = opt_weight(p + "mlp.gate.bias.device");
        if (layer >= core_start_ && layer < core_end_) {
            for (std::size_t s = 0; s < STREAMS.size(); ++s) {
                const auto cp = p + "controllers." + STREAMS[s] + ".";
                lw.controllers[s] = {bind_linear(cp + "down_weight"), bind_linear(cp + "gain_forget_weight")};
            }
        }
    }
}

auto Inkling2Impl::int8_preparation(const YAML::Node& config) -> Result<checkpoint::Preparation> {
    if (const auto valid = validate_config(config["model"]); !valid) return std::unexpected(valid.error());
    return checkpoint::Preparation{
        .source = config["weights_file"].as<std::string>(),
        .cache_directory = "kidi-inkling2-cpu-int8-v1",
        .format = "kidi-inkling2-cpu-int8-v1",
        .metadata = {{"model_config", YAML::Dump(config["model"])}},
        .convert = int8_checkpoint,
    };
}

auto Inkling2Impl::vq_preparation(const YAML::Node& config) -> Result<checkpoint::Preparation> {
    if (const auto valid = validate_config(config["model"]); !valid) return std::unexpected(valid.error());
    const std::string tag(core::to_string(core::InferencePrecision::VQ3D_COMPACT));
    return checkpoint::Preparation{
        .source = config["weights_file"].as<std::string>(),
        .cache_directory = "kidi-inkling2-" + tag + "-v2",
        .format = "kidi-inkling2-" + tag + "-v2",
        .metadata = {{"model_config", YAML::Dump(config["model"])}, {"precision", tag}},
        .convert = vq_checkpoint,
    };
}

auto Inkling2Impl::vq_checkpoint(const YAML::Node& config, const checkpoint::Weights& weights) -> Result<StateDict> {
    try {
        const ModuleScope construction(DType::BF16, false, tensor::Device::cpu());
        auto model = require(create(config));
        require(model->set_checkpoint(weights, {.precision = core::InferencePrecision::VQ3D_COMPACT}));
        StateDict result;
        const std::array<std::int32_t, 1> version{3};
        result.emplace("kidi.vq.version", require(Tensor::from_host({1}, std::span<const std::int32_t>(version))));
        for (const auto& [name, value] : model->weights_) {
            if (model->packed_.contains(name) && !name.ends_with("rel_logits_proj.proj_t")) continue;
            if (model->embed_q4_.values.defined() && name == "embed.weight") continue;
            result.emplace(std::string(PREFIX) + name, value);
        }
        if (model->embed_q4_.values.defined()) {
            result.emplace("kidi.q4.embed.values", model->embed_q4_.values);
            result.emplace("kidi.q4.embed.scales", model->embed_q4_.scales);
        }
        for (const auto& [name, packed] : model->packed_) {
            if (name.ends_with("wk_dv.weight") || name.ends_with("wv_dv.weight")) continue;
            const auto prefix = std::string(packed.bits == 4 ? Q4_PACKED_PREFIX : PACKED_PREFIX) + name;
            result.emplace(prefix + ".values", packed.values);
            result.emplace(prefix + ".scales", packed.scales);
        }
        for (std::size_t layer = 0; layer < model->stacked_experts_.size(); ++layer)
            for (std::size_t proj = 0; proj < 2; ++proj) {
                const auto prefix = "kidi.vq.expert." + std::to_string(layer) + "." + std::to_string(proj);
                const auto& w = model->stacked_experts_[layer][proj];
                const auto cb_key = "kidi.vq.codebook." + std::string(ops::vq_format_name(w.format));
                if (!result.contains(cb_key))
                    result.emplace(cb_key, require(ops::vq_codebook_for_checkpoint(w.format, w.codebook)));
                const std::array<std::int32_t, 1> fmt_code{static_cast<std::int32_t>(w.format)};
                result.emplace(prefix + ".format",
                               require(Tensor::from_host({1}, std::span<const std::int32_t>(fmt_code))));
                result.emplace(prefix + ".values", w.values);
                result.emplace(prefix + ".scales", w.scales);
                result.emplace(prefix + ".global", w.global);
            }
        // Pack 2D vision linear weights as Q4-g32-MSE (~174 MiB vs 607 MiB BF16) while keeping small vision tensors verbatim.
        constexpr std::string_view VISION_PREFIX = "model.visual.";
        constexpr std::string_view Q4_VISION_PREFIX = "kidi.q4.vision.";
        for (const auto& name : weights.names()) {
            if (!name.starts_with(VISION_PREFIX)) continue;
            auto t = require(weights.tensor(name));
            const auto suffix = name.substr(VISION_PREFIX.size());
            if (t.dimensions() == 2 && (t.dtype() == DType::BF16 || t.dtype() == DType::F32) &&
                t.size(1) % 32 == 0 && suffix.ends_with(".weight") &&
                suffix.find("embeddings.") == std::string_view::npos) {
                auto packed = pack_q4_mse(t, 32);
                const auto qprefix = std::string(Q4_VISION_PREFIX) + suffix;
                result.emplace(qprefix + ".values", std::move(packed.values));
                result.emplace(qprefix + ".scales", std::move(packed.scales));
            } else {
                result.emplace(name, std::move(t));
            }
        }
        return result;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Inkling2Impl::load_prepared_vq_checkpoint(const checkpoint::Weights& weights) -> Result<void> {
    try {
        const auto version = require(weights.tensor("kidi.vq.version"));
        if (version.dtype() != DType::I32 || version.numel() != 1 || require(version.data<std::int32_t>()).front() != 3)
            throw ops::Failure(
                {ErrorCode::INVALID_MANIFEST, "Inkling-2 VQ checkpoint must be version 3 with embedded codebooks"});
        const bool metal = device().kind == tensor::DeviceKind::A_GPU;
        decltype(weights_) staged_weights;
        for (const auto& name : weights.names()) {
            if (!name.starts_with(PREFIX)) continue;
            const auto local_name = name.substr(PREFIX.size());
            auto t = require(weights.tensor(name));
            // Stage only the requested rows instead of keeping the full vocabulary resident on Metal.
            if (metal && local_name == "embed.weight") {
                if (t.dimensions() != 2 || t.size(0) < static_cast<std::size_t>(vocabulary_size()) ||
                    t.size(1) != static_cast<std::size_t>(hidden_size()) || !t.is_host_accessible())
                    throw ops::Failure({ErrorCode::INVALID_MANIFEST, "invalid Inkling-2 host embedding matrix"});
                staged_weights.emplace(local_name, std::move(t));
                continue;
            }
            if (metal && t.dtype() == DType::BF16 && !cpu_projection(local_name)) {
                const auto raw = require(std::as_const(t).host_bytes());
                const auto* src = reinterpret_cast<const std::uint16_t*>(raw.data());
                std::vector<float> f32(t.numel());
                for (std::size_t i = 0; i < f32.size(); ++i)
                    f32[i] = std::bit_cast<float>(static_cast<std::uint32_t>(src[i]) << 16);
                std::vector<std::int64_t> sh(t.shape().begin(), t.shape().end());
                staged_weights.emplace(
                    local_name, require(Tensor::from_host(std::move(sh), std::span<const float>(f32), device())));
            } else {
                staged_weights.emplace(local_name, require(t.to(device())));
            }
            t.release_pages(false);
        }
        decltype(packed_) staged_packed;
        const auto load_packed = [&](std::string_view name) {
            if (metal) return require(weights.tensor(name, device()));
            const auto source = require(weights.tensor(name));
            auto result = require(source.to(device()));
            source.release_pages(false);
            return result;
        };
        for (const auto& name : weights.names()) {
            if (name.starts_with(PACKED_PREFIX) && name.ends_with(".values")) {
                const auto local_name = name.substr(
                    PACKED_PREFIX.size(), name.size() - PACKED_PREFIX.size() - std::string_view(".values").size());
                auto vals = load_packed(name);
                auto scs = load_packed(std::string(PACKED_PREFIX) + local_name + ".scales");
                const auto width = static_cast<std::int32_t>(vals.size(1));
                staged_packed[local_name] = {std::move(vals), std::move(scs), {}, 8, width};
            } else if (name.starts_with(Q4_PACKED_PREFIX) && name.ends_with(".values")) {
                const auto local_name = name.substr(
                    Q4_PACKED_PREFIX.size(), name.size() - Q4_PACKED_PREFIX.size() - std::string_view(".values").size());
                const auto load_owned = [&](const std::string& key) {
                    const auto source = require(weights.tensor(key));
                    auto result = require(source.to(device()));
                    source.release_pages(false);
                    return result;
                };
                auto vals = load_owned(name);
                auto scs = load_owned(std::string(Q4_PACKED_PREFIX) + local_name + ".scales");
                const auto group = static_cast<std::int32_t>((vals.size(1) * 2) / scs.size(1));
                staged_packed[local_name] = {std::move(vals), std::move(scs), {}, 4, group};
            }
        }
        for (std::int32_t layer = 0; layer < layers_; ++layer) {
            if (!local(layer)) continue;
            const auto p = "layers." + std::to_string(layer) + ".attn.";
            const auto found = staged_packed.find(p + "wkv_dv.weight");
            if (found != staged_packed.end()) {
                const auto half_rows = static_cast<std::int64_t>(found->second.values.size(0) / 2);
                staged_packed.insert_or_assign(p + "wk_dv.weight", narrow_packed(found->second, 0, half_rows));
                staged_packed.insert_or_assign(p + "wv_dv.weight", narrow_packed(found->second, half_rows, half_rows));
            }
        }
        ops::PackedWeight staged_embed_q4{};
        if (weights.contains("kidi.q4.embed.values")) {
            auto vals = require(weights.tensor("kidi.q4.embed.values"));
            auto scs = require(weights.tensor("kidi.q4.embed.scales"));
            const auto group = static_cast<std::int32_t>((vals.size(1) * 2) / scs.size(1));
            if (device().kind == tensor::DeviceKind::CUDA) {
                staged_embed_q4 = {require(vals.to(device())), require(scs.to(device())), {}, 4, group};
            } else {
                auto owned_vals = require(Tensor::empty({static_cast<std::int64_t>(vals.size(0)),
                                                         static_cast<std::int64_t>(vals.size(1))},
                                                        DType::U8, tensor::Device::cpu()));
                auto owned_scs = require(Tensor::empty({static_cast<std::int64_t>(scs.size(0)),
                                                        static_cast<std::int64_t>(scs.size(1))},
                                                       scs.dtype(), tensor::Device::cpu()));
                std::memcpy(require(owned_vals.host_bytes()).data(), require(std::as_const(vals).host_bytes()).data(),
                            vals.nbytes());
                std::memcpy(require(owned_scs.host_bytes()).data(), require(std::as_const(scs).host_bytes()).data(),
                            scs.nbytes());
                staged_embed_q4 = {std::move(owned_vals), std::move(owned_scs), {}, 4, group};
            }
            vals.release_pages(false);
            scs.release_pages(false);
        }
        // Copy expert banks to preserve decode bandwidth when routes change between tokens.
        const auto load_expert = [&](const std::string& name) {
            const auto source = require(weights.tensor(name));
            auto result = require(source.to(device()));
            if (metal) source.release_pages(false);
            return result;
        };
        std::map<ops::BlockScaledFormat, Tensor> codebooks;
        const auto load_codebook = [&](ops::BlockScaledFormat fmt) -> const Tensor& {
            if (const auto found = codebooks.find(fmt); found != codebooks.end()) return found->second;
            const auto key = "kidi.vq.codebook." + std::string(ops::vq_format_name(fmt));
            auto raw = require(weights.tensor(key));
            auto padded = require(ops::vq_codebook_from_checkpoint(fmt, raw));
            return codebooks.emplace(fmt, require(padded.to(device()))).first->second;
        };
        decltype(stacked_experts_) staged_stacks(static_cast<std::size_t>(layers_));
        for (std::int32_t layer = 0; layer < layers_; ++layer)
            for (std::size_t proj = 0; proj < 2; ++proj) {
                const auto prefix = "kidi.vq.expert." + std::to_string(layer) + "." + std::to_string(proj);
                const auto type = require(weights.tensor(prefix + ".format"));
                const auto fmt = static_cast<ops::BlockScaledFormat>(require(type.data<std::int32_t>()).front());
                if (fmt != ops::BlockScaledFormat::VQ3D && fmt != ops::BlockScaledFormat::VQ4D)
                    throw ops::Failure({ErrorCode::INVALID_MANIFEST, "invalid prepared Inkling-2 VQ expert format"});
                const auto& codebook = load_codebook(fmt);
                const auto group = fmt == ops::BlockScaledFormat::VQ3D ? 48 : 64;
                if (metal) {
                    const auto src_values = require(weights.tensor(prefix + ".values"));
                    const auto src_scales = require(weights.tensor(prefix + ".scales"));
                    const auto src_global = require(weights.tensor(prefix + ".global"));
                    if (src_values.dimensions() == 3 && src_values.size(1) > 0 && src_values.size(1) % 64 == 0 &&
                        (proj != 0 || (src_values.size(1) / 2) % 64 == 0)) {
                        auto tiled = require(ops::pack_vq_experts_tiled(
                            {fmt, src_values, src_scales, src_global, group, codebook}, proj == 0));
                        src_values.release_pages(false);
                        src_scales.release_pages(false);
                        src_global.release_pages(false);
                        staged_stacks[static_cast<std::size_t>(layer)][proj] = {require(tiled.values.to(device())),
                                                                                require(tiled.scales.to(device())),
                                                                                require(tiled.global.to(device())),
                                                                                fmt,
                                                                                tiled.group_size,
                                                                                codebook};
                        continue;
                    }
                }
                staged_stacks[static_cast<std::size_t>(layer)][proj] = {load_expert(prefix + ".values"),
                                                                        load_expert(prefix + ".scales"),
                                                                        load_expert(prefix + ".global"),
                                                                        fmt,
                                                                        group,
                                                                        codebook};
            }
        auto context = make_context();
        context_->synchronize();
        context_ = std::move(context);
        weights_ = std::move(staged_weights);
        packed_ = std::move(staged_packed);
        embed_q4_ = std::move(staged_embed_q4);
        experts_weights_.clear();
        stacked_experts_ = std::move(staged_stacks);
        bind_runtime_weights();
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Inkling2Impl::int8_checkpoint(const YAML::Node& config, const checkpoint::Weights& weights) -> Result<StateDict> {
    try {
        const ModuleScope construction(DType::BF16, false, tensor::Device::cpu());
        auto model = require(create(config));
        require(model->set_checkpoint(weights));
        StateDict result;
        result.emplace("kidi.cpu.version",
                       require(Tensor::from_host({1}, std::span<const std::int32_t>(std::array<std::int32_t, 1>{1}))));
        for (const auto& [name, value] : model->weights_) result.emplace(std::string(PREFIX) + name, value);
        for (const auto& [name, packed] : model->packed_) {
            const auto prefix = std::string(PACKED_PREFIX) + name;
            result.emplace(prefix + ".values", packed.values);
            result.emplace(prefix + ".scales", packed.scales);
        }
        for (std::size_t layer = 0; layer < model->experts_weights_.size(); ++layer)
            for (std::size_t expert = 0; expert < model->experts_weights_[layer].size(); ++expert)
                for (std::size_t projection = 0; projection < 2; ++projection) {
                    const auto prefix = "kidi.cpu.expert." + std::to_string(layer) + "." + std::to_string(expert) +
                                        "." + std::to_string(projection);
                    const auto& weight = model->experts_weights_[layer][expert][projection];
                    result.emplace(prefix + ".values", weight.values);
                    result.emplace(prefix + ".scales", weight.scales);
                }
        return result;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Inkling2Impl::load_prepared_checkpoint(const checkpoint::Weights& weights) -> Result<void> {
    try {
        const auto version = require(weights.tensor("kidi.cpu.version"));
        if (version.dtype() != DType::I32 || version.numel() != 1 || require(version.data<std::int32_t>()).front() != 1)
            throw ops::Failure({ErrorCode::INVALID_MANIFEST, "invalid prepared Inkling-2 CPU checkpoint version"});
        decltype(weights_) staged_weights;
        decltype(packed_) staged_packed;
        for (const auto& name : weights.names())
            if (name.starts_with(PREFIX))
                staged_weights.emplace(name.substr(PREFIX.size()), require(weights.tensor(name)));
        const auto load_packed = [&](const std::string& prefix, std::int64_t rows, std::int64_t width) {
            auto values = require(weights.tensor(prefix + ".values"));
            auto scales = require(weights.tensor(prefix + ".scales"));
            if (values.dtype() != DType::U8 || scales.dtype() != DType::F32 || values.dimensions() != 2 ||
                scales.dimensions() != 2 || values.size(0) != static_cast<std::size_t>(rows) ||
                values.size(1) != static_cast<std::size_t>(width) || scales.size(0) != static_cast<std::size_t>(rows) ||
                scales.size(1) != 1)
                throw ops::Failure({ErrorCode::INVALID_MANIFEST, "invalid prepared Inkling-2 INT8 weight: " + prefix});
            return ops::PackedWeight{std::move(values), std::move(scales), {}, 8, static_cast<std::int32_t>(width)};
        };
        for (const auto& [name, value] : staged_weights) {
            const auto prefix = std::string(PACKED_PREFIX) + name;
            if (cpu_projection(name)) {
                if (value.dimensions() != 2)
                    throw ops::Failure({ErrorCode::INVALID_MANIFEST, "invalid prepared Inkling-2 dense matrix"});
                staged_packed.emplace(name, load_packed(prefix, value.size(0), value.size(1)));
            }
        }
        bind_local_kv_packed(staged_weights, staged_packed);
        if (!staged_weights.contains("embed.weight") || !staged_packed.contains("unembed.weight"))
            throw ops::Failure({ErrorCode::INVALID_MANIFEST, "incomplete prepared Inkling-2 CPU checkpoint"});
        decltype(experts_weights_) staged_experts(static_cast<std::size_t>(layers_),
                                                  std::vector<std::array<ExpertWeight, 2>>(experts_));
        for (std::int32_t layer = 0; layer < layers_; ++layer)
            for (std::int32_t expert = 0; expert < experts_; ++expert)
                for (std::size_t projection = 0; projection < 2; ++projection) {
                    const auto prefix = "kidi.cpu.expert." + std::to_string(layer) + "." + std::to_string(expert) +
                                        "." + std::to_string(projection);
                    auto packed = load_packed(prefix, projection ? hidden_size() : 2 * intermediate_,
                                              projection ? intermediate_ : hidden_size());
                    staged_experts[layer][expert][projection] = {
                        std::move(packed.values), std::move(packed.scales), {}};
                }
        auto context = std::make_unique<ops::Context>(device(), false, std::nullopt, DType::BF16);
        context_->synchronize();
        context_ = std::move(context);
        weights_ = std::move(staged_weights);
        packed_ = std::move(staged_packed);
        experts_weights_ = std::move(staged_experts);
        stacked_experts_.clear();
        bind_runtime_weights();
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Inkling2Impl::load_checkpoint(const checkpoint::Weights& weights,
                                   RuntimeQuantization quantization) -> Result<void> {
    try {
        const bool vq = quantization.precision == core::InferencePrecision::VQ3D_COMPACT;
        if ((quantization.weight_bits != 0 && quantization.weight_bits != 8) ||
            (quantization.precision != core::InferencePrecision::CHECKPOINT &&
             quantization.precision != core::InferencePrecision::Q8 &&
             quantization.precision != core::InferencePrecision::BF16 && !vq))
            throw ops::Failure(
                {ErrorCode::UNSUPPORTED, "Inkling-2 supports native checkpoint, INT8, BF16, or vq3d-compact weights"});
        if (quantization.weight_bits && (quantization.precision == core::InferencePrecision::BF16 || vq))
            throw ops::Failure(
                {ErrorCode::INVALID_ARGUMENT, "BF16 or VQ precision cannot be combined with weight packing"});
        const bool cpu = device().kind == tensor::DeviceKind::CPU;
        const bool metal = device().kind == tensor::DeviceKind::A_GPU;
        if (weights.contains("kidi.vq.version")) {
            if (quantization.weight_bits || (quantization.precision != core::InferencePrecision::CHECKPOINT && !vq))
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT,
                                    "prepared Inkling-2 VQ checkpoints require checkpoint or vq3d-compact precision"});
            return load_prepared_vq_checkpoint(weights);
        }
        if (cpu && quantization.precision == core::InferencePrecision::BF16)
            throw ops::Failure({ErrorCode::UNSUPPORTED, "Inkling-2 CPU inference requires INT8 or VQ expert weights"});
        const bool packed =
            !vq && (cpu || quantization.weight_bits == 8 || quantization.precision == core::InferencePrecision::Q8);
        const bool native = !vq && quantization.precision == core::InferencePrecision::CHECKPOINT && !packed;
        if (cpu && !vq && weights.contains("kidi.cpu.version")) return load_prepared_checkpoint(weights);
        decltype(weights_) staged_weights;
        std::vector<Tensor> host_sources;
        std::vector<std::pair<std::string, std::size_t>> weight_uploads;
        std::vector<Tensor> mmap_tensors;
        const auto queue_host = [&](Tensor host) -> std::size_t {
            const auto index = host_sources.size();
            host_sources.push_back(std::move(host));
            return index;
        };
        const auto queue_floats = [&](std::vector<std::int64_t> shape,
                                      const std::vector<float>& values) -> std::size_t {
            return queue_host(
                require(Tensor::from_host(std::move(shape), std::span<const float>(values), tensor::Device::cpu())));
        };
        const auto D = static_cast<std::int64_t>(hidden_size());
        // Small tensors that kernels read as FP32, with load-time layout changes.
        const auto convert = [&](const std::string& name, const std::string& stored) {
            auto values = host_floats(weights, name);
            const auto shape = require(weights.tensor(std::string(PREFIX) + name)).shape();
            std::vector<std::int64_t> dims(shape.begin(), shape.end());
            if (name.starts_with("attn_res.")) dims = {static_cast<std::int64_t>(values.size()) / D, D};
            weight_uploads.emplace_back(stored, queue_floats(std::move(dims), values));
        };
        const auto skip_merged = [](std::string_view name) {
            return name.ends_with("wq_du.weight") || name.ends_with("wr_du.weight") ||
                   name.ends_with("gate_attn.weight") || name.ends_with("attn_sink_proj.weight") ||
                   name.ends_with("wk_dv.weight") || name.ends_with("wv_dv.weight") ||
                   name.ends_with("k_sconv.weight_proj") || name.ends_with("v_sconv.weight_proj") ||
                   name.ends_with("gain_weight") || name.ends_with("forget_weight") ||
                   name.ends_with("rel_logits_proj.proj");
        };
        for (const auto& full : weights.names()) {
            if (!full.starts_with(PREFIX) || full.find(".mlp.experts.") != std::string::npos) continue;
            const auto name = full.substr(PREFIX.size());
            if (skip_merged(name)) continue;
            const auto value = require(weights.tensor(full));
            if (name.ends_with("mlp.gate.bias")) {
                staged_weights[name] = require(weights.float32_tensor(full));
                weight_uploads.emplace_back(name + ".device", queue_host(staged_weights[name]));
                continue;
            }
            if (name.ends_with("sconv.weight") && value.dtype() == DType::BF16) {
                const auto channels = static_cast<std::int64_t>(value.size(0));
                const auto width = static_cast<std::int64_t>(value.size(2));
                const auto src_bytes = require(value.host_bytes());
                const auto* src = reinterpret_cast<const std::uint16_t*>(src_bytes.data());
                if (metal) {
                    std::vector<float> lagged(static_cast<std::size_t>(width * channels));
                    for (std::int64_t c = 0; c < channels; ++c)
                        for (std::int64_t lag = 0; lag < width; ++lag)
                            lagged[static_cast<std::size_t>(lag * channels + c)] = std::bit_cast<float>(
                                static_cast<std::uint32_t>(src[c * width + width - 1 - lag]) << 16);
                    weight_uploads.emplace_back(name, queue_floats({width, channels}, lagged));
                } else {
                    auto lagged = require(Tensor::empty({width, channels}, DType::BF16, tensor::Device::cpu()));
                    const auto dst_bytes = require(lagged.host_bytes());
                    auto* dst = reinterpret_cast<std::uint16_t*>(dst_bytes.data());
                    for (std::int64_t c = 0; c < channels; ++c)
                        for (std::int64_t lag = 0; lag < width; ++lag)
                            dst[lag * channels + c] = src[c * width + width - 1 - lag];
                    weight_uploads.emplace_back(name, queue_host(std::move(lagged)));
                }
                mmap_tensors.push_back(value);
                continue;
            }
            const bool small = name.ends_with("norm.weight") || name.ends_with("sconv.weight") ||
                               name.starts_with("attn_res.") || name.starts_with("middle_cycle") ||
                               (metal && !cpu_projection(name) && name != "embed.weight");
            if (small || value.dtype() == DType::F32)
                convert(name, name);
            else {
                weight_uploads.emplace_back(name, queue_host(value));
                mmap_tensors.push_back(value);
            }
        }
        const auto host_bf16 = [&](const std::string& name) {
            const auto tensor = require(weights.tensor(std::string(PREFIX) + name));
            if (tensor.dtype() != DType::BF16)
                throw ops::Failure({ErrorCode::UNSUPPORTED, "expected BF16 Inkling-2 weight: " + name});
            return tensor;
        };
        const auto concat_bf16 = [&](std::span<const Tensor> parts, std::int64_t cols) {
            std::int64_t rows = 0;
            for (const auto& part : parts) rows += static_cast<std::int64_t>(part.size(0));
            auto combined = require(Tensor::empty({rows, cols}, DType::BF16, tensor::Device::cpu()));
            auto dst = require(combined.host_bytes());
            std::size_t offset = 0;
            for (const auto& part : parts) {
                const auto src = require(part.host_bytes());
                std::memcpy(dst.data() + offset, src.data(), src.size());
                offset += src.size();
            }
            return combined;
        };
        std::vector<std::tuple<std::string, std::size_t, std::int64_t, std::int64_t>> narrow_views;
        for (std::int32_t layer = 0; layer < layers_; ++layer) {
            const auto p = "layers." + std::to_string(layer) + ".attn.";
            const auto wq = host_bf16(p + "wq_du.weight"), wr = host_bf16(p + "wr_du.weight");
            const auto gate = host_bf16(p + "gate_attn.weight"), sink = host_bf16(p + "attn_sink_proj.weight");
            const std::array qrg_parts{wq, wr, gate, sink};
            weight_uploads.emplace_back(p + "qrg_sink.weight", queue_host(concat_bf16(qrg_parts, D)));
            for (const auto& part : qrg_parts) mmap_tensors.push_back(part);

            const auto wk = host_bf16(p + "wk_dv.weight"), wv = host_bf16(p + "wv_dv.weight");
            mmap_tensors.push_back(wk);
            mmap_tensors.push_back(wv);
            if (local(layer)) {
                const std::array kv_parts{wk, wv};
                const auto slot = queue_host(concat_bf16(kv_parts, D));
                weight_uploads.emplace_back(p + "wkv_dv.weight", slot);
                narrow_views.emplace_back(p + "wk_dv.weight", slot, 0, static_cast<std::int64_t>(wk.size(0)));
                narrow_views.emplace_back(p + "wv_dv.weight", slot, static_cast<std::int64_t>(wk.size(0)),
                                          static_cast<std::int64_t>(wv.size(0)));
            } else {
                const auto kt = host_bf16(p + "k_sconv.weight_proj"), vt = host_bf16(p + "v_sconv.weight_proj");
                mmap_tensors.push_back(kt);
                mmap_tensors.push_back(vt);
                const std::array k_parts{wk, kt}, v_parts{wv, vt};
                weight_uploads.emplace_back(p + "wk_taps.weight", queue_host(concat_bf16(k_parts, D)));
                weight_uploads.emplace_back(p + "wv_taps.weight", queue_host(concat_bf16(v_parts, D)));
            }

            const auto rel_proj = host_bf16(p + "rel_logits_proj.proj");
            mmap_tensors.push_back(rel_proj);
            const auto width = static_cast<std::int64_t>(rel_proj.size(0));
            const auto extent = static_cast<std::int64_t>(rel_proj.size(1));
            auto rel_t = require(Tensor::empty({extent, width}, DType::BF16, tensor::Device::cpu()));
            const auto rel_src_bytes = require(rel_proj.host_bytes());
            const auto rel_dst_bytes = require(rel_t.host_bytes());
            const auto* rel_src = reinterpret_cast<const std::uint16_t*>(rel_src_bytes.data());
            auto* rel_dst = reinterpret_cast<std::uint16_t*>(rel_dst_bytes.data());
            for (std::int64_t r = 0; r < width; ++r)
                for (std::int64_t c = 0; c < extent; ++c) rel_dst[c * width + r] = rel_src[r * extent + c];
            weight_uploads.emplace_back(p + "rel_logits_proj.proj_t", queue_host(std::move(rel_t)));

            if (layer >= core_start_ && layer < core_end_) {
                for (const auto* stream : STREAMS) {
                    const auto cp = "layers." + std::to_string(layer) + ".controllers." + stream + ".";
                    const auto gain = host_bf16(cp + "gain_weight"), forget = host_bf16(cp + "forget_weight");
                    mmap_tensors.push_back(gain);
                    mmap_tensors.push_back(forget);
                    const auto rows = static_cast<std::int64_t>(gain.size(0));
                    const auto rank = static_cast<std::int64_t>(gain.size(1));
                    auto combined = require(Tensor::empty({rows * 2, rank}, DType::BF16, tensor::Device::cpu()));
                    const auto gain_bytes = require(gain.host_bytes());
                    const auto forget_bytes = require(forget.host_bytes());
                    const auto dst_bytes = require(combined.host_bytes());
                    std::memcpy(dst_bytes.data(), gain_bytes.data(), gain_bytes.size());
                    const auto* forget_src = reinterpret_cast<const std::uint16_t*>(forget_bytes.data());
                    auto* forget_dst = reinterpret_cast<std::uint16_t*>(dst_bytes.data() + gain_bytes.size());
                    const auto count = static_cast<std::size_t>(rows * rank);
                    for (std::size_t idx = 0; idx < count; ++idx)
                        forget_dst[idx] = forget_src[idx] ^ std::uint16_t{0x8000U};
                    weight_uploads.emplace_back(cp + "gain_forget_weight", queue_host(std::move(combined)));
                }
            }
        }
        {
            const auto queries = host_floats(weights, "middle_cycle_cross_pass_queries");
            const auto kv = host_floats(weights, "middle_cycle_cross_pass_kv_queries");
            for (auto layer = core_start_; layer < core_end_; ++layer) {
                const auto j = static_cast<std::size_t>(layer - core_start_);
                std::vector<float> stacked;
                for (const auto* row :
                     {&queries[2 * j * D], &kv[2 * j * D], &kv[(2 * j + 1) * D], &queries[(2 * j + 1) * D]})
                    stacked.insert(stacked.end(), row, row + D);
                weight_uploads.emplace_back("loop_queries." + std::to_string(layer), queue_floats({4, D}, stacked));
            }
        }
        weight_uploads.emplace_back("ones.hidden",
                                    queue_floats({D}, std::vector<float>(static_cast<std::size_t>(D), 1.F)));
        weight_uploads.emplace_back(
            "ones.head", queue_floats({head_width_}, std::vector<float>(static_cast<std::size_t>(head_width_), 1.F)));
        weight_uploads.emplace_back("logit_cap", queue_floats({1}, {logit_cap_}));
        weight_uploads.emplace_back("inverse_logit_cap", queue_floats({1}, {1.F / logit_cap_}));

        struct ExpertUpload {
            std::int32_t layer;
            std::size_t index, values, scales, global;
            Tensor host_values, host_scales, host_global;
        };
        std::vector<ExpertUpload> expert_uploads;
        expert_uploads.reserve(static_cast<std::size_t>(layers_) * 2);
        for (std::int32_t layer = 0; layer < layers_; ++layer) {
            const auto prefix = "layers." + std::to_string(layer) + ".mlp.experts.";
            for (std::size_t index = 0; index < 2; ++index) {
                const std::string projection = index ? "w2" : "w13";
                const auto values = require(weights.tensor(std::string(PREFIX) + prefix + projection + "_weight"));
                const auto scales =
                    require(weights.tensor(std::string(PREFIX) + prefix + projection + "_weight_scale"));
                std::size_t global_index = SIZE_MAX;
                auto host_global = expert_global_scale(weights, prefix + projection, values);
                if (!vq && host_global.defined()) global_index = queue_host(host_global);
                const auto width = index ? intermediate_ : hidden_size();
                const auto rows = index ? hidden_size() : 2 * intermediate_;
                const bool nvfp4 = values.dtype() == DType::U8;
                if (values.dimensions() != 3 || scales.dimensions() != 3 || (!nvfp4 && values.dtype() != DType::E4M3) ||
                    values.size(0) != static_cast<std::size_t>(experts_) ||
                    values.size(1) != static_cast<std::size_t>(rows) ||
                    values.size(2) != static_cast<std::size_t>(width / (nvfp4 ? 2 : 1)) ||
                    (scales.dtype() != DType::U8 && !(nvfp4 && scales.dtype() == DType::E4M3)) ||
                    scales.size(0) != values.size(0) || scales.size(1) != values.size(1) ||
                    scales.size(2) != static_cast<std::size_t>(width / (nvfp4 ? 16 : 32)))
                    throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "Inkling-2 expert geometry or format mismatch"});
                if (vq) {
                    expert_uploads.push_back({layer, index, SIZE_MAX, SIZE_MAX, SIZE_MAX, values, scales, host_global});
                } else {
                    expert_uploads.push_back(
                        {layer, index, queue_host(values), queue_host(scales), global_index, {}, {}, {}});
                    mmap_tensors.push_back(values);
                    mmap_tensors.push_back(scales);
                }
            }
        }
        const auto uploaded = require(Tensor::to_batch(host_sources, device()));
        host_sources.clear();
        host_sources.shrink_to_fit();
        for (const auto& mapped : mmap_tensors) mapped.release_pages(false);
        for (const auto& [name, slot] : weight_uploads) staged_weights[name] = uploaded[slot];
        for (const auto& [name, slot, offset, length] : narrow_views)
            staged_weights[name] = require(uploaded[slot].narrow(0, offset, length));

        const bool stacked = native || vq;
        decltype(experts_weights_) staged_experts(
            stacked ? 0 : static_cast<std::size_t>(layers_),
            std::vector<std::array<ExpertWeight, 2>>(stacked ? 0 : static_cast<std::size_t>(experts_)));
        decltype(stacked_experts_) staged_stacks(stacked ? static_cast<std::size_t>(layers_) : 0);
        ops::Context loading(vq ? tensor::Device::cpu() : device(), false, false, DType::BF16);
        for (const auto& entry : expert_uploads) {
            if (vq) {
                // Decode each NVFP4/MXFP8 bank on the CPU in 64-row chunks, then release its mapped pages.
                // Looped core layers (6..17, 3x passes = 75% compute) use VQ3D; single-pass prelude & tail use VQ4D.
                const bool vq3d = entry.layer >= core_start_ && entry.layer < core_end_;
                const auto fmt = vq3d ? ops::BlockScaledFormat::VQ3D : ops::BlockScaledFormat::VQ4D;
                auto packed_vq = require(ops::pack_vq_expert_weights(entry.host_values, entry.host_scales,
                                                                     entry.host_global, entry.index == 0, fmt));
                entry.host_values.release_pages(false);
                entry.host_scales.release_pages(false);
                if (metal && packed_vq.values.size(1) % 64 == 0 &&
                    (entry.index != 0 || (packed_vq.values.size(1) / 2) % 64 == 0))
                    packed_vq = require(ops::pack_vq_experts_tiled(packed_vq, entry.index == 0));
                staged_stacks[static_cast<std::size_t>(entry.layer)][entry.index] = {
                    require(packed_vq.values.to(device())),
                    require(packed_vq.scales.to(device())),
                    require(packed_vq.global.to(device())),
                    fmt,
                    packed_vq.group_size,
                    require(packed_vq.codebook.to(device()))};
                continue;
            }
            const auto& device_values = uploaded[entry.values];
            const auto& device_scales = uploaded[entry.scales];
            const Tensor global = entry.global == SIZE_MAX ? Tensor{} : uploaded[entry.global];
            if (native) {
                const auto fmt =
                    device_values.dtype() == DType::U8 ? ops::BlockScaledFormat::NVFP4 : ops::BlockScaledFormat::MXFP8;
                staged_stacks[static_cast<std::size_t>(entry.layer)][entry.index] = {device_values, device_scales,
                                                                                     global, fmt, 0};
            } else if (packed) {
                const auto packed_weight = loading.pack_experts(device_values, device_scales, global, entry.index == 0);
                for (std::int64_t expert = 0; expert < experts_; ++expert)
                    staged_experts[static_cast<std::size_t>(entry.layer)][expert][entry.index] = {
                        require(packed_weight.values.select(0, expert)),
                        require(packed_weight.scales.select(0, expert))};
            } else {
                const auto expanded =
                    loading.dequantize_experts(device_values, device_scales, global, entry.index == 0);
                for (std::int64_t expert = 0; expert < experts_; ++expert)
                    staged_experts[static_cast<std::size_t>(entry.layer)][expert][entry.index] = {
                        require(expanded.select(0, expert)), {}};
            }
            if (cpu) {
                device_values.release_pages(false);
                device_scales.release_pages(false);
            }
        }
        if (!native) loading.synchronize();
        auto context = make_context();
        context_->synchronize();
        context_ = std::move(context);
        // vq3d-compact uses uniform Q4-g32-MSE (F16 scales) for embed, unembed, and attention projections while keeping
        // routers and small tensors in BF16; CPU and Metal otherwise run dense projections as row-scaled INT8.
        decltype(packed_) staged_packed;
        ops::PackedWeight staged_embed_q4{};
        if (vq) {
            for (const auto& [name, tensor] : staged_weights) {
                if (tensor.dimensions() != 2 || tensor.dtype() != DType::BF16) continue;
                if (name == "embed.weight") {
                    auto host_t = tensor.is_host_accessible() ? tensor : require(tensor.to(tensor::Device::cpu()));
                    auto p = pack_q4_mse(host_t, 32);
                    if (device().kind == tensor::DeviceKind::CUDA)
                        staged_embed_q4 = {
                            require(p.values.to(device())), require(p.scales.to(device())), {}, 4, p.group_size};
                    else
                        staged_embed_q4 = std::move(p);
                } else if (q4_dense_projection(name)) {
                    auto host_t = tensor.is_host_accessible() ? tensor : require(tensor.to(tensor::Device::cpu()));
                    auto p = pack_q4_mse(host_t, 32);
                    staged_packed[name] = {
                        require(p.values.to(device())), require(p.scales.to(device())), {}, 4, p.group_size};
                }
            }
            bind_local_kv_packed(staged_weights, staged_packed);
            for (auto it = staged_weights.begin(); it != staged_weights.end();) {
                if ((staged_embed_q4.values.defined() && it->first == "embed.weight") ||
                    (staged_packed.contains(it->first) && !it->first.ends_with("rel_logits_proj.proj_t")))
                    it = staged_weights.erase(it);
                else
                    ++it;
            }
        } else if (cpu || metal) {
            for (const auto& [name, tensor] : staged_weights)
                if (tensor.dimensions() == 2 && tensor.dtype() == DType::BF16 && cpu_projection(name)) {
                    auto host_t = tensor.is_host_accessible() ? tensor : require(tensor.to(tensor::Device::cpu()));
                    auto p = require(ops::pack_rows_int8(host_t));
                    staged_packed[name] = {
                        require(p.values.to(device())), require(p.scales.to(device())), {}, 8, p.group_size};
                }
            bind_local_kv_packed(staged_weights, staged_packed);
            if (metal) {
                for (auto it = staged_weights.begin(); it != staged_weights.end();) {
                    if (staged_packed.contains(it->first) && !it->first.ends_with("rel_logits_proj.proj_t"))
                        it = staged_weights.erase(it);
                    else
                        ++it;
                }
            }
        }
        weights_ = std::move(staged_weights);
        packed_ = std::move(staged_packed);
        embed_q4_ = std::move(staged_embed_q4);
        experts_weights_ = std::move(staged_experts);
        stacked_experts_ = std::move(staged_stacks);
        bind_runtime_weights();
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}

auto Inkling2Impl::preparation_ns() const noexcept -> std::uint64_t { return context_->preparation_ns(); }
auto Inkling2Impl::release_model_workspaces() -> void {
    embed_staging_ = {};
    context_->release_workspaces();
}
auto Inkling2Impl::trim_model_workspaces() -> void {
    context_->synchronize();
    embed_staging_ = {};
    context_->clear_replays();
    context_->trim_workspaces();
}
auto Inkling2Impl::accelerator() const -> std::string_view { return context_->accelerator(); }
auto Inkling2Impl::supports_device_tokens() const -> bool {
    if (embed_q4_.values.defined() && embed_q4_.values.is_host_accessible()) return false;
    const auto& profile = device().profile();
    return profile.embedding && profile.supports(tensor::TokenSelection::CHAINED_DEVICE);
}

auto Inkling2Impl::cache_capacities(std::size_t capacity) const -> std::pair<std::size_t, std::size_t> {
    const auto global = std::min(max_positions(), ((capacity + 255) / 256) * 256);
    const auto local_cap = ring_caches(device()) && window_ > 0
                               ? std::min(global, static_cast<std::size_t>(window_) + RING_SPARE_ROWS)
                               : global;
    return {global, local_cap};
}

auto Inkling2Impl::create_state(std::size_t capacity) -> Result<std::unique_ptr<LanguageModelState>> {
    try {
        if (!capacity || capacity > max_positions())
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 state capacity"});
        auto state = std::make_unique<Inkling2State>();
        state->capacity = capacity;
        const auto [global_cap, local_cap] = cache_capacities(capacity);
        state->local_capacity = local_cap;
        const auto kv = static_cast<std::int64_t>(key_heads_) * head_width_;
        const auto zeros = [&](std::vector<std::int64_t> shape) {
            return require(Tensor::zeros(std::move(shape), DType::BF16, device()));
        };
        const auto cache_dtype = require(kv_cache_dtype(capacity));
        const bool vq3d_cache = cache_dtype == DType::U8 && kv_cache_precision() == core::KVCachePrecision::VQ3D;
        const auto cache_width =
            cache_dtype == DType::U8 ? (vq3d_cache ? static_cast<std::int64_t>(key_heads_) * 44 : kv / 4) : kv;
        const auto make_cache = [&](std::size_t cap) {
            return require(Tensor::zeros({1, static_cast<std::int64_t>(cap), cache_width}, cache_dtype, device()));
        };
        const auto make_scales = [&](std::size_t cap) {
            if (cache_dtype == DType::I8)
                return require(Tensor::zeros({static_cast<std::int64_t>(cap), kv / std::gcd(32, head_width_)},
                                             DType::F32, device()));
            if (cache_dtype == DType::U8)
                return require(Tensor::zeros({static_cast<std::int64_t>(cap), kv / 64}, DType::F16, device()));
            return Tensor{};
        };
        for (const auto layer : schedule()) {
            const auto cap = local(layer) ? local_cap : global_cap;
            state->visits.push_back({make_cache(cap), make_cache(cap), zeros({1, CONV_WIDTH, kv}),
                                     zeros({1, CONV_WIDTH, kv}), zeros({1, CONV_WIDTH, hidden_size()}),
                                     zeros({1, CONV_WIDTH, hidden_size()}), make_scales(cap), make_scales(cap)});
        }
        if (draft_head_) allocate_draft_caches(*state, global_cap);
        return state;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Inkling2Impl::grow_state(LanguageModelState& base, std::size_t capacity) -> Result<void> {
    if (device().kind != tensor::DeviceKind::A_GPU && device().kind != tensor::DeviceKind::CPU)
        return CausalLanguageModel::grow_state(base, capacity);
    auto* state = dynamic_cast<Inkling2State*>(&base);
    if (!state || !state->capacity || state->position > state->capacity || capacity < state->capacity ||
        capacity > max_positions())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 cache growth"});
    if (capacity == state->capacity) return {};
    try {
        const auto [global_cap, local_cap] = cache_capacities(capacity);
        const auto layers = schedule();
        const auto enlarge = [&](const Tensor& cache, std::int64_t axis, std::size_t rows) {
            if (!cache.defined()) return Tensor{};
            auto shape = std::vector(cache.shape().begin(), cache.shape().end());
            shape[axis] = static_cast<std::int64_t>(rows);
            auto expanded = require(Tensor::zeros(std::move(shape), cache.dtype(), device()));
            const auto old_rows = static_cast<std::int64_t>(cache.size(axis));
            const auto valid = static_cast<std::int64_t>(std::min(state->position, cache.size(axis)));
            const auto width = static_cast<std::int64_t>(cache.size(-1));
            if (valid) {
                const auto flat = require(cache.reshape({old_rows, width}));
                auto prefix = require(flat.narrow(0, 0, valid));
                if (axis == 1) prefix = require(prefix.reshape({1, valid, width}));
                context_->copy_slice_(expanded, prefix, axis, 0);
            }
            return expanded;
        };
        for (std::size_t index = 0; index < layers.size(); ++index) {
            auto& visit = state->visits[index];
            const auto cap = local(layers[index]) ? local_cap : global_cap;
            if (visit.key.size(1) >= cap) continue;
            auto key = enlarge(visit.key, 1, cap);
            auto value = enlarge(visit.value, 1, cap);
            auto key_scales = enlarge(visit.key_scales, 0, cap);
            auto value_scales = enlarge(visit.value_scales, 0, cap);
            // Once a local cache wraps, its size is fixed. Release old storage one visit at a time.
            context_->synchronize();
            visit.key = std::move(key);
            visit.value = std::move(value);
            visit.key_scales = std::move(key_scales);
            visit.value_scales = std::move(value_scales);
        }
        for (std::size_t index = 0; index < state->draft_keys.size(); ++index) {
            const auto draft_cap = global_cap + DRAFT_BLOCK;
            if (state->draft_keys[index].size(1) >= draft_cap) continue;
            auto key = enlarge(state->draft_keys[index], 1, draft_cap);
            auto value = enlarge(state->draft_values[index], 1, draft_cap);
            context_->synchronize();
            state->draft_keys[index] = std::move(key);
            state->draft_values[index] = std::move(value);
        }
        state->local_capacity = local_cap;
        state->capacity = capacity;
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Inkling2State::attach_embeddings(std::vector<EmbeddingSpan> spans) -> Result<void> {
    for (const auto& span : spans)
        if (!span.embeddings.defined() || span.embeddings.dimensions() != 3 || span.embeddings.size(0) != 1 ||
            span.position + span.embeddings.size(1) > capacity)
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 embedding span"});
    images = std::move(spans);
    return {};
}

auto Inkling2Impl::rewind(LanguageModelState& base, std::size_t position) -> Result<void> {
    auto* state = dynamic_cast<Inkling2State*>(&base);
    if (!state || !state->capacity || state->position > state->capacity || position > state->position)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 state rewind"});
    if (position == state->position) return {};
    if (!retains_local_history(*state, position, window_))
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Inkling-2 rewind would need overwritten local KV"});
    const auto conv_count = state->visits.size() * 4;
    const auto marked = std::ranges::find_if(state->rewind_points, [&](const auto& point) {
        return point.position == position && point.convs.size() == conv_count;
    });
    const bool has_marked = position != 0 && marked != state->rewind_points.end();
    const bool verified = position != 0 && !has_marked && !state->verify_convs.empty() &&
                          position >= state->verify_position && position <= state->verify_end;
    if (position != 0 && !has_marked && !verified)
        return std::unexpected(Error{ErrorCode::UNSUPPORTED,
                                     "Inkling-2 rewinds only to the initial state, its marked rewind point or "
                                     "inside the last CPU verification block"});
    try {
        // Required KV rows are still resident; only the short-convolution rings need restoring.
        if (position == 0 || (!has_marked && device().kind == tensor::DeviceKind::A_GPU)) context_->synchronize();
        std::size_t index = 0;
        for (auto& visit : state->visits) {
            std::size_t slot = 0;
            for (auto* cache : {&visit.key_conv, &visit.value_conv, &visit.attention_conv, &visit.mlp_conv}) {
                if (position == 0) {
                    require(cache->zero_());
                } else if (has_marked) {
                    context_->copy_slice_(*cache, marked->convs[index], 1, 0);
                } else {
                    // Rings hold raw convolution inputs at slot position % W: restore the block-start ring, then
                    // write back the last accepted inputs recorded during verification.
                    const auto snapshot = require(state->verify_convs[index].host_bytes());
                    auto destination = require(cache->host_bytes());
                    std::memcpy(destination.data(), snapshot.data(), destination.size());
                    const auto row_bytes = destination.size() / CONV_WIDTH;
                    const auto count = std::min<std::size_t>(CONV_WIDTH, position - state->verify_position);
                    const auto source = require(visit.rewind_inputs[slot].host_bytes());
                    for (auto absolute = position - count; absolute < position; ++absolute)
                        std::memcpy(destination.data() + (absolute % CONV_WIDTH) * row_bytes,
                                    source.data() + (absolute - state->verify_position) * row_bytes, row_bytes);
                }
                ++index;
                ++slot;
            }
        }
        if (has_marked) context_->synchronize();
        std::erase_if(state->rewind_points, [&](const auto& point) { return point.position > position; });
        // Later steps overwrite rows after `position`; only the accepted part of the block stays valid.
        if (position < state->verify_position) state->verify_convs.clear();
        if (position == 0 || position - 1 < state->draft_markov_start) state->draft_markov = {};
        state->verify_end = std::min(state->verify_end, position);
        state->position = position;
        std::erase_if(state->images, [&](const EmbeddingSpan& span) { return span.position >= position; });
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}

auto Inkling2Impl::mark_rewind_point(LanguageModelState& base) -> Result<void> {
    auto* state = dynamic_cast<Inkling2State*>(&base);
    if (!state) return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 state"});
    if (!state->position) return {};
    try {
        auto found = std::ranges::find_if(state->rewind_points,
                                          [&](const auto& point) { return point.position == state->position; });
        Inkling2State::RewindPoint* target = nullptr;
        if (found != state->rewind_points.end()) {
            target = &*found;
        } else {
            constexpr std::size_t MAX_REWIND_POINTS = 8;
            if (state->rewind_points.size() >= MAX_REWIND_POINTS) {
                auto victim = std::ranges::find_if(state->rewind_points, [&](const auto& point) {
                    return !retains_local_history(*state, point.position, window_);
                });
                if (victim == state->rewind_points.end()) victim = state->rewind_points.begin();
                auto recycled = std::move(*victim);
                state->rewind_points.erase(victim);
                state->rewind_points.push_back(std::move(recycled));
            } else {
                state->rewind_points.emplace_back();
            }
            target = &state->rewind_points.back();
            target->position = state->position;
        }
        target->convs.resize(state->visits.size() * 4);
        std::size_t index = 0;
        for (auto& visit : state->visits)
            for (auto* cache : {&visit.key_conv, &visit.value_conv, &visit.attention_conv, &visit.mlp_conv}) {
                auto& saved = target->convs[index++];
                if (!saved.defined() || !std::ranges::equal(saved.shape(), cache->shape()) ||
                    saved.dtype() != cache->dtype() || saved.device() != device())
                    saved =
                        require(Tensor::zeros(std::vector<std::int64_t>(cache->shape().begin(), cache->shape().end()),
                                              cache->dtype(), device()));
                context_->copy_slice_(saved, *cache, 1, 0);
            }
        if (device().kind != tensor::DeviceKind::CUDA) context_->synchronize();
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Inkling2Impl::rewind_floor(const LanguageModelState& base, std::size_t position) const -> std::size_t {
    const auto* state = dynamic_cast<const Inkling2State*>(&base);
    if (!state || position >= state->position) return position;
    if (!state->verify_convs.empty() && position >= state->verify_position && position <= state->verify_end)
        return position;
    std::size_t best = 0;
    for (const auto& point : state->rewind_points)
        if (point.position <= position && point.position > best &&
            retains_local_history(*state, point.position, window_))
            best = point.position;
    return best;
}

auto Inkling2Impl::snapshot_verification(Inkling2State& state) -> void {
    if (device().kind == tensor::DeviceKind::A_GPU) context_->synchronize();
    const bool allocate = state.verify_convs.empty();
    std::size_t index = 0;
    for (auto& visit : state.visits)
        for (auto* cache : {&visit.key_conv, &visit.value_conv, &visit.attention_conv, &visit.mlp_conv}) {
            if (allocate)
                state.verify_convs.push_back(
                    require(Tensor::empty(std::vector<std::int64_t>(cache->shape().begin(), cache->shape().end()),
                                          cache->dtype(), device())));
            const auto source = require(cache->host_bytes());
            std::memcpy(require(state.verify_convs[index++].host_bytes()).data(), source.data(), source.size());
        }
    state.verify_position = state.verify_end = state.position;
}

auto Inkling2Impl::save_convolution_input(Tensor& saved, const Tensor& input) -> void {
    if (!saved.defined() || !std::ranges::equal(saved.shape(), input.shape()) || saved.dtype() != input.dtype())
        saved =
            require(Tensor::empty(std::vector(input.shape().begin(), input.shape().end()), input.dtype(), device()));
    context_->copy_slice_(saved, input, 0, 0);
}

auto Inkling2Impl::bind_local_kv_packed(const std::map<std::string, Tensor, std::less<>>& weights,
                                        std::map<std::string, ops::PackedWeight, std::less<>>& packed) const -> void {
    for (std::int32_t layer = 0; layer < layers_; ++layer) {
        if (!local(layer)) continue;
        const auto p = "layers." + std::to_string(layer) + ".attn.";
        const auto combined = packed.find(p + "wkv_dv.weight");
        const auto wk = weights.find(p + "wk_dv.weight");
        const auto wv = weights.find(p + "wv_dv.weight");
        if (combined == packed.end() || wk == weights.end() || wv == weights.end() || wk->second.dimensions() != 2 ||
            wv->second.dimensions() != 2 || wk->second.size(0) + wv->second.size(0) != combined->second.values.size(0))
            throw ops::Failure({ErrorCode::INVALID_MANIFEST, "incomplete Inkling-2 local K/V packed weights"});
        const auto k_rows = static_cast<std::int64_t>(wk->second.size(0));
        const auto v_rows = static_cast<std::int64_t>(wv->second.size(0));
        packed.insert_or_assign(p + "wk_dv.weight", narrow_packed(combined->second, 0, k_rows));
        packed.insert_or_assign(p + "wv_dv.weight", narrow_packed(combined->second, k_rows, v_rows));
    }
}

auto Inkling2Impl::convolve(const Tensor& input, Tensor& state, const Tensor& weight, const Tensor& taps,
                            const Tensor& conv_slot, const Tensor& tail_slots, float scale, const Tensor& residual,
                            std::optional<DType> output_dtype, Tensor* saved_input, bool fuse_single_update) -> Tensor {
    if (saved_input) save_convolution_input(*saved_input, input);
    auto& context = *context_;
    const auto T = static_cast<std::int64_t>(input.size(0));
    const auto C = static_cast<std::int64_t>(input.size(1));
    // A U64 state is a table of per-request rings (batched decode), always updated in place.
    const bool table = state.dtype() == DType::U64;
    const bool fused_update = table || (fuse_single_update && T == 1);
    auto output = context.short_convolution(input, table ? state : require(state.reshape({CONV_WIDTH, C})), weight,
                                            taps, conv_slot, scale, residual, output_dtype, fused_update);
    if (!fused_update) {
        if (T == 1) {
            context.scatter_unique_(state, require(input.reshape({1, 1, C})), conv_slot);
        } else {
            const auto K = std::min<std::int64_t>(T, CONV_WIDTH);
            const auto tail = K == T ? input : require(input.narrow(0, T - K, K));
            context.scatter_unique_(state, require(tail.reshape({1, K, C})), tail_slots);
        }
    }
    return output;
}

auto Inkling2Impl::attention(std::int32_t layer, const std::array<Tensor, 3>& inputs, Inkling2Visit& cache,
                             const Tensor& positions, const Tensor& local_positions, const Tensor& conv_slot,
                             const Tensor& tail_slots) -> Tensor {
    auto& context = *context_;
    const auto& lw = layer_weights_[static_cast<std::size_t>(layer)];
    const bool is_local = lw.is_local;
    const auto T = static_cast<std::int64_t>(inputs[0].size(0));
    const auto kv = static_cast<std::int64_t>(key_heads_) * head_width_;
    const auto q_width = static_cast<std::int64_t>(heads_) * head_width_;
    const auto extent = lw.rel_extent;
    const auto width = lw.rel_width;
    const auto r_width = static_cast<std::int64_t>(heads_) * width;
    const bool split_prefill = device().kind == tensor::DeviceKind::A_GPU && T >= 16;
    Tensor q, r, gate, sink, k, v, k_taps, v_taps;
    if (split_prefill) {
        q = project_bf16(inputs[0], lw.wq);
        r = project_bf16(inputs[0], lw.wr);
        gate = project_bf16(inputs[0], lw.wgate);
        sink = project_bf16(inputs[0], lw.wsink);
        if (is_local) {
            k = project_bf16(inputs[1], lw.wk_dv);
            v = project_bf16(inputs[2], lw.wv_dv);
        } else {
            k = project_bf16(inputs[1], lw.wk_only);
            k_taps = project_bf16(inputs[1], lw.wtaps_k);
            v = project_bf16(inputs[2], lw.wv_only);
            v_taps = project_bf16(inputs[2], lw.wtaps_v);
        }
    } else {
        const auto split_cols = [&](const Tensor& tensor, std::int64_t offset, std::int64_t count) {
            if (T == 1)
                return require(
                    require(
                        require(tensor.reshape({static_cast<std::int64_t>(tensor.size(1))})).narrow(0, offset, count))
                        .reshape({1, count}));
            return context.slice(tensor, 1, offset, count);
        };
        const auto qrg_sink = project_bf16(inputs[0], lw.qrg_sink);
        q = split_cols(qrg_sink, 0, q_width);
        r = split_cols(qrg_sink, q_width, r_width);
        gate = split_cols(qrg_sink, q_width + r_width, q_width);
        sink = split_cols(qrg_sink, q_width * 2 + r_width, heads_);
        if (is_local) {
            if (inputs[1].storage_identity() == inputs[2].storage_identity() &&
                inputs[1].storage_offset() == inputs[2].storage_offset()) {
                const auto kv_proj = project_bf16(inputs[1], lw.wkv_dv);
                k = split_cols(kv_proj, 0, kv);
                v = split_cols(kv_proj, kv, kv);
            } else {
                k = project_bf16(inputs[1], lw.wk_dv);
                v = project_bf16(inputs[2], lw.wv_dv);
            }
        } else {
            const auto k_proj = project_bf16(inputs[1], lw.wk_taps);
            const auto v_proj = project_bf16(inputs[2], lw.wv_taps);
            k = split_cols(k_proj, 0, kv);
            k_taps = split_cols(k_proj, kv, static_cast<std::int64_t>(k_proj.size(1)) - kv);
            v = split_cols(v_proj, 0, kv);
            v_taps = split_cols(v_proj, kv, static_cast<std::int64_t>(v_proj.size(1)) - kv);
        }
    }
    const auto plain = 1.F / std::sqrt(static_cast<float>(CONV_WIDTH + 1));
    const auto dynamic = 1.F / std::sqrt(static_cast<float>(2 * CONV_WIDTH + 1));
    const auto conv_scale = is_local ? plain : dynamic;
    const bool fuse_kv_conv = device().kind == tensor::DeviceKind::CUDA || device().kind == tensor::DeviceKind::A_GPU;
    k = convolve(k, cache.key_conv, lw.k_sconv, k_taps, conv_slot, tail_slots, conv_scale, {}, {},
                 cache.record_rewind ? &cache.rewind_inputs[0] : nullptr, fuse_kv_conv);
    v = convolve(v, cache.value_conv, lw.v_sconv, v_taps, conv_slot, tail_slots, conv_scale, {}, {},
                 cache.record_rewind ? &cache.rewind_inputs[1] : nullptr, fuse_kv_conv);
    q = context.l2_clip(context.reshape(q, {T, heads_, head_width_}), lw.q_l2_clip, qk_clip_);
    const bool vq_kv = cache.key.dtype() == DType::U8 || cache.table_kv_mode >= 2;
    const bool fuse_kv_norm =
        cache.key_scales.defined() &&
        ((cache.key.dtype() == DType::I8 && device().kind == tensor::DeviceKind::A_GPU && head_width_ <= 256 &&
          head_width_ % 32 == 0 && (kv / static_cast<std::int64_t>(cache.key_scales.size(1))) == 32) ||
         (vq_kv && (device().kind == tensor::DeviceKind::CUDA || device().kind == tensor::DeviceKind::A_GPU) &&
          head_width_ == 128));
    if (!fuse_kv_norm) {
        k = context.l2_clip(context.reshape(k, {T, key_heads_, head_width_}), {}, qk_clip_);
        v = context.rms_norm(context.reshape(v, {T, key_heads_, head_width_}), runtime_.ones_head, EPSILON);
    }
    r = context.l2_clip(context.reshape(r, {T, heads_, width}), lw.rel_l2_clip, relative_clip_);
    const auto relative =
        context.reshape(project_bf16(context.reshape(r, {T * heads_, width}), lw.rel_proj_t), {T, heads_, extent});
    const auto& write_pos = (is_local && local_positions.defined()) ? local_positions : positions;
    const bool table = cache.table_rows > 0;
    if (cache.key_scales.defined()) {
        if (fuse_kv_norm) {
            context.quantize_cache_(cache.key, cache.key_scales, context.reshape(k, {T, key_heads_, head_width_}),
                                    write_pos, ops::Context::CacheNorm::L2_CLIP, qk_clip_, cache.table_kv_mode);
            context.quantize_cache_(cache.value, cache.value_scales, context.reshape(v, {T, key_heads_, head_width_}),
                                    write_pos, ops::Context::CacheNorm::RMS_NORM, EPSILON, cache.table_kv_mode);
        } else {
            context.quantize_cache_(cache.key, cache.key_scales, k, write_pos, ops::Context::CacheNorm::NONE, 0.F,
                                    cache.table_kv_mode);
            context.quantize_cache_(cache.value, cache.value_scales, v, write_pos, ops::Context::CacheNorm::NONE, 0.F,
                                    cache.table_kv_mode);
        }
    } else if (table) {
        context.scatter_kv_batched_(cache.key, cache.value, context.reshape(k, {1, T, kv}),
                                    context.reshape(v, {1, T, kv}), write_pos, cache.table_rows);
    } else {
        auto k_store = require(k.reshape({1, T, kv}));
        auto v_store = require(v.reshape({1, T, kv}));
        const bool direct_bf16 =
            cache.key.dtype() == DType::BF16 && k_store.dtype() == DType::F32 &&
            (device().kind == tensor::DeviceKind::CPU || device().kind == tensor::DeviceKind::A_GPU);
        if (!direct_bf16 && k_store.dtype() != cache.key.dtype()) k_store = context.cast(k_store, cache.key.dtype());
        if (!direct_bf16 && v_store.dtype() != cache.value.dtype())
            v_store = context.cast(v_store, cache.value.dtype());
        context.scatter_unique_(cache.key, k_store, write_pos);
        context.scatter_unique_(cache.value, v_store, write_pos);
    }
    const auto capacity = static_cast<std::int64_t>(table ? 0 : cache.key.size(1));
    const auto key_cols = static_cast<std::int64_t>(table ? 0 : cache.key.size(2));
    const auto val_cols = static_cast<std::int64_t>(table ? 0 : cache.value.size(2));
    const auto output = context.relative_attention(
        context.reshape(q, {T, heads_ * head_width_}),
        table ? cache.key : require(cache.key.reshape({capacity, key_cols})),
        table ? cache.value : require(cache.value.reshape({capacity, val_cols})), relative, sink, gate,
        {.heads = heads_,
         .key_heads = key_heads_,
         .start = 0,
         .window = is_local ? window_ : 0,
         .extent = extent,
         .log_alpha = is_local ? 0.F : log_alpha_,
         .log_floor = is_local ? 0.F : log_floor_,
         .ring_mode = is_local && local_positions.defined(),
         .cache_rows = cache.table_rows,
         .kv_mode = cache.table_kv_mode},
        positions, cache.key_scales, cache.value_scales);
    return project_bf16(output, lw.wo_ud);
}

auto Inkling2Impl::blend(std::int32_t layer, std::size_t stream_index, const Tensor& destination, const Tensor& message,
                         const Tensor& norm) -> Tensor {
    auto& context = *context_;
    const auto& ctrl = layer_weights_[static_cast<std::size_t>(layer)].controllers[stream_index];
    const auto pair = context.blend_prologue(destination, message, EPSILON, DType::BF16);
    const auto hidden = project_bf16(pair, ctrl.down);
    const auto gain_forget = project_bf16(hidden, ctrl.gain_forget);
    return context.blend_epilogue(destination, message, gain_forget, norm, EPSILON, DType::BF16);
}

auto Inkling2Impl::moe(std::int32_t layer, const Tensor& input) -> Tensor {
    auto& context = *context_;
    const auto& lw = layer_weights_[static_cast<std::size_t>(layer)];
    const auto router_raw = project_bf16(input, lw.router_gate);
    // Routing stays on the GPU: no host sync, uploads or per-expert launches. Decode reads each routed expert's
    // rows once per token; larger batches group rows by expert inside the projections.
    if (!stacked_experts_.empty()) {
        const auto routes = context.route_experts(router_raw, lw.gate_bias_device, experts_per_token_, route_scale_);
        const auto& [gate_up, down] = stacked_experts_[static_cast<std::size_t>(layer)];
        const auto activated = context.expert_silu(input, gate_up.block_scaled(), routes, gate_cap_, up_cap_);
        return context.expert_linear(activated, down.block_scaled(), routes, DType::BF16);
    }
    const auto routes = route_on_host(layer, router_raw);
    if (device().kind == tensor::DeviceKind::CPU)
        if (auto fused = moe_cpu_fused(layer, input, routes)) return *std::move(fused);
    return moe_per_expert(layer, input, routes);
}

auto Inkling2Impl::route_on_host(std::int32_t layer, const Tensor& router_logits) -> HostRoutes {
    const auto& lw = layer_weights_[static_cast<std::size_t>(layer)];
    const auto T = static_cast<std::int64_t>(router_logits.size(0));
    const auto router = context_->cast(router_logits, DType::F32);
    const auto logits = require(router.to(tensor::Device::cpu()));
    const auto scores_data = require(logits.data<float>());
    const auto bias_data = require(lw.gate_bias_host.data<float>());
    HostRoutes result;
    result.by_expert.resize(static_cast<std::size_t>(experts_));
    std::vector<float> scores(static_cast<std::size_t>(experts_));
    std::vector<std::int32_t> order(static_cast<std::size_t>(experts_));
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int32_t e = 0; e < experts_; ++e) scores[e] = 1.F / (1.F + std::exp(-scores_data[t * experts_ + e]));
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + experts_per_token_, order.end(),
                          [&](auto a, auto b) { return scores[a] + bias_data[a] > scores[b] + bias_data[b]; });
        float total = 0;
        for (std::int32_t slot = 0; slot < experts_per_token_; ++slot) total += scores[order[slot]];
        for (std::int32_t slot = 0; slot < experts_per_token_; ++slot)
            result.by_expert[order[slot]].emplace_back(static_cast<std::int32_t>(t),
                                                       scores[order[slot]] / (total + 1e-20F) * route_scale_);
    }
    result.tokens.reserve(static_cast<std::size_t>(T * experts_per_token_));
    result.scales.reserve(result.tokens.capacity());
    for (const auto& route : result.by_expert)
        for (const auto& [token, scale] : route) {
            result.tokens.push_back(token);
            result.scales.push_back(scale);
        }
    return result;
}

auto Inkling2Impl::moe_cpu_fused(std::int32_t layer, const Tensor& input, const HostRoutes& routes)
    -> std::optional<Tensor> {
    const auto& experts = experts_weights_[static_cast<std::size_t>(layer)];
    const auto T = static_cast<std::int64_t>(input.size(0));
    const auto row_int8 = [](const ExpertWeight& weight) {
        return weight.values.dtype() == DType::U8 && weight.values.dimensions() == 2 && weight.values.is_contiguous() &&
               weight.values.is_host_accessible() && weight.scales.defined() && weight.scales.dtype() == DType::F32 &&
               weight.scales.numel() == weight.values.size(0) && !weight.global.defined();
    };
    std::vector<ops::cpu::ExpertRows> chosen;
    std::vector<ops::cpu::RoutedExpert> batches;
    std::int64_t intermediate = 0;
    std::size_t batch_offset = 0;
    for (std::int32_t e = 0; e < experts_; ++e) {
        const auto& route = routes.by_expert[e];
        if (route.empty()) continue;
        const auto& gate_up = experts[e][0];
        const auto& down = experts[e][1];
        if (!row_int8(gate_up) || !row_int8(down) || gate_up.values.size(1) != hidden_size() ||
            down.values.size(0) != hidden_size() || gate_up.values.size(0) != 2 * down.values.size(1))
            return std::nullopt;
        intermediate = static_cast<std::int64_t>(down.values.size(1));
        chosen.push_back({reinterpret_cast<const std::int8_t*>(require(gate_up.values.data<std::uint8_t>()).data()),
                          require(gate_up.scales.data<float>()).data(),
                          reinterpret_cast<const std::int8_t*>(require(down.values.data<std::uint8_t>()).data()),
                          require(down.scales.data<float>()).data(), route.front().second});
        batches.push_back({chosen.back(), std::span(routes.tokens).subspan(batch_offset, route.size()),
                           std::span(routes.scales).subspan(batch_offset, route.size())});
        batch_offset += route.size();
    }
    const auto values = require(context_->cast(input, DType::F32).to(tensor::Device::cpu()));
    auto result = require(Tensor::empty({T, hidden_size()}, DType::F32, device()));
    if (T == 1)
        require(ops::cpu::expert_decode(require(values.data<float>()).data(), chosen, hidden_size(), intermediate,
                                        gate_cap_, up_cap_, require(result.data<float>()).data()));
    else
        require(ops::cpu::expert_prefill(require(values.data<float>()).data(), T, batches, hidden_size(), intermediate,
                                         gate_cap_, up_cap_, require(result.data<float>()).data()));
    return context_->cast(result, DType::BF16);
}

auto Inkling2Impl::moe_per_expert(std::int32_t layer, const Tensor& input, const HostRoutes& routes) -> Tensor {
    auto& context = *context_;
    const auto& experts = experts_weights_[static_cast<std::size_t>(layer)];
    const auto T = static_cast<std::int64_t>(input.size(0));
    const auto count = static_cast<std::int64_t>(routes.scales.size());
    const auto row_weights = require(Tensor::from_host({count}, std::span<const float>(routes.scales), device()));
    const auto indices =
        T == 1 ? Tensor{} : require(Tensor::from_host({count}, std::span<const std::int32_t>(routes.tokens), device()));
    auto output = T == 1 ? Tensor{} : require(Tensor::zeros({1, T, hidden_size()}, DType::F32, device()));
    const auto native = [](const ExpertWeight& weight) {
        return weight.values.dtype() == DType::E4M3 || weight.scales.dtype() == DType::E4M3 ||
               weight.scales.dtype() == DType::U8;
    };
    const auto project = [&](const Tensor& rows, const ExpertWeight& weight) {
        if (native(weight)) return context.block_scaled_linear(rows, weight.block_scaled());
        if (!weight.scales.defined()) return context.linear(rows, weight.values, {}, true);
        const auto activation = device().kind == tensor::DeviceKind::CPU ? context.cast(rows, DType::F32) : rows;
        return context.cast(context.packed_linear(activation, weight.values, weight.scales, 8,
                                                  static_cast<std::int32_t>(weight.values.size(1))),
                            DType::BF16);
    };
    std::int64_t offset = 0;
    for (std::int32_t e = 0; e < experts_; ++e) {
        const auto& route = routes.by_expert[e];
        if (route.empty()) continue;
        const auto n = static_cast<std::int64_t>(route.size());
        const auto index = T == 1 ? Tensor{} : require(indices.narrow(0, offset, n));
        const auto rows = T == 1 ? input : context.gather(input, index, 0);
        const auto routing = require(row_weights.narrow(0, offset, n));
        const auto& gate_up = experts[e][0];
        const auto activated =
            native(gate_up) ? context.block_scaled_silu(rows, gate_up.block_scaled(), routing, gate_cap_, up_cap_)
                            : context.silu_gate(project(rows, gate_up), gate_cap_, up_cap_, routing);
        const auto projected = context.cast(project(activated, experts[e][1]), DType::F32);
        offset += n;
        if (T == 1) {
            if (!output.defined())
                output = context.reshape(projected, {1, 1, hidden_size()});
            else
                context.add_(output, context.reshape(projected, {1, 1, hidden_size()}));
            continue;
        }
        const auto sum =
            context.add(context.gather(output, index, 1), context.reshape(projected, {1, n, hidden_size()}));
        context.scatter_unique_(output, sum, index);
    }
    return context.cast(context.reshape(output, {T, hidden_size()}), DType::BF16);
}

auto Inkling2Impl::visit(std::int32_t layer, Stream stream, Inkling2Visit& cache, const Tensor& positions,
                         const Tensor& local_positions, const Tensor& conv_slot, const Tensor& tail_slots,
                         std::span<const Tensor> bank) -> Stream {
    auto& context = *context_;
    const auto& lw = layer_weights_[static_cast<std::size_t>(layer)];
    const bool is_local = lw.is_local;
    const auto row = [&](const Tensor& stacked, std::int64_t index) { return require(stacked.select(0, index)); };
    Tensor messages;
    if (!bank.empty()) messages = context.residual_mix(bank, lw.loop_query, EPSILON);
    const auto prepare = [&](const Tensor& destination, std::size_t stream_index, const Tensor& norm) {
        if (messages.defined())
            return blend(layer, stream_index, destination, row(messages, static_cast<std::int64_t>(stream_index)),
                         norm);
        return context.rms_norm(destination, norm, EPSILON, DType::BF16);
    };
    std::array<Tensor, 3> inputs;
    if (layer == 0) {
        inputs.fill(context.rms_norm(stream.partial, lw.attn_norms[0], EPSILON));
    } else {
        BlockList sources = stream.blocks;
        sources.push_back(stream.partial);
        const auto destinations = context.residual_mix(sources.span(), lw.attn_query, EPSILON);
        const auto count = static_cast<std::int64_t>(destinations.size(0));
        for (std::size_t s = 0; s < 3; ++s)
            // Local layers share one input unless loop messages make the q/k/v streams differ.
            inputs[s] =
                is_local && s && !messages.defined()
                    ? inputs[0]
                    : prepare(row(destinations, count == 1 ? 0 : static_cast<std::int64_t>(s)), s, lw.attn_norms[s]);
    }
    const auto attended = attention(layer, inputs, cache, positions, local_positions, conv_slot, tail_slots);
    const auto plain = 1.F / std::sqrt(static_cast<float>(CONV_WIDTH + 1));
    if (layer % block_ == 0) stream.blocks.push_back(stream.partial);
    const auto residual = convolve(attended, cache.attention_conv, lw.attn_sconv, {}, conv_slot, tail_slots, plain,
                                   layer % block_ == 0 ? Tensor{} : stream.partial, DType::F32,
                                   cache.record_rewind ? &cache.rewind_inputs[2] : nullptr);
    BlockList sources = stream.blocks;
    sources.push_back(residual);
    const auto mixed = row(context.residual_mix(sources.span(), lw.mlp_query, EPSILON), 0);
    const auto mlp_input = prepare(mixed, 3, lw.mlp_norm);
    stream.partial = convolve(moe(layer, mlp_input), cache.mlp_conv, lw.mlp_sconv, {}, conv_slot, tail_slots, plain,
                              residual, DType::BF16, cache.record_rewind ? &cache.rewind_inputs[3] : nullptr);
    return stream;
}

auto Inkling2Impl::embed(const Tensor& ids) -> Tensor {
    auto& context = *context_;
    if (embed_q4_.values.defined()) {
        if (!embed_q4_.values.is_host_accessible()) {
            const auto embedded = context.embedding(ids, embed_q4_.values, embed_q4_.scales, hidden_size(), 4, 1.F);
            return require(embedded.reshape({static_cast<std::int64_t>(ids.size(0)), hidden_size()}));
        }
        const auto host_ids = ids.is_host_accessible() ? ids : require(ids.to(tensor::Device::cpu()));
        const auto indices = require(host_ids.data<std::int32_t>());
        const auto T = static_cast<std::int64_t>(indices.size());
        const auto vocab = static_cast<std::size_t>(embed_q4_.values.size(0));
        const auto half_cols = static_cast<std::size_t>(hidden_size() / 2);
        const auto group = static_cast<std::size_t>(embed_q4_.group_size);
        const auto group_bytes = group / 2;
        const auto groups = static_cast<std::size_t>(hidden_size()) / group;
        const auto* packed = require(embed_q4_.values.data<std::uint8_t>()).data();
        const bool f16_scales = embed_q4_.scales.dtype() == DType::F16;
        const auto scale_bytes = require(std::as_const(embed_q4_.scales).host_bytes());
        const auto* scales_f16 = reinterpret_cast<const std::uint16_t*>(scale_bytes.data());
        const auto* scales_f32 = reinterpret_cast<const float*>(scale_bytes.data());
        std::vector<float> decoded(static_cast<std::size_t>(T * hidden_size()));
        for (std::size_t i = 0; i < indices.size(); ++i) {
            const auto id = indices[i];
            if (id < 0 || static_cast<std::size_t>(id) >= vocab)
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "Inkling-2 embedding index outside the vocabulary"});
            const auto* src_row = packed + static_cast<std::size_t>(id) * half_cols;
            const auto sc_off = static_cast<std::size_t>(id) * groups;
            float* dst_row = decoded.data() + i * static_cast<std::size_t>(hidden_size());
            for (std::size_t g = 0; g < groups; ++g) {
                const float scale = f16_scales ? fp16_to_fp32(scales_f16[sc_off + g]) : scales_f32[sc_off + g];
                const auto* g_bytes = src_row + g * group_bytes;
                float* g_dst = dst_row + g * group;
                for (std::size_t b = 0; b < group_bytes; ++b) {
                    const std::uint8_t byte = g_bytes[b];
                    const int lo = static_cast<int>(byte & 0x0FU) - ((byte & 0x08U) ? 16 : 0);
                    const int hi = static_cast<int>(byte >> 4) - ((byte & 0x80U) ? 16 : 0);
                    g_dst[2 * b] = static_cast<float>(lo) * scale;
                    g_dst[2 * b + 1] = static_cast<float>(hi) * scale;
                }
            }
        }
        return context.cast(require(Tensor::from_host({T, hidden_size()}, std::span<const float>(decoded), device())),
                            DType::BF16);
    }
    const auto& embedding = runtime_.embed;
    if (embedding.device() == device()) return context.gather(embedding, ids, 0);
    const auto T = static_cast<std::int64_t>(ids.size(0));
    if (!embed_staging_.defined() || embed_staging_.dtype() != embedding.dtype() ||
        embed_staging_.device() != device() || static_cast<std::int64_t>(embed_staging_.size(0)) < T) {
        const auto alloc_rows = std::max<std::int64_t>(T, static_cast<std::int64_t>(MAX_STEP_TOKENS));
        embed_staging_ = require(Tensor::empty({alloc_rows, hidden_size()}, embedding.dtype(), device()));
    }
    auto rows = static_cast<std::int64_t>(embed_staging_.size(0)) == T ? embed_staging_
                                                                       : require(embed_staging_.narrow(0, 0, T));
    const auto source = require(embedding.host_bytes());
    const auto target = require(rows.host_bytes());
    const auto stride = embedding.nbytes() / embedding.size(0);
    const auto indices = require(ids.data<std::int32_t>());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        const auto id = indices[i];
        if (id < 0 || static_cast<std::size_t>(id) >= embedding.size(0))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "Inkling-2 embedding index outside the vocabulary"});
        std::memcpy(target.data() + i * stride, source.data() + id * stride, stride);
    }
    return rows;
}

auto Inkling2Impl::execute_step(const Tensor& ids, const Tensor& positions, const Tensor& local_positions,
                                const Tensor& conv_slot, const Tensor& tail_slots, std::span<Inkling2Visit> visits,
                                std::span<const EmbeddingSpan> images, std::size_t position, std::int64_t T,
                                bool all_logits, std::optional<ops::TokenOutput> select, Tensor* hidden,
                                bool need_logits, Inkling2State* draft_state) -> Tensor {
    auto& context = *context_;
    auto embedded = embed(ids);
    if (embedded.dtype() != DType::BF16) embedded = context.cast(embedded, DType::BF16);
    auto normed = context.rms_norm(embedded, runtime_.embed_norm, EPSILON);
    apply_embedding_spans(context, normed, images, position, hidden_size(), 0);
    Stream stream{{}, std::move(normed)};
    const bool collect_taps = draft_head_ && draft_state && !draft_state->draft_keys.empty();
    std::vector<Tensor> taps;
    std::size_t next_tap = 0;
    const auto record_tap = [&](std::size_t completed_visit) {
        if (collect_taps && next_tap < draft_taps_.size() &&
            completed_visit == static_cast<std::size_t>(draft_taps_[next_tap])) {
            taps.push_back(stream.partial);
            ++next_tap;
        }
    };
    std::size_t visit_index = 0;
    for (std::int32_t layer = 0; layer < core_start_; ++layer) {
        record_tap(visit_index);
        stream = visit(layer, std::move(stream), visits[visit_index++], positions, local_positions, conv_slot,
                       tail_slots, {});
    }
    const auto prelude = stream;
    for (std::int32_t pass = 0; pass < passes_; ++pass) {
        BlockList bank;
        if (pass) {
            const auto prev = stream.blocks.span();
            for (std::size_t i = prelude.blocks.size() + 1; i < prev.size(); ++i) bank.push_back(prev[i]);
            bank.push_back(stream.partial);
            stream = prelude;
        }
        for (auto layer = core_start_; layer < core_end_; ++layer) {
            record_tap(visit_index);
            stream = visit(layer, std::move(stream), visits[visit_index++], positions, local_positions, conv_slot,
                           tail_slots, pass ? bank.span() : std::span<const Tensor>{});
        }
    }
    for (auto layer = core_end_; layer < layers_; ++layer) {
        record_tap(visit_index);
        stream = visit(layer, std::move(stream), visits[visit_index++], positions, local_positions, conv_slot,
                       tail_slots, {});
    }

    if (!need_logits && !hidden && !collect_taps) return {};

    BlockList sources = stream.blocks;
    sources.push_back(stream.partial);
    const bool keep_all_rows = all_logits || collect_taps;
    const auto mix_rows = keep_all_rows ? T : 1;
    if (!keep_all_rows && T > 1)
        for (auto& source : sources.span()) source = context.slice(source, 0, T - 1, 1);
    const auto mixed = context.reshape(context.residual_mix(sources.span(), runtime_.output_query, EPSILON),
                                       {mix_rows, hidden_size()});
    auto normalized = context.rms_norm(mixed, runtime_.final_norm, EPSILON, DType::BF16);
    if (collect_taps) {
        taps.push_back(normalized);
        store_draft_context(taps, positions, *draft_state);
        if (!need_logits && !hidden) return {};
        if (!all_logits && T > 1) normalized = context.slice(normalized, 0, T - 1, 1);
    }
    const auto rows = all_logits ? T : 1;
    if (hidden) *hidden = normalized;
    auto logits = project_bf16(normalized, runtime_.unembed);
    if (logits.dtype() != DType::F32) logits = context.cast(logits, DType::F32);
    logits = context.multiply(context.tanh(context.multiply(logits, runtime_.inverse_logit_cap)), runtime_.logit_cap);
    Tensor trimmed;
    if (rows == 1) {
        trimmed = require(require(require(logits.reshape({padded_vocabulary_})).narrow(0, 0, vocabulary_size()))
                              .reshape({1, vocabulary_size()}));
    } else {
        trimmed = context.slice(logits, 1, 0, vocabulary_size());
    }
    if (select) return context.greedy_token(trimmed, *select);
    return trimmed;
}

auto Inkling2Impl::run_forward(const Tensor& ids, const Tensor& positions, const Tensor& local_positions,
                               const Tensor& conv_slot, const Tensor& tail_slots, Inkling2State& state, std::int64_t T,
                               bool all_logits, std::optional<ops::TokenOutput> select, Tensor* hidden,
                               bool need_logits) -> Tensor {
    auto& context = *context_;
    const bool replay_prefill = device().kind == tensor::DeviceKind::CUDA && !need_logits && T >= 128 &&
                                std::has_single_bit(static_cast<std::size_t>(T)) && !all_logits && !hidden;
    // Native decode (T == 1) and power-of-two CUDA prefill chunks run inside captured CUDA graphs across positions.
    // Image slices depend on the request and position, so they cannot use a cached text-only CUDA graph. CPU steps
    // stay eager: short convolution, relative attention and cache updates run on the host outside captured operators.
    if ((T == 1 || replay_prefill) && !draft_head_ &&
        (!embed_q4_.values.defined() || !embed_q4_.values.is_host_accessible()) &&
        device().kind != tensor::DeviceKind::CPU && !stacked_experts_.empty() && context.replay_enabled() &&
        !needs_image_step(state, static_cast<std::size_t>(T), hidden_size(), device())) {
        // Ring caches add the local write slot as a step input, after ids, positions, conv_slot (and tail_slots for
        // T > 1). Each visit passes its caches, plus their scales when INT8, so every request binds to the graph.
        const bool ring = local_positions.defined();
        const bool has_tail = T > 1;
        const bool scaled = state.visits.front().key_scales.defined();
        const std::size_t tail_index = 3;
        const std::size_t local_index = has_tail ? 4 : 3;
        const std::size_t first_visit = local_index + (ring ? 1 : 0), per_visit = scaled ? 8 : 6;
        auto& step = state.replay_inputs;
        step.clear();
        step.reserve(first_visit + state.visits.size() * per_visit);
        step.push_back(ids);
        step.push_back(positions);
        step.push_back(conv_slot);
        if (has_tail) step.push_back(tail_slots);
        if (ring) step.push_back(local_positions);
        for (const auto& visit : state.visits) {
            step.push_back(visit.key);
            step.push_back(visit.value);
            step.push_back(visit.key_conv);
            step.push_back(visit.value_conv);
            step.push_back(visit.attention_conv);
            step.push_back(visit.mlp_conv);
            if (scaled) {
                step.push_back(visit.key_scales);
                step.push_back(visit.value_scales);
            }
        }
        const char* kv_tag = "";
        if (scaled) {
            if (state.visits.front().key.dtype() == DType::I8)
                kv_tag = ":int8";
            else if (state.visits.front().key.size(2) == static_cast<std::size_t>(key_heads_) * 44)
                kv_tag = ":vq3d";
            else
                kv_tag = ":vq4d";
        }
        std::string key = (T == 1 ? "inkling2_decode:" : "inkling2_prefill:" + std::to_string(T) + ":") +
                          std::to_string(state.capacity) + (ring ? ":ring" : "") + kv_tag;
        if (!need_logits)
            key += ":prefill";
        else if (!select)
            key += ":logits";
        else if (*select == ops::TokenOutput::DEVICE)
            key += ":token_device";
        else
            key += ":token_host";
        if (hidden) key += ":hidden";
        // Prefill chunks key every structural parameter (T, capacity, ring, scaled, output mode), so compile on the
        // first capture before intervening tail lengths can evict eager operators from the context cache.
        const auto outputs = context.replay(
            key, step,
            [&](std::span<const Tensor> operands) {
                for (std::size_t index = 0; index < state.visits.size(); ++index) {
                    const auto base = first_visit + index * per_visit;
                    auto& visit = state.visits[index];
                    visit.key = operands[base];
                    visit.value = operands[base + 1];
                    visit.key_conv = operands[base + 2];
                    visit.value_conv = operands[base + 3];
                    visit.attention_conv = operands[base + 4];
                    visit.mlp_conv = operands[base + 5];
                    if (scaled) {
                        visit.key_scales = operands[base + 6];
                        visit.value_scales = operands[base + 7];
                    }
                }
                Tensor captured_hidden;
                auto result =
                    execute_step(operands[0], operands[1], ring ? operands[local_index] : Tensor{}, operands[2],
                                 has_tail ? operands[tail_index] : Tensor{}, state.visits, state.images, state.position,
                                 T, false, select, hidden ? &captured_hidden : nullptr, need_logits);
                if (!need_logits && !hidden) return std::vector<Tensor>{};
                if (hidden) return std::vector{std::move(result), std::move(captured_hidden)};
                return std::vector{std::move(result)};
            },
            T == 1);
        if (!need_logits && !hidden) return {};
        if (hidden) *hidden = outputs[1];
        return outputs[0];
    }
    return execute_step(ids, positions, local_positions, conv_slot, tail_slots, state.visits, state.images,
                        state.position, T, all_logits, select, hidden, need_logits, draft_head_ ? &state : nullptr);
}

// Routed experts decode each weight tile once per step, so short steps leave most tokens per expert tile unused.
auto Inkling2Impl::prefill_chunk_size(std::size_t requested) const -> std::size_t {
    return std::max(requested, MAX_STEP_TOKENS);
}

auto Inkling2Impl::prefill(std::span<const std::int32_t> tokens, LanguageModelState& state) -> Result<void> {
    try {
        auto result = stage_host_step(tokens, dynamic_cast<Inkling2State&>(state), false, std::nullopt, nullptr, false);
        if (!result) return std::unexpected(std::move(result.error()));
        return {};
    } catch (const std::bad_cast&) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 state"});
    }
}

auto Inkling2Impl::stage_host_step(std::span<const std::int32_t> tokens, Inkling2State& state, bool all_logits,
                                   std::optional<ops::TokenOutput> select, Tensor* hidden, bool need_logits)
    -> Result<Tensor> {
    try {
        if (tokens.empty() || state.position + tokens.size() > state.capacity)
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "Inkling-2 input exceeds state capacity"});
        const bool ring_local =
            ring_caches(device()) && state.local_capacity > 0 && state.local_capacity < state.capacity;
        auto max_step = MAX_STEP_TOKENS;
        if (ring_local && state.local_capacity > static_cast<std::size_t>(window_))
            max_step = std::min(max_step, state.local_capacity - static_cast<std::size_t>(window_));
        // Prepared CUDA operators keep output buffers for every step length they see, so arbitrary prompt tails would
        // accumulate memory. CUDA steps use power-of-two lengths of at least 16, plus one shorter tail.
        const auto step_length = [&](std::size_t remaining) {
            const auto length = std::min(remaining, max_step);
            return device().kind == tensor::DeviceKind::CUDA && length >= 16 && length < max_step
                       ? std::bit_floor(length)
                       : length;
        };
        if (step_length(tokens.size()) < tokens.size()) {
            std::vector<Tensor> outputs;
            std::vector<Tensor> hiddens;
            for (std::size_t offset = 0, count = 0; offset < tokens.size(); offset += count) {
                count = step_length(tokens.size() - offset);
                const bool last = offset + count == tokens.size();
                Tensor chunk_hidden;
                const bool chunk_logits = all_logits || (last && need_logits);
                auto chunk_out =
                    stage_host_step(tokens.subspan(offset, count), state, all_logits, last ? select : std::nullopt,
                                    hidden ? &chunk_hidden : nullptr, chunk_logits);
                if (!chunk_out) return chunk_out;
                if (chunk_logits) outputs.push_back(std::move(*chunk_out));
                if (hidden && (all_logits || last)) hiddens.push_back(std::move(chunk_hidden));
            }
            if (hidden) {
                *hidden = hiddens.size() == 1 ? std::move(hiddens.front()) : context_->concat(hiddens, 0);
                if (device().kind != tensor::DeviceKind::CUDA) context_->synchronize();
            }
            if (!need_logits) return Tensor{};
            if (outputs.size() == 1) return std::move(outputs.front());
            auto joined = context_->concat(outputs, 0);
            if (device().kind != tensor::DeviceKind::CUDA) context_->synchronize();
            return joined;
        }
        auto& context = *context_;
        const auto T = static_cast<std::int64_t>(tokens.size());
        const auto start = state.position;
        // Multi-token all-logits steps are speculative verification blocks: keep enough state to roll back
        // to any accepted prefix without disturbing the prompt rewind point.
        const bool record_rewind =
            (device().kind == tensor::DeviceKind::CPU || device().kind == tensor::DeviceKind::A_GPU) && all_logits &&
            T > 1;
        for (auto& visit : state.visits) visit.record_rewind = record_rewind;
        if (record_rewind)
            snapshot_verification(state);
        else
            state.verify_end = std::min(state.verify_end, start);
        auto& step = T == 1 ? state.decode_step : state.prefill_step;
        const bool direct_inputs =
            device().kind == tensor::DeviceKind::CPU || device().kind == tensor::DeviceKind::A_GPU;
        const auto input_dev = direct_inputs ? device() : tensor::Device::cpu();
        const std::array<std::int64_t, 1> len_shape{T}, one_shape{1};
        auto& token_buf = step_input(step.token, len_shape, DType::I32, input_dev);
        std::ranges::copy(tokens, require(token_buf.data<std::int32_t>()).begin());
        auto& pos_buf = step_input(step.positions, len_shape, DType::I32, input_dev);
        const auto pos_span = require(pos_buf.data<std::int32_t>());
        for (std::int64_t t = 0; t < T; ++t) pos_span[t] = static_cast<std::int32_t>(start + t);
        Tensor local_pos_buf;
        if (ring_local) {
            local_pos_buf = step_input(step.local_positions, len_shape, DType::I32, input_dev);
            const auto lspan = require(local_pos_buf.data<std::int32_t>());
            for (std::int64_t t = 0; t < T; ++t)
                lspan[t] = static_cast<std::int32_t>((start + static_cast<std::size_t>(t)) % state.local_capacity);
        }
        auto& slot_buf = step_input(step.conv_slot, one_shape, DType::I32, input_dev);
        require(slot_buf.data<std::int32_t>())[0] = static_cast<std::int32_t>(start % CONV_WIDTH);
        Tensor tail_buf;
        if (T > 1) {
            const auto K = std::min<std::int64_t>(T, CONV_WIDTH);
            const std::array<std::int64_t, 1> tail_shape{K};
            tail_buf = step_input(step.tail_slots, tail_shape, DType::I32, input_dev);
            const auto tail_span = require(tail_buf.data<std::int32_t>());
            for (std::int64_t i = 0; i < K; ++i)
                tail_span[i] = static_cast<std::int32_t>((start + T - K + i) % CONV_WIDTH);
        }
        Tensor output;
        if (direct_inputs) {
            output = run_forward(token_buf, pos_buf, local_pos_buf, slot_buf, tail_buf, state, T, all_logits, select,
                                 hidden, need_logits);
        } else {
            std::vector<Tensor> to_stage{token_buf, pos_buf, slot_buf};
            if (T > 1) to_stage.push_back(tail_buf);
            if (ring_local) to_stage.push_back(local_pos_buf);
            const auto staged = context.stage_inputs(to_stage);
            const Tensor tail_arg = T > 1 ? staged[3] : Tensor{};
            const Tensor local_pos_arg = ring_local ? staged.back() : Tensor{};
            output = run_forward(staged[0], staged[1], local_pos_arg, staged[2], tail_arg, state, T, all_logits, select,
                                 hidden, need_logits);
        }
        if (device().kind != tensor::DeviceKind::CUDA) context.synchronize();
        state.position += tokens.size();
        if (record_rewind) state.verify_end = state.position;
        return output;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}

auto Inkling2Impl::forward(std::span<const std::int32_t> tokens, LanguageModelState& base, bool all_logits,
                           tensor::Tensor* hidden) -> Result<Tensor> {
    try {
        return stage_host_step(tokens, dynamic_cast<Inkling2State&>(base), all_logits, std::nullopt, hidden);
    } catch (const std::bad_cast&) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 state"});
    }
}

auto Inkling2Impl::select_token(std::span<const std::int32_t> tokens, LanguageModelState& base, bool all_tokens,
                                tensor::Tensor* hidden) -> Result<Tensor> {
    try {
        return stage_host_step(tokens, dynamic_cast<Inkling2State&>(base), all_tokens, ops::TokenOutput::HOST, hidden);
    } catch (const std::bad_cast&) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 state"});
    }
}

auto Inkling2Impl::select_batch_tokens(std::span<const std::int32_t> tokens,
                                       std::span<LanguageModelState* const> base_states) -> Result<Tensor> {
    if (tokens.empty() || tokens.size() != base_states.size())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "batch token count must match states"});
    const bool device_embed = embed_q4_.values.defined() ? (embed_q4_.values.device() == device())
                                                         : (weight("embed.weight").device() == device());
    if (tokens.size() == 1 || device().kind != tensor::DeviceKind::CUDA || stacked_experts_.empty() || !device_embed)
        return CausalLanguageModel::select_batch_tokens(tokens, base_states);
    try {
        std::vector<Inkling2State*> states;
        states.reserve(base_states.size());
        for (auto* base : base_states) {
            auto* state = dynamic_cast<Inkling2State*>(base);
            if (!state || state->position >= state->capacity || state->visits.empty())
                return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 batched state"});
            states.push_back(state);
        }
        const auto& lead = *states.front();
        const bool scaled = lead.visits.front().key_scales.defined();
        const bool ring = ring_caches(device()) && lead.local_capacity > 0 && lead.local_capacity < lead.capacity;
        const auto lead_dtype = lead.visits.front().key.dtype();
        const bool vq_kv = scaled && lead_dtype == DType::U8;
        const std::int32_t table_kv_mode =
            vq_kv ? (lead.visits.front().key.size(2) == static_cast<std::size_t>(key_heads_) * 44 ? 3 : 2) : 0;
        // Batched kernels cover BF16, INT8, and VQ3D/VQ4D caches of one shape; anything else decodes sequentially.
        if (lead_dtype != (scaled ? (vq_kv ? DType::U8 : DType::I8) : DType::BF16))
            return CausalLanguageModel::select_batch_tokens(tokens, base_states);
        for (std::size_t i = 0; i < states.size(); ++i) {
            if (states[i]->capacity != lead.capacity || states[i]->local_capacity != lead.local_capacity ||
                states[i]->visits.front().key.dtype() != lead.visits.front().key.dtype() ||
                states[i]->visits.front().key.size(2) != lead.visits.front().key.size(2))
                return CausalLanguageModel::select_batch_tokens(tokens, base_states);
            for (std::size_t j = 0; j < i; ++j)
                if (states[i] == states[j] || states[i]->visits.front().key.storage_identity() ==
                                                  states[j]->visits.front().key.storage_identity())
                    return std::unexpected(
                        Error{ErrorCode::INVALID_ARGUMENT, "batched requests must not alias mutable caches"});
        }
        if (std::ranges::any_of(states, [&](const Inkling2State* state) {
                return needs_image_step(*state, 1, hidden_size(), device());
            }))
            return CausalLanguageModel::select_batch_tokens(tokens, base_states);

        auto& context = *context_;
        const auto B = static_cast<std::int64_t>(tokens.size());
        const auto V = static_cast<std::int64_t>(lead.visits.size());
        const std::array<std::int64_t, 1> batch_shape{B};
        auto& token_host = step_input(batch_step_.token, batch_shape, DType::I32);
        std::ranges::copy(tokens, require(token_host.data<std::int32_t>()).begin());
        auto& pos_host = step_input(batch_step_.positions, batch_shape, DType::I32);
        auto& slot_host = step_input(batch_step_.conv_slot, batch_shape, DType::I32);
        const auto pos_span = require(pos_host.data<std::int32_t>());
        const auto slot_span = require(slot_host.data<std::int32_t>());
        for (std::int64_t b = 0; b < B; ++b) {
            const auto pos = states[static_cast<std::size_t>(b)]->position;
            pos_span[b] = static_cast<std::int32_t>(pos);
            slot_span[b] = static_cast<std::int32_t>(pos % CONV_WIDTH);
        }
        std::vector<Tensor> to_stage{token_host, pos_host, slot_host};
        if (ring) {
            auto& lpos_host = step_input(batch_step_.local_positions, batch_shape, DType::I32);
            const auto lspan = require(lpos_host.data<std::int32_t>());
            for (std::int64_t b = 0; b < B; ++b)
                lspan[b] =
                    static_cast<std::int32_t>(states[static_cast<std::size_t>(b)]->position % lead.local_capacity);
            to_stage.push_back(lpos_host);
        }
        // One U64 [visits, batch] table of device pointers per cache kind, uploaded with the step inputs.
        constexpr std::array kinds{&Inkling2Visit::key,        &Inkling2Visit::value,          &Inkling2Visit::key_conv,
                                   &Inkling2Visit::value_conv, &Inkling2Visit::attention_conv, &Inkling2Visit::mlp_conv,
                                   &Inkling2Visit::key_scales, &Inkling2Visit::value_scales};
        const std::size_t table_count = scaled ? kinds.size() : kinds.size() - 2;
        const auto first_table = to_stage.size();
        const std::array<std::int64_t, 2> table_shape{V, B};
        for (std::size_t k = 0; k < table_count; ++k) {
            auto& table = step_input(batch_tables_[k], table_shape, DType::U64);
            const auto entries = require(table.data<std::uint64_t>());
            for (std::int64_t v = 0; v < V; ++v)
                for (std::int64_t b = 0; b < B; ++b)
                    entries[v * B + b] = context.device_address(
                        states[static_cast<std::size_t>(b)]->visits[static_cast<std::size_t>(v)].*kinds[k]);
            to_stage.push_back(table);
        }
        const auto staged = context.stage_inputs(to_stage);
        // Visit v of the batch is row v of every table; its caches keep the per-request (local or global) rows.
        const auto step = [&](std::span<const Tensor> operands) {
            std::vector<Inkling2Visit> visits(static_cast<std::size_t>(V));
            for (std::int64_t v = 0; v < V; ++v) {
                auto& visit = visits[static_cast<std::size_t>(v)];
                for (std::size_t k = 0; k < table_count; ++k)
                    visit.*kinds[k] = require(operands[first_table + k].select(0, v));
                visit.table_rows = static_cast<std::int64_t>(lead.visits[static_cast<std::size_t>(v)].key.size(1));
                visit.table_kv_mode = table_kv_mode;
            }
            return execute_step(operands[0], operands[1], ring ? operands[3] : Tensor{}, operands[2], {}, visits, {}, 0,
                                B, true, ops::TokenOutput::HOST, nullptr);
        };
        Tensor selected;
        if (context.replay_enabled()) {
            const char* kv_tag = !scaled ? "" : (table_kv_mode == 3 ? ":vq3d" : table_kv_mode == 2 ? ":vq4d" : ":int8");
            const std::string key = "inkling2_batch:" + std::to_string(B) + ":" + std::to_string(lead.capacity) +
                                    (ring ? ":ring" : "") + kv_tag + ":token_host";
            selected = context.replay(
                key, staged, [&](std::span<const Tensor> operands) { return std::vector{step(operands)}; }, false)[0];
        } else {
            selected = step(staged);
        }
        for (auto* state : states) {
            state->position += 1;
            state->verify_end = std::min(state->verify_end, state->position);
        }
        return selected;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}

auto Inkling2Impl::forward_device_token(const Tensor& token, LanguageModelState& base) -> Result<Tensor> {
    try {
        auto& state = dynamic_cast<Inkling2State&>(base);
        if (token.dtype() != DType::I32 || token.dimensions() != 1 || token.size(0) != 1 ||
            token.device() != device() || state.position >= state.capacity)
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 device token or state"});
        auto& context = *context_;
        const auto start = state.position;
        const std::array<std::int64_t, 1> one_shape{1};
        auto& pos_host = step_input(state.decode_step.positions, one_shape, DType::I32);
        require(pos_host.data<std::int32_t>())[0] = static_cast<std::int32_t>(start);
        auto& slot_host = step_input(state.decode_step.conv_slot, one_shape, DType::I32);
        require(slot_host.data<std::int32_t>())[0] = static_cast<std::int32_t>(start % CONV_WIDTH);
        const bool ring_local =
            ring_caches(device()) && state.local_capacity > 0 && state.local_capacity < state.capacity;
        std::vector<Tensor> to_stage{pos_host, slot_host};
        if (ring_local) {
            auto& lpos = step_input(state.decode_step.local_positions, one_shape, DType::I32);
            require(lpos.data<std::int32_t>())[0] = static_cast<std::int32_t>(start % state.local_capacity);
            to_stage.push_back(lpos);
        }
        const auto staged = context.stage_inputs(to_stage);
        const bool device_embed = embed_q4_.values.defined() ? (embed_q4_.values.device() == device())
                                                             : (weight("embed.weight").device() == device());
        if (!device_embed) context.synchronize();
        const auto output_mode = supports_device_tokens() ? ops::TokenOutput::DEVICE : ops::TokenOutput::HOST;
        auto selected = run_forward(token, staged[0], ring_local ? staged[2] : Tensor{}, staged[1], {}, state, 1, false,
                                    output_mode, nullptr);
        state.position += 1;
        return require(require(selected.to(device())).reshape({1}));
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}

} // namespace kidi::model
