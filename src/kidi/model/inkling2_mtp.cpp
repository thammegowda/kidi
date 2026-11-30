// Inkling-2 DSpark MTP draft head: a 3-layer block drafter over fused target features plus a recurrent Markov head.
#include "kidi/model/inkling2.h"
#include "kidi/checkpoint/weights.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <optional>

namespace kidi::model {
using ops::require;
using tensor::DType;
using tensor::Tensor;

struct Inkling2Impl::DraftHead {
    struct Layer {
        Tensor input_norm, post_norm, mix_norm, q_norm, k_norm, context_k_norm;
        ops::PackedWeight qkv, context_kv, output, gate_up, down;
        bool local = false;
    };
    std::optional<checkpoint::Weights> source; // keeps the host-resident Markov embedding table mapped
    std::vector<Layer> layers;
    std::vector<Tensor> alpha; // softmax(fuse_weight) as [1] scalars, [mix row * taps + tap]
    Tensor markov_norm, final_norm, mask_rows, markov_bias, fold_bias, markov_table;
    Tensor relative, sink, gate; // neutral relative-attention operands for one block
    ops::PackedWeight markov_hidden, markov_context, fold;
    std::vector<float> recurrent; // rnn_proj columns for [state, previous token] as [3 * rank, 2 * rank]
    std::vector<float> inverse_frequency;
    std::int64_t heads = 0, key_heads = 0, width = 0, rank = 0, window = 0, taps = 0;
    float epsilon = 1e-6F;

    auto key_width() const { return key_heads * width; }
    auto query_width() const { return heads * width; }
};

namespace {
constexpr float TARGET_EPSILON = 1e-6F;

auto bf16_to_float(std::uint16_t value) -> float { return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16); }

auto host_matrix(const checkpoint::Weights& weights, const std::string& name) -> Tensor {
    return require(weights.float32_tensor(name));
}

/// Concatenates host matrices with equal widths along rows.
auto stack_rows(const checkpoint::Weights& weights, std::initializer_list<std::string> names) -> Tensor {
    std::vector<Tensor> parts;
    std::int64_t rows = 0;
    for (const auto& name : names) {
        parts.push_back(require(weights.tensor(name)));
        if (parts.back().dimensions() != 2 || parts.back().size(1) != parts.front().size(1) ||
            parts.back().dtype() != parts.front().dtype())
            throw ops::Failure({ErrorCode::INVALID_MANIFEST, "mismatched Inkling-2 MTP projection: " + name});
        rows += static_cast<std::int64_t>(parts.back().size(0));
    }
    auto stacked = require(Tensor::empty({rows, static_cast<std::int64_t>(parts.front().size(1))},
                                         parts.front().dtype()));
    auto target = require(stacked.host_bytes());
    std::size_t offset = 0;
    for (const auto& part : parts) {
        const auto bytes = require(part.host_bytes());
        std::memcpy(target.data() + offset, bytes.data(), bytes.size());
        offset += bytes.size();
    }
    return stacked;
}

/// Columns [begin, begin + count) of a host F32 matrix.
auto columns(const Tensor& matrix, std::int64_t begin, std::int64_t count) -> std::vector<float> {
    const auto data = require(matrix.data<float>());
    const auto rows = static_cast<std::int64_t>(matrix.size(0)), width = static_cast<std::int64_t>(matrix.size(1));
    std::vector<float> out(static_cast<std::size_t>(rows * count));
    for (std::int64_t row = 0; row < rows; ++row)
        std::copy_n(data.begin() + row * width + begin, count, out.begin() + row * count);
    return out;
}

// DBGTMP begin
int dbg_calls = 0;
auto dbg_dump(ops::Context& context, const std::string& name, const Tensor& tensor) -> void {
    auto f = tensor.dtype() == DType::F32 ? tensor : context.cast(tensor, DType::F32);
    context.synchronize();
    auto host = require(f.to(tensor::Device::cpu()));
    auto data = require(host.data<float>());
    std::string shape;
    for (std::size_t d = 0; d < host.dimensions(); ++d) shape += std::to_string(host.size(d)) + " ";
    FILE* out = std::fopen(("/tmp/mtpdbg/" + name + ".bin").c_str(), "wb");
    std::fwrite(data.data(), 4, data.size(), out);
    std::fclose(out);
    out = std::fopen(("/tmp/mtpdbg/" + name + ".shape").c_str(), "w");
    std::fputs(shape.c_str(), out);
    std::fclose(out);
}
// DBGTMP end

auto sigmoid(float value) -> float { return 1.F / (1.F + std::exp(-value)); }
} // namespace

auto Inkling2Impl::load_draft_head(const std::filesystem::path& directory) -> Result<void> {
    try {
        if (device().kind != tensor::DeviceKind::A_GPU)
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "the Inkling-2 MTP draft head runs on Metal"});
        // Prepared checkpoints live in a subdirectory of the original release, which ships mtp.safetensors.
        auto root = directory;
        if (!std::filesystem::exists(root / "mtp.safetensors")) root = root.parent_path();
        if (!std::filesystem::exists(root / "mtp.safetensors") || !std::filesystem::exists(root / "config.json"))
            return std::unexpected(Error{ErrorCode::IO, "no Inkling-2 mtp.safetensors near " + directory.string()});
        const auto config = YAML::LoadFile((root / "config.json").string())["mtp_config"];
        if (!config || config["markov_head_type"].as<std::string>("") != "rnn_hidden" ||
            config["hidden_size"].as<std::int32_t>() != hidden_ ||
            config["block_size"].as<std::size_t>() != DRAFT_BLOCK || config["q_bias"].as<bool>(false) ||
            config["o_bias"].as<bool>(false))
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "unsupported Inkling-2 mtp_config"});
        auto taps = config["target_layer_ids"].as<std::vector<std::int32_t>>();
        if (taps.size() < 2 || !std::ranges::is_sorted(taps) ||
            taps.back() != static_cast<std::int32_t>(schedule().size()))
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "Inkling-2 MTP taps must end at the final norm"});

        auto head = std::make_shared<DraftHead>();
        head->source = require(checkpoint::Weights::load(root / "mtp.safetensors"));
        const auto& weights = *head->source;
        head->heads = config["num_attention_heads"].as<std::int64_t>();
        head->key_heads = config["num_key_value_heads"].as<std::int64_t>();
        head->width = config["head_dim"].as<std::int64_t>();
        head->rank = config["markov_rank"].as<std::int64_t>();
        head->window = config["sliding_window_size"].as<std::int64_t>();
        head->epsilon = config["rms_norm_eps"].as<float>();
        head->taps = static_cast<std::int64_t>(taps.size());
        const auto theta = config["rope_theta"].as<double>();
        for (std::int64_t j = 0; j < head->width / 2; ++j)
            head->inverse_frequency.push_back(
                static_cast<float>(std::pow(theta, -2.0 * static_cast<double>(j) / static_cast<double>(head->width))));
        const auto local_ids = config["local_layer_ids"].as<std::vector<std::int32_t>>();
        const auto layer_count = config["num_hidden_layers"].as<std::int32_t>();

        const auto on_device = [&](const Tensor& host) { return require(host.to(device())); };
        const auto vector = [&](const std::string& name) { return on_device(host_matrix(weights, name)); };
        const auto pack = [&](const Tensor& host) {
            auto packed = require(ops::pack_rows_int8(host));
            packed.values = on_device(packed.values);
            packed.scales = on_device(packed.scales);
            return packed;
        };
        for (std::int32_t index = 0; index < layer_count; ++index) {
            const auto p = "layers." + std::to_string(index) + ".";
            const auto a = p + "self_attn.";
            head->layers.push_back({vector(p + "input_layernorm.weight"), vector(p + "post_attention_layernorm.weight"),
                                    vector(p + "dflare_norm.weight"), vector(a + "q_norm.weight"),
                                    vector(a + "k_norm.weight"), vector(a + "k_norm_ctx.weight"),
                                    pack(stack_rows(weights, {a + "q_proj.weight", a + "k_proj.weight",
                                                              a + "v_proj.weight"})),
                                    pack(stack_rows(weights, {a + "k_proj_ctx.weight", a + "v_proj_ctx.weight"})),
                                    pack(require(weights.tensor(a + "o_proj.weight"))),
                                    pack(stack_rows(weights, {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"})),
                                    pack(require(weights.tensor(p + "mlp.down_proj.weight"))),
                                    std::ranges::contains(local_ids, index)});
        }

        // Each draft layer, then the Markov head, mixes the target taps with its softmax row of fuse_weight.
        const auto fuse = host_matrix(weights, "fuse_weight");
        const auto fuse_data = require(fuse.data<float>());
        if (fuse.dimensions() != 2 || fuse.size(0) != static_cast<std::size_t>(layer_count + 1) ||
            fuse.size(1) != taps.size())
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid Inkling-2 MTP fuse_weight"});
        for (std::int64_t row = 0; row <= layer_count; ++row) {
            const auto values = fuse_data.subspan(static_cast<std::size_t>(row * head->taps),
                                                  static_cast<std::size_t>(head->taps));
            const auto peak = *std::ranges::max_element(values);
            double total = 0;
            for (const auto value : values) total += std::exp(static_cast<double>(value - peak));
            for (const auto value : values) {
                const std::array alpha{static_cast<float>(std::exp(static_cast<double>(value - peak)) / total)};
                head->alpha.push_back(require(Tensor::from_host({1}, std::span<const float>(alpha), device())));
            }
        }

        const auto hidden = static_cast<std::int64_t>(hidden_);
        const auto block = static_cast<std::int64_t>(DRAFT_BLOCK);
        head->markov_norm = vector("markov_head.dflare_norm.weight");
        head->final_norm = vector("norm.weight");
        const auto mask = host_matrix(weights, "mask_embed");
        std::vector<float> masks;
        for (std::int64_t row = 1; row < block; ++row)
            masks.insert(masks.end(), require(mask.data<float>()).begin(), require(mask.data<float>()).end());
        head->mask_rows = require(Tensor::from_host({block - 1, hidden}, std::span<const float>(masks), device()));
        const auto zeros = [&](std::vector<std::int64_t> shape, float value) {
            std::vector<float> data(static_cast<std::size_t>(
                std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies<>())), value);
            return require(Tensor::from_host(std::move(shape), std::span<const float>(data), device()));
        };
        // Plain softmax attention through the relative kernel: no offsets, no sink mass, sigmoid(gate) == 1.
        head->relative = zeros({block, head->heads, 1}, 0.F);
        head->sink = zeros({block, head->heads}, -1e30F);
        head->gate = zeros({block, head->query_width()}, 1e4F);

        // rnn_proj columns: [state | previous token embedding | draft hidden | f_rnn], each output [gate|cand|out].
        const auto rank = head->rank;
        const auto projection = host_matrix(weights, "markov_head.rnn_proj.weight");
        if (projection.dimensions() != 2 || projection.size(0) != static_cast<std::size_t>(3 * rank) ||
            projection.size(1) != static_cast<std::size_t>(2 * rank + 2 * hidden))
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid Inkling-2 MTP rnn_proj"});
        head->recurrent = columns(projection, 0, 2 * rank);
        const auto packed_columns = [&](std::int64_t begin) {
            const auto part = columns(projection, begin, hidden);
            return pack(require(Tensor::from_host({3 * rank, hidden}, std::span<const float>(part))));
        };
        head->markov_hidden = packed_columns(2 * rank);
        head->markov_context = packed_columns(2 * rank + hidden);
        head->markov_bias = vector("markov_head.rnn_proj.bias");
        head->markov_table = require(weights.tensor("markov_head.markov_w1.weight"));
        if (head->markov_table.dtype() != DType::BF16 || head->markov_table.size(1) != static_cast<std::size_t>(rank))
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid Inkling-2 MTP markov_w1"});

        // Fold hidden_out into the target LM head once: logits += (U W_out) latent + U b_out.
        auto& context = *context_;
        const auto out_weight = host_matrix(weights, "markov_head.hidden_out.weight"); // [hidden, rank]
        std::vector<float> transposed(static_cast<std::size_t>(rank * hidden));
        const auto out_data = require(out_weight.data<float>());
        for (std::int64_t h = 0; h < hidden; ++h)
            for (std::int64_t r = 0; r < rank; ++r) transposed[r * hidden + h] = out_data[h * rank + r];
        auto folded = project_bf16(require(Tensor::from_host({rank, hidden}, std::span<const float>(transposed),
                                                             device())), "unembed.weight");
        auto bias = project_bf16(on_device(host_matrix(weights, "markov_head.hidden_out.bias").reshape({1, hidden})
                                               .value()),
                                 "unembed.weight");
        if (folded.dtype() != DType::F32) folded = context.cast(folded, DType::F32);
        if (bias.dtype() != DType::F32) bias = context.cast(bias, DType::F32);
        context.synchronize();
        const auto rows = static_cast<std::int64_t>(folded.size(1));
        const auto folded_host = require(folded.to(tensor::Device::cpu()));
        const auto folded_data = require(folded_host.data<float>());
        std::vector<float> fold(static_cast<std::size_t>(rows * rank));
        for (std::int64_t r = 0; r < rank; ++r)
            for (std::int64_t v = 0; v < rows; ++v) fold[v * rank + r] = folded_data[r * rows + v];
        head->fold = pack(require(Tensor::from_host({rows, rank}, std::span<const float>(fold))));
        head->fold_bias = require(bias.reshape({rows}));

        taps.pop_back();
        draft_taps_ = std::move(taps);
        draft_head_ = std::move(head);
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, std::string("Inkling-2 MTP head: ") + error.what()});
    }
}

auto Inkling2Impl::allocate_draft_caches(Inkling2State& state, std::size_t capacity) -> void {
    const auto& head = *draft_head_;
    state.draft_keys.clear();
    state.draft_values.clear();
    const auto rows = static_cast<std::int64_t>(capacity + DRAFT_BLOCK);
    for (std::size_t layer = 0; layer < head.layers.size(); ++layer) {
        state.draft_keys.push_back(require(Tensor::zeros({1, rows, head.key_width()}, DType::BF16, device())));
        state.draft_values.push_back(require(Tensor::zeros({1, rows, head.key_width()}, DType::BF16, device())));
    }
}

namespace {
/// NeoX rotary angles [1, count, 1, width / 2] for positions start, start + 1, ...
auto rotary_angles(const std::vector<float>& inverse_frequency, std::size_t start, std::int64_t count,
                   tensor::Device device) -> std::pair<Tensor, Tensor> {
    const auto half = static_cast<std::int64_t>(inverse_frequency.size());
    std::vector<float> cosine(static_cast<std::size_t>(count * half)), sine(cosine.size());
    for (std::int64_t t = 0; t < count; ++t)
        for (std::int64_t j = 0; j < half; ++j) {
            const auto angle = static_cast<double>(start + static_cast<std::size_t>(t)) * inverse_frequency[j];
            cosine[t * half + j] = static_cast<float>(std::cos(angle));
            sine[t * half + j] = static_cast<float>(std::sin(angle));
        }
    return {require(Tensor::from_host({1, count, 1, half}, std::span<const float>(cosine), device)),
            require(Tensor::from_host({1, count, 1, half}, std::span<const float>(sine), device))};
}

auto packed_linear(ops::Context& context, const Tensor& input, const ops::PackedWeight& weight) -> Tensor {
    return context.packed_linear(input, weight.values, weight.scales, 8, weight.group_size);
}

// Per-head RMS norm plus NeoX rotary on a channel range of [T, C] rows; returns [1, T, heads, width].
auto rotate_heads(ops::Context& context, const Tensor& rows, std::int64_t offset, std::int64_t heads,
                  std::int64_t width, const Tensor& norm, const Tensor& cosine, const Tensor& sine, float epsilon)
    -> Tensor {
    const auto T = static_cast<std::int64_t>(rows.size(0));
    const auto heads_rows = context.reshape(context.slice(rows, 1, offset, heads * width), {1, T, heads, width});
    return context.rms_rotary(heads_rows, norm, cosine, sine, epsilon);
}

auto store_rows(ops::Context& context, Tensor& cache, const Tensor& rows, const Tensor& positions) -> void {
    auto update = context.reshape(rows, {1, static_cast<std::int64_t>(positions.size(0)),
                                         static_cast<std::int64_t>(cache.size(2))});
    context.scatter_unique_(cache, context.cast(update, cache.dtype()), positions);
}
} // namespace

auto Inkling2Impl::store_draft_context(std::span<const Tensor> features, const Tensor& positions,
                                       Inkling2State& state) -> void {
    auto& context = *context_;
    const auto& head = *draft_head_;
    const auto T = static_cast<std::int64_t>(features.front().size(0));
    std::vector<Tensor> taps;
    for (const auto& feature : features)
        taps.push_back(feature.dtype() == DType::F32 ? feature : context.cast(feature, DType::F32));
    const auto mix = [&](std::size_t row, const Tensor& norm) {
        Tensor sum;
        for (std::size_t tap = 0; tap < taps.size(); ++tap) {
            const auto term = context.multiply(taps[tap], head.alpha[row * taps.size() + tap]);
            sum = tap ? context.add(sum, term) : term;
        }
        return context.rms_norm(sum, norm, head.epsilon);
    };
    const auto [cosine, sine] = rotary_angles(head.inverse_frequency, state.position, T, device());
    const auto kv = head.key_width();
    const bool dbg = dbg_calls == 0; // DBGTMP
    if (dbg) for (std::size_t i = 0; i < taps.size(); ++i) dbg_dump(context, "tap" + std::to_string(i), taps[i]); // DBGTMP
    for (std::size_t index = 0; index < head.layers.size(); ++index) {
        const auto& layer = head.layers[index];
        const auto projected = packed_linear(context, mix(index, layer.mix_norm), layer.context_kv);
        const auto key = rotate_heads(context, projected, 0, head.key_heads, head.width, layer.context_k_norm, cosine,
                                      sine, head.epsilon);
        if (dbg) dbg_dump(context, "ctxkey" + std::to_string(index), key); // DBGTMP
        if (dbg) dbg_dump(context, "ctxval" + std::to_string(index), context.slice(projected, 1, kv, kv)); // DBGTMP
        store_rows(context, state.draft_keys[index], key, positions);
        store_rows(context, state.draft_values[index], context.slice(projected, 1, kv, kv), positions);
    }
    state.draft_markov = context.add(packed_linear(context, mix(head.layers.size(), head.markov_norm),
                                                   head.markov_context),
                                     head.markov_bias);
    state.draft_markov_start = state.position;
    if (dbg) dbg_dump(context, "markov_ctx", state.draft_markov); // DBGTMP
    std::fprintf(stderr, "DBGSTORE pos=%zu T=%lld\n", (size_t)state.position, (long long)T); // DBGTMP
    ++dbg_calls; // DBGTMP
}

auto Inkling2Impl::self_draft(LanguageModelState& base, std::int32_t last_token, std::size_t limit,
                              std::vector<std::int32_t>& drafts) -> Result<void> {
    drafts.clear();
    try {
        auto& state = dynamic_cast<Inkling2State&>(base);
        if (!draft_head_ || state.draft_keys.empty())
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Inkling-2 MTP draft head is not loaded"});
        const auto& head = *draft_head_;
        const auto P = state.position;
        const auto markov_rows = state.draft_markov.defined() ? state.draft_markov.size(0) : 0;
        if (!P || P - 1 < state.draft_markov_start || P - 1 >= state.draft_markov_start + markov_rows ||
            P + DRAFT_BLOCK > state.draft_keys.front().size(1))
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "Inkling-2 MTP draft needs the last target step"});
        if (last_token < 0 || last_token >= vocabulary_)
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "Inkling-2 MTP anchor outside the vocabulary"});
        const auto count = static_cast<std::int64_t>(std::min(limit, DRAFT_BLOCK - 1));
        if (!count) return {};
        auto& context = *context_;
        const auto block = static_cast<std::int64_t>(DRAFT_BLOCK);
        const auto kv = head.key_width(), q_width = head.query_width();

        // Block rows sit at P .. P + 7 and attend bidirectionally: every query sees keys up to P + 7.
        std::vector<std::int32_t> slots(DRAFT_BLOCK), last(DRAFT_BLOCK, static_cast<std::int32_t>(P + DRAFT_BLOCK - 1));
        std::iota(slots.begin(), slots.end(), static_cast<std::int32_t>(P));
        const std::array anchor{last_token};
        const auto staged = context.stage_inputs(std::array{
            require(Tensor::from_host({1}, std::span<const std::int32_t>(anchor))),
            require(Tensor::from_host({block}, std::span<const std::int32_t>(slots))),
            require(Tensor::from_host({block}, std::span<const std::int32_t>(last)))});
        const auto [cosine, sine] = rotary_angles(head.inverse_frequency, P, block, device());
        const auto first = context.rms_norm(embed(staged[0]), weight("embed_norm.weight"), TARGET_EPSILON);
        Tensor residual = context.concat(std::array{first, head.mask_rows}, 0), mlp;
        for (std::size_t index = 0; index < head.layers.size(); ++index) {
            const auto& layer = head.layers[index];
            if (mlp.defined()) residual = context.add(residual, mlp);
            const auto qkv = packed_linear(context, context.rms_norm(residual, layer.input_norm, head.epsilon),
                                           layer.qkv);
            const auto query =
                rotate_heads(context, qkv, 0, head.heads, head.width, layer.q_norm, cosine, sine, head.epsilon);
            const auto key = rotate_heads(context, qkv, q_width, head.key_heads, head.width, layer.k_norm, cosine, sine,
                                          head.epsilon);
            auto& keys = state.draft_keys[index];
            auto& values = state.draft_values[index];
            store_rows(context, keys, key, staged[1]);
            store_rows(context, values, context.slice(qkv, 1, q_width + kv, kv), staged[1]);
            const auto capacity = static_cast<std::int64_t>(keys.size(1));
            const auto attended = context.relative_attention(
                context.reshape(query, {block, q_width}), require(keys.reshape({capacity, kv})),
                require(values.reshape({capacity, kv})), head.relative, head.sink, head.gate,
                {.heads = head.heads,
                 .key_heads = head.key_heads,
                 .start = 0,
                 .window = layer.local ? head.window + block : 0,
                 .extent = 1},
                staged[2]);
            residual = context.add(residual, packed_linear(context, attended, layer.output));
            const auto gate_up = packed_linear(context, context.rms_norm(residual, layer.post_norm, head.epsilon),
                                               layer.gate_up);
            mlp = packed_linear(context, context.silu_gate(gate_up), layer.down);
        }
        const auto hidden = context.rms_norm(context.add(residual, mlp), head.final_norm, head.epsilon);
        const bool dbg = dbg_calls == 1; // DBGTMP
        std::fprintf(stderr, "DBGDRAFT P=%zu start=%zu last=%d count=%lld\n", (size_t)P, state.draft_markov_start, last_token, (long long)count); // DBGTMP
        if (dbg) { dbg_dump(context, "first", first); dbg_dump(context, "hidden", hidden); std::fprintf(stderr, "DBG P=%zu last=%d\n", (size_t)P, last_token); } // DBGTMP

        // Markov head: base logits from the target LM head plus a recurrent low-rank correction per step.
        const auto rows = context.slice(hidden, 0, 1, count);
        auto base_logits = project_bf16(rows, "unembed.weight");
        if (base_logits.dtype() != DType::F32) base_logits = context.cast(base_logits, DType::F32);
        base_logits = context.add(base_logits, head.fold_bias);
        const auto f_rnn = require(require(state.draft_markov.narrow(
                                               0, static_cast<std::int64_t>(P - 1 - state.draft_markov_start), 1))
                                       .reshape({3 * head.rank}));
        const auto markov_context = context.add(packed_linear(context, rows, head.markov_hidden), f_rnn);
        if (dbg) { dbg_dump(context, "base", base_logits); dbg_dump(context, "mctx", markov_context); } // DBGTMP
        context.synchronize();
        const auto context_host = require(markov_context.to(tensor::Device::cpu()));
        const auto context_rows = require(context_host.data<float>());

        const auto rank = static_cast<std::size_t>(head.rank);
        const auto padded = static_cast<std::int64_t>(base_logits.size(1));
        const auto table = require(head.markov_table.host_bytes());
        std::vector<float> state_vector(rank, 0.F), inputs(2 * rank), raw(3 * rank), latent(rank);
        std::int32_t previous = last_token;
        for (std::int64_t step = 0; step < count; ++step) {
            std::ranges::copy(state_vector, inputs.begin());
            const auto* row = reinterpret_cast<const std::uint16_t*>(table.data()) + previous * rank;
            for (std::size_t r = 0; r < rank; ++r) inputs[rank + r] = bf16_to_float(row[r]);
            for (std::size_t out = 0; out < 3 * rank; ++out) {
                const auto* weights = head.recurrent.data() + out * 2 * rank;
                raw[out] = context_rows[step * 3 * rank + out] +
                           std::inner_product(inputs.begin(), inputs.end(), weights, 0.F);
            }
            for (std::size_t r = 0; r < rank; ++r) {
                const auto gate = sigmoid(raw[r]);
                state_vector[r] = gate * state_vector[r] + (1.F - gate) * std::tanh(raw[rank + r]);
                latent[r] = std::tanh(raw[2 * rank + r]);
            }
            const auto correction = packed_linear(
                context, require(Tensor::from_host({1, head.rank}, std::span<const float>(latent), device())), head.fold);
            const auto logits = context.add(correction, require(require(base_logits.select(0, step)).reshape({1, padded})));
            // Softcapping is monotonic, so the argmax of the raw logits is the draft token.
            const auto trimmed =
                require(require(require(logits.reshape({padded})).narrow(0, 0, vocabulary_)).reshape({1, vocabulary_}));
            const auto token = context.greedy_token(trimmed, ops::TokenOutput::HOST);
            context.synchronize();
            previous = require(require(token.to(tensor::Device::cpu())).data<std::int32_t>())[0];
            if (previous < 0 || previous >= vocabulary_)
                return std::unexpected(Error{ErrorCode::RUNTIME, "Inkling-2 MTP drafted an invalid token"});
            if (dbg) { dbg_dump(context, "latent" + std::to_string(step), require(Tensor::from_host({1, head.rank}, std::span<const float>(latent)))); dbg_dump(context, "logits" + std::to_string(step), trimmed); std::fprintf(stderr, "DBG draft %d\n", previous); } // DBGTMP
            drafts.push_back(previous);
            std::fprintf(stderr, "DBGTOK %zu %d\n", (size_t)(P + 1 + step), previous); // DBGTMP
        }
        return {};
    } catch (const std::bad_cast&) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 state"});
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}
} // namespace kidi::model
