#include "kidi/model/inkling2_vision.h"
#include "kidi/layers/linear.h"
#include "kidi/layers/transformer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <string_view>
#include <utility>

namespace kidi::model {
using ops::require;
using tensor::DType;
using tensor::Tensor;

namespace {
constexpr std::string_view VISION_PREFIX = "model.visual.";
constexpr std::string_view Q4_VISION_PREFIX = "kidi.q4.vision.";

auto fp16_to_fp32(std::uint16_t h) noexcept -> float {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1FU;
    const std::uint32_t mant = h & 0x3FFU;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        return std::ldexp(static_cast<float>(mant), -24) * (sign ? -1.F : 1.F);
    }
    if (exp == 31) return std::bit_cast<float>(sign | 0x7F800000U | (mant << 13));
    return std::bit_cast<float>(sign | ((exp + 112U) << 23) | (mant << 13));
}

auto unpack_q4_g32(const Tensor& values, const Tensor& scales) -> Tensor {
    if (values.dimensions() != 2 || scales.dimensions() != 2 || values.dtype() != DType::U8 ||
        (scales.dtype() != DType::F16 && scales.dtype() != DType::F32))
        throw ops::Failure({ErrorCode::INVALID_MANIFEST, "invalid Inkling-2 Q4 vision tensor"});
    const auto rows = static_cast<std::size_t>(values.size(0));
    const auto half_cols = static_cast<std::size_t>(values.size(1));
    const auto cols = half_cols * 2;
    const auto groups = static_cast<std::size_t>(scales.size(1));
    if (scales.size(0) != values.size(0) || groups == 0 || cols % groups != 0)
        throw ops::Failure({ErrorCode::INVALID_MANIFEST, "Inkling-2 Q4 vision scale shape mismatch"});
    const auto group_size = cols / groups;
    const auto packed = require(values.data<std::uint8_t>());
    const auto scale_bytes = require(scales.host_bytes());
    const bool f16 = scales.dtype() == DType::F16;
    std::vector<float> out(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t g = 0; g < groups; ++g) {
            const float s = f16 ? fp16_to_fp32(reinterpret_cast<const std::uint16_t*>(scale_bytes.data())[r * groups + g])
                                : reinterpret_cast<const float*>(scale_bytes.data())[r * groups + g];
            const std::size_t base = r * cols + g * group_size;
            for (std::size_t c = 0; c < group_size; ++c) {
                const std::size_t off = base + c;
                const std::uint8_t nib = (packed[off / 2] >> ((off & 1U) * 4U)) & 0x0FU;
                const int q = nib >= 8 ? static_cast<int>(nib) - 16 : static_cast<int>(nib);
                out[off] = static_cast<float>(q) * s;
            }
        }
    }
    return require(Tensor::from_host({static_cast<std::int64_t>(rows), static_cast<std::int64_t>(cols)},
                                     std::span<const float>(out), tensor::Device::cpu()));
}
auto get(const YAML::Node& config, const char* key) -> std::int32_t { return config[key].as<std::int32_t>(); }

auto intermediate_size(const YAML::Node& config) -> std::int32_t {
    if (config["intermediate_size"] && !config["intermediate_size"].IsNull()) return get(config, "intermediate_size");
    return static_cast<std::int32_t>(get(config, "hidden_size") * config["mlp_ratio"].as<double>(4.0));
}

KIDI_MODULE(HostEmbeddings);
/// Learned position table and class token, combined on the host before upload.
class HostEmbeddingsImpl : public Module {
public:
    Tensor positions, class_token, class_position;
    HostEmbeddingsImpl(std::int32_t table, std::int32_t hidden) {
        const auto cpu = tensor::Device::cpu();
        register_parameter("position_embedding", positions, {table, hidden}, DType::F32, allocate_parameters, cpu);
        register_parameter("class_embedding", class_token, {hidden}, DType::F32, allocate_parameters, cpu);
        register_parameter("cls_position_embedding", class_position, {hidden}, DType::F32, allocate_parameters, cpu);
    }
};

KIDI_MODULE(EncoderMlp);
class EncoderMlpImpl : public Module {
public:
    EncoderMlpImpl(std::int32_t hidden, std::int32_t intermediate)
        : fc_(hidden, intermediate, true, true), proj_(intermediate, hidden, true, true) {
        register_module("c_fc", fc_);
        register_module("c_proj", proj_);
    }
    auto forward(ops::Context& context, const Tensor& input) const -> Tensor {
        return proj_->forward(context, context.gelu(fc_->forward(context, input)));
    }

private:
    layers::Linear fc_, proj_;
};

KIDI_MODULE(EncoderLayer);
class EncoderLayerImpl : public Module {
public:
    EncoderLayerImpl(std::int32_t hidden, std::int32_t intermediate, std::int32_t heads, float epsilon)
        : norm1_(hidden, epsilon), norm2_(hidden, epsilon), attention_(hidden, heads), mlp_(hidden, intermediate) {
        register_module("ln_1", norm1_);
        register_module("ln_2", norm2_);
        register_module("self_attn", attention_);
        register_module("mlp", mlp_);
        register_parameter("ls_1", scale1_, {hidden}, DType::F32);
        register_parameter("ls_2", scale2_, {hidden}, DType::F32);
    }
    auto forward(ops::Context& context, const Tensor& input, const Tensor& cosine, const Tensor& sine) const -> Tensor {
        auto hidden = context.add(
            input,
            context.multiply(attention_->forward(context, norm1_->forward(context, input), cosine, sine), scale1_));
        return context.add(hidden, context.multiply(mlp_->forward(context, norm2_->forward(context, hidden)), scale2_));
    }

private:
    layers::LayerNorm norm1_, norm2_;
    layers::VisionAttention attention_;
    EncoderMlp mlp_;
    Tensor scale1_, scale2_;
};

// Per-axis taps of F.interpolate(mode="bilinear", align_corners=False) with border clamping.
auto bilinear_taps(std::int32_t index, std::int32_t size, std::int32_t side)
    -> std::array<std::pair<std::int32_t, float>, 2> {
    const auto source = (static_cast<float>(index) + 0.5F) * static_cast<float>(side) / static_cast<float>(size) - 0.5F;
    const auto floor = std::floor(source);
    std::array<std::pair<std::int32_t, float>, 2> taps;
    for (std::int32_t offset = 0; offset < 2; ++offset) {
        const auto tap = static_cast<std::int32_t>(floor) + offset;
        taps[offset] = {std::clamp(tap, 0, side - 1), std::max(0.F, 1.F - std::abs(source - floor - offset))};
    }
    return taps;
}
} // namespace

struct Inkling2VisionImpl::State {
    std::int32_t hidden, heads, patch, merge, side, projection, output;
    float theta;
    ops::Context context{module_device};
    layers::Linear patch_embedding;
    HostEmbeddings embeddings;
    layers::LayerNorm pre_norm;
    ModuleList<EncoderLayerImpl> layers;
    layers::Linear proj_in, proj_out;

    explicit State(const YAML::Node& config)
        : hidden(get(config, "hidden_size")),
          heads(get(config, "num_attention_heads")),
          patch(get(config, "native_patch_size")),
          merge(get(config, "adapter_merge_size")),
          side(get(config, "posemb_grid_size")),
          projection(get(config, "projection_hidden_dim")),
          output(get(config, "text_hidden_size")),
          theta(config["rope_parameters"] ? config["rope_parameters"]["rope_theta"].as<float>(10000.F) : 10000.F),
          patch_embedding(3 * patch * patch, hidden, true, false),
          embeddings(side * side, hidden),
          pre_norm(hidden, config["layer_norm_eps"].as<float>(1e-5F)),
          proj_in(hidden * merge * merge, projection, true, config["projector_bias"].as<bool>(false)),
          proj_out(projection, output, true, config["projector_bias"].as<bool>(false)) {
        const auto epsilon = config["layer_norm_eps"].as<float>(1e-5F);
        for (std::int32_t index = 0; index < get(config, "num_hidden_layers"); ++index)
            layers->push_back(EncoderLayer(hidden, intermediate_size(config), heads, epsilon));
    }
};

auto Inkling2VisionImpl::validate_config(const YAML::Node& config) -> Result<void> {
    try {
        const auto hidden = get(config, "hidden_size"), heads = get(config, "num_attention_heads");
        const auto rope = config["rope_parameters"];
        if (!config.IsMap() || config["hidden_act"].as<std::string>("gelu") != "gelu" ||
            config["num_channels"].as<std::int32_t>(3) != 3 || hidden <= 0 || heads <= 0 || hidden % heads ||
            (hidden / heads) % 4 || get(config, "num_hidden_layers") <= 0 || intermediate_size(config) <= 0 ||
            get(config, "native_patch_size") <= 0 || get(config, "adapter_merge_size") <= 0 ||
            get(config, "posemb_grid_size") <= 0 || get(config, "projection_hidden_dim") <= 0 ||
            get(config, "text_hidden_size") <= 0 ||
            (rope && rope.IsMap() && rope["rope_type"].as<std::string>("axial") != "axial"))
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "unsupported Inkling-2 vision configuration"});
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, error.what()});
    }
}

Inkling2VisionImpl::Inkling2VisionImpl(const YAML::Node& config) {
    if (auto valid = validate_config(config); !valid) throw ops::Failure(valid.error());
    impl_ = std::make_unique<State>(config);
    config_ = YAML::Clone(config);
    register_module("patch_embedding", impl_->patch_embedding);
    register_module("embeddings", impl_->embeddings);
    register_module("ln_pre", impl_->pre_norm);
    register_module("layers", impl_->layers);
    register_module("proj_in", impl_->proj_in);
    register_module("proj_out", impl_->proj_out);
}
Inkling2VisionImpl::~Inkling2VisionImpl() = default;

auto Inkling2VisionImpl::output_dim() const noexcept -> std::int32_t { return impl_->output; }
auto Inkling2VisionImpl::release_workspaces() -> void { impl_->context.release_workspaces(); }

auto Inkling2VisionImpl::state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> {
    using checkpoint::StateMappingOp;
    return {
        {.sources = {R"(^(?!model\.visual\.).*)"}, .op = StateMappingOp::IGNORE},
        {.sources = {R"(^model\.visual\.backbone\.embeddings\.patch_embedding\.weight$)"},
         .destination = "patch_embedding.weight"},
        {.sources = {R"(^model\.visual\.backbone\.embeddings\.(\w+)$)"}, .destination = "embeddings.$1"},
        {.sources = {R"(^model\.visual\.backbone\.layers\.(\d+)\.self_attn\.q_proj\.(weight|bias)$)",
                     "model.visual.backbone.layers.$1.self_attn.k_proj.$2",
                     "model.visual.backbone.layers.$1.self_attn.v_proj.$2"},
         .destination = "layers.$1.self_attn.qkv.$2"},
        {.sources = {R"(^model\.visual\.backbone\.layers\.(\d+)\.self_attn\.out_proj\.(weight|bias)$)"},
         .destination = "layers.$1.self_attn.proj.$2"},
        {.sources = {R"(^model\.visual\.backbone\.layers\.(\d+)\.ls_([12])\.gamma$)"},
         .destination = "layers.$1.ls_$2"},
        {.sources = {R"(^model\.visual\.backbone\.(.+)$)"}, .destination = "$1"},
        {.sources = {R"(^model\.visual\.(.+)$)"}, .destination = "$1"},
    };
}

// The checkpoint rotates interleaved (even, odd) channel pairs; reordering each query and key head to
// [even channels, odd channels] turns that into the half-split rotation `ops::Context::rotary` applies.
auto Inkling2VisionImpl::set_checkpoint(const checkpoint::Weights& weights) -> Result<void> {
    std::optional<checkpoint::Weights> expanded;
    try {
        bool has_q4_vision = false;
        for (const auto& name : weights.names()) {
            if (name.starts_with(Q4_VISION_PREFIX) && name.ends_with(".values")) {
                has_q4_vision = true;
                break;
            }
        }
        if (has_q4_vision) {
            expanded.emplace(require(weights.mapped({})));
            for (const auto& name : weights.names()) {
                if (!name.starts_with(Q4_VISION_PREFIX) || !name.ends_with(".values")) continue;
                const auto suffix = name.substr(Q4_VISION_PREFIX.size(),
                                                name.size() - Q4_VISION_PREFIX.size() - std::string_view(".values").size());
                const auto vals = require(weights.tensor(name));
                const auto scs = require(weights.tensor(std::string(Q4_VISION_PREFIX) + suffix + ".scales"));
                require(expanded->add(std::string(VISION_PREFIX) + suffix, unpack_q4_g32(vals, scs)));
            }
        }
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
    auto state = prepare_checkpoint(expanded ? *expanded : weights);
    if (!state) return std::unexpected(std::move(state.error()));
    try {
        const auto hidden = static_cast<std::size_t>(impl_->hidden);
        const auto width = hidden / static_cast<std::size_t>(impl_->heads);
        for (auto& [name, value] : *state) {
            if (!name.ends_with(".self_attn.qkv.weight") && !name.ends_with(".self_attn.qkv.bias")) continue;
            const auto source = require(std::as_const(value).data<float>());
            const auto columns = source.size() / (3 * hidden);
            std::vector<float> reordered(source.begin(), source.end());
            for (std::size_t head = 0; head < 2 * hidden; head += width)
                for (std::size_t channel = 0; channel < width; ++channel) {
                    const auto from = head + (channel < width / 2 ? 2 * channel : 2 * (channel - width / 2) + 1);
                    std::copy_n(source.begin() + (from * columns), columns,
                                reordered.begin() + ((head + channel) * columns));
                }
            std::vector<std::int64_t> shape(value.shape().begin(), value.shape().end());
            value = require(Tensor::from_host(shape, std::span<const float>(reordered), value.device()));
        }
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
    return set_state(*state);
}

auto inkling2_image_options(const YAML::Node& config, const VisionModel::ImageRequest& request)
    -> image::Inkling2ImageOptions {
    return {.patch = config["native_patch_size"].as<std::int32_t>(),
            .merge = config["adapter_merge_size"].as<std::int32_t>(),
            .max_tokens = request.tokens > 0 ? static_cast<std::size_t>(request.tokens) : 0,
            .max_pixels = request.max_pixels ? request.max_pixels : image::MAX_RESIZED_PIXELS};
}

auto Inkling2VisionImpl::encode_image(std::span<const std::uint8_t> encoded, const ImageRequest& request)
    -> Result<EmbeddingSpan> {
    const auto pixels = image::prepare_inkling2(encoded, inkling2_image_options(config_, request));
    if (!pixels) return std::unexpected(pixels.error());
    auto embeddings = forward(*pixels);
    if (!embeddings) return std::unexpected(std::move(embeddings.error()));
    return EmbeddingSpan{.embeddings = std::move(*embeddings), .grid = {1, pixels->rows, pixels->columns}};
}

auto Inkling2VisionImpl::forward(const image::Inkling2Image& image) -> Result<Tensor> {
    try {
        auto& state = *impl_;
        auto& context = state.context;
        const auto merge = state.merge;
        const auto width = static_cast<std::size_t>(3) * state.patch * state.patch;
        const auto grid_h = image.rows * merge, grid_w = image.columns * merge;
        const std::int64_t patches = static_cast<std::int64_t>(grid_h) * grid_w, length = patches + 1;
        if (image.rows <= 0 || image.columns <= 0 || image.patches.size() != static_cast<std::size_t>(patches) * width)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Inkling-2 image patches"});

        // Sequence row 0 is the class token at rotary position (0, 0); patch rows follow in spatial-merge block
        // order at 1-based (row, column) positions.
        const auto hidden = static_cast<std::size_t>(state.hidden);
        const auto table = require(std::as_const(state.embeddings->positions).data<float>());
        const auto class_token = require(std::as_const(state.embeddings->class_token).data<float>());
        const auto class_position = require(std::as_const(state.embeddings->class_position).data<float>());
        std::vector<float> positions(static_cast<std::size_t>(length) * hidden);
        std::vector<std::pair<std::int32_t, std::int32_t>> coordinates(static_cast<std::size_t>(length));
        for (std::size_t channel = 0; channel < hidden; ++channel)
            positions[channel] = class_token[channel] + class_position[channel];
        for (std::int64_t index = 0; index < patches; ++index) {
            const auto in_column = index % merge, in_row = (index / merge) % merge;
            const auto block_column = (index / (merge * merge)) % image.columns;
            const auto block_row = index / (static_cast<std::int64_t>(merge) * merge * image.columns);
            const auto row = static_cast<std::int32_t>(block_row * merge + in_row);
            const auto column = static_cast<std::int32_t>(block_column * merge + in_column);
            coordinates[index + 1] = {row + 1, column + 1};
            auto* out = positions.data() + (index + 1) * hidden;
            for (const auto& [row_tap, row_weight] : bilinear_taps(row, grid_h, state.side))
                for (const auto& [column_tap, column_weight] : bilinear_taps(column, grid_w, state.side)) {
                    const auto weight = row_weight * column_weight;
                    const auto* source =
                        table.data() + (static_cast<std::size_t>(row_tap) * state.side + column_tap) * hidden;
                    for (std::size_t channel = 0; channel < hidden; ++channel) out[channel] += weight * source[channel];
                }
        }

        // Axial rotary after the head reordering in `set_checkpoint`: half table [column, row] * frequencies.
        const auto quarter = state.hidden / state.heads / 4;
        std::vector<float> cosine(static_cast<std::size_t>(length) * 2 * quarter), sine(cosine.size());
        for (std::int64_t index = 0; index < length; ++index) {
            const auto [row, column] = coordinates[index];
            for (std::int32_t axis = 0; axis < 2; ++axis)
                for (std::int32_t channel = 0; channel < quarter; ++channel) {
                    const auto frequency =
                        1.0 / std::pow(static_cast<double>(state.theta), 2.0 * channel / (2.0 * quarter));
                    const auto angle = static_cast<float>(axis ? row : column) * static_cast<float>(frequency);
                    const auto offset = (index * 2 + axis) * quarter + channel;
                    cosine[offset] = std::cos(angle);
                    sine[offset] = std::sin(angle);
                }
        }

        const auto device = this->device();
        const auto pixels = require(Tensor::from_host({1, patches, static_cast<std::int64_t>(width)},
                                                      std::span<const float>(image.patches), device));
        const auto position_rows =
            require(Tensor::from_host({1, length, state.hidden}, std::span<const float>(positions), device));
        const auto cos =
            require(Tensor::from_host({1, length, 1, 2 * quarter}, std::span<const float>(cosine), device));
        const auto sin = require(Tensor::from_host({1, length, 1, 2 * quarter}, std::span<const float>(sine), device));

        auto values = require(Tensor::zeros({1, length, state.hidden}, DType::F32, device));
        context.copy_slice_(values, state.patch_embedding->forward(context, pixels), 1, 1);
        values = state.pre_norm->forward(context, context.add(values, position_rows));
        for (const auto& layer : *state.layers) values = layer->forward(context, values, cos, sin);
        const auto tokens = patches / (merge * merge);
        const auto merged = context.reshape(context.slice(values, 1, 1, patches),
                                            {1, tokens, static_cast<std::int64_t>(state.hidden) * merge * merge});
        auto output = state.proj_out->forward(context, context.gelu(state.proj_in->forward(context, merged)));
        context.synchronize();
        return output;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

} // namespace kidi::model
