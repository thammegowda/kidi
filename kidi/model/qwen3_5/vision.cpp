#include "kidi/model/qwen3_5/vision.h"
#include "kidi/layers/linear.h"
#include "kidi/layers/transformer.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace kidi::model {
using ops::require;
using tensor::DType;
using tensor::Tensor;

namespace {
auto get(const YAML::Node& config, const char* key) -> std::int32_t { return config[key].as<std::int32_t>(); }

KIDI_MODULE(PatchEmbed);
/// Conv3d with stride == kernel, applied as one projection over flattened (channel, time, row, column) patches.
class PatchEmbedImpl : public Module {
public:
    PatchEmbedImpl(std::int32_t hidden, std::int32_t channels, std::int32_t temporal, std::int32_t patch)
        : hidden_(hidden), inputs_(channels * temporal * patch * patch) {
        register_parameter("weight", weight_, {hidden, channels, temporal, patch, patch}, DType::F32);
        register_parameter("bias", bias_, {hidden}, DType::F32);
    }
    auto forward(ops::Context& context, const Tensor& patches) const -> Tensor {
        return context.linear(patches, context.reshape(weight_, {hidden_, inputs_}), bias_, true);
    }

private:
    std::int64_t hidden_, inputs_;
    Tensor weight_, bias_;
};

KIDI_MODULE(PositionTable);
class PositionTableImpl : public Module {
public:
    Tensor weight;
    PositionTableImpl(std::int32_t positions, std::int32_t hidden) {
        // Interpolated positions are assembled on the host, so the table never needs a device read-back.
        register_parameter("weight", weight, {positions, hidden}, DType::F32, allocate_parameters,
                           tensor::Device::cpu());
    }
};

KIDI_MODULE(VisionMlp);
class VisionMlpImpl : public Module {
public:
    VisionMlpImpl(std::int32_t input, std::int32_t intermediate, std::int32_t output, bool approximate)
        : approximate_(approximate), fc1_(input, intermediate, true, true), fc2_(intermediate, output, true, true) {
        register_module("linear_fc1", fc1_);
        register_module("linear_fc2", fc2_);
    }
    auto forward(ops::Context& context, const Tensor& input) const -> Tensor {
        return fc2_->forward(context, context.gelu(fc1_->forward(context, input), approximate_));
    }

private:
    bool approximate_;
    layers::Linear fc1_, fc2_;
};

KIDI_MODULE(VisionBlock);
class VisionBlockImpl : public Module {
public:
    VisionBlockImpl(std::int32_t hidden, std::int32_t intermediate, std::int32_t heads)
        : norm1_(hidden, 1e-6F),
          norm2_(hidden, 1e-6F),
          attention_(hidden, heads),
          mlp_(hidden, intermediate, hidden, true) {
        register_module("norm1", norm1_);
        register_module("norm2", norm2_);
        register_module("attn", attention_);
        register_module("mlp", mlp_);
    }
    auto forward(ops::Context& context, const Tensor& input, const Tensor& cosine, const Tensor& sine,
                 std::int64_t frames) const -> Tensor {
        auto hidden =
            context.add(input, attention_->forward(context, norm1_->forward(context, input), cosine, sine, frames));
        return context.add(hidden, mlp_->forward(context, norm2_->forward(context, hidden)));
    }

private:
    layers::LayerNorm norm1_, norm2_;
    layers::VisionAttention attention_;
    VisionMlp mlp_;
};

KIDI_MODULE(PatchMerger);
class PatchMergerImpl : public Module {
public:
    PatchMergerImpl(std::int32_t hidden, std::int32_t merged, std::int32_t output)
        : merged_(merged), norm_(hidden, 1e-6F), mlp_(merged, merged, output, false) {
        register_module("norm", norm_);
        register_module("mlp", mlp_);
    }
    auto forward(ops::Context& context, const Tensor& input) const -> Tensor {
        const auto rows = static_cast<std::int64_t>(input.numel()) / merged_;
        return mlp_->forward(context, context.reshape(norm_->forward(context, input), {1, rows, merged_}));
    }

private:
    std::int64_t merged_;
    layers::LayerNorm norm_;
    VisionMlp mlp_;
};

// Per-axis taps of F.interpolate(mode="bilinear", align_corners=True) with border clamping.
auto bilinear_taps(std::int32_t index, std::int32_t size, std::int32_t side)
    -> std::array<std::pair<std::int32_t, float>, 2> {
    const auto source =
        static_cast<float>(index) * static_cast<float>(side - 1) / static_cast<float>(std::max(size - 1, 1));
    const auto floor = std::floor(source);
    std::array<std::pair<std::int32_t, float>, 2> taps;
    for (std::int32_t offset = 0; offset < 2; ++offset) {
        const auto tap = static_cast<std::int32_t>(floor) + offset;
        taps[offset] = {std::clamp(tap, 0, side - 1), std::max(0.F, 1.F - std::abs(source - floor - offset))};
    }
    return taps;
}
} // namespace

struct Qwen3_5VisionImpl::State {
    std::int32_t hidden, heads, channels, patch, temporal, merge, side;
    float theta;
    ops::Context context{module_device};
    PatchEmbed patch_embed;
    PositionTable positions;
    ModuleList<VisionBlockImpl> blocks;
    PatchMerger merger;

    State(const YAML::Node& config, std::int32_t output)
        : hidden(get(config, "hidden_size")),
          heads(get(config, "num_heads")),
          channels(config["in_channels"].as<std::int32_t>(3)),
          patch(get(config, "patch_size")),
          temporal(get(config, "temporal_patch_size")),
          merge(get(config, "spatial_merge_size")),
          side(static_cast<std::int32_t>(std::lround(std::sqrt(get(config, "num_position_embeddings"))))),
          theta(config["rope_parameters"] ? config["rope_parameters"]["rope_theta"].as<float>(10000.F) : 10000.F),
          patch_embed(hidden, channels, temporal, patch),
          positions(get(config, "num_position_embeddings"), hidden),
          merger(hidden, hidden * merge * merge, output) {
        for (std::int32_t index = 0; index < get(config, "depth"); ++index)
            blocks->push_back(VisionBlock(hidden, get(config, "intermediate_size"), heads));
    }
};

auto Qwen3_5VisionImpl::validate_config(const YAML::Node& config) -> Result<void> {
    try {
        const auto hidden = get(config, "hidden_size"), heads = get(config, "num_heads");
        const auto positions = get(config, "num_position_embeddings");
        const auto side = static_cast<std::int32_t>(std::lround(std::sqrt(positions)));
        if (!config.IsMap() || config["hidden_act"].as<std::string>("gelu_pytorch_tanh") != "gelu_pytorch_tanh" ||
            config["in_channels"].as<std::int32_t>(3) != 3 || hidden <= 0 || heads <= 0 || hidden % heads ||
            (hidden / heads) % 4 || get(config, "depth") <= 0 || get(config, "intermediate_size") <= 0 ||
            get(config, "patch_size") <= 0 || get(config, "temporal_patch_size") <= 0 ||
            get(config, "spatial_merge_size") <= 0 || get(config, "out_hidden_size") <= 0 || side < 2 ||
            side * side != positions)
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "unsupported Qwen3.5 vision configuration"});
        if (const auto deepstack = config["deepstack_visual_indexes"];
            deepstack && deepstack.IsSequence() && deepstack.size())
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Qwen3.5 deepstack vision features are unsupported"});
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, error.what()});
    }
}

Qwen3_5VisionImpl::Qwen3_5VisionImpl(const YAML::Node& config)
    : VisionModel(config.IsMap() ? config["out_hidden_size"].as<std::int32_t>(0) : 0) {
    if (auto valid = validate_config(config); !valid) throw ops::Failure(valid.error());
    impl_ = std::make_unique<State>(config, output_dim());
    config_ = YAML::Clone(config);
    register_module("patch_embed", impl_->patch_embed);
    register_module("pos_embed", impl_->positions);
    register_module("blocks", impl_->blocks);
    register_module("merger", impl_->merger);
}
Qwen3_5VisionImpl::~Qwen3_5VisionImpl() = default;

auto Qwen3_5VisionImpl::release_workspaces() -> void { impl_->context.release_workspaces(); }

auto Qwen3_5VisionImpl::state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> {
    using checkpoint::StateMappingOp;
    return {
        {.sources = {R"(^(?!model\.visual\.).*)"}, .op = StateMappingOp::IGNORE},
        {.sources = {R"(^model\.visual\.patch_embed\.proj\.(weight|bias)$)"}, .destination = "patch_embed.$1"},
        {.sources = {R"(^model\.visual\.merger\.(linear_fc[12])\.(weight|bias)$)"}, .destination = "merger.mlp.$1.$2"},
        {.sources = {R"(^model\.visual\.(.+)$)"}, .destination = "$1"},
    };
}

auto qwen3_5_image_options(const YAML::Node& config, const VisionModel::ImageRequest& request)
    -> image::Qwen3_5ImageOptions {
    image::Qwen3_5ImageOptions options{.patch = config["patch_size"].as<std::int32_t>(),
                                       .merge = config["spatial_merge_size"].as<std::int32_t>(),
                                       .temporal = config["temporal_patch_size"].as<std::int32_t>()};
    const auto unit = static_cast<std::size_t>(options.patch) * options.merge;
    options.max_pixels = request.max_pixels ? request.max_pixels : image::MAX_RESIZED_PIXELS;
    if (request.tokens > 0)
        options.max_pixels = std::min(options.max_pixels, static_cast<std::size_t>(request.tokens) * unit * unit);
    options.min_pixels = std::min(options.min_pixels, options.max_pixels);
    return options;
}

auto Qwen3_5VisionImpl::image_tokens(const YAML::Node& config, std::span<const std::uint8_t> encoded,
                                     const ImageRequest& request) -> Result<std::size_t> {
    return image::qwen3_5_image_tokens(encoded, qwen3_5_image_options(config, request));
}

auto Qwen3_5VisionImpl::encode_image(std::span<const std::uint8_t> encoded, const ImageRequest& request)
    -> Result<EmbeddingSpan> {
    const auto pixels = image::prepare_qwen3_5(encoded, qwen3_5_image_options(config_, request));
    if (!pixels) return std::unexpected(pixels.error());
    auto embeddings = forward(*pixels);
    if (!embeddings) return std::unexpected(std::move(embeddings.error()));
    const auto merge = impl_->merge;
    return EmbeddingSpan{.embeddings = std::move(*embeddings),
                         .grid = {pixels->grid_t, pixels->grid_h / merge, pixels->grid_w / merge}};
}

auto Qwen3_5VisionImpl::forward(const image::Qwen3_5Image& image) -> Result<Tensor> {
    try {
        auto& state = *impl_;
        auto& context = state.context;
        const auto merge = state.merge;
        const auto width = static_cast<std::size_t>(state.channels) * state.temporal * state.patch * state.patch;
        const std::int64_t frame = static_cast<std::int64_t>(image.grid_h) * image.grid_w;
        const std::int64_t length = frame * image.grid_t;
        if (image.grid_t <= 0 || image.grid_h <= 0 || image.grid_w <= 0 || image.grid_h % merge ||
            image.grid_w % merge || image.patches.size() != static_cast<std::size_t>(length) * width)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Qwen3.5 image patches"});

        // Patch (row, column) coordinates in spatial-merge block order, repeated per frame.
        std::vector<std::pair<std::int32_t, std::int32_t>> coordinates(static_cast<std::size_t>(frame));
        const auto blocks_w = image.grid_w / merge;
        for (std::int64_t index = 0; index < frame; ++index) {
            const auto in_column = index % merge, in_row = (index / merge) % merge;
            const auto block_column = (index / (merge * merge)) % blocks_w;
            const auto block_row = index / (static_cast<std::int64_t>(merge) * merge * blocks_w);
            coordinates[index] = {static_cast<std::int32_t>(block_row * merge + in_row),
                                  static_cast<std::int32_t>(block_column * merge + in_column)};
        }

        const auto hidden = static_cast<std::size_t>(state.hidden);
        const auto table = require(std::as_const(state.positions->weight).data<float>());
        std::vector<float> positions(static_cast<std::size_t>(length) * hidden);
        for (std::int64_t index = 0; index < frame; ++index) {
            const auto [row, column] = coordinates[index];
            const auto rows = bilinear_taps(row, image.grid_h, state.side);
            const auto columns = bilinear_taps(column, image.grid_w, state.side);
            auto* out = positions.data() + index * hidden;
            for (const auto& [row_tap, row_weight] : rows)
                for (const auto& [column_tap, column_weight] : columns) {
                    const auto weight = row_weight * column_weight;
                    const auto* source =
                        table.data() + (static_cast<std::size_t>(row_tap) * state.side + column_tap) * hidden;
                    for (std::size_t channel = 0; channel < hidden; ++channel) out[channel] += weight * source[channel];
                }
        }
        for (std::int64_t time = 1; time < image.grid_t; ++time)
            std::copy_n(positions.begin(), frame * hidden, positions.begin() + time * frame * hidden);

        // Axial rotary: the half table is [row * frequencies, column * frequencies].
        const auto quarter = state.hidden / state.heads / 4;
        std::vector<float> cosine(static_cast<std::size_t>(length) * 2 * quarter), sine(cosine.size());
        for (std::int64_t index = 0; index < length; ++index) {
            const auto [row, column] = coordinates[index % frame];
            for (std::int32_t axis = 0; axis < 2; ++axis)
                for (std::int32_t channel = 0; channel < quarter; ++channel) {
                    const auto frequency =
                        1.0 / std::pow(static_cast<double>(state.theta), 2.0 * channel / (2.0 * quarter));
                    const auto angle = static_cast<float>(axis ? column : row) * static_cast<float>(frequency);
                    const auto offset = (index * 2 + axis) * quarter + channel;
                    cosine[offset] = std::cos(angle);
                    sine[offset] = std::sin(angle);
                }
        }

        const auto device = this->device();
        const auto patches = require(Tensor::from_host({1, length, static_cast<std::int64_t>(width)},
                                                       std::span<const float>(image.patches), device));
        const auto position_rows =
            require(Tensor::from_host({1, length, state.hidden}, std::span<const float>(positions), device));
        const auto cos =
            require(Tensor::from_host({1, length, 1, 2 * quarter}, std::span<const float>(cosine), device));
        const auto sin = require(Tensor::from_host({1, length, 1, 2 * quarter}, std::span<const float>(sine), device));

        auto values = context.add(state.patch_embed->forward(context, patches), position_rows);
        for (const auto& block : *state.blocks) values = block->forward(context, values, cos, sin, image.grid_t);
        auto output = state.merger->forward(context, values);
        context.synchronize();
        return output;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

} // namespace kidi::model
