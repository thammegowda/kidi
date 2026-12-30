#include "kidi/model/muse_glimmer_vision.h"

#include "kidi/image/qwen3_5.h"
#include "kidi/layers/gemma4.h"
#include "kidi/layers/transformer.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace kidi::model {
using ops::require;
using tensor::DType;
using tensor::Tensor;

namespace {
auto get(const YAML::Node& config, const char* name) -> std::int32_t { return config[name].as<std::int32_t>(); }

auto resize(std::int32_t width, std::int32_t height, std::int32_t patch, std::int32_t merge,
            std::size_t maximum) -> std::pair<std::int32_t, std::int32_t> {
    const auto unit = patch * merge;
    double h = static_cast<double>(height) / unit, w = static_cast<double>(width) / unit;
    if (h * w > maximum) {
        h = std::sqrt(maximum * static_cast<double>(height) / width);
        w = h * static_cast<double>(width) / height;
    }
    double best = INFINITY;
    std::pair<std::int32_t, std::int32_t> result{unit, unit};
    for (const auto row : {std::max(1, static_cast<int>(std::floor(h))), std::max(1, static_cast<int>(std::ceil(h)))})
        for (const auto column :
             {std::max(1, static_cast<int>(std::floor(w))), std::max(1, static_cast<int>(std::ceil(w)))}) {
            if (static_cast<std::size_t>(row) * column > maximum) continue;
            const auto difference = std::abs(static_cast<double>(row) / column - static_cast<double>(height) / width);
            if (difference < best) {
                best = difference;
                result = {column * unit, row * unit};
            }
        }
    return result;
}

auto options(const YAML::Node& config, const VisionModel::ImageRequest& request) -> image::Qwen3_5ImageOptions {
    return {.patch = get(config, "patch_size"),
            .merge = get(config, "merge_size"),
            .temporal = get(config, "patch_temporal"),
            .min_pixels = 0,
            .max_pixels = request.max_pixels ? request.max_pixels : image::MAX_RESIZED_PIXELS};
}

auto limit(const YAML::Node& config, const VisionModel::ImageRequest& request) -> std::size_t {
    const auto maximum = config["max_image_tokens"].as<std::size_t>(4096);
    auto result = std::min(maximum, request.tokens > 0 ? static_cast<std::size_t>(request.tokens) : maximum);
    if (request.max_pixels) {
        const auto unit = static_cast<std::size_t>(get(config, "patch_size")) * get(config, "merge_size");
        result = std::min(result, std::max(std::size_t{1}, request.max_pixels / (unit * unit)));
    }
    return std::max(std::size_t{1}, result);
}

auto image_options(const YAML::Node& config, const VisionModel::ImageRequest& request) -> image::Qwen3_5ImageOptions {
    auto result = options(config, request);
    const auto unit = static_cast<std::size_t>(result.patch) * result.merge;
    result.max_pixels = std::min(result.max_pixels, limit(config, request) * unit * unit);
    return result;
}

auto patchify(std::span<const std::uint8_t> encoded, const YAML::Node& config,
              const VisionModel::ImageRequest& request) -> Result<image::Qwen3_5Image> {
    const auto opts = image_options(config, request);
    const auto maximum = limit(config, request);
    auto resized = image::decode_resized(
        encoded,
        [&](std::int32_t width, std::int32_t height) { return resize(width, height, opts.patch, opts.merge, maximum); },
        image::Resample::Pillow);
    if (!resized) return std::unexpected(resized.error());
    auto patches = image::qwen3_5_patchify(*resized, opts);
    if (!patches) return patches;
    const auto width = static_cast<std::size_t>(3) * opts.temporal * opts.patch * opts.patch;
    std::vector<float> reordered(patches->patches.size());
    for (std::int32_t y = 0; y < patches->grid_h; ++y)
        for (std::int32_t x = 0; x < patches->grid_w; ++x) {
            const auto index =
                ((y / opts.merge) * (patches->grid_w / opts.merge) + x / opts.merge) * (opts.merge * opts.merge) +
                (y % opts.merge) * opts.merge + x % opts.merge;
            const auto row = static_cast<std::size_t>(y) * patches->grid_w + x;
            auto* destination = reordered.data() + row * width;
            const auto* source = patches->patches.data() + index * width;
            for (std::size_t channel = 0; channel < 3; ++channel)
                for (std::int32_t frame = 0; frame < opts.temporal; ++frame)
                    for (std::size_t pixel = 0; pixel < static_cast<std::size_t>(opts.patch) * opts.patch; ++pixel)
                        *destination++ = source[(channel * opts.temporal + frame) * opts.patch * opts.patch + pixel];
        }
    // The reference lays out (temporal, channel, row, column), not (channel, temporal, row, column).
    for (std::int32_t row = 0; row < patches->grid_h * patches->grid_w; ++row) {
        auto* destination = patches->patches.data() + row * width;
        const auto* source = reordered.data() + row * width;
        for (std::int32_t frame = 0; frame < opts.temporal; ++frame)
            for (std::int32_t channel = 0; channel < 3; ++channel)
                for (std::size_t pixel = 0; pixel < static_cast<std::size_t>(opts.patch) * opts.patch; ++pixel)
                    *destination++ = source[(channel * opts.temporal + frame) * opts.patch * opts.patch + pixel];
    }
    return patches;
}

auto taps(std::int32_t index, std::int32_t size, std::int32_t side) -> std::array<std::pair<int, float>, 2> {
    const auto position = (index + 0.5F) * side / size - 0.5F;
    const auto floor = static_cast<int>(std::floor(position));
    std::array<std::pair<int, float>, 2> result;
    for (int offset = 0; offset < 2; ++offset) {
        const auto tap = floor + offset;
        result[offset] = {std::clamp(tap, 0, side - 1),
                          tap < 0 || tap >= side ? 0.F : std::max(0.F, 1.F - std::abs(position - tap))};
    }
    return result;
}

KIDI_MODULE(Patch);
class PatchImpl : public Module {
public:
    Tensor positions;
    PatchImpl(std::int32_t patch, std::int32_t temporal, std::int32_t hidden, std::int32_t side)
        : projection_(3 * temporal * patch * patch, hidden, true, false) {
        register_module("patch_embedding", projection_);
        register_parameter("position_embedding_table", positions, {side * side, hidden}, DType::F32,
                           allocate_parameters, tensor::Device::cpu());
    }
    auto forward(ops::Context& context, const Tensor& input) const -> Tensor {
        return projection_->forward(context, input);
    }

private:
    layers::Linear projection_;
};

KIDI_MODULE(Mlp);
class MlpImpl : public Module {
public:
    MlpImpl(std::int32_t input, std::int32_t intermediate, std::int32_t output, bool bias, bool final_gelu = false)
        : first_(input, intermediate, true, bias), second_(intermediate, output, true, bias), final_gelu_(final_gelu) {
        register_module("fc1", first_);
        register_module("fc2", second_);
    }
    auto forward(ops::Context& context, const Tensor& input) const -> Tensor {
        auto result = second_->forward(context, context.gelu(first_->forward(context, input)));
        return final_gelu_ ? context.gelu(result) : result;
    }

private:
    layers::Linear first_, second_;
    bool final_gelu_;
};

KIDI_MODULE(VisionBlock);
class VisionBlockImpl : public Module {
public:
    VisionBlockImpl(std::int32_t hidden, std::int32_t intermediate, std::int32_t heads, float epsilon)
        : norm1_(hidden, epsilon),
          norm2_(hidden, epsilon),
          attention_(hidden, heads),
          mlp_(hidden, intermediate, hidden, true) {
        register_module("norm1", norm1_);
        register_module("norm2", norm2_);
        register_module("attn", attention_);
        register_module("mlp", mlp_);
    }
    auto forward(ops::Context& context, const Tensor& input, const Tensor& cosine, const Tensor& sine,
                 std::span<const std::int64_t> boundaries, bool window) const -> Tensor {
        const auto normalized = norm1_->forward(context, input);
        const auto attended = window ? attention_->forward_segments(context, normalized, cosine, sine, boundaries)
                                     : attention_->forward(context, normalized, cosine, sine);
        auto output = context.add(input, attended);
        return context.add(output, mlp_->forward(context, norm2_->forward(context, output)));
    }

private:
    layers::LayerNorm norm1_, norm2_;
    layers::VisionAttention attention_;
    Mlp mlp_;
};

auto index_tensor(std::span<const std::int32_t> indices, tensor::Device device) -> Tensor {
    return require(Tensor::from_host({static_cast<std::int64_t>(indices.size())}, indices, device));
}
} // namespace

struct MuseGlimmerVisionImpl::State {
    std::int32_t hidden, heads, patch, temporal, merge, side, window;
    float theta;
    std::vector<bool> windows;
    ops::Context context{module_device, false, std::nullopt, module_dtype};
    Patch patch_embed;
    layers::LayerNorm pre, post;
    ModuleList<VisionBlockImpl> blocks;
    Mlp adapter;
    layers::Linear projection;
    layers::RmsNorm perception_norm;

    State(const YAML::Node& config, std::int32_t output)
        : hidden(get(config, "hidden_size")),
          heads(get(config, "num_attention_heads")),
          patch(get(config, "patch_size")),
          temporal(get(config, "patch_temporal")),
          merge(get(config, "merge_size")),
          side(get(config, "pos_emb_height")),
          window(get(config, "pos_emb_height")),
          theta(config["rope_parameters"]["rope_theta"].as<float>(10000.F)),
          patch_embed(patch, temporal, hidden, side),
          pre(hidden, config["layer_norm_eps"].as<float>(1e-5F)),
          post(hidden, config["layer_norm_eps"].as<float>(1e-5F)),
          adapter(get(config, "out_hidden_size"), get(config, "projector_hidden_size"),
                  get(config, "projector_hidden_size"), false, true),
          projection(get(config, "projector_hidden_size"), output, true, false),
          perception_norm(output, config["rms_norm_eps"].as<float>(1e-5F), false) {
        for (std::int32_t index = 0; index < get(config, "num_hidden_layers"); ++index) {
            windows.push_back(config["layer_types"][index].as<std::string>() == "window_attention");
            blocks->push_back(VisionBlock(hidden, get(config, "intermediate_size"), heads,
                                          config["layer_norm_eps"].as<float>(1e-5F)));
        }
    }
};

auto MuseGlimmerVisionImpl::validate_config(const YAML::Node& config) -> Result<void> {
    try {
        if (!config.IsMap() || config["model_type"].as<std::string>() != "muse_glimmer_vision" ||
            config["hidden_act"].as<std::string>("gelu") != "gelu" ||
            config["projector_hidden_act"].as<std::string>("gelu") != "gelu" ||
            !config["use_ij_pos_encoding"].as<bool>(true))
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "unsupported Muse Glimmer vision configuration"});
        const auto hidden = get(config, "hidden_size"), heads = get(config, "num_attention_heads");
        const auto merge = get(config, "merge_size"), side = get(config, "pos_emb_height");
        if (hidden <= 0 || heads <= 0 || hidden % heads || (hidden / heads) % 4 || side <= 0 ||
            side != get(config, "pos_emb_width") || get(config, "patch_size") <= 0 ||
            get(config, "patch_temporal") <= 0 || merge <= 0 ||
            get(config, "out_hidden_size") != hidden * merge * merge || get(config, "projector_hidden_size") <= 0 ||
            get(config, "text_hidden_size") <= 0)
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid Muse Glimmer vision dimensions"});
        const auto layers = get(config, "num_hidden_layers");
        const auto types = config["layer_types"];
        if (layers <= 0 || !types || !types.IsSequence() || types.size() != static_cast<std::size_t>(layers))
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "invalid Muse Glimmer vision layers"});
        for (const auto& type : types)
            if (const auto name = type.as<std::string>(); name != "window_attention" && name != "full_attention")
                return std::unexpected(Error{ErrorCode::UNSUPPORTED, "unsupported Muse Glimmer vision layer: " + name});
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, error.what()});
    }
}

MuseGlimmerVisionImpl::MuseGlimmerVisionImpl(const YAML::Node& config)
    : VisionModel(config.IsMap() ? config["text_hidden_size"].as<std::int32_t>(0) : 0) {
    if (auto valid = validate_config(config); !valid) throw ops::Failure(valid.error());
    impl_ = std::make_unique<State>(config, output_dim());
    config_ = YAML::Clone(config);
    register_module("patch_embedder", impl_->patch_embed);
    register_module("ln_pre", impl_->pre);
    register_module("ln_post", impl_->post);
    register_module("layers", impl_->blocks);
    register_module("vision_adapter", impl_->adapter);
    register_module("vision_projection", impl_->projection);
}
MuseGlimmerVisionImpl::~MuseGlimmerVisionImpl() = default;

auto MuseGlimmerVisionImpl::release_workspaces() -> void { impl_->context.release_workspaces(); }

auto MuseGlimmerVisionImpl::state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> {
    using checkpoint::StateMappingOp;
    return {
        {.sources = {R"(^lm_head\..*)"}, .op = StateMappingOp::IGNORE},
        {.sources = {R"(^model\.language_model\..*)"}, .op = StateMappingOp::IGNORE},
        {.sources = {R"(^model\.vision_tower\.(.+)$)"}, .destination = "$1"},
        {.sources = {R"(^model\.(vision_adapter|vision_projection)\.(.+)$)"}, .destination = "$1.$2"},
        {.sources = {R"(^layers\.(\d+)\.attn\.q_proj\.(weight|bias)$)", "layers.$1.attn.k_proj.$2",
                     "layers.$1.attn.v_proj.$2"},
         .destination = "layers.$1.attn.qkv.$2"},
        {.sources = {R"(^patch_embedder\.position_embedding_table\.weight$)"},
         .destination = "patch_embedder.position_embedding_table"},
    };
}

auto MuseGlimmerVisionImpl::tokens(const YAML::Node& config, std::span<const std::uint8_t> encoded,
                                   const ImageRequest& request) -> Result<std::size_t> {
    const auto size = image::decoded_size(encoded);
    if (!size) return std::unexpected(size.error());
    const auto opts = image_options(config, request);
    const auto target = resize(size->first, size->second, opts.patch, opts.merge, limit(config, request));
    const auto unit = opts.patch * opts.merge;
    return static_cast<std::size_t>(target.first / unit) * (target.second / unit);
}

auto MuseGlimmerVisionImpl::encode_image(std::span<const std::uint8_t> encoded,
                                         const ImageRequest& request) -> Result<EmbeddingSpan> {
    const auto image = patchify(encoded, config_, request);
    if (!image) return std::unexpected(image.error());
    try {
        auto& s = *impl_;
        auto& context = s.context;
        const auto height = image->grid_h, width = image->grid_w, hidden = s.hidden;
        const auto length = height * width;
        const auto row_width = static_cast<std::int64_t>(3 * s.temporal * s.patch * s.patch);
        const auto patches =
            require(Tensor::from_host({1, length, row_width}, std::span<const float>(image->patches), device()));
        const auto table = require(std::as_const(s.patch_embed->positions).data<float>());
        std::vector<float> positions(static_cast<std::size_t>(length) * hidden);
        for (std::int32_t index = 0; index < length; ++index) {
            auto* destination = positions.data() + static_cast<std::size_t>(index) * hidden;
            for (const auto& [column, cw] : taps(index % height, height, s.side))
                for (const auto& [row, rw] : taps(index / height, width, s.side)) {
                    const auto* source = table.data() + (static_cast<std::size_t>(row) * s.side + column) * hidden;
                    for (std::int32_t channel = 0; channel < hidden; ++channel)
                        destination[channel] += source[channel] * rw * cw;
                }
        }
        const auto pos = require(Tensor::from_host({1, length, hidden}, std::span<const float>(positions), device()));
        auto values = s.patch_embed->forward(context, patches);
        values = context.add(values, pos.dtype() == values.dtype() ? pos : context.cast(pos, values.dtype()));
        values = s.pre->forward(context, values);
        std::vector<std::int32_t> order, reverse(length);
        std::vector<std::int64_t> boundaries{0};
        for (std::int32_t top = 0; top < height; top += s.window)
            for (std::int32_t left = 0; left < width; left += s.window) {
                for (std::int32_t y = top; y < std::min(top + s.window, height); ++y)
                    for (std::int32_t x = left; x < std::min(left + s.window, width); ++x)
                        order.push_back(y * width + x);
                boundaries.push_back(static_cast<std::int64_t>(order.size()));
            }
        for (std::int32_t index = 0; index < length; ++index) reverse[order[index]] = index;
        const auto indices = index_tensor(order, device());
        values = context.gather(values, indices, 1);
        const auto half = hidden / s.heads / 2, quarter = half / 2;
        std::vector<float> cosine(static_cast<std::size_t>(length) * half), sine(cosine.size());
        for (std::int32_t index = 0; index < length; ++index) {
            const auto position = order[index], y = position / width, x = position % width;
            for (std::int32_t channel = 0; channel < quarter; ++channel) {
                const auto frequency = std::pow(s.theta, -2.F * channel / (2.F * quarter));
                for (std::int32_t axis = 0; axis < 2; ++axis) {
                    const auto angle = (axis ? y + 1 : x + 1) * frequency;
                    const auto offset = index * half + axis * quarter + channel;
                    cosine[offset] = std::cos(angle);
                    sine[offset] = std::sin(angle);
                }
            }
        }
        const auto cos = require(Tensor::from_host({1, length, 1, half}, std::span<const float>(cosine), device()));
        const auto sin = require(Tensor::from_host({1, length, 1, half}, std::span<const float>(sine), device()));
        for (std::size_t index = 0; index < s.windows.size(); ++index)
            values = s.blocks->at(index)->forward(context, values, cos, sin, boundaries, s.windows[index]);
        values = context.gather(values, index_tensor(reverse, device()), 1);
        values = s.post->forward(context, values);
        std::vector<std::int32_t> shuffle;
        for (std::int32_t y = 0; y < height; y += s.merge)
            for (std::int32_t x = 0; x < width; x += s.merge)
                for (std::int32_t dy = 0; dy < s.merge; ++dy)
                    for (std::int32_t dx = 0; dx < s.merge; ++dx) shuffle.push_back((y + dy) * width + x + dx);
        values = context.gather(values, index_tensor(shuffle, device()), 1);
        values = context.reshape(values, {1, length / (s.merge * s.merge), s.merge * s.merge, hidden});
        const std::array<std::int64_t, 4> axes{0, 1, 3, 2};
        values = context.reshape(context.transpose(values, axes),
                                 {1, length / (s.merge * s.merge), s.merge * s.merge * hidden});
        values = s.adapter->forward(context, values);
        values = s.projection->forward(context, values);
        values = s.perception_norm->forward(context, values);
        context.synchronize();
        return EmbeddingSpan{.embeddings = std::move(values)};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

} // namespace kidi::model
