#include "kidi/model/gemma4/vision.h"
#include "kidi/checkpoint/config.h"
#include "kidi/layers/decoder.h"
#include "kidi/runtime/parity_math.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <cstdint>
#include <utility>

namespace kidi::model {
using ops::require;
using tensor::DType;
using tensor::Tensor;

namespace {
using StageCallback = std::function<void(std::string_view, const Tensor&)>;

// CPU slices bound workspace memory. GPU projections and fused attention run whole to avoid fixed dispatch overhead.
#if defined(__ANDROID__)
constexpr std::int64_t VISION_ROWS = 256;
#else
constexpr std::int64_t VISION_ROWS = 32;
#endif
auto slice_rows(const ops::Context& context, bool attention) -> std::int64_t {
    const auto& profile = context.device().profile();
    if (profile.host) {
        if (attention && context.precision() == core::InferencePrecision::QAT_FP32)
            return std::numeric_limits<std::int64_t>::max();
        return VISION_ROWS;
    }
    if (attention && !profile.fused_attention) return static_cast<std::int64_t>(profile.attention_query_rows);
    return std::numeric_limits<std::int64_t>::max();
}

auto project_rows(ops::Context& context, const layers::Linear& layer, const Tensor& input) -> Tensor {
    const auto length = static_cast<std::int64_t>(input.size(1));
    const auto rows = slice_rows(context, false);
    if (length <= rows) return layer->forward(context, input);
    Tensor output;
    for (std::int64_t start = 0; start < length; start += rows) {
        const auto count = std::min(rows, length - start);
        const auto part = layer->forward(context, context.slice(input, 1, start, count));
        if (!output.defined())
            output = require(
                Tensor::empty({1, length, static_cast<std::int64_t>(part.size(2))}, part.dtype(), context.device()));
        context.copy_slice_(output, part, 1, start);
    }
    return output;
}

auto project_pair_rows(ops::Context& context, const layers::Linear& layer, const Tensor& input)
    -> std::pair<Tensor, Tensor> {
    const auto length = static_cast<std::int64_t>(input.size(1));
    const auto rows = slice_rows(context, false);
    if (length <= rows) {
        const auto projected = layer->forward(context, input);
        const auto width = static_cast<std::int64_t>(projected.size(2) / 2);
        return {context.slice(projected, 2, 0, width), context.slice(projected, 2, width, width)};
    }
    Tensor first, second;
    for (std::int64_t start = 0; start < length; start += rows) {
        const auto count = std::min(rows, length - start);
        const auto part = layer->forward(context, context.slice(input, 1, start, count));
        const auto width = static_cast<std::int64_t>(part.size(2) / 2);
        if (!first.defined()) {
            first = require(Tensor::empty({1, length, width}, part.dtype(), context.device()));
            second = require(Tensor::empty({1, length, width}, part.dtype(), context.device()));
        }
        context.copy_slice_(first, context.slice(part, 2, 0, width), 1, start);
        context.copy_slice_(second, context.slice(part, 2, width, width), 1, start);
    }
    return {std::move(first), std::move(second)};
}

KIDI_MODULE(VisionAttention);
class VisionAttentionImpl : public Module {
public:
    VisionAttentionImpl(const YAML::Node& config, bool quantized)
        : width_(config["head_dim"].as<int>()),
          heads_(config["num_attention_heads"].as<int>()),
          query_(config["hidden_size"].as<int>(), heads_ * width_, true, false, quantized ? 8 : 0),
          key_value_(config["hidden_size"].as<int>(), 2 * heads_ * width_, true, false, quantized ? 8 : 0),
          output_(heads_ * width_, config["hidden_size"].as<int>(), true, false, quantized ? 8 : 0),
          query_norm_(width_, config["rms_norm_eps"].as<float>()),
          key_norm_(width_, config["rms_norm_eps"].as<float>()),
          value_norm_(width_, config["rms_norm_eps"].as<float>(), false) {
        register_module("q_proj", query_);
        register_module("kv_proj", key_value_);
        register_module("o_proj", output_);
        register_module("q_norm", query_norm_);
        register_module("k_norm", key_norm_);
    }

    auto forward(ops::Context& context, const Tensor& input, const Tensor& cosine, const Tensor& sine,
                 const Tensor& mask, const StageCallback& observer) -> Tensor {
        const auto length = static_cast<std::int64_t>(input.size(1));
        const auto rotary = [&](const Tensor& projected, layers::RmsNorm& norm, std::string_view norm_stage,
                                std::string_view rope_stage) {
            const auto shaped = context.reshape(projected, {1, length, heads_, width_});
            if (!observer)
                return context.reshape(norm->forward_axial_rotary(context, shaped, cosine, sine),
                                       {1, length, heads_ * width_});
            auto normalized = norm->forward(context, shaped);
            if (observer) observer(norm_stage, normalized);
            std::array<Tensor, 2> axes;
            for (int axis = 0; axis < 2; ++axis)
                axes[axis] = context.rotary(context.slice(normalized, 3, axis * width_ / 2, width_ / 2),
                                            context.slice(cosine, 0, axis, 1), context.slice(sine, 0, axis, 1));
            auto rotated = context.concat(axes, 3);
            if (observer) observer(rope_stage, rotated);
            return context.reshape(rotated, {1, length, heads_ * width_});
        };
        const auto query_projected = project_rows(context, query_, input);
        if (observer) observer("q_proj", query_projected);
        const auto query = rotary(query_projected, query_norm_, "q_norm", "q_rope");
        const auto [key_projected, value_projected] = project_pair_rows(context, key_value_, input);
        if (observer) observer("k_proj", key_projected);
        const auto key = rotary(key_projected, key_norm_, "k_norm", "k_rope");
        if (observer) observer("v_proj", value_projected);
        const auto value_normalized =
            value_norm_->forward(context, context.reshape(value_projected, {1, length, heads_, width_}));
        if (observer) observer("v_norm", value_normalized);
        const auto value = context.reshape(value_normalized, {1, length, heads_ * width_});
        const auto rows = slice_rows(context, true);
        Tensor attended;
        if (length <= rows) {
            attended = context.grouped_query_attention(query, key, value, heads_, heads_, mask, 1.F);
        } else {
            attended = require(Tensor::empty({1, length, heads_ * width_}, DType::F32, context.device()));
            for (std::int64_t start = 0; start < length; start += rows) {
                const auto count = std::min(rows, length - start);
                const auto part = context.grouped_query_attention(context.slice(query, 1, start, count), key, value,
                                                                  heads_, heads_, mask, 1.F);
                context.copy_slice_(attended, part, 1, start);
            }
        }
        if (observer) observer("attended", attended);
        auto output = project_rows(context, output_, attended);
        if (observer) observer("o_proj", output);
        return output;
    }

private:
    std::int32_t width_, heads_;
    layers::Linear query_, key_value_, output_;
    layers::RmsNorm query_norm_, key_norm_, value_norm_;
};

auto forward_vision_mlp(ops::Context& context, const layers::GatedFeedForward& layer, const Tensor& input,
                        const StageCallback& observer) -> Tensor {
    const auto length = static_cast<std::int64_t>(input.size(1));
    const auto chunk = slice_rows(context, false);
    const auto observe = [&](const layers::GatedFeedForwardStages& stages) {
        observer("gate_proj", stages.gate);
        observer("up_proj", stages.up);
        observer("mlp_hidden", stages.hidden);
        observer("down_proj", stages.output);
    };
    if (length <= chunk) {
        if (!observer) return layer->forward(context, input);
        auto stages = layer->forward_stages(context, input);
        observe(stages);
        return stages.output;
    }
    auto output =
        require(Tensor::empty({1, length, static_cast<std::int64_t>(input.size(2))}, input.dtype(), context.device()));
    Tensor gate_output, up_output, hidden_output;
    for (std::int64_t start = 0; start < length; start += chunk) {
        const auto count = std::min(chunk, length - start);
        const auto rows = context.slice(input, 1, start, count);
        Tensor part;
        if (observer) {
            auto stages = layer->forward_stages(context, rows);
            if (!gate_output.defined()) {
                const auto intermediate = static_cast<std::int64_t>(stages.gate.size(2));
                gate_output = require(Tensor::empty({1, length, intermediate}, DType::F32, context.device()));
                up_output = require(Tensor::empty({1, length, intermediate}, DType::F32, context.device()));
                hidden_output = require(Tensor::empty({1, length, intermediate}, DType::F32, context.device()));
            }
            context.copy_slice_(gate_output, stages.gate, 1, start);
            context.copy_slice_(up_output, stages.up, 1, start);
            context.copy_slice_(hidden_output, stages.hidden, 1, start);
            part = std::move(stages.output);
        } else {
            part = layer->forward(context, rows);
        }
        context.copy_slice_(output, part, 1, start);
    }
    if (observer) observe({gate_output, up_output, hidden_output, output});
    return output;
}

KIDI_MODULE(VisionBlock);
class VisionBlockImpl : public Module {
public:
    VisionBlockImpl(const YAML::Node& config, bool quantized)
        : attention_(config, quantized),
          mlp_(config["hidden_size"].as<int>(), config["intermediate_size"].as<int>(), quantized ? 8 : 0),
          input_norm_(config["hidden_size"].as<int>(), config["rms_norm_eps"].as<float>()),
          attention_norm_(config["hidden_size"].as<int>(), config["rms_norm_eps"].as<float>()),
          feed_forward_norm_(config["hidden_size"].as<int>(), config["rms_norm_eps"].as<float>()),
          output_norm_(config["hidden_size"].as<int>(), config["rms_norm_eps"].as<float>()) {
        register_module("self_attn", attention_);
        register_module("mlp", mlp_);
        register_module("input_layernorm", input_norm_);
        register_module("post_attention_layernorm", attention_norm_);
        register_module("pre_feedforward_layernorm", feed_forward_norm_);
        register_module("post_feedforward_layernorm", output_norm_);
    }
    auto forward(ops::Context& context, const Tensor& input, const Tensor& cosine, const Tensor& sine,
                 const Tensor& mask, const StageCallback& observer) -> Tensor {
        if (observer) observer("input", input);
        const auto attention_input = input_norm_->forward(context, input);
        if (observer) observer("input_norm", attention_input);
        const auto attention_output = attention_->forward(context, attention_input, cosine, sine, mask, observer);
        Tensor hidden;
        if (observer) {
            const auto normalized = attention_norm_->forward(context, attention_output);
            observer("post_attention_norm", normalized);
            hidden = context.add(input, normalized);
        } else {
            hidden = attention_norm_->forward_residual(context, attention_output, input);
        }
        if (observer) observer("attention_residual", hidden);
        const auto feed_forward_input = feed_forward_norm_->forward(context, hidden);
        if (observer) observer("pre_ffn_norm", feed_forward_input);
        const auto mlp_output = forward_vision_mlp(context, mlp_, feed_forward_input, observer);
        if (observer) observer("mlp", mlp_output);
        if (!observer) return output_norm_->forward_residual(context, mlp_output, hidden);
        const auto normalized = output_norm_->forward(context, mlp_output);
        observer("post_ffn_norm", normalized);
        return context.add(hidden, normalized);
    }

private:
    VisionAttention attention_;
    layers::GatedFeedForward mlp_;
    layers::RmsNorm input_norm_, attention_norm_, feed_forward_norm_, output_norm_;
};

KIDI_MODULE(VisionEncoder);
class VisionEncoderImpl : public Module {
public:
    ModuleList<VisionBlockImpl> layers;
    VisionEncoderImpl(const YAML::Node& config, bool quantized) {
        register_module("layers", layers);
        for (int index = 0; index < config["num_hidden_layers"].as<int>(); ++index)
            layers->push_back(VisionBlock(config, quantized));
    }
};

KIDI_MODULE(VisionPatch);
class VisionPatchImpl : public Module {
public:
    layers::Linear projection;
    Tensor positions;
    explicit VisionPatchImpl(const YAML::Node& config) : projection(768, config["hidden_size"].as<int>(), true, false) {
        register_module("input_proj", projection);
        // Image positions are assembled on the host, so the table never needs a device read-back.
        register_parameter("position_embedding_table", positions,
                           {2, config["position_embedding_size"].as<int>(), config["hidden_size"].as<int>()},
                           DType::F32, allocate_parameters, tensor::Device::cpu());
    }
};

KIDI_MODULE(VisionTower);
class VisionTowerImpl : public Module {
public:
    VisionPatch patch;
    VisionEncoder encoder;
    VisionTowerImpl(const YAML::Node& config, bool quantized) : patch(config), encoder(config, quantized) {
        register_module("patch_embedder", patch);
        register_module("encoder", encoder);
    }
};

KIDI_MODULE(VisionProjection);
class VisionProjectionImpl : public Module {
public:
    layers::Linear projection;
    layers::RmsNorm norm;
    VisionProjectionImpl(int hidden, int text_width, float epsilon)
        : projection(hidden, text_width, true, false), norm(hidden, epsilon, false) {
        register_module("embedding_projection", projection);
    }
};
} // namespace

struct Gemma4VisionImpl::State {
    ops::Context context{module_device, true};
    int hidden, heads, head_width, positions;
    float theta;
    core::InferencePrecision precision = core::InferencePrecision::CHECKPOINT;
    VisionTower tower;
    VisionProjection projection;
    State(const YAML::Node& config, int output_width, bool quantized)
        : hidden(config["hidden_size"].as<int>()),
          heads(config["num_attention_heads"].as<int>()),
          head_width(config["head_dim"].as<int>()),
          positions(config["position_embedding_size"].as<int>()),
          theta(config["rope_parameters"]["rope_theta"].as<float>()),
          tower(config, quantized),
          projection(hidden, output_width, config["rms_norm_eps"].as<float>()) {
        if (const auto region_layers = context.device().profile().region_layers; region_layers)
            context.set_replay_capacity(std::max<std::size_t>(
                1, (config["num_hidden_layers"].as<std::size_t>() + region_layers - 1) / region_layers));
    }
};

auto Gemma4VisionImpl::validate_config(const YAML::Node& config) -> Result<void> {
    try {
        if (config["patch_size"].as<int>() != 16 || config["pooling_kernel_size"].as<int>() != 3 ||
            config["standardize"].as<bool>(false) || config["use_clipped_linears"].as<bool>(false) ||
            config["head_dim"].as<int>() % 4 ||
            config["num_key_value_heads"].as<int>() != config["num_attention_heads"].as<int>())
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "unsupported Gemma vision architecture"});
        return {};
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, error.what()});
    }
}

Gemma4VisionImpl::Gemma4VisionImpl(const YAML::Node& config, std::int32_t text_width, bool quantized)
    : VisionModel(text_width) {
    if (auto valid = validate_config(config); !valid) throw ops::Failure(valid.error());
    impl_ = std::make_unique<State>(config, text_width, quantized);
    register_module("vision_tower", impl_->tower);
    register_module("embed_vision", impl_->projection);
}
Gemma4VisionImpl::Gemma4VisionImpl(const YAML::Node& config, const YAML::Node& model_config)
    : Gemma4VisionImpl(config, model_config["hidden_size"].as<std::int32_t>(), checkpoint::native_qat(model_config)) {}
Gemma4VisionImpl::~Gemma4VisionImpl() = default;
auto Gemma4VisionImpl::set_precision(core::InferencePrecision precision) noexcept -> void {
    impl_->precision = precision;
    impl_->context.set_precision(precision);
}
auto Gemma4VisionImpl::release_workspaces() -> void {
    if (device().profile().region_layers)
        impl_->context.trim_workspaces();
    else
        impl_->context.release_workspaces();
}

auto Gemma4VisionImpl::state_mapping_specs() const -> std::vector<checkpoint::StateMappingSpec> {
    using checkpoint::StateMappingOp;
    using checkpoint::StateMappingSpec;
    return {
        {.sources = {R"(^(?!(?:model\.)?(?:vision_tower|embed_vision)\.).*)"}, .op = StateMappingOp::IGNORE},
        {.sources =
             {R"(^model\.((?:vision_tower|embed_vision)\..+?)(?:\.linear)?\.(weight|weight_scale|input_activation_scale|output_activation_scale|bias)$)"},
         .destination = "$1.$2"},
        {.sources = {R"(^model\.((?:vision_tower|embed_vision)\..+)$)"}, .destination = "$1"},
        {.sources = {R"(^vision_tower\.encoder\.layers\.(\d+)\.mlp\.gate_proj\.(weight|weight_scale)$)",
                     "vision_tower.encoder.layers.$1.mlp.up_proj.$2"},
         .destination = "vision_tower.encoder.layers.$1.mlp.gate_up_proj.$2"},
        {.sources =
             {R"(^vision_tower\.encoder\.layers\.(\d+)\.mlp\.gate_proj\.(input_activation_scale|output_activation_scale)$)",
              "vision_tower.encoder.layers.$1.mlp.up_proj.$2"},
         .destination = "vision_tower.encoder.layers.$1.mlp.gate_up_proj.$2",
         .op = StateMappingOp::IDENTICAL},
        {.sources = {R"(^vision_tower\.encoder\.layers\.(\d+)\.self_attn\.k_proj\.(weight|weight_scale)$)",
                     "vision_tower.encoder.layers.$1.self_attn.v_proj.$2"},
         .destination = "vision_tower.encoder.layers.$1.self_attn.kv_proj.$2"},
        {.sources =
             {R"(^vision_tower\.encoder\.layers\.(\d+)\.self_attn\.k_proj\.(input_activation_scale|output_activation_scale)$)",
              "vision_tower.encoder.layers.$1.self_attn.v_proj.$2"},
         .destination = "vision_tower.encoder.layers.$1.self_attn.kv_proj.$2",
         .op = StateMappingOp::IDENTICAL},
    };
}

auto Gemma4VisionImpl::image_tokens(const YAML::Node&, std::span<const std::uint8_t> encoded,
                                    const ImageRequest& request) -> Result<std::size_t> {
    return image::gemma4_image_tokens(encoded, request.tokens,
                                      request.max_pixels ? request.max_pixels : image::MAX_RESIZED_PIXELS);
}

auto Gemma4VisionImpl::encode_image(std::span<const std::uint8_t> encoded, const ImageRequest& request)
    -> Result<EmbeddingSpan> {
    const auto pixels = image::prepare_gemma4(encoded, request.tokens,
                                              request.max_pixels ? request.max_pixels : image::MAX_RESIZED_PIXELS);
    if (!pixels) return std::unexpected(pixels.error());
    auto embeddings = forward(*pixels);
    if (!embeddings) return std::unexpected(std::move(embeddings.error()));
    return EmbeddingSpan{.embeddings = std::move(*embeddings)};
}

auto Gemma4VisionImpl::forward(const image::Gemma4Image& image) -> Result<Tensor> { return forward(image, {}); }

auto Gemma4VisionImpl::forward(const image::Gemma4Image& image, const BlockObserver& observer) -> Result<Tensor> {
    return forward(image, observer, {}, 0);
}

auto Gemma4VisionImpl::forward(const image::Gemma4Image& image, const BlockObserver& block_observer,
                               const StageObserver& stage_observer, std::size_t stage_layers) -> Result<Tensor> {
    try {
        auto& state = *impl_;
        auto& context = state.context;
        const std::int64_t length = static_cast<std::int64_t>(image.patch_rows) * image.patch_columns;
        if (image.patch_rows <= 0 || image.patch_columns <= 0 || image.patch_rows % 3 || image.patch_columns % 3 ||
            image.patch_rows > state.positions || image.patch_columns > state.positions || length > 10080 ||
            image.patches.size() != length * 768)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Gemma image patches"});
        std::vector<float> pixels(image.patches.size()), position(length * state.hidden);
        std::ranges::transform(image.patches, pixels.begin(), [](float value) { return 2.F * (value - 0.5F); });
        const auto table_storage = require(state.tower->patch->positions.to(tensor::Device::cpu()));
        const auto table = require(table_storage.data<float>());
        for (std::int64_t patch = 0; patch < length; ++patch)
            for (int channel = 0; channel < state.hidden; ++channel)
                position[patch * state.hidden + channel] =
                    table[(patch % image.patch_columns) * state.hidden + channel] +
                    table[(state.positions + patch / image.patch_columns) * state.hidden + channel];
        const auto patches = require(Tensor::from_host({1, length, 768}, std::span<const float>(pixels), device()));
        const auto positions =
            require(Tensor::from_host({1, length, state.hidden}, std::span<const float>(position), device()));
        std::vector<float> cosine(2 * length * (state.head_width / 4)), sine(cosine.size());
        for (std::int64_t patch = 0; patch < length; ++patch)
            for (int axis = 0; axis < 2; ++axis)
                for (int channel = 0; channel < state.head_width / 4; ++channel) {
                    const auto coordinate = axis ? patch / image.patch_columns : patch % image.patch_columns;
                    const auto exponent = static_cast<float>(channel) * 4 / state.head_width;
                    const auto parity_math = state.precision == core::InferencePrecision::QAT_FP32;
                    const auto frequency =
                        parity_math ? 1.F / std::pow(state.theta, exponent) : std::pow(state.theta, -exponent);
                    const auto offset = (axis * length + patch) * (state.head_width / 4) + channel;
                    const auto angle = static_cast<float>(coordinate) * frequency;
                    if (parity_math) {
                        if (std::abs(angle) >= 125.F)
                            throw ops::Failure(
                                {ErrorCode::UNSUPPORTED, "qat-fp32 vision parity supports RoPE angles below 125"});
                        cosine[offset] = runtime::parity::cosine(angle);
                        sine[offset] = runtime::parity::sine(angle);
                    } else {
                        cosine[offset] = std::cos(angle);
                        sine[offset] = std::sin(angle);
                    }
                }
        const auto cos =
            require(Tensor::from_host({2, length, 1, state.head_width / 4}, std::span<const float>(cosine), device()));
        const auto sin =
            require(Tensor::from_host({2, length, 1, state.head_width / 4}, std::span<const float>(sine), device()));
        const auto mask = require(Tensor::zeros({1, 1, 1, length}, DType::F32, device()));
        auto hidden = context.add(project_rows(context, state.tower->patch->projection, patches), positions);
        const auto& layers = *state.tower->encoder->layers;
        const auto region_layers = context.device().profile().region_layers;
        if (region_layers && !block_observer && !stage_observer) {
            std::size_t region = 0;
            for (auto first = layers.begin(); first != layers.end(); ++region) {
                auto last = first;
                for (std::size_t count = 0; count < region_layers && last != layers.end(); ++count) ++last;
                const std::array inputs{hidden, cos, sin, mask};
                hidden = context
                             .replay(
                                 "vision:" + std::to_string(length) + ':' + std::to_string(region), inputs,
                                 [&](std::span<const Tensor> operands) {
                                     auto value = operands[0];
                                     for (auto layer = first; layer != last; ++layer)
                                         value = (*layer)->forward(context, value, operands[1], operands[2],
                                                                   operands[3], {});
                                     return std::vector<Tensor>{value};
                                 },
                                 false)
                             .front();
                first = last;
            }
        } else {
            if (stage_observer && stage_layers) {
                stage_observer(0, "rope_cos", cos);
                stage_observer(0, "rope_sin", sin);
            }
            std::size_t layer_index = 0;
            for (const auto& layer : layers) {
                StageCallback stage_callback;
                if (stage_observer && layer_index < stage_layers)
                    stage_callback = [&](std::string_view stage, const Tensor& tensor) {
                        context.synchronize();
                        stage_observer(layer_index, stage, tensor);
                    };
                hidden = layer->forward(context, hidden, cos, sin, mask, stage_callback);
                if (block_observer) {
                    context.synchronize();
                    block_observer(layer_index, hidden);
                }
                ++layer_index;
            }
        }
        const auto grid = context.reshape(hidden, {image.patch_rows / 3, 3, image.patch_columns / 3, 3, state.hidden});
        Tensor pooled;
        for (std::int64_t row = 0; row < 3; ++row)
            for (std::int64_t column = 0; column < 3; ++column) {
                const auto part = context.slice(context.slice(grid, 1, row, 1), 3, column, 1);
                pooled = pooled.defined() ? context.add(pooled, part) : part;
            }
        const auto scale = std::sqrt(static_cast<float>(state.hidden)) / 9.F;
        pooled = context.multiply(context.reshape(pooled, {1, length / 9, state.hidden}),
                                  require(Tensor::from_host({}, std::span<const float>(&scale, 1), device())));
        auto output = state.projection->projection->forward(context, state.projection->norm->forward(context, pooled));
        context.synchronize();
        return output;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}
} // namespace kidi::model