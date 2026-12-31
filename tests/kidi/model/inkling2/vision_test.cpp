#include "kidi/model/inkling2/image.h"
#include "kidi/model/inkling2/model.h"
#include "kidi/model/inkling2/vision.h"
#include "kidi/ops/context.h"
#include "kidi/ops/quantization.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

namespace {
using kidi::ops::require;

template <typename T>
auto values_of(const kidi::tensor::Tensor& tensor) -> std::vector<T> {
    const auto bytes = require(tensor.copy_to_host());
    std::vector<T> values(bytes.size() / sizeof(T));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(T));
    return values;
}

auto max_difference(std::span<const float> actual, std::span<const float> expected) -> float {
    float largest = 0;
    for (std::size_t index = 0; index < expected.size(); ++index) {
        const auto difference = std::abs(actual[index] - expected[index]);
        if (!std::isfinite(difference)) return difference;
        largest = std::max(largest, difference);
    }
    return largest;
}

TEST(Inkling2VisionParityTest, NonFiniteValuesFailComparison) {
    const std::array<float, 1> finite{0};
    for (const auto value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        const std::array nonfinite{value};
        EXPECT_FALSE(std::isfinite(max_difference(nonfinite, finite)));
        EXPECT_FALSE(std::isfinite(max_difference(finite, nonfinite)));
    }
}

class Inkling2VisionTest : public ::testing::Test {
protected:
    void SetUp() override {
        const std::filesystem::path directory(KIDI_INKLING2_VISION_FIXTURE);
        config = YAML::LoadFile((directory / "config.json").string())["vision_config"];
        weights.emplace(require(kidi::checkpoint::Weights::load(directory / "model.safetensors")));
        reference.emplace(require(kidi::checkpoint::Weights::load(directory / "reference.safetensors")));
        image = values_of<std::uint8_t>(require(reference->tensor("image")));
        grid = values_of<std::int32_t>(require(reference->tensor("grid")));
    }

    YAML::Node config;
    std::optional<kidi::checkpoint::Weights> weights, reference;
    std::vector<std::uint8_t> image;
    std::vector<std::int32_t> grid;
};

// The fixture is RGBA and not a whole number of blocks: covers checkerboard compositing and -1 padding.
TEST_F(Inkling2VisionTest, PreprocessingMatchesProcessor) {
    const auto options = kidi::model::inkling2_image_options(config, {});
    const auto prepared = require(kidi::image::prepare_inkling2(image, options));
    EXPECT_EQ(prepared.rows, grid[1]);
    EXPECT_EQ(prepared.columns, grid[2]);
    // The processor keeps each block as one (y, x, channel) row; kidi splits it into its merge x merge patches.
    const auto expected = values_of<float>(require(reference->tensor("patches")));
    ASSERT_EQ(prepared.patches.size(), expected.size());
    const auto patch = options.patch, merge = options.merge, block = patch * merge;
    float largest = 0;
    for (std::size_t token = 0; token < static_cast<std::size_t>(grid[1] * grid[2]); ++token)
        for (std::int32_t y = 0; y < block; ++y)
            for (std::int32_t x = 0; x < block; ++x)
                for (std::int32_t channel = 0; channel < 3; ++channel) {
                    const auto source = ((token * block + y) * block + x) * 3 + channel;
                    const auto target =
                        (((token * merge + y / patch) * merge + x / patch) * patch + y % patch) * patch * 3 +
                        (x % patch) * 3 + channel;
                    const auto difference = std::abs(prepared.patches[target] - expected[source]);
                    largest = std::isfinite(difference) ? std::max(largest, difference)
                                                        : std::numeric_limits<float>::infinity();
                }
    EXPECT_LT(largest, 1e-6F);
    EXPECT_EQ(require(kidi::image::inkling2_image_tokens(image, options)), static_cast<std::size_t>(grid[1] * grid[2]));
}

TEST_F(Inkling2VisionTest, TokenLimitDownscales) {
    const auto options = kidi::model::inkling2_image_options(config, {.tokens = 20});
    const auto prepared = require(kidi::image::prepare_inkling2(image, options));
    EXPECT_LE(prepared.rows * prepared.columns, 20);
    EXPECT_GE(prepared.rows * prepared.columns, 12) << "the downscale should use most of the budget";
    EXPECT_EQ(require(kidi::image::inkling2_image_tokens(image, options)),
              static_cast<std::size_t>(prepared.rows * prepared.columns));
}

TEST_F(Inkling2VisionTest, FeaturesMatchReference) {
    const kidi::ModuleScope scope(kidi::tensor::DType::F32, false, kidi::tensor::Device::cpu());
    auto vision = kidi::model::Inkling2Vision(config);
    EXPECT_EQ(vision->output_dim(), config["text_hidden_size"].as<std::int32_t>());
    require(vision->set_checkpoint(*weights));
    const auto span = require(vision->encode_image(image, {}));
    EXPECT_EQ(span.grid, (std::array<std::int32_t, 3>{1, grid[1], grid[2]}));
    const auto actual = values_of<float>(span.embeddings);
    const auto expected = values_of<float>(require(reference->tensor("features")));
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_LT(max_difference(actual, expected), 1e-4F);
}

// Real checkpoints are BF16 and the vision tower is built in BF16; wider F32 checkpoint tensors round into those slots.
TEST_F(Inkling2VisionTest, Bf16ParametersLoadF32CheckpointTensors) {
    const kidi::ModuleScope scope(kidi::tensor::DType::BF16, false, kidi::tensor::Device::cpu());
    auto vision = kidi::model::Inkling2Vision(config);
    require(vision->set_checkpoint(*weights));
    const auto span = require(vision->encode_image(image, {}));
    const auto actual = values_of<float>(span.embeddings);
    const auto expected = values_of<float>(require(reference->tensor("features")));
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_LT(max_difference(actual, expected), 5e-2F);
}

TEST_F(Inkling2VisionTest, Q4PackedWeightsExecuteDirectlyOnCpuAndMetal) {
    using namespace kidi;
    constexpr std::string_view VISUAL = "model.visual.";
    constexpr std::string_view Q4 = "kidi.q4.vision.";
    ops::Context cpu_ctx(tensor::Device::cpu());
    // Pack every vision linear projection (except patch_embedding, which stays dense) into Q4 + F16 scales.
    const std::array ignore_all{
        checkpoint::StateMappingSpec{.sources = {".*"}, .op = checkpoint::StateMappingOp::IGNORE}};
    auto stripped = require(weights->mapped(ignore_all));
    for (const auto& name : weights->names()) {
        const auto tensor = require(weights->tensor(name));
        const bool is_linear_weight = name.starts_with(VISUAL) && name.ends_with(".weight") &&
                                      tensor.dimensions() == 2 && name.find("patch_embedding") == std::string::npos;
        if (!is_linear_weight) {
            require(stripped.add(name, tensor));
            continue;
        }
        const auto host = tensor.dtype() == tensor::DType::F32 ? tensor : cpu_ctx.cast(tensor, tensor::DType::F32);
        const auto packed = require(ops::pack_weight(host, 4, 8));
        const auto scales_f16 = cpu_ctx.cast(packed.scales, tensor::DType::F16);
        const auto suffix = name.substr(VISUAL.size());
        require(stripped.add(std::string(Q4) + suffix + ".values", packed.values));
        require(stripped.add(std::string(Q4) + suffix + ".scales", scales_f16));
    }
    const auto reference_features = values_of<float>(require(reference->tensor("features")));
    // Compare Q4 packed execution against the exact dequantized FP32 reference (eliminating quantization error from
    // the parity check, leaving only FP16-tile vs FP32 accumulation noise).
    auto dequant_weights = require(weights->mapped(ignore_all));
    for (const auto& name : stripped.names()) {
        if (!name.starts_with(Q4)) {
            require(dequant_weights.add(name, require(stripped.tensor(name))));
            continue;
        }
        if (!name.ends_with(".values")) continue;
        const auto suffix = name.substr(Q4.size(), name.size() - Q4.size() - std::string_view(".values").size());
        const auto vals = require(stripped.tensor(name));
        const auto scs =
            cpu_ctx.cast(require(stripped.tensor(std::string(Q4) + suffix + ".scales")), tensor::DType::F32);
        const auto vbytes = require(std::as_const(vals).data<std::uint8_t>());
        const auto sfloats = require(std::as_const(scs).data<float>());
        const auto rows = static_cast<std::size_t>(vals.size(0));
        const auto cols = static_cast<std::size_t>(vals.size(1) * 2);
        const auto groups = static_cast<std::size_t>(scs.size(1));
        const auto group_size = cols / groups;
        std::vector<float> dense(rows * cols);
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t c = 0; c < cols; ++c) {
                const auto nib = (vbytes[r * (cols / 2) + c / 2] >> ((c & 1U) * 4U)) & 0x0FU;
                const int q = (nib ^ 8U) - 8;
                dense[r * cols + c] = static_cast<float>(q) * sfloats[r * groups + c / group_size];
            }
        require(dequant_weights.add(
            std::string(VISUAL) + suffix,
            require(tensor::Tensor::from_host({static_cast<std::int64_t>(rows), static_cast<std::int64_t>(cols)},
                                              std::span<const float>(dense)))));
    }
    std::vector<float> dequant_ref;
    {
        const ModuleScope scope(tensor::DType::F32, false, tensor::Device::cpu());
        auto vision = model::Inkling2Vision(config);
        require(vision->set_checkpoint(dequant_weights));
        dequant_ref = values_of<float>(require(vision->encode_image(image, {})).embeddings);
    }
    std::vector<tensor::Device> targets{tensor::Device::cpu()};
    if (const auto metal = tensor::BackendRegistry::instance().backend(tensor::Device::apple_gpu());
        metal && (*metal)->is_available(tensor::Device::apple_gpu()))
        targets.push_back(tensor::Device::apple_gpu());
    for (const auto device : targets) {
        SCOPED_TRACE(tensor::to_string(device));
        const ModuleScope scope(tensor::DType::F32, false, device);
        auto vision = model::Inkling2Vision(config);
        require(vision->set_checkpoint(stripped));
        const auto span = require(vision->encode_image(image, {}));
        EXPECT_EQ(span.grid, (std::array<std::int32_t, 3>{1, grid[1], grid[2]}));
        const auto actual = values_of<float>(span.embeddings);
        ASSERT_EQ(actual.size(), dequant_ref.size());
        // Metal runs floating-point activations (FP16 MPP / FP32 GEMV) against the Q4 weights; CPU YNNPACK uses
        // dynamic INT8 activation quantization (A8W4), which adds ~0.05 max drift across 2 ViT layers.
        const float tolerance = device == tensor::Device::cpu() ? 0.1F : 5e-3F;
        EXPECT_LT(max_difference(actual, dequant_ref), tolerance);
        EXPECT_LT(max_difference(actual, reference_features), 1.0F);
    }
}

TEST_F(Inkling2VisionTest, TextDecoderSplicesImageRowsAcrossChunks) {
    using namespace kidi;
    using tensor::DType;
    using tensor::Tensor;
    constexpr std::int64_t WIDTH = 32, VOCAB = 4;
    const auto text_config = YAML::Load(R"(
model_type: inkling2_loop_text
hidden_size: 32
num_hidden_layers: 0
num_attention_heads: 1
num_key_value_heads: 1
head_dim: 32
vocab_size: 4
n_routed_experts: 1
num_experts_per_tok: 1
intermediate_size: 32
n_layers_per_attn_res_block: 1
sliding_window_size: 16
local_layer_ids: []
rel_extent: 4
model_max_length: 16
sconv_kernel_size: 4
use_value_norm_no_gamma: true
attn_res_normalize_values: true
q_bias: false
o_bias: false
route_scale: 1
mlp_gate_softcap: 4
mlp_up_softcap: 25
final_logit_softcapping: 30
qk_l2_clip_threshold: 1
rel_l2_clip_threshold: 1
log_scaling_alpha: 0
log_scaling_n_floor: 0
)");
    ops::Context context;
    std::vector<float> table(VOCAB * WIDTH), ones(WIDTH, 1.F), zeros(WIDTH);
    for (std::int64_t token = 0; token < VOCAB; ++token) table[token * WIDTH + token] = 1.F;
    const auto floats = [](std::vector<std::int64_t> shape, const std::vector<float>& values) {
        return require(Tensor::from_host(std::move(shape), std::span<const float>(values)));
    };
    const auto matrix = context.cast(floats({VOCAB, WIDTH}, table), DType::BF16);
    const auto add = [&](const std::string& name, const Tensor& value) {
        require(weights->add("model.llm." + name, value));
    };
    add("embed.weight", matrix);
    add("unembed.weight", matrix);
    add("embed_norm.weight", floats({WIDTH}, ones));
    add("norm.weight", floats({WIDTH}, ones));
    add("attn_res.output_query", floats({1, WIDTH}, zeros));
    add("middle_cycle_cross_pass_queries", floats({1, WIDTH}, zeros));
    add("middle_cycle_cross_pass_kv_queries", floats({1, WIDTH}, zeros));

    const ModuleScope scope(DType::F32, false, tensor::Device::cpu());
    auto text = require(model::create<model::Inkling2Impl>(text_config));
    require(text->set_checkpoint(*weights));
    const std::array<std::int32_t, 4> tokens{0, 0, 0, 0};
    std::vector<float> image_rows(2 * WIDTH);
    image_rows[1] = 1.F;
    image_rows[WIDTH + 2] = 1.F;
    const model::EmbeddingSpan image_span{1, floats({1, 2, WIDTH}, image_rows)};
    auto full_state = require(text->create_state(tokens.size()));
    require(full_state->attach_embeddings({image_span}));
    const auto full = values_of<float>(require(text->forward(tokens, *full_state, true)));
    auto plain_state = require(text->create_state(tokens.size()));
    const auto plain = values_of<float>(require(text->forward(tokens, *plain_state, true)));
    ASSERT_EQ(full.size(), tokens.size() * VOCAB);
    for (std::size_t token = 0; token < tokens.size(); ++token) {
        const auto actual = std::span(full).subspan(token * VOCAB, VOCAB);
        const auto baseline = std::span(plain).subspan(token * VOCAB, VOCAB);
        if (token == 1 || token == 2)
            EXPECT_GT(max_difference(actual, baseline), 1.F);
        else
            EXPECT_LT(max_difference(actual, baseline), 1e-5F);
    }

    auto chunked_state = require(text->create_state(tokens.size()));
    require(chunked_state->attach_embeddings({image_span}));
    for (std::size_t token = 0; token < tokens.size(); ++token) {
        const auto actual =
            values_of<float>(require(text->forward(std::span(tokens).subspan(token, 1), *chunked_state)));
        EXPECT_LT(max_difference(actual, std::span(full).subspan(token * VOCAB, VOCAB)), 1e-5F) << token;
    }

    auto invalid_state = require(text->create_state(tokens.size()));
    const auto invalid_image = require(Tensor::zeros({1, 1, WIDTH - 1}, DType::F32));
    require(invalid_state->attach_embeddings({{0, invalid_image}}));
    const auto invalid = text->forward(std::span(tokens).first(1), *invalid_state);
    ASSERT_FALSE(invalid);
    EXPECT_EQ(invalid.error().code, ErrorCode::INVALID_ARGUMENT);
    EXPECT_EQ(invalid_state->sequence_position(), 0U);
}
} // namespace
