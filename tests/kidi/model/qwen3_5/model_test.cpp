#include "kidi/inference/generator.h"
#include "kidi/checkpoint/quantization.h"
#include "kidi/model/qwen3_5/model.h"
#include "kidi/model/qwen3_5/vision.h"
#include "kidi/tensor/backend.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>

#include <unistd.h>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

namespace {
using kidi::ops::require;

template <typename T>
auto values_of(const kidi::tensor::Tensor& tensor) -> std::vector<T> {
    const auto bytes = require(tensor.copy_to_host());
    std::vector<T> values(bytes.size() / sizeof(T));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(T));
    return values;
}

struct Reference {
    std::vector<std::int32_t> tokens;
    std::vector<float> logits;
};

auto load_reference(const std::filesystem::path& path) -> Reference {
    const auto reference = require(kidi::checkpoint::Weights::load(path));
    return {values_of<std::int32_t>(require(reference.tensor("tokens"))),
            values_of<float>(require(reference.tensor("logits")))};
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

TEST(Qwen3_5ParityTest, NonFiniteValuesFailComparison) {
    const std::array<float, 1> finite{0};
    for (const auto value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        const std::array nonfinite{value};
        EXPECT_FALSE(std::isfinite(max_difference(nonfinite, finite)));
        EXPECT_FALSE(std::isfinite(max_difference(finite, nonfinite)));
    }
}

TEST(Qwen3_5StateLayoutTest, TracksEveryLayerAndIgnoresCacheCapacity) {
    using kidi::model::Qwen3_5State;
    using kidi::tensor::DType;
    using kidi::tensor::Tensor;
    Qwen3_5State first;
    first.layers.resize(2);
    first.layers[0].convolution = require(Tensor::zeros({2, 8}, DType::F32));
    auto& cache = first.layers[1].cache;
    cache.key = require(Tensor::zeros({1, 8, 16}, DType::I8));
    cache.value = require(Tensor::zeros({1, 8, 16}, DType::I8));
    cache.key_quantization.dynamic_scales = require(Tensor::zeros({8, 2}, DType::F32));
    cache.value_quantization.dynamic_scales = require(Tensor::zeros({8, 2}, DType::F32));
    auto second = Qwen3_5State{};
    second.layers = first.layers;
    second.layers[1].cache.key = require(Tensor::zeros({1, 32, 16}, DType::I8));
    second.layers[1].cache.value = require(Tensor::zeros({1, 32, 16}, DType::I8));
    second.layers[1].cache.key_quantization.dynamic_scales = require(Tensor::zeros({32, 2}, DType::F32));
    second.layers[1].cache.value_quantization.dynamic_scales = require(Tensor::zeros({32, 2}, DType::F32));
    const auto layout = kidi::model::qwen3_5_state_layout(first);
    EXPECT_EQ(layout, kidi::model::qwen3_5_state_layout(second));
    second.layers[1].cache.value = require(Tensor::zeros({1, 32, 16}, DType::BF16));
    EXPECT_NE(layout, kidi::model::qwen3_5_state_layout(second));
    second.layers[1].cache.value = first.layers[1].cache.value;
    second.layers[1].cache.value_quantization.dynamic_scales = {};
    EXPECT_NE(layout, kidi::model::qwen3_5_state_layout(second));
    second.layers = first.layers;
    second.layers[0].convolution = require(Tensor::zeros({2, 9}, DType::F32));
    EXPECT_NE(layout, kidi::model::qwen3_5_state_layout(second));
}

class Qwen3_5Test : public ::testing::Test {
protected:
    void SetUp() override {
        const std::filesystem::path directory(KIDI_QWEN3_5_FIXTURE);
        const auto config = YAML::LoadFile((directory / "config.json").string());
        const kidi::ModuleScope scope(kidi::tensor::DType::F32, false, kidi::tensor::Device::cpu());
        model = require(kidi::model::create<kidi::model::Qwen3_5Impl>(config));
        require(model->set_checkpoint(require(kidi::checkpoint::Weights::load(directory / "model.safetensors"))));
        reference = load_reference(directory / "reference.safetensors");
        vocabulary = static_cast<std::size_t>(model->vocabulary_size());
        ASSERT_EQ(reference.logits.size(), reference.tokens.size() * vocabulary);
    }
    auto row(std::size_t token) const -> std::span<const float> {
        return std::span(reference.logits).subspan(token * vocabulary, vocabulary);
    }
    auto step(kidi::model::LanguageModelState& state, std::size_t token) -> std::vector<float> {
        return values_of<float>(require(model->forward(std::span(reference.tokens).subspan(token, 1), state)));
    }

    kidi::model::Qwen3_5 model{nullptr};
    Reference reference;
    std::size_t vocabulary = 0;
};

TEST_F(Qwen3_5Test, PrefillMatchesReference) {
    EXPECT_EQ(require(model->kv_cache_dtype(16)), kidi::tensor::DType::I8);
    auto state = require(model->create_state(16));
    const auto logits = values_of<float>(require(model->forward(reference.tokens, *state, true)));
    ASSERT_EQ(logits.size(), reference.logits.size()) << "logits must be narrowed to the unpadded vocabulary";
    EXPECT_LT(max_difference(logits, reference.logits), 1e-2F);
}

TEST_F(Qwen3_5Test, GenericQuantizationTargetsUseCheckpointNames) {
    const std::filesystem::path directory(KIDI_QWEN3_5_FIXTURE);
    const auto weights = require(kidi::checkpoint::Weights::load(directory / "model.safetensors"));
    const auto targets = require(model->quantization_targets(weights));
    EXPECT_FALSE(targets.empty());
    EXPECT_TRUE(std::ranges::any_of(targets, [](const auto& name) { return name.ends_with(".q_proj.weight"); }));
    EXPECT_TRUE(std::ranges::any_of(targets, [](const auto& name) { return name.ends_with(".gate_proj.weight"); }));
    EXPECT_TRUE(std::ranges::any_of(targets, [](const auto& name) { return name.ends_with(".in_proj_qkv.weight"); }));
    EXPECT_FALSE(std::ranges::any_of(targets, [](const auto& name) { return name.contains("embed_tokens"); }));
    EXPECT_FALSE(std::ranges::any_of(targets, [](const auto& name) { return name.contains("vision"); }));
}

TEST_F(Qwen3_5Test, ChunkedPrefillMatchesReference) {
    auto state = require(model->create_state(16));
    constexpr std::size_t PREFIX = 3;
    require(model->prefill(std::span(reference.tokens).first(PREFIX), *state));
    const auto logits =
        values_of<float>(require(model->forward(std::span(reference.tokens).subspan(PREFIX), *state, true)));
    const auto expected = std::span(reference.logits).subspan(PREFIX * vocabulary);
    ASSERT_EQ(logits.size(), expected.size());
    EXPECT_LT(max_difference(logits, expected), 1e-2F);
}

TEST_F(Qwen3_5Test, LowBitPrefillAndDecodeUseTheSameWeights) {
    const std::filesystem::path directory(KIDI_QWEN3_5_FIXTURE);
    const auto weights = require(kidi::checkpoint::Weights::load(directory / "model.safetensors"));
    for (const auto bits : {4, 8}) {
        SCOPED_TRACE(bits);
        require(model->set_checkpoint(weights, {.weight_bits = bits,
                                                .group_size = 4,
                                                .precision = bits == 4 ? kidi::core::InferencePrecision::Q4
                                                                       : kidi::core::InferencePrecision::Q8}));
        auto full = require(model->create_state(16));
        const auto logits = values_of<float>(require(model->forward(reference.tokens, *full, true)));
        ASSERT_EQ(logits.size(), reference.logits.size());
        EXPECT_TRUE(std::ranges::all_of(logits, [](float value) { return std::isfinite(value); }));
        auto decoded = require(model->create_state(16));
        for (std::size_t token = 0; token < reference.tokens.size(); ++token) {
            const auto actual = step(*decoded, token);
            EXPECT_LT(max_difference(actual, std::span(logits).subspan(token * vocabulary, vocabulary)), 1e-4F)
                << "token " << token;
        }
    }
}

TEST_F(Qwen3_5Test, DecodeAndRewindMatchReference) {
    auto state = require(model->create_state(16));
    constexpr std::size_t PROMPT = 3;
    require(model->prefill(std::span(reference.tokens).first(PROMPT), *state));
    require(model->mark_rewind_point(*state));
    for (auto pass = 0; pass < 2; ++pass) {
        for (auto token = PROMPT; token < reference.tokens.size(); ++token)
            EXPECT_LT(max_difference(step(*state, token), row(token)), 1e-2F) << "pass " << pass << " token " << token;
        EXPECT_EQ(model->rewind_floor(*state, PROMPT + 1), PROMPT);
        require(model->rewind(*state, PROMPT));
    }
    EXPECT_EQ(model->rewind_floor(*state, PROMPT - 1), 0U);
    EXPECT_FALSE(model->rewind(*state, PROMPT - 1)) << "linear attention cannot rewind to an unmarked position";
    require(model->rewind(*state, 0));
    for (std::size_t token = 0; token < reference.tokens.size(); ++token)
        EXPECT_LT(max_difference(step(*state, token), row(token)), 1e-2F) << "after reset, token " << token;
}

auto available(kidi::tensor::Device device) -> bool {
    const auto backend = kidi::tensor::BackendRegistry::instance().backend(device);
    return backend && (*backend)->is_available(device) && (*backend)->supports_execution();
}

auto expect_device_matches_reference(kidi::tensor::Device device) -> void {
    const std::filesystem::path directory(KIDI_QWEN3_5_FIXTURE);
    const kidi::ModuleScope scope(kidi::tensor::DType::F32, true, device);
    auto model =
        require(kidi::model::create<kidi::model::Qwen3_5Impl>(YAML::LoadFile((directory / "config.json").string())));
    require(model->set_checkpoint(require(kidi::checkpoint::Weights::load(directory / "model.safetensors"))));
    const auto reference = load_reference(directory / "reference.safetensors");
    const auto vocabulary = static_cast<std::size_t>(model->vocabulary_size());
    const auto row = [&](std::size_t token) {
        return std::span(reference.logits).subspan(token * vocabulary, vocabulary);
    };
    auto full = require(model->create_state(16));
    EXPECT_LT(
        max_difference(values_of<float>(require(model->forward(reference.tokens, *full, true))), reference.logits),
        1e-2F);

    constexpr std::size_t PROMPT = 3;
    auto state = require(model->create_state(16));
    require(model->prefill(std::span(reference.tokens).first(PROMPT), *state));
    require(model->mark_rewind_point(*state));
    for (auto pass = 0; pass < 2; ++pass) {
        for (auto token = PROMPT; token < reference.tokens.size(); ++token) {
            const auto logits =
                values_of<float>(require(model->forward(std::span(reference.tokens).subspan(token, 1), *state)));
            EXPECT_LT(max_difference(logits, row(token)), 1e-2F) << "pass " << pass << " token " << token;
        }
        require(model->rewind(*state, PROMPT));
    }
}

// NVFP4 needs widths divisible by 16, so the fixture's feed-forward grows from 24 to 32 with zeros; outputs are
// unchanged. An untied head also covers padded vocabulary rows.
auto widened_checkpoint(const std::filesystem::path& root, bool tied) -> void {
    using kidi::tensor::Tensor;
    const std::filesystem::path fixture(KIDI_QWEN3_5_FIXTURE);
    std::filesystem::create_directories(root);
    auto config = nlohmann::json::parse(std::ifstream(fixture / "config.json"));
    config["intermediate_size"] = 32;
    config["tie_word_embeddings"] = tied;
    std::ofstream(root / "config.json") << config;
    auto state = require(require(kidi::checkpoint::Weights::load(fixture / "model.safetensors")).state_dict());
    for (auto& [name, value] : state) {
        if (!name.contains(".mlp.")) continue;
        const auto rows = value.size(0), width = value.size(1);
        const auto wide_rows = rows == 24 ? 32 : rows, wide_width = width == 24 ? 32 : width;
        const auto data = values_of<float>(value);
        std::vector<float> wide(wide_rows * wide_width);
        for (std::size_t row = 0; row < rows; ++row)
            std::copy_n(data.begin() + static_cast<std::ptrdiff_t>(row * width), width,
                        wide.begin() + static_cast<std::ptrdiff_t>(row * wide_width));
        value = require(Tensor::from_host({static_cast<std::int64_t>(wide_rows), static_cast<std::int64_t>(wide_width)},
                                          std::span<const float>(wide)));
    }
    if (!tied) {
        const auto embedding =
            std::ranges::find_if(state, [](const auto& entry) { return entry.first.ends_with("embed_tokens.weight"); });
        ASSERT_NE(embedding, state.end());
        state.insert_or_assign("lm_head.weight", embedding->second);
    }
    require(kidi::checkpoint::Weights::save(root / "model.safetensors", state));
}

auto expect_exports_match_runtime_packing(kidi::tensor::Device device) -> void {
    using kidi::ops::WeightFormat;
    const auto root = std::filesystem::temp_directory_path() / ("kidi-qwen-export-" + std::to_string(::getpid()));
    const auto reference = load_reference(std::filesystem::path(KIDI_QWEN3_5_FIXTURE) / "reference.safetensors");
    for (const bool tied : {true, false}) {
        std::filesystem::remove_all(root);
        widened_checkpoint(root / "source", tied);
        const auto config = YAML::LoadFile((root / "source/config.json").string());
        const auto weights = require(kidi::checkpoint::Weights::load(root / "source/model.safetensors"));
        const kidi::ModuleScope scope(kidi::tensor::DType::F32, !device.profile().host, device);
        auto model = require(kidi::model::create<kidi::model::Qwen3_5Impl>(config));
        const auto targets = require(model->quantization_targets(weights));
        EXPECT_EQ(std::ranges::contains(targets, "lm_head.weight"), !tied);
        const auto run = [&] {
            auto state = require(model->create_state(16));
            return values_of<float>(require(model->forward(reference.tokens, *state, true)));
        };
        for (const auto format : {WeightFormat::Q8, WeightFormat::Q4_ASYM, WeightFormat::NVFP4}) {
            SCOPED_TRACE(std::string(to_string(format)) + (tied ? " tied" : " untied"));
            const auto destination = root / to_string(format);
            require(kidi::checkpoint::export_quantized(root / "source", destination, weights, targets,
                                                       {.format = format, .group_size = 16, .shard_bytes = 8192}));
            const auto exported =
                require(kidi::checkpoint::Weights::load(destination / "model.safetensors.index.json"));
            require(model->set_checkpoint(weights, {.group_size = 16, .format = format}));
            const auto runtime = run();
            // This tiny random model amplifies rounding: 8-bit rounded weights in FP32 already move logits by 0.92.
            if (format == WeightFormat::Q8) EXPECT_LT(max_difference(runtime, reference.logits), 1.2F);
            require(model->set_checkpoint(exported, {.group_size = 16}));
            const auto portable = run();
            ASSERT_EQ(portable.size(), reference.logits.size());
            EXPECT_LT(max_difference(portable, runtime), 1e-3F);
            auto decoded = require(model->create_state(16));
            for (std::size_t token = 0; token < reference.tokens.size(); ++token) {
                const auto actual =
                    values_of<float>(require(model->forward(std::span(reference.tokens).subspan(token, 1), *decoded)));
                const auto width = static_cast<std::size_t>(model->vocabulary_size());
                EXPECT_LT(max_difference(actual, std::span(portable).subspan(token * width, width)), 3e-2F) << token;
            }
            EXPECT_FALSE(model->set_checkpoint(
                exported, {.format = format == WeightFormat::Q8 ? WeightFormat::NVFP4 : WeightFormat::Q8}));
        }
        require(model->set_checkpoint(weights));
        EXPECT_LT(max_difference(run(), reference.logits), 1e-2F) << "packed weights survived a full-precision reload";
    }
    std::filesystem::remove_all(root);
}

TEST(Qwen3_5CpuTest, ExportedCheckpointsMatchRuntimePacking) {
    expect_exports_match_runtime_packing(kidi::tensor::Device::cpu());
}

TEST(Qwen3_5CudaTest, ExportedCheckpointsMatchRuntimePacking) {
    if (!available(kidi::tensor::Device::cuda())) GTEST_SKIP() << "CUDA unavailable";
    expect_exports_match_runtime_packing(kidi::tensor::Device::cuda());
}

TEST(Qwen3_5MetalTest, ExportedCheckpointsMatchRuntimePacking) {
    if (!available(kidi::tensor::Device::apple_gpu())) GTEST_SKIP() << "Metal unavailable";
    expect_exports_match_runtime_packing(kidi::tensor::Device::apple_gpu());
}

TEST(Qwen3_5CudaTest, PrefillDecodeAndRewindMatchReference) {
    if (!available(kidi::tensor::Device::cuda())) GTEST_SKIP() << "CUDA unavailable";
    expect_device_matches_reference(kidi::tensor::Device::cuda());
}

TEST(Qwen3_5CudaTest, UnsupportedBatchHeadWidthFallsBackToSeparateRequests) {
    const auto device = kidi::tensor::Device::cuda();
    if (!available(device)) GTEST_SKIP() << "CUDA unavailable";
    const std::filesystem::path directory(KIDI_QWEN3_5_FIXTURE);
    const kidi::ModuleScope scope(kidi::tensor::DType::F32, true, device);
    auto model =
        require(kidi::model::create<kidi::model::Qwen3_5Impl>(YAML::LoadFile((directory / "config.json").string())));
    require(model->set_checkpoint(require(kidi::checkpoint::Weights::load(directory / "model.safetensors"))));
    const auto reference = load_reference(directory / "reference.safetensors");
    auto first = require(model->create_state(16)), second = require(model->create_state(16));
    auto first_alone = require(model->create_state(16)), second_alone = require(model->create_state(16));
    const std::array<kidi::model::LanguageModelState*, 2> states{first.get(), second.get()};
    for (std::size_t step = 0; step < 2; ++step) {
        const std::array tokens{reference.tokens[step], reference.tokens[step + 1]};
        const std::array expected{require(model->forward_token(std::span(tokens).first(1), *first_alone)),
                                  require(model->forward_token(std::span(tokens).last(1), *second_alone))};
        const auto actual = values_of<std::int32_t>(require(model->select_batch_tokens(tokens, states)));
        EXPECT_EQ(actual, (std::vector<std::int32_t>{expected.begin(), expected.end()}));
    }
}

TEST(Qwen3_5MetalTest, PrefillDecodeAndRewindMatchReference) {
    if (!available(kidi::tensor::Device::apple_gpu())) GTEST_SKIP() << "Metal unavailable";
    expect_device_matches_reference(kidi::tensor::Device::apple_gpu());
}

TEST(Qwen3_5MetalTest, PackedPrefillAndDecodeUseTheSameWeights) {
    const auto device = kidi::tensor::Device::apple_gpu();
    if (!available(device)) GTEST_SKIP() << "Metal unavailable";
    const std::filesystem::path directory(KIDI_QWEN3_5_FIXTURE);
    const kidi::ModuleScope scope(kidi::tensor::DType::F32, true, device);
    auto model =
        require(kidi::model::create<kidi::model::Qwen3_5Impl>(YAML::LoadFile((directory / "config.json").string())));
    const auto weights = require(kidi::checkpoint::Weights::load(directory / "model.safetensors"));
    const auto reference = load_reference(directory / "reference.safetensors");
    const auto vocabulary = static_cast<std::size_t>(model->vocabulary_size());
    for (const auto bits : {4, 8}) {
        SCOPED_TRACE(bits);
        // The generator maps Q4/Q8 to checkpoint execution on Metal; packing happens at load time.
        require(model->set_checkpoint(weights, {.weight_bits = bits, .group_size = 4}));
        for (const auto& [name, value] : model->state_dict())
            if (name.ends_with("proj.weight") || name == "lm_head.weight")
                EXPECT_EQ(value.dtype(), kidi::tensor::DType::U8) << name << " kept full-precision device weights";
        auto full = require(model->create_state(16));
        const auto logits = values_of<float>(require(model->forward(reference.tokens, *full, true)));
        ASSERT_EQ(logits.size(), reference.logits.size());
        EXPECT_TRUE(std::ranges::all_of(logits, [](float value) { return std::isfinite(value); }));
        auto decoded = require(model->create_state(16));
        for (std::size_t token = 0; token < reference.tokens.size(); ++token) {
            const auto actual =
                values_of<float>(require(model->forward(std::span(reference.tokens).subspan(token, 1), *decoded)));
            // Multi-row packed prefill tiles activations in FP16; single-row decode accumulates in FP32.
            EXPECT_LT(max_difference(actual, std::span(logits).subspan(token * vocabulary, vocabulary)), 3e-2F)
                << "token " << token;
        }
    }
}

TEST(Qwen3_5MetalTest, GrowStateAndMultipleRewindPointsMatchReference) {
    const auto device = kidi::tensor::Device::apple_gpu();
    if (!available(device)) GTEST_SKIP() << "Metal unavailable";
    const std::filesystem::path directory(KIDI_QWEN3_5_FIXTURE);
    const kidi::ModuleScope scope(kidi::tensor::DType::F32, true, device);
    auto model =
        require(kidi::model::create<kidi::model::Qwen3_5Impl>(YAML::LoadFile((directory / "config.json").string())));
    require(model->set_checkpoint(require(kidi::checkpoint::Weights::load(directory / "model.safetensors"))));
    const auto reference = load_reference(directory / "reference.safetensors");
    const auto vocabulary = static_cast<std::size_t>(model->vocabulary_size());
    const auto row = [&](std::size_t token) {
        return std::span(reference.logits).subspan(token * vocabulary, vocabulary);
    };

    auto state = require(model->create_state(4));
    require(model->prefill(std::span(reference.tokens).first(2), *state));
    require(model->mark_rewind_point(*state));
    require(model->prefill(std::span(reference.tokens).subspan(2, 2), *state));
    require(model->mark_rewind_point(*state));
    require(model->grow_state(*state, 16));
    EXPECT_EQ(state->sequence_capacity(), 16U);

    // Querying before the second mark falls back to the first marked point rather than resetting to 0.
    EXPECT_EQ(model->rewind_floor(*state, 3), 2U);
    require(model->rewind(*state, 2));
    for (std::size_t token = 2; token < reference.tokens.size(); ++token) {
        const auto logits =
            values_of<float>(require(model->forward(std::span(reference.tokens).subspan(token, 1), *state)));
        EXPECT_LT(max_difference(logits, row(token)), 1e-2F) << "token " << token;
    }
}

TEST(Qwen3_5MetalTest, Int8KvCachePrefillGrowAndDecodeMatchReference) {
    const auto device = kidi::tensor::Device::apple_gpu();
    if (!available(device)) GTEST_SKIP() << "Metal unavailable";
    const std::filesystem::path directory(KIDI_QWEN3_5_FIXTURE);
    const kidi::ModuleScope scope(kidi::tensor::DType::F32, true, device);
    auto model =
        require(kidi::model::create<kidi::model::Qwen3_5Impl>(YAML::LoadFile((directory / "config.json").string())));
    require(model->set_checkpoint(require(kidi::checkpoint::Weights::load(directory / "model.safetensors"))));
    EXPECT_EQ(require(model->kv_cache_dtype(16)), kidi::tensor::DType::I8);
    model->set_kv_cache_precision(kidi::core::KVCachePrecision::FP32);
    EXPECT_FALSE(model->kv_cache_dtype(16).has_value());
    model->set_kv_cache_precision(kidi::core::KVCachePrecision::INT8);
    EXPECT_EQ(require(model->kv_cache_dtype(16)), kidi::tensor::DType::I8);

    const auto reference = load_reference(directory / "reference.safetensors");
    const auto vocabulary = static_cast<std::size_t>(model->vocabulary_size());
    const auto row = [&](std::size_t token) {
        return std::span(reference.logits).subspan(token * vocabulary, vocabulary);
    };

    auto state = require(model->create_state(4));
    require(model->prefill(std::span(reference.tokens).first(3), *state));
    require(model->grow_state(*state, 16));
    for (std::size_t token = 3; token < reference.tokens.size(); ++token) {
        const auto logits =
            values_of<float>(require(model->forward(std::span(reference.tokens).subspan(token, 1), *state)));
        EXPECT_LT(max_difference(logits, row(token)), 2e-2F) << "token " << token;
    }
}

class Qwen3_5VisionTest : public ::testing::Test {
protected:
    void SetUp() override {
        const std::filesystem::path directory(KIDI_QWEN3_5_VISION_FIXTURE);
        config = YAML::LoadFile((directory / "config.json").string());
        weights.emplace(require(kidi::checkpoint::Weights::load(directory / "model.safetensors")));
        reference.emplace(require(kidi::checkpoint::Weights::load(directory / "reference.safetensors")));
        image = values_of<std::uint8_t>(require(reference->tensor("image")));
        const auto grid = values_of<std::int32_t>(require(reference->tensor("grid")));
        expected_grid = {grid[0], grid[1] / 2, grid[2] / 2};
        tokens = values_of<std::int32_t>(require(reference->tensor("tokens")));
        image_start = static_cast<std::size_t>(std::ranges::find(tokens, IMAGE_TOKEN) - tokens.begin());
    }
    auto encode() -> kidi::model::EmbeddingSpan {
        const kidi::ModuleScope scope(kidi::tensor::DType::F32, false, kidi::tensor::Device::cpu());
        auto vision = kidi::model::Qwen3_5Vision(config["vision_config"]);
        EXPECT_EQ(vision->output_dim(), config["text_config"]["hidden_size"].as<std::int32_t>());
        require(vision->set_checkpoint(*weights));
        auto span = require(vision->encode_image(image, {SOFT_TOKENS}));
        span.position = image_start;
        return span;
    }
    auto text_model() -> kidi::model::Qwen3_5 {
        const kidi::ModuleScope scope(kidi::tensor::DType::F32, false, kidi::tensor::Device::cpu());
        auto text = YAML::Clone(config["text_config"]);
        text["type"] = "qwen3_5";
        auto model = require(kidi::model::create<kidi::model::Qwen3_5Impl>(text));
        require(model->set_checkpoint(*weights));
        return model;
    }

    static constexpr std::int32_t IMAGE_TOKEN = 26, SOFT_TOKENS = 2;
    YAML::Node config;
    std::optional<kidi::checkpoint::Weights> weights, reference;
    std::vector<std::uint8_t> image;
    std::array<std::int32_t, 3> expected_grid{};
    std::vector<std::int32_t> tokens;
    std::size_t image_start = 0;
};

TEST_F(Qwen3_5VisionTest, PreprocessingMatchesPilProcessor) {
    const auto options = kidi::model::qwen3_5_image_options(config["vision_config"], {SOFT_TOKENS});
    const auto prepared = require(kidi::image::prepare_qwen3_5(image, options));
    EXPECT_EQ(prepared.grid_t, expected_grid[0]);
    EXPECT_EQ(prepared.grid_h, expected_grid[1] * 2);
    EXPECT_EQ(prepared.grid_w, expected_grid[2] * 2);
    const auto expected = values_of<float>(require(reference->tensor("patches")));
    ASSERT_EQ(prepared.patches.size(), expected.size());
    EXPECT_LT(max_difference(prepared.patches, expected), 1e-5F);
    EXPECT_EQ(require(kidi::image::qwen3_5_image_tokens(image, options)),
              static_cast<std::size_t>(expected_grid[1] * expected_grid[2]));
}

TEST(Qwen3_5ResizeTest, HonorsPixelCap) {
    kidi::image::Qwen3_5ImageOptions options;
    constexpr std::size_t UNIT = 32;
    for (const auto budget : {1U, 2U, 7U, 64U}) {
        options.min_pixels = options.max_pixels = budget * UNIT * UNIT;
        for (const auto [width, height] : {std::pair{200, 1}, std::pair{1, 200}, std::pair{100, 100}}) {
            SCOPED_TRACE(::testing::Message() << width << "x" << height << " budget " << budget);
            const auto target = kidi::image::qwen3_5_resize(width, height, options);
            ASSERT_TRUE(target) << target.error().message;
            EXPECT_GT(target->first, 0);
            EXPECT_GT(target->second, 0);
            EXPECT_EQ(target->first % UNIT, 0);
            EXPECT_EQ(target->second % UNIT, 0);
            EXPECT_LE(static_cast<std::size_t>(target->first) * target->second, options.max_pixels);
        }
    }
    options.min_pixels = 0;
    options.max_pixels = UNIT * UNIT - 1;
    EXPECT_FALSE(kidi::image::qwen3_5_resize(1, 1, options));
}

TEST_F(Qwen3_5VisionTest, TokenBudgetMatchesPreparedImage) {
    for (const auto budget : {1, 2, 7}) {
        const auto options = kidi::model::qwen3_5_image_options(config["vision_config"], {budget});
        const auto prepared = require(kidi::image::prepare_qwen3_5(image, options));
        const auto tokens =
            static_cast<std::size_t>(prepared.grid_h / options.merge) * (prepared.grid_w / options.merge);
        EXPECT_LE(tokens, budget);
        EXPECT_EQ(require(kidi::image::qwen3_5_image_tokens(image, options)), tokens);
    }
}

TEST_F(Qwen3_5VisionTest, FeaturesMatchReference) {
    const auto span = encode();
    EXPECT_EQ(span.grid, expected_grid);
    const auto actual = values_of<float>(span.embeddings);
    const auto expected = values_of<float>(require(reference->tensor("features")));
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_LT(max_difference(actual, expected), 1e-4F);
}

TEST_F(Qwen3_5VisionTest, ImagePromptLogitsMatchReference) {
    const auto span = encode();
    auto model = text_model();
    const auto expected = values_of<float>(require(reference->tensor("logits")));
    const auto vocabulary = static_cast<std::size_t>(model->vocabulary_size());
    ASSERT_EQ(expected.size(), tokens.size() * vocabulary);
    {
        auto state = require(model->create_state(tokens.size()));
        require(state->attach_embeddings({span}));
        const auto logits = values_of<float>(require(model->forward(tokens, *state, true)));
        ASSERT_EQ(logits.size(), expected.size());
        EXPECT_LT(max_difference(logits, expected), 1e-2F);
    }
    // Chunks split the image span, and the text after it decodes one token at a time with shifted positions.
    auto state = require(model->create_state(tokens.size()));
    require(state->attach_embeddings({span}));
    const auto split = image_start + 1, decoded = tokens.size() - 3;
    require(model->prefill(std::span(tokens).first(split), *state));
    const auto chunk =
        values_of<float>(require(model->forward(std::span(tokens).subspan(split, decoded - split), *state, true)));
    EXPECT_LT(max_difference(chunk, std::span(expected).subspan(split * vocabulary, (decoded - split) * vocabulary)),
              1e-2F);
    for (auto token = decoded; token < tokens.size(); ++token) {
        const auto logits = values_of<float>(require(model->forward(std::span(tokens).subspan(token, 1), *state)));
        EXPECT_LT(max_difference(logits, std::span(expected).subspan(token * vocabulary, vocabulary)), 1e-2F)
            << "token " << token;
    }
}

TEST_F(Qwen3_5VisionTest, GeneratorUsesTokenizerSpansAndRequestTokenBudget) {
    const auto root = std::filesystem::temp_directory_path() / "kidi-qwen-generator-vision";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const std::filesystem::path fixture(KIDI_QWEN3_5_VISION_FIXTURE);
    std::filesystem::copy_file(fixture / "config.json", root / "config.json");
    std::filesystem::copy_file(fixture / "model.safetensors", root / "model.safetensors");
    nlohmann::ordered_json vocabulary;
    for (int token = 0; token < 26; ++token) vocabulary["t" + std::to_string(token)] = token;
    std::ofstream(root / "tokenizer.json") << nlohmann::ordered_json{
        {"model", {{"type", "WordLevel"}, {"unk_token", "t0"}, {"vocab", vocabulary}}},
        {"pre_tokenizer", {{"type", "WhitespaceSplit"}}},
        {"added_tokens",
         nlohmann::ordered_json::array({{{"id", 26}, {"content", "<|image_pad|>"}, {"special", true}},
                                        {{"id", 27}, {"content", "<|video_pad|>"}, {"special", true}},
                                        {{"id", 28}, {"content", "<|vision_start|>"}, {"special", true}},
                                        {{"id", 29}, {"content", "<|vision_end|>"}, {"special", true}}})}};
    std::ofstream(root / "tokenizer_config.json") << R"({"eos_token":"t25"})";
    std::ofstream(root / "chat_template.jinja")
        << "{% for m in messages %}{% for p in m.content %}"
           "{% if p.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
           "{% else %}{{ p.text }}{% endif %}{% endfor %}{% endfor %}";
    auto generator = require(kidi::inference::Generator::load(root, kidi::tensor::Device::cpu()));
    EXPECT_TRUE(generator.vision_supported());
    require(generator.configure_serving({1, 4, 16, 2}));
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string base64;
    for (std::size_t index = 0; index < image.size(); index += 3) {
        const std::uint32_t value = (static_cast<std::uint32_t>(image[index]) << 16) |
                                    (index + 1 < image.size() ? static_cast<std::uint32_t>(image[index + 1]) << 8 : 0) |
                                    (index + 2 < image.size() ? static_cast<std::uint32_t>(image[index + 2]) : 0);
        base64.push_back(alphabet[(value >> 18) & 63]);
        base64.push_back(alphabet[(value >> 12) & 63]);
        base64.push_back(index + 1 < image.size() ? alphabet[(value >> 6) & 63] : '=');
        base64.push_back(index + 2 < image.size() ? alphabet[value & 63] : '=');
    }
    const auto messages = nlohmann::ordered_json::array(
        {{{"role", "user"},
          {"content", nlohmann::ordered_json::array(
                          {{{"type", "text"}, {"text", "t2"}},
                           {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64," + base64}}}},
                           {{"type", "text"}, {"text", "t3"}}})}}});
    kidi::inference::GenerationOptions options{.maximum_new_tokens = 1, .context_size = 16, .image_tokens = 2};
    EXPECT_EQ(require(generator.chat_prompt_tokens(messages, {}, options)), 6U);
    options.image_tokens = 1;
    EXPECT_EQ(require(generator.chat_prompt_tokens(messages, {}, options)), 5U);
    options.image_tokens = 2;
    require(generator.enqueue_chat(messages, options));
    bool completed = false;
    while (generator.pending_requests())
        for (auto& event : require(generator.step()).events)
            if (event.completed) {
                EXPECT_EQ(event.completed->generation.token_ids.size(), 1U);
                completed = true;
            }
    EXPECT_TRUE(completed);

    auto text_only = YAML::Clone(config);
    text_only["vision_config"] = YAML::Node(YAML::NodeType::Null);
    std::ofstream(root / "config.json") << YAML::Dump(text_only);
    auto text_generator = require(kidi::inference::Generator::load(root, kidi::tensor::Device::cpu()));
    EXPECT_FALSE(text_generator.vision_supported());
    EXPECT_FALSE(text_generator.chat_prompt_tokens(messages, {}, options));

    auto invalid = YAML::Clone(config);
    invalid["vision_config"].remove("out_hidden_size");
    std::ofstream(root / "config.json") << YAML::Dump(invalid);
    auto invalid_generator = kidi::inference::Generator::load(root, kidi::tensor::Device::cpu());
    EXPECT_FALSE(invalid_generator);
    if (!invalid_generator) EXPECT_EQ(invalid_generator.error().code, kidi::ErrorCode::INVALID_MANIFEST);

    const auto original_weights = require(kidi::checkpoint::Weights::load(fixture / "model.safetensors"));
    kidi::StateDict text_weights;
    for (const auto& name : original_weights.names())
        if (!name.starts_with("model.visual.")) text_weights.emplace(name, require(original_weights.tensor(name)));
    require(kidi::checkpoint::Weights::save(root / "text.safetensors", text_weights));
    auto missing = YAML::Clone(config);
    missing["weights_file"] = "text.safetensors";
    std::ofstream(root / "config.json") << YAML::Dump(missing);
    auto missing_generator = kidi::inference::Generator::load(root, kidi::tensor::Device::cpu());
    EXPECT_FALSE(missing_generator);
    if (!missing_generator) EXPECT_EQ(missing_generator.error().code, kidi::ErrorCode::INVALID_ARGUMENT);
    std::filesystem::remove_all(root);
}

// Optional parity against a real checkpoint: KIDI_QWEN3_5_CHECKPOINT (directory) and KIDI_QWEN3_5_REFERENCE
// (written by `reference.py --checkpoint`, optionally with `--image`).
TEST(Qwen3_5CheckpointTest, MatchesReferenceLogits) {
    const auto* checkpoint = std::getenv("KIDI_QWEN3_5_CHECKPOINT");
    const auto* reference_path = std::getenv("KIDI_QWEN3_5_REFERENCE");
    if (!checkpoint || !reference_path) GTEST_SKIP() << "set KIDI_QWEN3_5_CHECKPOINT and KIDI_QWEN3_5_REFERENCE";
    const std::filesystem::path directory(checkpoint);
    const auto reference = load_reference(reference_path);
    const auto root = YAML::LoadFile((directory / "config.json").string());
    auto config = YAML::Clone(root["text_config"]);
    config["type"] = "qwen3_5";
    config["unpadded_vocab_size"] = reference.logits.size() / reference.tokens.size();
    const kidi::ModuleScope scope{kidi::tensor::DType::BF16, true, kidi::tensor::Device::cpu()};
    auto model = require(kidi::model::create<kidi::model::Qwen3_5Impl>(config));
    const auto weights = require(kidi::checkpoint::Weights::load(directory / "model.safetensors.index.json"));
    require(model->set_checkpoint(weights));
    auto state = require(model->create_state(reference.tokens.size()));
    if (const auto image = require(kidi::checkpoint::Weights::load(reference_path)).tensor("image")) {
        const kidi::ModuleScope vision_scope{kidi::tensor::DType::F32, false, kidi::tensor::Device::cpu()};
        auto vision = kidi::model::Qwen3_5Vision(root["vision_config"]);
        require(vision->set_checkpoint(weights));
        auto span = require(vision->encode_image(values_of<std::uint8_t>(*image), {}));
        span.position = static_cast<std::size_t>(
            std::ranges::find(reference.tokens, root["image_token_id"].as<std::int32_t>()) - reference.tokens.begin());
        ASSERT_EQ(std::ranges::count(reference.tokens, root["image_token_id"].as<std::int32_t>()),
                  span.embeddings.size(1));
        require(state->attach_embeddings({span}));
    }
    const auto logits = values_of<float>(require(model->forward(reference.tokens, *state, true)));
    ASSERT_EQ(logits.size(), reference.logits.size());
    const auto vocabulary = static_cast<std::size_t>(model->vocabulary_size());
    std::size_t agreed = 0;
    for (std::size_t token = 0; token < reference.tokens.size(); ++token) {
        const auto actual = std::span(logits).subspan(token * vocabulary, vocabulary);
        const auto expected = std::span(reference.logits).subspan(token * vocabulary, vocabulary);
        agreed +=
            std::ranges::max_element(actual) - actual.begin() == std::ranges::max_element(expected) - expected.begin();
    }
    const auto last = max_difference(std::span(logits).last(vocabulary), std::span(reference.logits).last(vocabulary));
    RecordProperty("greedy_agreement", std::to_string(agreed) + "/" + std::to_string(reference.tokens.size()));
    RecordProperty("last_token_max_difference", std::to_string(last));
    EXPECT_GE(agreed * 10, reference.tokens.size() * 9)
        << "greedy agreement " << agreed << "/" << reference.tokens.size();
    EXPECT_LT(last, 0.5F);
}

} // namespace
