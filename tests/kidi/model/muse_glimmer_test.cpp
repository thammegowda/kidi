#include "kidi/model/muse_glimmer.h"
#include "kidi/model/registry.h"
#include "kidi/checkpoint/config.h"
#include "kidi/checkpoint/quantization.h"
#include "kidi/inference/generator.h"
#include "kidi/ops/quantization.h"
#include "kidi/tensor/backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <gtest/gtest.h>

namespace {
using kidi::ops::require;
using kidi::tensor::Tensor;
constexpr std::int32_t PATCH_TOKEN = 20;

template <typename T>
auto values(const Tensor& tensor) -> std::vector<T> {
    const auto bytes = require(tensor.copy_to_host());
    std::vector<T> output(bytes.size() / sizeof(T));
    std::memcpy(output.data(), bytes.data(), bytes.size());
    return output;
}

auto difference(std::span<const float> actual, std::span<const float> expected) -> float {
    if (actual.size() != expected.size()) return INFINITY;
    float maximum = 0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        if (!std::isfinite(actual[index])) return INFINITY;
        maximum = std::max(maximum, std::abs(actual[index] - expected[index]));
    }
    return maximum;
}

auto base64(std::span<const std::uint8_t> bytes) -> std::string {
    constexpr std::string_view alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string encoded;
    for (std::size_t index = 0; index < bytes.size(); index += 3) {
        const std::uint32_t value = (static_cast<std::uint32_t>(bytes[index]) << 16) |
                                    (index + 1 < bytes.size() ? static_cast<std::uint32_t>(bytes[index + 1]) << 8 : 0) |
                                    (index + 2 < bytes.size() ? static_cast<std::uint32_t>(bytes[index + 2]) : 0);
        encoded.push_back(alphabet[(value >> 18) & 63]);
        encoded.push_back(alphabet[(value >> 12) & 63]);
        encoded.push_back(index + 1 < bytes.size() ? alphabet[(value >> 6) & 63] : '=');
        encoded.push_back(index + 2 < bytes.size() ? alphabet[value & 63] : '=');
    }
    return encoded;
}

auto available(kidi::tensor::Device device) -> bool {
    const auto backend = kidi::tensor::BackendRegistry::instance().backend(device);
    return backend && (*backend)->is_available(device) && (*backend)->supports_execution();
}

auto expect_int8_kv(kidi::model::CausalLanguageModel& model, std::span<const std::int32_t> tokens,
                    std::span<const float> logits) -> void {
    model.set_kv_cache_precision(kidi::core::KVCachePrecision::INT8);
    auto state = require(model.create_state(16));
    EXPECT_LT(difference(values<float>(require(model.forward(tokens, *state, true))), logits), 0.05F);
    require(model.rewind(*state, 0));
    require(model.prefill(tokens.first(3), *state));
    for (std::size_t index = 3; index < tokens.size(); ++index) {
        const auto output = values<float>(require(model.forward(tokens.subspan(index, 1), *state)));
        const auto row = logits.subspan(index * model.vocabulary_size(), model.vocabulary_size());
        EXPECT_LT(difference(output, row), 0.05F) << index;
    }
}

class MuseGlimmerTest : public ::testing::Test {
protected:
    void SetUp() override {
        directory = KIDI_MUSE_GLIMMER_FIXTURE;
        config = require(kidi::checkpoint::load_config(directory));
        const kidi::ModuleScope scope(kidi::tensor::DType::F32, false, kidi::tensor::Device::cpu());
        model = require(kidi::model::create_model_as<kidi::model::CausalLanguageModel>(
            config["model"], {.device = kidi::tensor::Device::cpu(),
                              .parameter_dtype = kidi::tensor::DType::F32,
                              .vision_config = config["vision"]}));
        require(model->set_checkpoint(require(kidi::checkpoint::Weights::load(directory / "model.safetensors"))));
        const auto reference = require(kidi::checkpoint::Weights::load(directory / "reference.safetensors"));
        tokens = values<std::int32_t>(require(reference.tensor("tokens")));
        logits = values<float>(require(reference.tensor("logits")));
        image = values<std::uint8_t>(require(reference.tensor("image")));
        features = values<float>(require(reference.tensor("features")));
        multimodal_tokens = values<std::int32_t>(require(reference.tensor("multimodal_tokens")));
        multimodal_logits = values<float>(require(reference.tensor("multimodal_logits")));
    }
    auto row(std::size_t index) -> std::span<const float> {
        return std::span(logits).subspan(index * model->vocabulary_size(), model->vocabulary_size());
    }

    std::filesystem::path directory;
    YAML::Node config;
    std::shared_ptr<kidi::model::CausalLanguageModel> model;
    std::vector<std::int32_t> tokens, multimodal_tokens;
    std::vector<float> logits, features, multimodal_logits;
    std::vector<std::uint8_t> image;
};

TEST_F(MuseGlimmerTest, PrefillDecodeAndRewindMatchReference) {
    EXPECT_EQ(require(model->kv_cache_dtype(16)), kidi::tensor::DType::F32);
    auto state = require(model->create_state(16));
    EXPECT_LT(difference(values<float>(require(model->forward(tokens, *state, true))), logits), 1e-3F);
    require(model->rewind(*state, 0));
    require(model->prefill(std::span(tokens).first(3), *state));
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t index = 3; index < tokens.size(); ++index) {
            const auto output = values<float>(require(model->forward(std::span(tokens).subspan(index, 1), *state)));
            EXPECT_LT(difference(output, row(index)), 1e-3F) << index;
        }
        require(model->rewind(*state, 3));
    }
}

TEST_F(MuseGlimmerTest, NopeAndSlidingAttentionAreConfiguredPerLayer) {
    auto invalid = YAML::Clone(config["model"]);
    invalid["layer_types"][0] = "linear_attention";
    EXPECT_FALSE(kidi::model::MuseGlimmerImpl::validate_config(invalid));
    invalid = YAML::Clone(config["model"]);
    invalid["layer_rope_theta"][0] = -1;
    EXPECT_FALSE(kidi::model::MuseGlimmerImpl::validate_config(invalid));
    const auto* descriptor = kidi::model::find_model("muse_glimmer");
    ASSERT_NE(descriptor, nullptr);
    ASSERT_NE(descriptor->vision, nullptr);
}

TEST_F(MuseGlimmerTest, RuntimeQuantizationPreservesPrefillAndDecodeParity) {
    const auto weights = require(kidi::checkpoint::Weights::load(directory / "model.safetensors"));
    require(model->set_checkpoint(weights, {.weight_bits = 4, .group_size = 8, .packed_prefill = true}));
    auto full = require(model->create_state(16));
    const auto expected = values<float>(require(model->forward(tokens, *full, true)));
    auto decode = require(model->create_state(16));
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const auto output = values<float>(require(model->forward(std::span(tokens).subspan(index, 1), *decode)));
        const auto reference = std::span(expected).subspan(index * model->vocabulary_size(), model->vocabulary_size());
        EXPECT_LT(difference(output, reference), 1e-3F);
    }
}

TEST_F(MuseGlimmerTest, Int8StreamingPacksEmbeddingsAndFusedProjections) {
    const auto weights = require(kidi::checkpoint::Weights::load(directory / "model.safetensors"));
    require(model->set_checkpoint(weights, {.weight_bits = 8, .group_size = 8}));
    const auto state = model->state_dict();
    EXPECT_EQ(state.at("embed_tokens.weight").dtype(), kidi::tensor::DType::U8);
    EXPECT_EQ(state.at("layers.0.qkv_proj.weight").dtype(), kidi::tensor::DType::U8);
    EXPECT_EQ(state.at("layers.0.mlp.gate_up_proj.weight").dtype(), kidi::tensor::DType::U8);
    auto cache = require(model->create_state(16));
    EXPECT_LT(difference(values<float>(require(model->forward(tokens, *cache, true))), logits), 0.02F);
}

TEST_F(MuseGlimmerTest, Int8KvPrefillDecodeAndRewindMatchReference) {
    model->set_kv_cache_precision(kidi::core::KVCachePrecision::INT8);
    EXPECT_EQ(require(model->kv_cache_dtype(16)), kidi::tensor::DType::I8);
    auto state = require(model->create_state(16));
    const auto& cache = dynamic_cast<kidi::model::MuseGlimmerState&>(*state);
    ASSERT_EQ(cache.caches.size(), 4U);
    EXPECT_EQ(cache.caches[0].key_quantization.block_size, 8U);
    EXPECT_EQ(cache.caches[0].key_quantization.dynamic_scales.size(0), 16U);
    EXPECT_EQ(cache.caches[0].key_quantization.dynamic_scales.size(1), 1U);
    EXPECT_EQ(state->cache_bytes(), 4U * (16U * 8U * 2U + 16U * 4U * 2U));
    EXPECT_LT(difference(values<float>(require(model->forward(tokens, *state, true))), logits), 0.05F);
    require(model->rewind(*state, 0));
    require(model->prefill(std::span(tokens).first(3), *state));
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t index = 3; index < tokens.size(); ++index) {
            const auto output = values<float>(require(model->forward(std::span(tokens).subspan(index, 1), *state)));
            EXPECT_LT(difference(output, row(index)), 0.05F) << index;
        }
        require(model->rewind(*state, 3));
    }
}

TEST_F(MuseGlimmerTest, PortableQ8CheckpointLoadsExplicitly) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = std::filesystem::temp_directory_path() / ("portable-muse-q8-" + std::to_string(stamp));
    const auto variant = root / "model-q8";
    std::filesystem::create_directories(root);
    const auto source = require(kidi::checkpoint::Weights::load(directory / "model.safetensors"));
    const auto targets = require(model->quantization_targets(source));
    EXPECT_NE(std::ranges::find(targets, "model.language_model.layers.0.self_attn.q_proj.weight"), targets.end());
    EXPECT_EQ(std::ranges::find(targets, "model.language_model.embed_tokens.weight"), targets.end());
    EXPECT_EQ(std::ranges::find(targets, "model.vision_tower.layers.0.attn.q_proj.weight"), targets.end());
    require(kidi::checkpoint::export_quantized(directory, variant, source, targets, {.shard_bytes = 8192}));
    const auto weights = require(kidi::checkpoint::Weights::load(variant / "model.safetensors.index.json"));
    EXPECT_TRUE(weights.contains("model.language_model.layers.0.self_attn.q_proj.weight_packed"));
    EXPECT_TRUE(weights.contains("model.language_model.embed_tokens.weight"));
    EXPECT_EQ(require(weights.tensor("model.language_model.layers.0.self_attn.q_proj.weight_packed")).dtype(),
              kidi::tensor::DType::I32);
    EXPECT_EQ(require(weights.tensor("model.language_model.layers.0.self_attn.q_proj.weight_scale")).dtype(),
              kidi::tensor::DType::F32);
    EXPECT_FALSE(std::ranges::any_of(weights.names(), [](const auto& name) { return name.starts_with("kidi."); }));
    const std::string projection = "model.language_model.layers.0.self_attn.q_proj.weight";
    const auto runtime = require(kidi::ops::pack_rows_int8(require(source.tensor(projection))));
    const auto portable = require(kidi::checkpoint::packed_int8_rows(weights, projection, 0, runtime.values.size(0)));
    EXPECT_EQ(values<std::uint8_t>(portable.values), values<std::uint8_t>(runtime.values));
    EXPECT_EQ(values<float>(portable.scales), values<float>(runtime.scales));
    if (available(kidi::tensor::Device::cuda())) {
        kidi::ops::Context cuda(kidi::tensor::Device::cuda());
        const auto rows = static_cast<std::int64_t>(runtime.values.size(0));
        const auto width = static_cast<std::int64_t>(runtime.values.size(1));
        auto codes = require(Tensor::empty({rows, width}, kidi::tensor::DType::U8, cuda.device()));
        auto scales = require(Tensor::empty({rows, 1}, kidi::tensor::DType::F32, cuda.device()));
        require(kidi::checkpoint::copy_packed_int8_rows(weights, projection, 0, runtime.values.size(0), codes, scales,
                                                        0, cuda));
        EXPECT_EQ(values<std::uint8_t>(codes), values<std::uint8_t>(runtime.values));
        EXPECT_EQ(values<float>(scales), values<float>(runtime.scales));
    }
    EXPECT_FALSE(std::filesystem::exists(variant / "config.json.lock"));
    require(model->set_checkpoint(weights));
    EXPECT_EQ(model->state_dict().at("embed_tokens.weight").dtype(), kidi::tensor::DType::F32);
    auto state = require(model->create_state(16));
    EXPECT_LT(difference(values<float>(require(model->forward(tokens, *state, true))), logits), 0.03F);
    auto generator =
        require(kidi::inference::Generator::load(variant, {.precision = kidi::core::InferencePrecision::Q8}));
    EXPECT_TRUE(generator.vision_supported());
    auto explicit_variant = require(kidi::inference::Generator::load(variant, kidi::inference::ModelLoadOptions{}));
    EXPECT_TRUE(explicit_variant.vision_supported());
    const std::array<std::string, 2> invalid{projection, "zzz.weight"};
    EXPECT_FALSE(kidi::checkpoint::export_quantized(directory, variant, source, invalid,
                                                    {.rows = 1, .shard_bytes = 8192, .force = true}));
    EXPECT_TRUE(std::filesystem::exists(variant / "config.json"));
    for (const auto& entry : std::filesystem::directory_iterator(root))
        EXPECT_FALSE(entry.path().filename().string().starts_with(".kidi-export-"));
    const auto copy = root / "copy";
    require(kidi::checkpoint::export_quantized(variant, copy, weights, targets, {.shard_bytes = 8192}));
    const auto copied = require(kidi::checkpoint::Weights::load(copy / "model.safetensors.index.json"));
    EXPECT_EQ(
        require(require(weights.tensor(projection.substr(0, projection.size() - 7) + ".weight_packed")).copy_to_host()),
        require(require(copied.tensor(projection.substr(0, projection.size() - 7) + ".weight_packed")).copy_to_host()));
    std::filesystem::remove_all(root);
}

TEST_F(MuseGlimmerTest, PortableQ4AsymmetricExportMatchesRuntime) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto destination = std::filesystem::temp_directory_path() / ("muse-q4-asym-" + std::to_string(stamp));
    const auto source = require(kidi::checkpoint::Weights::load(directory / "model.safetensors"));
    const auto targets = require(model->quantization_targets(source));
    require(model->set_checkpoint(source, {.weight_bits = 4, .group_size = 8,
                                           .format = kidi::ops::WeightFormat::Q4_ASYM}));
    auto online = require(model->create_state(16));
    const auto expected = values<float>(require(model->forward(tokens, *online, true)));
    require(kidi::checkpoint::export_quantized(directory, destination, source, targets,
                                               {.format = kidi::ops::WeightFormat::Q4_ASYM, .group_size = 8}));
    const auto weights = require(kidi::checkpoint::Weights::load(destination / "model.safetensors.index.json"));
    EXPECT_TRUE(weights.contains("model.language_model.layers.0.self_attn.q_proj.weight_zero_point"));
    EXPECT_EQ(require(weights.tensor("model.language_model.layers.0.self_attn.q_proj.weight_zero_point")).dtype(),
              kidi::tensor::DType::I32);
    const auto config = YAML::LoadFile((destination / "config.json").string());
    EXPECT_FALSE(config["quantization_config"]["config_groups"]["group_0"]["weights"]["symmetric"].as<bool>());
    require(model->set_checkpoint(weights));
    auto portable = require(model->create_state(16));
    EXPECT_LT(difference(values<float>(require(model->forward(tokens, *portable, true))), expected), 1e-3F);
    std::filesystem::remove_all(destination);
}

TEST(MuseGlimmerExportTest, AffinePackingPreservesPartialWordsAcrossRowChunks) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = std::filesystem::temp_directory_path() / ("muse-q4-tail-" + std::to_string(stamp));
    std::filesystem::create_directories(root);
    const std::array<float, 18> data{1, -2, 3, 4, -5, 6, 7, -8, 9, -1, 2, -3, 4, 5, -6, 7, 8, -9};
    const auto raw = require(Tensor::from_host({3, 6}, std::span<const float>(data)));
    require(kidi::checkpoint::Weights::save(root / "model.safetensors", {{"linear.weight", raw}}));
    {
        std::ofstream(root / "config.json") << "{}";
    }
    const auto source = require(kidi::checkpoint::Weights::load(root / "model.safetensors"));
    const std::array<std::string, 1> targets{"linear.weight"};
    const auto destination = root / "export";
    require(kidi::checkpoint::export_quantized(
        root, destination, source, targets, {.format = kidi::ops::WeightFormat::Q4_ASYM, .group_size = 2, .rows = 1}));
    const auto weights = require(kidi::checkpoint::Weights::load(destination / "model.safetensors.index.json"));
    const auto actual = require(require(weights.tensor("linear.weight_packed")).copy_to_host());
    const auto runtime = require(kidi::ops::pack_asymmetric_int4(raw, 2));
    const auto expected = require(runtime.values.copy_to_host());
    ASSERT_EQ(actual.size(), 12U);
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t byte = 0; byte < 3; ++byte)
            EXPECT_EQ(actual[row * 4 + byte], expected[row * 3 + byte] ^ std::byte{0x88});
        EXPECT_EQ(actual[row * 4 + 3], std::byte{0});
    }
    std::filesystem::remove_all(root);
}

TEST_F(MuseGlimmerTest, Nvfp4ExporterUsesStandardTensors) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto destination = std::filesystem::temp_directory_path() / ("muse-nvfp4-" + std::to_string(stamp));
    const auto source = require(kidi::checkpoint::Weights::load(directory / "model.safetensors"));
    const std::array<std::string, 1> targets{"model.language_model.layers.0.self_attn.q_proj.weight"};
    require(kidi::checkpoint::export_quantized(directory, destination, source, targets,
                                               {.format = kidi::ops::WeightFormat::NVFP4}));
    const auto weights = require(kidi::checkpoint::Weights::load(destination / "model.safetensors.index.json"));
    EXPECT_EQ(require(weights.tensor(targets[0].substr(0, targets[0].size() - 7) + ".weight_packed")).dtype(),
              kidi::tensor::DType::U8);
    EXPECT_EQ(require(weights.tensor(targets[0].substr(0, targets[0].size() - 7) + ".weight_scale")).dtype(),
              kidi::tensor::DType::E4M3);
    EXPECT_EQ(require(weights.tensor(targets[0].substr(0, targets[0].size() - 7) + ".weight_global_scale")).dtype(),
              kidi::tensor::DType::F32);
    const auto config = YAML::LoadFile((destination / "config.json").string());
    EXPECT_EQ(config["quantization_config"]["format"].as<std::string>(), "nvfp4-pack-quantized");
    std::filesystem::remove_all(destination);
}

TEST_F(MuseGlimmerTest, CudaInt8KvMatchesReference) {
    const auto device = kidi::tensor::Device::cuda();
    if (!available(device)) GTEST_SKIP() << "CUDA unavailable";
    const kidi::ModuleScope scope(kidi::tensor::DType::F32, true, device);
    auto cuda = require(kidi::model::create_model_as<kidi::model::CausalLanguageModel>(
        config["model"], {.device = device, .parameter_dtype = kidi::tensor::DType::F32}));
    require(cuda->set_checkpoint(require(kidi::checkpoint::Weights::load(directory / "model.safetensors"))));
    expect_int8_kv(*cuda, tokens, logits);
}

TEST_F(MuseGlimmerTest, CudaDecodeReplayMatchesEager) {
    const auto device = kidi::tensor::Device::cuda();
    if (!available(device)) GTEST_SKIP() << "CUDA unavailable";
    const kidi::ModuleScope scope(kidi::tensor::DType::F32, true, device);
    const auto weights = require(kidi::checkpoint::Weights::load(directory / "model.safetensors"));
    const auto previous = kidi::ops::profile_options();
    auto logged = previous;
    logged.log_graph_captures = true;
    kidi::ops::set_profile_options(logged);
    auto replay = require(kidi::model::create_model_as<kidi::model::CausalLanguageModel>(
        config["model"], {.device = device, .parameter_dtype = kidi::tensor::DType::F32}));
    require(replay->set_checkpoint(weights));
    kidi::ops::EagerScope eager_scope;
    auto eager = require(kidi::model::create_model_as<kidi::model::CausalLanguageModel>(
        config["model"], {.device = device, .parameter_dtype = kidi::tensor::DType::F32}));
    require(eager->set_checkpoint(weights));
    EXPECT_TRUE(replay->supports_device_tokens());
    for (const auto kv : {kidi::core::KVCachePrecision::INT8, kidi::core::KVCachePrecision::BF16}) {
        replay->set_kv_cache_precision(kv);
        eager->set_kv_cache_precision(kv);
        auto replay_state = require(replay->create_state(16)), eager_state = require(eager->create_state(16));
        require(replay->prefill(std::span(tokens).first(3), *replay_state));
        require(eager->prefill(std::span(tokens).first(3), *eager_state));
        testing::internal::CaptureStderr();
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t index = 3; index < tokens.size(); ++index) {
                const auto token =
                    require(Tensor::from_host({1}, std::span<const std::int32_t>(tokens).subspan(index, 1), device));
                const auto actual = require(replay->forward_device_token(token, *replay_state));
                EXPECT_EQ(actual.device(), device);
                const auto expected = require(eager->forward_token(std::span(tokens).subspan(index, 1), *eager_state));
                EXPECT_EQ(values<std::int32_t>(actual)[0], expected) << "pass=" << pass << " token=" << index;
            }
            if (pass == 0) replay->trim_workspaces();
            require(replay->rewind(*replay_state, 3));
            require(eager->rewind(*eager_state, 3));
        }
        const auto captures = testing::internal::GetCapturedStderr();
        const auto capture = captures.find("kidi_cuda_graph|key=muse_decode:");
        EXPECT_NE(capture, std::string::npos);
        if (capture != std::string::npos)
            EXPECT_EQ(captures.find("kidi_cuda_graph|key=muse_decode:", capture + 1), std::string::npos) << captures;
        const auto direct = kv == kidi::core::KVCachePrecision::INT8 ? "direct_inputs=17" : "direct_inputs=9";
        EXPECT_NE(captures.find(direct), std::string::npos) << captures;
    }
    kidi::ops::set_profile_options(previous);
}

TEST_F(MuseGlimmerTest, CudaDecodeReplayCropsSlidingHistory) {
    const auto device = kidi::tensor::Device::cuda();
    if (!available(device)) GTEST_SKIP() << "CUDA unavailable";
    const kidi::ModuleScope scope(kidi::tensor::DType::F32, true, device);
    auto config_model = YAML::Clone(config["model"]);
    config_model["max_position_embeddings"] = 384;
    const auto weights = require(kidi::checkpoint::Weights::load(directory / "model.safetensors"));
    auto replay = require(kidi::model::MuseGlimmerImpl::create(config_model));
    require(replay->set_checkpoint(weights));
    kidi::ops::EagerScope eager_scope;
    auto eager = require(kidi::model::MuseGlimmerImpl::create(config_model));
    require(eager->set_checkpoint(weights));
    for (const auto kv : {kidi::core::KVCachePrecision::INT8, kidi::core::KVCachePrecision::BF16}) {
        replay->set_kv_cache_precision(kv);
        eager->set_kv_cache_precision(kv);
        auto replay_state = require(replay->create_state(384)), eager_state = require(eager->create_state(384));
        std::vector<std::int32_t> prompt(256);
        for (std::size_t index = 0; index < prompt.size(); ++index) prompt[index] = tokens[index % tokens.size()];
        require(replay->prefill(prompt, *replay_state));
        require(eager->prefill(prompt, *eager_state));
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t index = 0; index < 5; ++index) {
                const auto input = std::span(tokens).subspan(index, 1);
                const auto actual = values<float>(require(replay->forward(input, *replay_state)));
                const auto expected = values<float>(require(eager->forward(input, *eager_state)));
                EXPECT_LT(difference(actual, expected), 1e-3F) << "pass=" << pass << " token=" << index;
            }
            require(replay->rewind(*replay_state, 256));
            require(eager->rewind(*eager_state, 256));
        }
    }
}

TEST_F(MuseGlimmerTest, MetalInt8KvMatchesReference) {
    const auto device = kidi::tensor::Device::apple_gpu();
    if (!available(device)) GTEST_SKIP() << "Metal unavailable";
    const kidi::ModuleScope scope(kidi::tensor::DType::F32, true, device);
    auto metal = require(kidi::model::create_model_as<kidi::model::CausalLanguageModel>(
        config["model"], {.device = device, .parameter_dtype = kidi::tensor::DType::F32}));
    require(metal->set_checkpoint(require(kidi::checkpoint::Weights::load(directory / "model.safetensors"))));
    expect_int8_kv(*metal, tokens, logits);
}

auto check_cuda_int8_head128(std::int64_t keys, std::int64_t key_start, std::int64_t window) -> void {
    const auto device = kidi::tensor::Device::cuda();
    constexpr std::int64_t heads = 32, key_heads = 2, width = 128;
    const auto make = [&](std::int64_t rows, std::int64_t columns, float phase) {
        std::vector<float> data(static_cast<std::size_t>(rows * columns));
        for (std::size_t index = 0; index < data.size(); ++index)
            data[index] = std::sin(static_cast<float>(index) * 0.13F + phase);
        return require(Tensor::from_host({1, rows, columns}, std::span<const float>(data), device));
    };
    kidi::ops::Context context(device, false, std::nullopt, kidi::tensor::DType::BF16);
    kidi::ops::Context cpu(kidi::tensor::Device::cpu(), false, std::nullopt, kidi::tensor::DType::F32);
    auto key = context.cast(make(keys, key_heads * width, 0.2F), kidi::tensor::DType::BF16);
    auto value = context.cast(make(keys, key_heads * width, 0.7F), kidi::tensor::DType::BF16);
    auto key_i8 = require(Tensor::zeros({1, keys, key_heads * width}, kidi::tensor::DType::I8, device));
    auto value_i8 = require(Tensor::zeros({1, keys, key_heads * width}, kidi::tensor::DType::I8, device));
    auto key_scales = require(Tensor::zeros({keys, key_heads * width / 32}, kidi::tensor::DType::F32, device));
    auto value_scales = require(Tensor::zeros({keys, key_heads * width / 32}, kidi::tensor::DType::F32, device));
    std::vector<std::int32_t> positions(static_cast<std::size_t>(keys));
    for (std::size_t index = 0; index < positions.size(); ++index) positions[index] = static_cast<std::int32_t>(index);
    auto all_positions = require(Tensor::from_host({keys}, std::span<const std::int32_t>(positions), device));
    context.quantize_cache_(key_i8, key_scales, require(key.reshape({keys, key_heads, width})), all_positions);
    context.quantize_cache_(value_i8, value_scales, require(value.reshape({keys, key_heads, width})), all_positions);
    const kidi::ops::BlockwiseQuantization key_quant{.block_size = 32, .dynamic_scales = key_scales};
    const kidi::ops::BlockwiseQuantization value_quant{.block_size = 32, .dynamic_scales = value_scales};
    for (const auto queries : {8, 1}) {
        auto query = context.cast(make(queries, heads * width, 1.1F), kidi::tensor::DType::BF16);
        std::vector<std::int32_t> current(static_cast<std::size_t>(queries));
        for (std::size_t index = 0; index < current.size(); ++index)
            current[index] = static_cast<std::int32_t>(keys - queries + index);
        auto pos = require(Tensor::from_host({1, 1, queries, 1}, std::span<const std::int32_t>(current), device));
        const auto reference = context.grouped_query_attention_causal(query, key, value, heads, key_heads, pos, window,
                                                                      1.F / std::sqrt(float(width)), key_start);
        const auto actual =
            context.grouped_query_attention_causal(query, key_i8, value_i8, heads, key_heads, pos, window,
                                                   1.F / std::sqrt(float(width)), key_start, key_quant, value_quant);
        const auto actual_values = values<float>(context.cast(actual, kidi::tensor::DType::F32));
        const auto reference_values = values<float>(context.cast(reference, kidi::tensor::DType::F32));
        const auto cpu_reference = cpu.grouped_query_attention_causal(
            cpu.cast(require(query.to(kidi::tensor::Device::cpu())), kidi::tensor::DType::F32),
            cpu.cast(require(key.to(kidi::tensor::Device::cpu())), kidi::tensor::DType::F32),
            cpu.cast(require(value.to(kidi::tensor::Device::cpu())), kidi::tensor::DType::F32), heads, key_heads,
            require(pos.to(kidi::tensor::Device::cpu())), window, 1.F / std::sqrt(float(width)), key_start);
        const auto cpu_values = values<float>(cpu.cast(cpu_reference, kidi::tensor::DType::F32));
        EXPECT_LT(difference(actual_values, reference_values), 0.02F)
            << "queries=" << queries << " first=" << actual_values[0] << "/" << reference_values[0]
            << " cpu=" << cpu_values[0];
    }
}

TEST_F(MuseGlimmerTest, CudaInt8KvFlashHead128) {
    if (!available(kidi::tensor::Device::cuda())) GTEST_SKIP() << "CUDA unavailable";
    check_cuda_int8_head128(600, 0, 4);
}

TEST_F(MuseGlimmerTest, CudaInt8KvDecodeHead128) {
    if (!available(kidi::tensor::Device::cuda())) GTEST_SKIP() << "CUDA unavailable";
    check_cuda_int8_head128(1536, 0, 0);
    check_cuda_int8_head128(1536, 256, 512);
}

TEST_F(MuseGlimmerTest, Bf16CheckpointAndCache) {
    const kidi::ModuleScope scope(kidi::tensor::DType::BF16, false, kidi::tensor::Device::cpu());
    auto bf16 = require(kidi::model::create_model_as<kidi::model::CausalLanguageModel>(
        config["model"], {.device = kidi::tensor::Device::cpu(),
                          .parameter_dtype = kidi::tensor::DType::BF16,
                          .vision_config = config["vision"]}));
    require(bf16->set_checkpoint(require(kidi::checkpoint::Weights::load(directory / "model.safetensors"))));
    EXPECT_EQ(require(bf16->kv_cache_dtype(16)), kidi::tensor::DType::BF16);
    auto state = require(bf16->create_state(16));
    EXPECT_LT(difference(values<float>(require(bf16->forward(tokens, *state, true))), logits), 0.02F);
    EXPECT_TRUE(bf16->vision_enabled());
    const auto span = require(bf16->encode_image(image, {2, 0}));
    kidi::ops::Context context;
    auto widened = context.cast(span.embeddings, kidi::tensor::DType::F32);
    context.synchronize();
    EXPECT_LT(difference(values<float>(widened), features), 0.02F);
}

TEST_F(MuseGlimmerTest, VisionAndChatMatchReference) {
    ASSERT_TRUE(model->vision_enabled());
    EXPECT_EQ(require(model->image_tokens(image, {2, 0})), 2U);
    auto span = require(model->encode_image(image, {2, 0}));
    EXPECT_LT(difference(values<float>(span.embeddings), features), 1e-3F);
    const auto patch = std::ranges::find(multimodal_tokens, PATCH_TOKEN);
    ASSERT_NE(patch, multimodal_tokens.end());
    span.position = static_cast<std::size_t>(patch - multimodal_tokens.begin());
    auto state = require(model->create_state(16));
    require(state->attach_embeddings({span}));
    const auto logits = values<float>(require(model->forward(multimodal_tokens, *state, true)));
    EXPECT_LT(difference(logits, multimodal_logits), 1e-3F);

    auto generator = require(kidi::inference::Generator::load(directory, kidi::tensor::Device::cpu()));
    EXPECT_TRUE(generator.vision_supported());
    require(generator.configure_serving({1, 4, 16, 2}));
    const auto messages = nlohmann::ordered_json::array(
        {{{"role", "user"},
          {"content", nlohmann::ordered_json::array(
                          {{{"type", "text"}, {"text", "t2 t5"}},
                           {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64," + base64(image)}}}},
                           {{"type", "text"}, {"text", "t7 t3 t8"}}})}}});
    kidi::inference::GenerationOptions options{
        .maximum_new_tokens = 1, .context_size = 16, .ignore_eos = true, .image_tokens = 2};
    EXPECT_EQ(require(generator.chat_prompt_tokens(messages, {}, options)), multimodal_tokens.size());
    require(generator.enqueue_chat(messages, options));
    const auto last = std::span(multimodal_logits)
                          .subspan((multimodal_tokens.size() - 1) * model->vocabulary_size(), model->vocabulary_size());
    const auto predicted = static_cast<std::int32_t>(std::ranges::max_element(last) - last.begin());
    bool completed = false;
    while (generator.pending_requests())
        for (auto& event : require(generator.step()).events)
            if (event.completed) {
                EXPECT_EQ(event.completed->generation.token_ids, (std::vector<std::int32_t>{predicted}));
                completed = true;
            }
    EXPECT_TRUE(completed);
}

TEST_F(MuseGlimmerTest, HubRegistersShardedCheckpoint) {
    const auto raw = YAML::Load("model_type: muse_glimmer\ntext_config: {}\n");
    const auto files = require(kidi::checkpoint::hub_files(raw, false));
    EXPECT_NE(std::ranges::find(files, "model.safetensors.index.json"), files.end());
    EXPECT_NE(std::ranges::find(files, "tokenizer.json"), files.end());
}

} // namespace
