#include "kidi/model/qwen4/model.h"
#include "kidi/inference/generator.h"
#include "kidi/tensor/backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include <gtest/gtest.h>

namespace {
using kidi::ops::require;
using kidi::tensor::DType;

const std::filesystem::path FIXTURE(KIDI_QWEN4_FIXTURE);
constexpr std::size_t CAPACITY = 32;

template <typename T>
auto values_of(const kidi::tensor::Tensor& tensor) -> std::vector<T> {
    const auto bytes = require(tensor.copy_to_host());
    std::vector<T> values(bytes.size() / sizeof(T));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(T));
    return values;
}

auto max_difference(std::span<const float> actual, std::span<const float> expected) -> float {
    if (actual.size() != expected.size()) return std::numeric_limits<float>::infinity();
    float largest = 0;
    for (std::size_t index = 0; index < expected.size(); ++index) {
        const auto difference = std::abs(actual[index] - expected[index]);
        if (!std::isfinite(difference)) return std::numeric_limits<float>::infinity();
        largest = std::max(largest, difference);
    }
    return largest;
}

auto fixture_weights() -> kidi::checkpoint::Weights {
    return require(kidi::checkpoint::Weights::load(FIXTURE / "model.safetensors"));
}

/// Compares with logits from the Hugging Face implementation (reference.py).
class Qwen4Test : public ::testing::TestWithParam<DType> {
protected:
    void SetUp() override {
        const auto device = kidi::tensor::Device::cuda();
        const auto backend = kidi::tensor::BackendRegistry::instance().backend(device);
        if (!backend || !(*backend)->is_available(device) || !(*backend)->supports_execution())
            GTEST_SKIP() << "CUDA unavailable";
        const kidi::ModuleScope scope(GetParam(), true, device);
        model =
            require(kidi::model::create<kidi::model::Qwen4Impl>(YAML::LoadFile((FIXTURE / "config.json").string())));
        require(model->set_checkpoint(fixture_weights()));
        const auto reference = require(kidi::checkpoint::Weights::load(FIXTURE / "reference.safetensors"));
        tokens = values_of<std::int32_t>(require(reference.tensor("tokens")));
        logits = values_of<float>(require(reference.tensor("logits")));
        vocabulary = static_cast<std::size_t>(model->vocabulary_size());
        ASSERT_EQ(logits.size(), tokens.size() * vocabulary);
    }
    auto expected(std::size_t first, std::size_t count) const -> std::span<const float> {
        return std::span(logits).subspan(first * vocabulary, count * vocabulary);
    }
    auto step(kidi::model::LanguageModelState& state, std::size_t first, std::size_t count) -> std::vector<float> {
        return values_of<float>(require(model->forward(std::span(tokens).subspan(first, count), state, true)));
    }

    static auto tolerance() -> float { return GetParam() == DType::F32 ? 1e-2F : 0.3F; }

    kidi::model::Qwen4 model{nullptr};
    std::vector<std::int32_t> tokens;
    std::vector<float> logits;
    std::size_t vocabulary = 0;
};

TEST_P(Qwen4Test, PrefillMatchesReference) {
    auto state = require(model->create_state(CAPACITY));
    EXPECT_LT(max_difference(step(*state, 0, tokens.size()), logits), tolerance());
}

TEST_P(Qwen4Test, KvDefaultsFollowWeightPrecision) {
    using kidi::core::InferencePrecision;
    using kidi::core::KVCachePrecision;
    EXPECT_EQ(require(model->kv_cache_dtype(CAPACITY)), DType::I8);
    model->set_precision(InferencePrecision::Q8);
    EXPECT_EQ(require(model->kv_cache_dtype(CAPACITY)), DType::I8);
    model->set_precision(InferencePrecision::BF16);
    EXPECT_EQ(require(model->kv_cache_dtype(CAPACITY)), DType::BF16);
    model->set_kv_cache_precision(KVCachePrecision::INT8);
    EXPECT_EQ(require(model->kv_cache_dtype(CAPACITY)), DType::I8);
    model->set_kv_cache_precision(KVCachePrecision::BF16);
    model->set_precision(InferencePrecision::CHECKPOINT);
    EXPECT_EQ(require(model->kv_cache_dtype(CAPACITY)), DType::BF16);
    model->set_kv_cache_precision(KVCachePrecision::AUTO);
    EXPECT_EQ(require(model->kv_cache_dtype(CAPACITY)), DType::I8);
}

TEST_P(Qwen4Test, RejectsInvalidExpertGlobals) {
    const std::array<std::string, 1> names{"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2"};
    for (const float invalid : {0.F, -1.F, std::numeric_limits<float>::quiet_NaN()}) {
        auto weights = fixture_weights().without(names);
        const std::array value{invalid};
        require(weights.add(names[0], require(kidi::tensor::Tensor::from_host({1}, std::span<const float>(value)))));
        const auto loaded = model->set_checkpoint(weights);
        ASSERT_FALSE(loaded);
        EXPECT_EQ(loaded.error().code, kidi::ErrorCode::UNSUPPORTED);
    }
    auto weights = fixture_weights().without(names);
    const std::array<std::uint16_t, 2> wrong_type{0, 0};
    require(weights.add(names[0], require(kidi::tensor::Tensor::from_host({2}, std::span<const std::uint16_t>(wrong_type)))));
    const auto loaded = model->set_checkpoint(weights);
    ASSERT_FALSE(loaded);
    EXPECT_EQ(loaded.error().code, kidi::ErrorCode::UNSUPPORTED);
}

TEST_P(Qwen4Test, Int8KvMaskedPrefillDecodeAndBatchedStateMatchBf16) {
    using kidi::core::KVCachePrecision;
    constexpr std::size_t PROMPT = 7;
    std::vector<std::vector<float>> reference;
    model->set_kv_cache_precision(KVCachePrecision::BF16);
    auto bf16 = require(model->create_state(CAPACITY));
    require(model->prefill(std::span(tokens).first(PROMPT), *bf16));
    for (auto token = PROMPT; token < tokens.size(); ++token) reference.push_back(step(*bf16, token, 1));

    model->set_kv_cache_precision(KVCachePrecision::INT8);
    auto int8 = require(model->create_state(PROMPT + 2));
    const auto& state = dynamic_cast<kidi::model::Qwen4State&>(*int8);
    EXPECT_EQ(state.layers[2].cache.key.dtype(), DType::I8);
    EXPECT_EQ(state.layers[2].cache.key_quantization.dynamic_scales.dtype(), DType::F32);
    EXPECT_EQ(state.layers[2].index_keys.dtype(), DType::BF16);
    require(model->prefill(std::span(tokens).first(PROMPT), *int8));
    require(model->mark_rewind_point(*int8));
    step(*int8, PROMPT, 2);
    require(model->rewind(*int8, PROMPT));
    require(model->grow_state(*int8, CAPACITY));
    for (auto token = PROMPT; token < tokens.size(); ++token)
        EXPECT_LT(max_difference(step(*int8, token, 1), reference[token - PROMPT]), 0.12F) << "token " << token;

    auto full = require(model->create_state(CAPACITY));
    const auto prefilled = step(*full, 0, tokens.size());
    for (auto token = PROMPT; token < tokens.size(); ++token)
        EXPECT_LT(max_difference(std::span(prefilled).subspan(token * vocabulary, vocabulary), reference[token - PROMPT]),
                  0.12F) << "prefill token " << token;
}

TEST_P(Qwen4Test, HostNgramsMatchDeviceAcrossEosAndRewind) {
    const kidi::ModuleScope scope(GetParam(), true, kidi::tensor::Device::cuda());
    auto offloaded =
        require(kidi::model::create<kidi::model::Qwen4Impl>(YAML::LoadFile((FIXTURE / "config.json").string())));
    require(offloaded->set_checkpoint(fixture_weights(), {.context_size = 1024 * 1024}));
    auto device_state = require(model->create_state(CAPACITY));
    auto host_state = require(offloaded->create_state(CAPACITY));
    const auto match_step = [&](std::size_t first, std::size_t count) {
        const auto input = std::span(tokens).subspan(first, count);
        const auto expected = require(model->forward(input, *device_state, true));
        const auto actual = require(offloaded->forward(input, *host_state, true));
        EXPECT_EQ(require(actual.copy_to_host()), require(expected.copy_to_host())) << "position " << first;
    };
    match_step(0, 5);
    match_step(5, 1); // EOS in its own step.
    require(model->mark_rewind_point(*device_state));
    require(offloaded->mark_rewind_point(*host_state));
    match_step(6, 3); // Crosses the indexer's budget.
    require(model->rewind(*device_state, 6));
    require(offloaded->rewind(*host_state, 6));
    match_step(6, tokens.size() - 6);
}

TEST_P(Qwen4Test, DecodeAfterRewindAndGrowthMatchesReference) {
    constexpr std::size_t PROMPT = 7;
    auto state = require(model->create_state(PROMPT + 2));
    require(model->prefill(std::span(tokens).first(PROMPT), *state));
    require(model->mark_rewind_point(*state));
    step(*state, PROMPT, 2);
    require(model->rewind(*state, PROMPT));
    require(model->grow_state(*state, CAPACITY));
    for (auto token = PROMPT; token < tokens.size(); ++token)
        EXPECT_LT(max_difference(step(*state, token, 1), expected(token, 1)), tolerance()) << "token " << token;
}

TEST_P(Qwen4Test, Int8PrefillAndDecodeAgree) {
    require(
        model->set_checkpoint(fixture_weights(), {.weight_bits = 8, .precision = kidi::core::InferencePrecision::Q8}));
    auto full = require(model->create_state(CAPACITY));
    const auto prefilled = step(*full, 0, tokens.size());
    // INT8 activations are coarse at this width; the bound only catches wrong weights.
    EXPECT_LT(max_difference(prefilled, logits), 0.5F);
    auto state = require(model->create_state(CAPACITY));
    for (std::size_t token = 0; token < tokens.size(); ++token)
        EXPECT_LT(max_difference(step(*state, token, 1), std::span(prefilled).subspan(token * vocabulary, vocabulary)),
                  0.1F)
            << "token " << token;
}

TEST_P(Qwen4Test, BatchedDecodeMatchesSeparateRequests) {
    // Requests at different positions that stay within the indexer budget, as batching requires.
    constexpr std::array<std::size_t, 3> PROMPTS{1, 3, 4};
    constexpr std::size_t STEPS = 4;
    std::vector<std::unique_ptr<kidi::model::LanguageModelState>> batched, separate;
    for (const auto prompt : PROMPTS)
        for (auto* states : {&batched, &separate}) {
            states->push_back(require(model->create_state(CAPACITY)));
            require(model->prefill(std::span(tokens).first(prompt), *states->back()));
        }
    std::vector<kidi::model::LanguageModelState*> rows;
    for (const auto& state : batched) rows.push_back(state.get());
    for (std::size_t offset = 0; offset < STEPS; ++offset) {
        std::vector<std::int32_t> inputs, expected;
        for (std::size_t row = 0; row < PROMPTS.size(); ++row) {
            inputs.push_back(tokens[PROMPTS[row] + offset]);
            expected.push_back(require(model->forward_token(std::span(inputs).last(1), *separate[row])));
        }
        EXPECT_EQ(require(model->forward_batch_tokens(inputs, rows)), expected) << "step " << offset;
    }
    // The states must match too, so continue each request alone.
    for (std::size_t row = 0; row < PROMPTS.size(); ++row) {
        const auto next = PROMPTS[row] + STEPS;
        EXPECT_LT(max_difference(step(*batched[row], next, 1), step(*separate[row], next, 1)), tolerance());
    }
}

TEST_P(Qwen4Test, BatchingTracksAllocatedCacheLayoutAcrossPrecisionChanges) {
    using kidi::core::KVCachePrecision;
    using State = kidi::model::LanguageModelState;
    const auto create = [&](KVCachePrecision precision, std::size_t capacity) {
        model->set_kv_cache_precision(precision);
        return require(model->create_state(capacity));
    };
    std::vector<std::unique_ptr<State>> batch, separate;
    for (const auto precision : {KVCachePrecision::INT8, KVCachePrecision::BF16}) {
        for (const auto capacity : {16U, 32U, 64U}) {
            batch.push_back(create(precision, capacity));
            separate.push_back(create(precision, capacity));
        }
    }
    const auto run = [&](std::array<std::size_t, 3> indices, std::size_t token) {
        std::array<State*, 3> states{};
        std::array<std::int32_t, 3> inputs{}, expected{};
        for (std::size_t row = 0; row < indices.size(); ++row) {
            states[row] = batch[indices[row]].get();
            inputs[row] = tokens[token + row];
            expected[row] = require(model->forward_token(std::span(inputs).subspan(row, 1), *separate[indices[row]]));
        }
        EXPECT_EQ(require(model->forward_batch_tokens(inputs, states)),
                  (std::vector<std::int32_t>{expected.begin(), expected.end()}));
    };
    // Neither padding nor replay keys may consult this now-invalid model setting.
    model->set_kv_cache_precision(KVCachePrecision::FP32);
    run({0, 1, 2}, 0);
    run({3, 4, 5}, 1);
    run({0, 1, 2}, 2);
    run({0, 3, 1}, 3);
    for (std::size_t row = 0; row < batch.size(); ++row)
        EXPECT_LT(max_difference(step(*batch[row], 7, 1), step(*separate[row], 7, 1)), tolerance()) << row;
}

INSTANTIATE_TEST_SUITE_P(Cuda, Qwen4Test, ::testing::Values(DType::F32, DType::BF16),
                         [](const auto& parameter) { return std::string(kidi::tensor::to_string(parameter.param)); });

TEST(Qwen4CpuTest, LoadingReportsMissingExpertSupport) {
    const kidi::ModuleScope scope(DType::F32, false, kidi::tensor::Device::cpu());
    auto model =
        require(kidi::model::create<kidi::model::Qwen4Impl>(YAML::LoadFile((FIXTURE / "config.json").string())));
    const auto loaded = model->set_checkpoint(fixture_weights());
    ASSERT_FALSE(loaded);
    EXPECT_EQ(loaded.error().code, kidi::ErrorCode::UNSUPPORTED);
}

TEST(Qwen4CpuTest, PackageEffortsReachChatTemplates) {
    const auto device = kidi::tensor::Device::cuda();
    const auto backend = kidi::tensor::BackendRegistry::instance().backend(device);
    if (!backend || !(*backend)->is_available(device) || !(*backend)->supports_execution())
        GTEST_SKIP() << "CUDA unavailable";
    const auto unique = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto temp = std::filesystem::temp_directory_path() / ("kidi-qwen4-reasoning-" + unique);
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::filesystem::remove_all(path); }
    } cleanup{temp};
    std::filesystem::create_directories(temp / "tokenizer-compat");
    std::filesystem::copy_file(FIXTURE / "model.safetensors", temp / "model.safetensors");
    std::ofstream(temp / "config.json") << R"({"model_type":"qwen4_moe","text_config":)" <<
        std::ifstream(FIXTURE / "config.json").rdbuf() << "}";
    nlohmann::ordered_json vocabulary{{"x", 0}, {"low", 1}, {"high", 2}, {"xhigh", 3}, {"off", 4}, {"none", 5}};
    for (int token = 6; token < 60; ++token) vocabulary["p" + std::to_string(token)] = token;
    std::ofstream(temp / "tokenizer-compat" / "tokenizer.json")
        << nlohmann::ordered_json{{"version", "1.0"}, {"pre_tokenizer", {{"type", "WhitespaceSplit"}}},
                                  {"model", {{"type", "WordLevel"}, {"unk_token", "x"}, {"vocab", vocabulary}}}};
    std::ofstream(temp / "tokenizer-compat" / "tokenizer_config.json") << "{}";
    std::ofstream(temp / "tokenizer-compat" / "chat_template.jinja")
        << "{% if reasoning_effort == 'low' %}low low{% elif reasoning_effort == 'high' %}high high high"
           "{% elif reasoning_effort == 'xhigh' %}xhigh xhigh xhigh xhigh xhigh"
           "{% elif reasoning_effort == 'off' %}off off off off{% else %}none{% endif %}";
    auto generator = require(kidi::inference::Generator::load(temp, {.device = device}));
    const auto messages = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "x"}}});
    const auto count = [&](const nlohmann::ordered_json& args) {
        return require(generator.chat_prompt_tokens(messages, args));
    };
    EXPECT_EQ(count({}), 2);
    EXPECT_EQ(require(generator.chat_prompt_tokens(std::array<kidi::text::ChatMessage, 1>{{"user", "x"}})), 2);
    EXPECT_EQ(count({{"reasoning_effort", "none"}, {"enable_thinking", false}}), 4);
    EXPECT_EQ(count({{"reasoning_effort", "off"}}), 4);
    EXPECT_EQ(count({{"enable_thinking", false}}), 4);
    EXPECT_EQ(count({{"enable_thinking", true}}), 2);
    EXPECT_EQ(count({{"reasoning_effort", "high"}}), 3);
    EXPECT_EQ(count({{"reasoning_effort", "xhigh"}}), 5);
    EXPECT_FALSE(generator.chat_prompt_tokens(messages, {{"reasoning_effort", "medium"}}));
    EXPECT_FALSE(generator.chat_prompt_tokens(messages, {{"reasoning_effort", "low"}, {"enable_thinking", false}}));
}

} // namespace
