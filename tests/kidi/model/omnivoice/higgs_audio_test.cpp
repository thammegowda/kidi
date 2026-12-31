#include "kidi/model/omnivoice/higgs_audio.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>

namespace {

auto set_quantized(kidi::Module& module, std::int8_t weight, float scale, std::int8_t bias = 0, float bias_scale = 1.F)
    -> void {
    for (auto& [name, tensor] : module.state_dict()) {
        if (tensor.dtype() == kidi::tensor::DType::I8) {
            auto values = tensor.data<std::int8_t>();
            ASSERT_TRUE(values) << name;
            std::ranges::fill(*values, name.ends_with("bias") ? bias : weight);
        } else {
            auto values = tensor.data<float>();
            ASSERT_TRUE(values) << name;
            std::ranges::fill(*values, name.ends_with("bias_scale") ? bias_scale : scale);
        }
    }
}

auto higgs_tokens(kidi::ops::Context& context, std::vector<float>& expected) -> void {
    using namespace kidi;
    layers::HiggsDecoder decoder(layers::HiggsDecoderShape{2, 4, 2, 2, 2, 4, {2}});
    ASSERT_NO_FATAL_FAILURE(set_quantized(*decoder, 1, 0.5F));
    for (auto& [name, tensor] : decoder->state_dict())
        if (name.ends_with("codebook.weight")) {
            auto values = ops::require(tensor.data<std::int8_t>());
            for (std::size_t index = 0; index < values.size(); ++index)
                values[index] = static_cast<std::int8_t>(index + 1);
        }
    constexpr std::array<std::int32_t, 4> CODES{0, 1, 2, 3};
    const auto tokens = ops::require(
        ops::require(tensor::Tensor::from_host({2, 2}, std::span<const std::int32_t>(CODES))).to(context.device()));
    const auto output = decoder->forward(context, tokens);
    context.synchronize();
    const auto values = ops::require(output.data<float>());
    expected.assign(values.begin(), values.end());
    ASSERT_EQ(expected.size(), 4U);
    EXPECT_TRUE(std::ranges::all_of(expected, [](float value) { return std::isfinite(value); }));

    constexpr std::array<std::int32_t, 6> PADDED{9, 9, 0, 1, 2, 3};
    const auto padded = ops::require(
        ops::require(tensor::Tensor::from_host({3, 2}, std::span<const std::int32_t>(PADDED))).to(context.device()));
    const auto view = ops::require(padded.narrow(0, 1, 2));
    const auto replayed = decoder->forward(context, view);
    context.synchronize();
    const auto actual = ops::require(replayed.data<float>());
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t index = 0; index < actual.size(); ++index)
        EXPECT_LE(std::abs(actual[index] - expected[index]), 1e-5F * std::max(1.F, std::abs(expected[index])))
            << "index " << index;

    const auto rejects = [&](const tensor::Tensor& input) {
        try {
            (void)decoder->forward(context, input);
            return false;
        } catch (const ops::Failure& error) {
            return error.error().code == ErrorCode::INVALID_ARGUMENT;
        }
    };
    EXPECT_TRUE(rejects(ops::require(tokens.reshape({4}))));
    constexpr std::array<std::int32_t, 4> INVALID{0, 4, 1, 2};
    const auto invalid = ops::require(
        ops::require(tensor::Tensor::from_host({2, 2}, std::span<const std::int32_t>(INVALID))).to(context.device()));
    EXPECT_TRUE(rejects(invalid));
}

TEST(HiggsAudioTest, Decoder) {
    const kidi::ModuleScope scope{kidi::tensor::DType::I8, true, kidi::tensor::Device::cpu()};
    kidi::ops::Context context{kidi::tensor::Device::cpu()};
    std::vector<float> cpu_higgs;
    ASSERT_NO_FATAL_FAILURE(higgs_tokens(context, cpu_higgs));
#if defined(__APPLE__)
    {
        using namespace kidi;
        const ModuleScope metal_scope(tensor::DType::I8, true, tensor::Device::apple_gpu());
        ops::Context metal(tensor::Device::apple_gpu());
        std::vector<float> metal_higgs;
        ASSERT_NO_FATAL_FAILURE(higgs_tokens(metal, metal_higgs));
        ASSERT_EQ(metal_higgs.size(), cpu_higgs.size());
        for (std::size_t index = 0; index < cpu_higgs.size(); ++index)
            EXPECT_LE(std::abs(metal_higgs[index] - cpu_higgs[index]),
                      1e-2F * std::max(1.F, std::abs(cpu_higgs[index])))
                << "index " << index;
    }
#endif
}

} // namespace
