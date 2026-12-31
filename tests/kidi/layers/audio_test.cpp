#include "kidi/layers/audio.h"

#include <array>
#include <cmath>

#include <gtest/gtest.h>

namespace {

constexpr float TOLERANCE = 1e-2F;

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

class AudioTest : public ::testing::Test {
protected:
    const kidi::ModuleScope scope{kidi::tensor::DType::I8, true, kidi::tensor::Device::cpu()};
    kidi::ops::Context context{kidi::tensor::Device::cpu()};
    const std::array<float, 3> input_values{1.F, 2.F, 3.F};
};

TEST_F(AudioTest, Conv1d) {
    using namespace kidi;
    layers::Conv1d convolution(1, 1, 3, 1, 1);
    ASSERT_NO_FATAL_FAILURE(set_quantized(*convolution, 1, 1.F, 1, 1.F));
    auto input = tensor::Tensor::from_host({1, 3, 1}, std::span<const float>(input_values));
    ASSERT_TRUE(input);
    const auto convolved = convolution->forward(context, *input);
    context.synchronize();
    const auto convolved_values = convolved.data<float>();
    ASSERT_TRUE(convolved_values);
    ASSERT_EQ(convolved_values->size(), 3U);
    EXPECT_NEAR((*convolved_values)[0], 4.F, TOLERANCE);
    EXPECT_NEAR((*convolved_values)[1], 7.F, TOLERANCE);
    EXPECT_NEAR((*convolved_values)[2], 6.F, TOLERANCE);
}

TEST_F(AudioTest, ConvTranspose1d) {
    using namespace kidi;
    layers::ConvTranspose1d transposed(1, 1, 4, 2, 1);
    ASSERT_NO_FATAL_FAILURE(set_quantized(*transposed, 1, 1.F));
    const std::array transposed_input_values{1.F, 2.F};
    auto transposed_input = tensor::Tensor::from_host({1, 2, 1}, std::span<const float>(transposed_input_values));
    ASSERT_TRUE(transposed_input);
    const auto expanded = transposed->forward(context, *transposed_input);
    const auto expanded_values = expanded.data<float>();
    const std::array expected{1.F, 3.F, 3.F, 2.F};
    ASSERT_TRUE(expanded_values);
    ASSERT_EQ(expanded_values->size(), expected.size());
    for (std::size_t index = 0; index < expected.size(); ++index)
        EXPECT_NEAR((*expanded_values)[index], expected[index], TOLERANCE) << "index " << index;
}

TEST_F(AudioTest, Snake1d) {
    using namespace kidi;
    auto input = tensor::Tensor::from_host({1, 3, 1}, std::span<const float>(input_values));
    ASSERT_TRUE(input);
    layers::Snake1d snake(1);
    ASSERT_NO_FATAL_FAILURE(set_quantized(*snake, 1, 1.F));
    const auto activated = snake->forward(context, *input);
    const auto activated_values = activated.data<float>();
    ASSERT_TRUE(activated_values);
    ASSERT_EQ(activated_values->size(), input_values.size());
    for (std::size_t index = 0; index < input_values.size(); ++index)
        EXPECT_NEAR((*activated_values)[index],
                    input_values[index] + std::sin(input_values[index]) * std::sin(input_values[index]), TOLERANCE)
            << "index " << index;
}

} // namespace
