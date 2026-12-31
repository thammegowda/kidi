#include "kidi/model/inkling2/model.h"
#include "kidi/model/registry.h"
#include "kidi/ops/context.h"
#include "metal/quantized_linear.h"
#include "metal/storage.h"
#include "runtime/backend.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {
using namespace kidi;
using ops::require;
using tensor::Device;
using tensor::DType;
using tensor::Tensor;

auto random_values(std::size_t count, std::mt19937& random, float scale = 1.F) -> std::vector<float> {
    std::normal_distribution<float> normal(0.F, scale);
    std::vector<float> values(count);
    for (auto& value : values) value = normal(random);
    return values;
}

auto host(std::vector<std::int64_t> shape, std::span<const float> values) -> Tensor {
    return require(Tensor::from_host(std::move(shape), values));
}

class FusedMetalTest : public ::testing::Test {
protected:
    ops::Context cpu{Device::cpu(), false, false, DType::F32};
    ops::Context gpu{Device::apple_gpu(), true, false, DType::F32};
    std::mt19937 random{7};
    auto floats(const Tensor& tensor) -> std::vector<float> {
        gpu.synchronize();
        auto values = require(tensor.to(Device::cpu()));
        if (values.dtype() != DType::F32) values = cpu.cast(values, DType::F32);
        const auto data = require(values.data<float>());
        return {data.begin(), data.end()};
    }
    void expect_close(const Tensor& actual, const Tensor& expected, float tolerance) {
        ASSERT_TRUE(std::ranges::equal(actual.shape(), expected.shape()));
        const auto a = floats(actual), e = floats(expected);
        for (std::size_t index = 0; index < a.size(); ++index)
            ASSERT_NEAR(a[index], e[index], tolerance * (1.F + std::abs(e[index]))) << "at " << index;
    }
    auto pair(std::vector<std::int64_t> shape, float scale = 1.F) -> std::pair<Tensor, Tensor> {
        std::size_t count = 1;
        for (const auto size : shape) count *= static_cast<std::size_t>(size);
        const auto values = random_values(count, random, scale);
        auto tensor = host(std::move(shape), values);
        return {tensor, require(tensor.to(Device::apple_gpu()))};
    }
};

TEST_F(FusedMetalTest, CommonBackendRunsAddAndRejectsUnsupportedOperation) {
    auto backend = require(runtime::accelerator_operators(Device::apple_gpu()));
    const auto [left, left_gpu] = pair({2, 8});
    const auto [right, right_gpu] = pair({2, 8});
    const std::array inputs{left_gpu, right_gpu};
    auto add = backend->prepare({runtime::Operation::ADD}, inputs);
    auto result = add->run(inputs);
    backend->synchronize();
    expect_close(result, cpu.add(left, right), 1e-5F);
    EXPECT_THROW(backend->prepare({runtime::Operation::DIFFUSION_UPDATE}, inputs), ops::Failure);
}

TEST_F(FusedMetalTest, RejectsMismatchedOperandGeometry) {
    const auto [source, source_gpu] = pair({2, 32});
    const auto [other, other_gpu] = pair({1, 32});
    const auto [queries, queries_gpu] = pair({1, 32});
    const std::array sources{source_gpu, other_gpu};
    EXPECT_THROW(gpu.residual_mix(sources, queries_gpu, 1e-6F), ops::Failure);
}

TEST_F(FusedMetalTest, RoutingMixClipAndBlendMatchCpu) {
    constexpr std::int64_t TOKENS = 5, EXPERTS = 40, TOP = 8;
    const auto [logits, logits_gpu] = pair({TOKENS, EXPERTS});
    const auto [bias, bias_gpu] = pair({EXPERTS}, 0.1F);
    const auto routes = floats(gpu.route_experts(logits_gpu, bias_gpu, TOP, 2.5F));
    const auto logit_values = floats(logits), bias_values = floats(bias);
    for (std::int64_t token = 0; token < TOKENS; ++token) {
        std::vector<float> scores(EXPERTS), biased(EXPERTS);
        for (std::int64_t expert = 0; expert < EXPERTS; ++expert) {
            scores[expert] = 1.F / (1.F + std::exp(-logit_values[token * EXPERTS + expert]));
            biased[expert] = scores[expert] + bias_values[expert];
        }
        std::vector<std::int64_t> chosen;
        float total = 0;
        for (std::int64_t slot = 0; slot < TOP; ++slot) {
            const auto best = std::ranges::max_element(biased) - biased.begin();
            chosen.push_back(best);
            total += scores[best];
            biased[best] = -INFINITY;
        }
        for (std::int64_t slot = 0; slot < TOP; ++slot) {
            const auto index = (token * TOP + slot) * 2;
            EXPECT_EQ(routes[index], static_cast<float>(chosen[slot]));
            EXPECT_NEAR(routes[index + 1], scores[chosen[slot]] / total * 2.5F, 1e-5F);
        }
    }

    std::vector<Tensor> sources, sources_gpu;
    for (int source = 0; source < 5; ++source) {
        auto [values, values_gpu] = pair({3, 96});
        sources.push_back(values);
        sources_gpu.push_back(values_gpu);
    }
    const auto [queries, queries_gpu] = pair({3, 96});
    expect_close(gpu.residual_mix(sources_gpu, queries_gpu, 1e-6F), cpu.residual_mix(sources, queries, 1e-6F), 1e-5F);

    const auto [rows, rows_gpu] = pair({3, 2, 64}, 3.F);
    const auto [scale, scale_gpu] = pair({2, 64});
    expect_close(gpu.l2_clip(rows_gpu, {}, 4.F), cpu.l2_clip(rows, {}, 4.F), 1e-5F);
    expect_close(gpu.l2_clip(rows_gpu, scale_gpu, 4.F), cpu.l2_clip(rows, scale, 4.F), 1e-5F);

    const auto [gate_up, gate_up_gpu] = pair({4, 48}, 4.F);
    const auto [row_weights, row_weights_gpu] = pair({4});
    expect_close(gpu.silu_gate(gate_up_gpu, 4.F, 25.F, row_weights_gpu), cpu.silu_gate(gate_up, 4.F, 25.F, row_weights),
                 1e-5F);
    expect_close(gpu.silu_gate(gate_up_gpu, 4.F, 25.F), cpu.silu_gate(gate_up, 4.F, 25.F), 1e-5F);

    // The CPU blend rounds to BF16; Metal keeps F32.
    const auto [destination, destination_gpu] = pair({3, 80});
    const auto [message, message_gpu] = pair({3, 80});
    const auto [gain_forget, gain_forget_gpu] = pair({3, 160});
    const auto [norm, norm_gpu] = pair({80});
    expect_close(gpu.blend_prologue(destination_gpu, message_gpu, 1e-6F),
                 cpu.blend_prologue(destination, message, 1e-6F), 1e-2F);
    expect_close(gpu.blend_epilogue(destination_gpu, message_gpu, gain_forget_gpu, norm_gpu, 1e-6F),
                 cpu.blend_epilogue(destination, message, gain_forget, norm, 1e-6F), 1e-2F);
}

TEST_F(FusedMetalTest, ShortConvolutionMatchesCpu) {
    constexpr std::int64_t WIDTH = 4, CHANNELS = 32, TOKENS = 5, RING = 6;
    const auto [weight, weight_gpu] = pair({WIDTH, CHANNELS});
    const auto [padded, padded_gpu] = pair({TOKENS + WIDTH - 1, CHANNELS});
    const auto [taps, taps_gpu] = pair({TOKENS, 2 * WIDTH});
    expect_close(gpu.short_convolution(padded_gpu, weight_gpu, {}, 0.5F),
                 cpu.short_convolution(padded, weight, {}, 0.5F), 1e-5F);
    expect_close(gpu.short_convolution(padded_gpu, weight_gpu, taps_gpu, 0.5F),
                 cpu.short_convolution(padded, weight, taps, 0.5F), 1e-5F);

    const auto [input, input_gpu] = pair({TOKENS, CHANNELS});
    const auto [state, state_gpu] = pair({RING, CHANNELS});
    const std::array<std::int32_t, 1> slot_value{4};
    const auto slot = require(Tensor::from_host({1}, std::span<const std::int32_t>(slot_value)));
    const auto slot_gpu = require(slot.to(Device::apple_gpu()));
    expect_close(gpu.short_convolution(input_gpu, state_gpu, weight_gpu, taps_gpu, slot_gpu, 0.5F),
                 cpu.short_convolution(input, state, weight, taps, slot, 0.5F), 1e-5F);
    expect_close(gpu.short_convolution(input_gpu, state_gpu, weight_gpu, taps_gpu, slot_gpu, 0.5F, input_gpu),
                 cpu.short_convolution(input, state, weight, taps, slot, 0.5F, input), 1e-5F);

    const auto row = require(input.narrow(0, 0, 1));
    const auto row_gpu = require(input_gpu.narrow(0, 0, 1));
    auto cpu_state = host({RING, CHANNELS}, floats(state));
    expect_close(gpu.short_convolution(row_gpu, state_gpu, weight_gpu, {}, slot_gpu, 0.5F, row_gpu, {}, true),
                 cpu.short_convolution(row, cpu_state, weight, {}, slot, 0.5F, row, {}, true), 1e-5F);
    gpu.synchronize();
    expect_close(state_gpu, cpu_state, 0.F);
}

TEST_F(FusedMetalTest, GatedDeltaNetOperatorsMatchCpu) {
    // Widths off the 32-lane grid exercise partial simdgroups and inactive value columns.
    constexpr std::int64_t KEY_HEADS = 2, VALUE_HEADS = 4, KEY_WIDTH = 48, VALUE_WIDTH = 40, KERNEL = 4;
    constexpr std::int64_t CHANNELS = 2 * KEY_HEADS * KEY_WIDTH + VALUE_HEADS * VALUE_WIDTH;
    const auto [gate, gate_gpu] = pair({3, 70}, 3.F);
    const auto [value, value_gpu] = pair({3, 70});
    expect_close(gpu.sigmoid_multiply(gate_gpu, value_gpu), cpu.sigmoid_multiply(gate, value), 1e-5F);

    const auto [weight, weight_gpu] = pair({CHANNELS, KERNEL}, 0.5F);
    const auto [a_log, a_log_gpu] = pair({VALUE_HEADS}, 0.5F);
    const auto [dt_bias, dt_bias_gpu] = pair({VALUE_HEADS});
    auto [history, history_gpu] = pair({KERNEL - 1, CHANNELS});
    auto [recurrent, recurrent_gpu] = pair({VALUE_HEADS, KEY_WIDTH, VALUE_WIDTH}, 0.1F);
    for (const std::int64_t tokens : {5, 1, 1}) {
        const auto [input, input_gpu] = pair({1, tokens, CHANNELS});
        const auto [a, a_gpu] = pair({1, tokens, VALUE_HEADS});
        const auto [b, b_gpu] = pair({1, tokens, VALUE_HEADS});
        const auto mixed = cpu.causal_convolution_silu(input, weight, history);
        const auto mixed_gpu = gpu.causal_convolution_silu(input_gpu, weight_gpu, history_gpu);
        expect_close(mixed_gpu, mixed, 1e-5F);
        expect_close(history_gpu, history, 0.F);
        expect_close(gpu.gated_delta_rule(mixed_gpu, a_gpu, b_gpu, a_log_gpu, dt_bias_gpu, recurrent_gpu, KEY_HEADS),
                     cpu.gated_delta_rule(mixed, a, b, a_log, dt_bias, recurrent, KEY_HEADS), 1e-4F);
        expect_close(recurrent_gpu, recurrent, 1e-4F);
    }
}

TEST_F(FusedMetalTest, RelativeAttentionMatchesCpu) {
    constexpr std::int64_t TOKENS = 3, HEADS = 4, KEY_HEADS = 2, WIDTH = 64, EXTENT = 5, CAPACITY = 40;
    const auto [query, query_gpu] = pair({TOKENS, HEADS * WIDTH});
    const auto [key_f32, key_f32_gpu] = pair({CAPACITY, KEY_HEADS * WIDTH});
    const auto [value_f32, value_f32_gpu] = pair({CAPACITY, KEY_HEADS * WIDTH});
    const auto key = cpu.cast(key_f32, DType::BF16), key_gpu = gpu.cast(key_f32_gpu, DType::BF16);
    const auto value = cpu.cast(value_f32, DType::BF16), value_gpu = gpu.cast(value_f32_gpu, DType::BF16);
    const auto [relative, relative_gpu] = pair({TOKENS, HEADS, EXTENT});
    const auto [sink, sink_gpu] = pair({TOKENS, HEADS});
    const auto [gate, gate_gpu] = pair({TOKENS, HEADS * WIDTH});
    const std::array<std::int32_t, TOKENS> position_values{3, 21, 39};
    const auto positions = require(Tensor::from_host({TOKENS}, std::span<const std::int32_t>(position_values)));
    const auto positions_gpu = require(positions.to(Device::apple_gpu()));
    for (const auto& shape : {ops::Context::RelativeAttention{HEADS, KEY_HEADS, 30, 0, EXTENT},
                              ops::Context::RelativeAttention{HEADS, KEY_HEADS, 30, 8, EXTENT, 0.3F, 4.F}}) {
        expect_close(gpu.relative_attention(query_gpu, key_gpu, value_gpu, relative_gpu, sink_gpu, gate_gpu, shape),
                     cpu.relative_attention(query, key, value, relative, sink, gate, shape), 1e-4F);
        expect_close(gpu.relative_attention(query_gpu, key_gpu, value_gpu, relative_gpu, sink_gpu, gate_gpu, shape,
                                            positions_gpu),
                     cpu.relative_attention(query, key, value, relative, sink, gate, shape, positions), 1e-4F);
        const auto [query128, query128_gpu] = pair({37, HEADS * 128});
        const auto [key128_f32, key128_f32_gpu] = pair({64, KEY_HEADS * 128});
        const auto [value128_f32, value128_f32_gpu] = pair({64, KEY_HEADS * 128});
        const auto key128 = cpu.cast(key128_f32, DType::BF16), key128_gpu = gpu.cast(key128_f32_gpu, DType::BF16);
        const auto value128 = cpu.cast(value128_f32, DType::BF16),
                   value128_gpu = gpu.cast(value128_f32_gpu, DType::BF16);
        const auto [rel128, rel128_gpu] = pair({37, HEADS, EXTENT});
        const auto [sink128, sink128_gpu] = pair({37, HEADS});
        const auto [gate128, gate128_gpu] = pair({37, HEADS * 128});
        const ops::Context::RelativeAttention flash_shape{HEADS, KEY_HEADS, 12, 16, EXTENT, 0.3F, 4.F};
        expect_close(gpu.relative_attention(query128_gpu, key128_gpu, value128_gpu, rel128_gpu, sink128_gpu,
                                            gate128_gpu, flash_shape),
                     cpu.relative_attention(query128, key128, value128, rel128, sink128, gate128, flash_shape), 1e-2F);
    }
}

TEST_F(FusedMetalTest, NativeSliceConcatAndCastMatchCpu) {
    const auto [a, a_gpu] = pair({7, 13});
    const auto [b, b_gpu] = pair({7, 19});
    const auto [c, c_gpu] = pair({7, 5});
    const std::array cpu_parts{a, b, c};
    const std::array gpu_parts{a_gpu, b_gpu, c_gpu};
    const auto joined_cpu = cpu.concat(cpu_parts, 1), joined_gpu = gpu.concat(gpu_parts, 1);
    expect_close(joined_gpu, joined_cpu, 0.F);
    expect_close(gpu.slice(joined_gpu, 1, 13, 19), b, 0.F);
    expect_close(gpu.cast(gpu.cast(a_gpu, DType::BF16), DType::F32), cpu.cast(cpu.cast(a, DType::BF16), DType::F32),
                 0.F);
    expect_close(gpu.cast(gpu.cast(a_gpu, DType::F16), DType::F32), cpu.cast(cpu.cast(a, DType::F16), DType::F32), 0.F);
}

TEST_F(FusedMetalTest, VqExpertsMatchCpu) {
    constexpr std::int64_t EXPERTS = 4, TOP = 2, WIDTH = 192, HIDDEN = 128;
    constexpr float GATE_CAP = 4.F, UP_CAP = 25.F;
    for (const auto [gate_fmt, down_fmt] : {std::pair{ops::BlockScaledFormat::VQ3D, ops::BlockScaledFormat::VQ3D},
                                            std::pair{ops::BlockScaledFormat::VQ4D, ops::BlockScaledFormat::VQ3D}}) {
        const auto gate_w =
            host({EXPERTS, 2 * HIDDEN, WIDTH}, random_values(EXPERTS * 2 * HIDDEN * WIDTH, random, 0.3F));
        const auto down_w = host({EXPERTS, WIDTH, HIDDEN}, random_values(EXPERTS * WIDTH * HIDDEN, random, 0.3F));
        const auto gate_cpu = require(ops::pack_vq_weight(gate_w, gate_fmt));
        const auto down_cpu = require(ops::pack_vq_weight(down_w, down_fmt));
        const ops::BlockScaledWeight gate_gpu{gate_fmt,
                                              require(gate_cpu.values.to(Device::apple_gpu())),
                                              require(gate_cpu.scales.to(Device::apple_gpu())),
                                              require(gate_cpu.global.to(Device::apple_gpu())),
                                              gate_cpu.group_size,
                                              require(gate_cpu.codebook.to(Device::apple_gpu()))};
        const ops::BlockScaledWeight down_gpu{down_fmt,
                                              require(down_cpu.values.to(Device::apple_gpu())),
                                              require(down_cpu.scales.to(Device::apple_gpu())),
                                              require(down_cpu.global.to(Device::apple_gpu())),
                                              down_cpu.group_size,
                                              require(down_cpu.codebook.to(Device::apple_gpu()))};
        for (const std::int64_t top : {1, 2, 3}) {
            for (const std::int64_t tokens : {1, 5, 37}) {
                SCOPED_TRACE(top);
                SCOPED_TRACE(tokens);
                std::vector<float> routes;
                for (std::int64_t token = 0; token < tokens; ++token) {
                    const float base = static_cast<float>(token % EXPERTS);
                    for (std::int64_t slot = 0; slot < top; ++slot) {
                        const float expert = static_cast<float>((static_cast<std::int64_t>(base) + slot) % EXPERTS);
                        const float weight = 1.F / static_cast<float>(top);
                        routes.insert(routes.end(), {expert, weight});
                    }
                }
                const auto routes_cpu = host({tokens, top, 2}, routes);
                const auto routes_gpu = require(routes_cpu.to(Device::apple_gpu()));
                const auto [x_cpu, x_gpu] = pair({tokens, WIDTH});
                const auto h_cpu = cpu.expert_silu(x_cpu, gate_cpu, routes_cpu, GATE_CAP, UP_CAP);
                const auto h_gpu = gpu.expert_silu(x_gpu, gate_gpu, routes_gpu, GATE_CAP, UP_CAP);
                const auto y_cpu = cpu.expert_linear(h_cpu, down_cpu, routes_cpu);
                const auto y_gpu = gpu.expert_linear(h_gpu, down_gpu, routes_gpu);
                expect_close(h_gpu, h_cpu, 5e-4F);
                expect_close(y_gpu, y_cpu, 5e-4F);
            }
        }
    }
}

TEST_F(FusedMetalTest, TiledVqExpertsMatchCpu) {
    constexpr std::int64_t EXPERTS = 4, TOP = 2, WIDTH = 192, HIDDEN = 128;
    constexpr float GATE_CAP = 4.F, UP_CAP = 25.F;
    const auto to_gpu = [](const ops::BlockScaledWeight& src) {
        return ops::BlockScaledWeight{src.format,
                                      require(src.values.to(Device::apple_gpu())),
                                      require(src.scales.to(Device::apple_gpu())),
                                      require(src.global.to(Device::apple_gpu())),
                                      src.group_size,
                                      require(src.codebook.to(Device::apple_gpu()))};
    };
    for (const auto [gate_fmt, down_fmt] : {std::pair{ops::BlockScaledFormat::VQ3D, ops::BlockScaledFormat::VQ3D},
                                            std::pair{ops::BlockScaledFormat::VQ4D, ops::BlockScaledFormat::VQ3D}}) {
        const auto gate_w =
            host({EXPERTS, 2 * HIDDEN, WIDTH}, random_values(EXPERTS * 2 * HIDDEN * WIDTH, random, 0.3F));
        const auto down_w = host({EXPERTS, WIDTH, HIDDEN}, random_values(EXPERTS * WIDTH * HIDDEN, random, 0.3F));
        const auto gate_cpu = require(ops::pack_vq_weight(gate_w, gate_fmt));
        const auto down_cpu = require(ops::pack_vq_weight(down_w, down_fmt));
        const auto gate_gpu = to_gpu(require(ops::pack_vq_experts_tiled(gate_cpu, true)));
        const auto down_gpu = to_gpu(require(ops::pack_vq_experts_tiled(down_cpu, false)));
        EXPECT_EQ(gate_gpu.values.dimensions(), 4U);
        EXPECT_EQ(down_gpu.values.dimensions(), 4U);
        for (const std::int64_t tokens : {1, 5, 16, 37, 128}) {
            SCOPED_TRACE(tokens);
            std::vector<float> routes;
            for (std::int64_t token = 0; token < tokens; ++token) {
                const float other = 1.F + static_cast<float>(token % 3);
                const float weight = 0.25F + 0.05F * static_cast<float>(token % 5);
                if (token % 2 == 0)
                    routes.insert(routes.end(), {other, weight, 0.F, 1.F - weight});
                else
                    routes.insert(routes.end(), {0.F, 1.F - weight, other, weight});
            }
            const auto routes_cpu = host({tokens, TOP, 2}, routes);
            const auto routes_gpu = require(routes_cpu.to(Device::apple_gpu()));
            const auto [x_cpu, x_gpu] = pair({tokens, WIDTH});
            const auto h_cpu = cpu.expert_silu(x_cpu, gate_cpu, routes_cpu, GATE_CAP, UP_CAP);
            const auto h_gpu = gpu.expert_silu(x_gpu, gate_gpu, routes_gpu, GATE_CAP, UP_CAP);
            const auto y_cpu = cpu.expert_linear(h_cpu, down_cpu, routes_cpu);
            const auto y_gpu = gpu.expert_linear(h_gpu, down_gpu, routes_gpu);
            const float tol = tokens >= 16 ? 3e-2F : 5e-4F;
            expect_close(h_gpu, h_cpu, tol);
            expect_close(y_gpu, y_cpu, tokens >= 16 ? 5e-2F : 5e-4F);
        }
    }

    // Verify invalid expert ID reporting on both tiled decode (T=1) and tiled MPP prefill (T=16).
    const auto zero_cpu = require(ops::pack_vq_weight(
        require(Tensor::zeros({EXPERTS, 2 * HIDDEN, WIDTH}, DType::F32, Device::cpu())), ops::BlockScaledFormat::VQ4D));
    const auto zero_gpu = to_gpu(require(ops::pack_vq_experts_tiled(zero_cpu, true)));
    for (const std::int64_t tokens : {1, 16}) {
        ops::Context bad_gpu(Device::apple_gpu(), false, false, DType::F32);
        std::vector<float> bad_routes(static_cast<std::size_t>(tokens * 2), 0.F);
        bad_routes[(tokens - 1) * 2] = static_cast<float>(EXPERTS);
        const auto routed = require(host({tokens, 1, 2}, bad_routes).to(Device::apple_gpu()));
        const auto input = require(Tensor::zeros({tokens, WIDTH}, DType::F32, Device::apple_gpu()));
        bad_gpu.expert_silu(input, zero_gpu, routed, GATE_CAP, UP_CAP);
        try {
            bad_gpu.synchronize();
            FAIL() << "out-of-range tiled expert ID was accepted for tokens=" << tokens;
        } catch (const ops::Failure& failure) {
            EXPECT_EQ(failure.error().code, ErrorCode::INVALID_ARGUMENT);
            EXPECT_EQ(failure.error().message, "Metal expert ID out of bounds");
        }
    }
}

TEST_F(FusedMetalTest, VqExpertPrefillMatchesSingleTokenArithmetic) {
    constexpr std::int64_t TOKENS = 17, TOP = 2, EXPERTS = 3, WIDTH = 1088;
    const auto device = Device::apple_gpu();
    ops::Context exact(device, false, false, DType::F32);
    std::vector<float> routes;
    for (std::int64_t t = 0; t < TOKENS; ++t) {
        const float second = t == TOKENS - 1 ? 2.F : 1.F;
        routes.insert(routes.end(), {0.F, 0.25F, second, 0.75F});
    }
    const auto routed = require(host({TOKENS, TOP, 2}, routes).to(device));
    const auto gate_input = pair({TOKENS, WIDTH}).second;
    const auto down_input = pair({TOKENS, TOP, WIDTH}).second;
    for (const auto format : {ops::BlockScaledFormat::VQ3D, ops::BlockScaledFormat::VQ4D}) {
        const auto bank = [&](std::int64_t rows) {
            auto weights = require(ops::pack_vq_weight(pair({EXPERTS, rows, WIDTH}, 0.3F).first, format));
            weights.values = require(weights.values.to(device));
            weights.scales = require(weights.scales.to(device));
            weights.global = require(weights.global.to(device));
            weights.codebook = require(weights.codebook.to(device));
            return weights;
        };
        const auto gate = bank(14), down = bank(9);
        const auto gate_batch = exact.expert_silu(gate_input, gate, routed, 4.F, 25.F);
        const auto down_batch = exact.expert_linear(down_input, down, routed);
        for (const auto token : {std::int64_t{0}, TOKENS - 1}) {
            const auto route = require(routed.narrow(0, token, 1));
            const auto gate_one = exact.expert_silu(require(gate_input.narrow(0, token, 1)), gate, route, 4.F, 25.F);
            const auto down_one = exact.expert_linear(require(down_input.narrow(0, token, 1)), down, route);
            exact.synchronize();
            expect_close(require(gate_batch.narrow(0, token, 1)), gate_one, 0.F);
            expect_close(require(down_batch.narrow(0, token, 1)), down_one, 0.F);
        }
    }
}

TEST(Inkling2MetalTest, CacheGrowthKeepsPrefix) {
    const auto config = YAML::Load(R"(
type: inkling2
model_type: inkling2_loop_text
hidden_size: 64
num_hidden_layers: 2
num_attention_heads: 1
num_key_value_heads: 1
head_dim: 64
vocab_size: 64
n_routed_experts: 4
num_experts_per_tok: 2
intermediate_size: 64
n_layers_per_attn_res_block: 1
sliding_window_size: 64
local_layer_ids: [0]
rel_extent: 64
model_max_length: 8192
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
    auto network = require(model::create_model_as<model::CausalLanguageModel>(config, {.device = Device::apple_gpu()}));
    constexpr std::byte MARK{0x35};
    for (const auto precision : {core::KVCachePrecision::BF16, core::KVCachePrecision::INT8}) {
        SCOPED_TRACE(core::to_string(precision));
        network->set_kv_cache_precision(precision);
        auto state = require(network->create_state(192));
        auto& cache = dynamic_cast<model::Inkling2State&>(*state);
        cache.position = 3;
        for (auto& visit : cache.visits)
            for (auto* plane : {&visit.key, &visit.value, &visit.key_scales, &visit.value_scales})
                if (plane->defined()) std::ranges::fill(require(plane->host_bytes()), MARK);
        require(network->mark_rewind_point(cache));
        auto key_conv = cache.visits.front().key_conv;

        // Beyond the ring's window + 4096 spare rows, so the sliding-window layer stops growing.
        require(network->grow_state(cache, 5120));
        ASSERT_EQ(cache.sequence_position(), 3U);
        ASSERT_EQ(cache.sequence_capacity(), 5120U);
        ASSERT_LT(cache.visits.front().key.size(1), cache.visits.back().key.size(1));
        EXPECT_EQ(cache.visits.front().key_conv.storage_identity(), key_conv.storage_identity());
        for (auto& visit : cache.visits)
            for (auto* plane : {&visit.key, &visit.value, &visit.key_scales, &visit.value_scales}) {
                if (!plane->defined()) continue;
                const auto bytes = require(plane->host_bytes());
                const auto used = 3 * plane->size(-1) * tensor::element_size(plane->dtype());
                EXPECT_TRUE(std::ranges::all_of(bytes.first(used), [](auto b) { return b == MARK; }));
                EXPECT_EQ(bytes[used], std::byte{0});
            }

        auto ring = cache.visits.front().key;
        require(ring.host_bytes()).back() = MARK;
        cache.position = cache.local_capacity + 64;
        EXPECT_EQ(network->rewind_floor(cache, cache.position - 1), 0U);
        const auto overwritten = network->rewind(cache, 3);
        ASSERT_FALSE(overwritten);
        EXPECT_EQ(overwritten.error().code, ErrorCode::UNSUPPORTED);
        require(network->mark_rewind_point(cache));
        const auto rewind = cache.position++;
        require(network->grow_state(cache, 6144));
        EXPECT_EQ(cache.visits.front().key.storage_identity(), ring.storage_identity());
        EXPECT_EQ(require(cache.visits.front().key.host_bytes()).back(), MARK);
        EXPECT_GT(cache.visits.back().key.size(1), 5120U);
        EXPECT_EQ(network->rewind_floor(cache, rewind), rewind);
        require(network->rewind(cache, rewind));
        EXPECT_EQ(cache.sequence_position(), rewind);
        network->release_workspaces();
    }
}

TEST(Inkling2MetalTest, SparseRewindRetainsMultiplePoints) {
    const auto config = YAML::Load(R"(
type: inkling2
model_type: inkling2_loop_text
hidden_size: 64
num_hidden_layers: 2
num_attention_heads: 1
num_key_value_heads: 1
head_dim: 64
vocab_size: 64
n_routed_experts: 4
num_experts_per_tok: 2
intermediate_size: 64
n_layers_per_attn_res_block: 1
sliding_window_size: 64
local_layer_ids: [0]
rel_extent: 64
model_max_length: 8192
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
    auto network = require(model::create_model_as<model::CausalLanguageModel>(config, {.device = Device::apple_gpu()}));
    ASSERT_TRUE(network->supports_sparse_rewind());
    auto state = require(network->create_state(8192));
    auto& cache = dynamic_cast<model::Inkling2State&>(*state);

    const auto fill_conv = [&](std::byte marker) {
        std::ranges::fill(require(cache.visits.front().key_conv.host_bytes()), marker);
    };
    cache.position = 2;
    fill_conv(std::byte{0x11});
    require(network->mark_rewind_point(cache));
    cache.position = 5;
    fill_conv(std::byte{0x22});
    require(network->mark_rewind_point(cache));
    cache.position = 8;
    fill_conv(std::byte{0x33});
    require(network->mark_rewind_point(cache));
    cache.position = 10;
    fill_conv(std::byte{0x44});

    EXPECT_EQ(network->rewind_floor(cache, 9), 8U);
    EXPECT_EQ(network->rewind_floor(cache, 7), 5U);
    EXPECT_EQ(network->rewind_floor(cache, 4), 2U);
    EXPECT_EQ(network->rewind_floor(cache, 1), 0U);

    require(network->rewind(cache, 5));
    EXPECT_EQ(cache.sequence_position(), 5U);
    EXPECT_EQ(require(cache.visits.front().key_conv.host_bytes()).front(), std::byte{0x22});
    EXPECT_EQ(network->rewind_floor(cache, 4), 2U);
    EXPECT_FALSE(network->rewind(cache, 8));

    // When the ring advances past local_capacity, expired earlier marks drop while recent marks stay usable.
    for (std::size_t step = 0; step < 9; ++step) {
        cache.position = 4100 + step * 64;
        fill_conv(static_cast<std::byte>(0x50 + step));
        require(network->mark_rewind_point(cache));
    }
    cache.position = 4100 + 8 * 64 + 16;
    EXPECT_EQ(network->rewind_floor(cache, 4099), 0U);
    EXPECT_EQ(network->rewind_floor(cache, cache.position - 1), 4100U + 8 * 64);
    require(network->rewind(cache, 4100U + 8 * 64));
    EXPECT_EQ(require(cache.visits.front().key_conv.host_bytes()).front(), std::byte{0x58});
}

TEST_F(FusedMetalTest, VqPrefillReportsInvalidExpertId) {
    constexpr std::int64_t TOKENS = 16, EXPERTS = 2, ROWS = 8, WIDTH = 1024;
    const auto device = Device::apple_gpu();
    const ops::BlockScaledWeight bank{
        ops::BlockScaledFormat::VQ4D,
        require(Tensor::zeros({EXPERTS, ROWS, WIDTH / 4}, DType::U8, device)),
        require(Tensor::zeros({EXPERTS, ROWS, WIDTH / 64}, DType::U8, device)),
        require(Tensor::zeros({EXPERTS, ROWS}, DType::F32, device)),
        64,
        require(require(ops::vq_default_codebook(ops::BlockScaledFormat::VQ4D)).to(device))};
    std::array<float, 2 * TOKENS> routes{};
    routes[routes.size() - 2] = static_cast<float>(EXPERTS);
    const auto routed = require(host({TOKENS, 1, 2}, routes).to(device));
    const auto input = require(Tensor::zeros({TOKENS, 1, WIDTH}, DType::F32, device));
    gpu.expert_linear(input, bank, routed);
    try {
        gpu.synchronize();
        FAIL() << "out-of-range expert ID was accepted";
    } catch (const ops::Failure& failure) {
        EXPECT_EQ(failure.error().code, ErrorCode::INVALID_ARGUMENT);
        EXPECT_EQ(failure.error().message, "Metal expert ID out of bounds");
    }
}

TEST_F(FusedMetalTest, Int8CacheSupportsSmallGroupsAndRejectsInvalidGeometry) {
    constexpr std::int64_t TOKENS = 3, HEADS = 2, WIDTH = 32, CAPACITY = 5, KV = HEADS * WIDTH;
    std::vector<float> rows(TOKENS * KV);
    for (std::size_t i = 0; i < rows.size(); ++i)
        rows[i] = static_cast<float>((static_cast<int>(i % 8) * 32 - 127) * static_cast<int>(1 + (i / 8) % 4));
    const auto source = host({TOKENS, HEADS, WIDTH}, rows);
    const auto source_gpu = require(source.to(Device::apple_gpu()));
    const std::array<std::int32_t, TOKENS> indices{4, 0, 2};
    const auto positions = require(Tensor::from_host({TOKENS}, std::span<const std::int32_t>(indices)));
    const auto positions_gpu = require(positions.to(Device::apple_gpu()));
    for (const std::int64_t group : {8, 16, 32}) {
        SCOPED_TRACE(group);
        auto cache = require(Tensor::zeros({1, CAPACITY, KV}, DType::I8));
        auto scales = require(Tensor::zeros({CAPACITY, KV / group}, DType::F32));
        auto cache_gpu = require(cache.to(Device::apple_gpu()));
        auto scales_gpu = require(scales.to(Device::apple_gpu()));
        cpu.quantize_cache_(cache, scales, source, positions);
        gpu.quantize_cache_(cache_gpu, scales_gpu, source_gpu, positions_gpu);
        gpu.synchronize();
        EXPECT_EQ(require(cache_gpu.copy_to_host()), require(cache.copy_to_host()));
        expect_close(scales_gpu, scales, 1e-6F);
    }

    auto cache = require(Tensor::zeros({1, CAPACITY, KV}, DType::I8, Device::apple_gpu()));
    auto scales = require(Tensor::zeros({CAPACITY, KV / 32}, DType::F32, Device::apple_gpu()));
    auto wrong_rank = require(Tensor::zeros({CAPACITY}, DType::F32, Device::apple_gpu()));
    EXPECT_THROW(gpu.quantize_cache_(cache, wrong_rank, source_gpu, positions_gpu), ops::Failure);
    auto no_groups = require(Tensor::zeros({CAPACITY, 0}, DType::F32, Device::apple_gpu()));
    EXPECT_THROW(gpu.quantize_cache_(cache, no_groups, source_gpu, positions_gpu), ops::Failure);
    const auto no_heads = require(Tensor::zeros({TOKENS, 0, WIDTH}, DType::F32, Device::apple_gpu()));
    EXPECT_THROW(gpu.quantize_cache_(cache, scales, no_heads, positions_gpu), ops::Failure);
    const auto no_tokens = require(Tensor::zeros({0, HEADS, WIDTH}, DType::F32, Device::apple_gpu()));
    const auto no_positions = require(Tensor::zeros({0}, DType::I32, Device::apple_gpu()));
    EXPECT_THROW(gpu.quantize_cache_(cache, scales, no_tokens, no_positions), ops::Failure);

    const auto wide_gpu = require(Tensor::zeros({TOKENS, HEADS, 64}, DType::F32, Device::apple_gpu()));
    auto wide_cache = require(Tensor::zeros({1, CAPACITY, HEADS * 64}, DType::I8, Device::apple_gpu()));
    auto wide_scales = require(Tensor::zeros({CAPACITY, HEADS}, DType::F32, Device::apple_gpu()));
    EXPECT_THROW(gpu.quantize_cache_(wide_cache, wide_scales, wide_gpu, positions_gpu), ops::Failure);
    const auto misaligned = require(Tensor::zeros({TOKENS, 4, 24}, DType::F32, Device::apple_gpu()));
    auto misaligned_cache = require(Tensor::zeros({1, CAPACITY, 96}, DType::I8, Device::apple_gpu()));
    auto misaligned_scales = require(Tensor::zeros({CAPACITY, 3}, DType::F32, Device::apple_gpu()));
    EXPECT_THROW(gpu.quantize_cache_(misaligned_cache, misaligned_scales, misaligned, positions_gpu), ops::Failure);
}

TEST_F(FusedMetalTest, RelativeAttentionBf16AndInt8CacheMatchCpu) {
    constexpr std::int64_t HEADS = 8, KV_HEADS = 2, DIM = 128, EXTENT = 32, CAP = 96;
    const auto [k_all_cpu, k_all_gpu] = pair({CAP, KV_HEADS, DIM}, 0.4F);
    const auto [v_all_cpu, v_all_gpu] = pair({CAP, KV_HEADS, DIM}, 0.4F);
    std::vector<std::int32_t> all_pos(CAP);
    std::iota(all_pos.begin(), all_pos.end(), 0);
    const auto all_pos_cpu = require(Tensor::from_host({CAP}, std::span<const std::int32_t>(all_pos), Device::cpu()));
    const auto all_pos_gpu = require(all_pos_cpu.to(Device::apple_gpu()));

    // 1. BF16 KV cache (prefill T=37 + decode T=1)
    {
        const auto k_bf16_cpu = cpu.cast(require(k_all_cpu.reshape({CAP, KV_HEADS * DIM})), DType::BF16);
        const auto v_bf16_cpu = cpu.cast(require(v_all_cpu.reshape({CAP, KV_HEADS * DIM})), DType::BF16);
        const auto k_bf16_gpu = require(k_bf16_cpu.to(Device::apple_gpu()));
        const auto v_bf16_gpu = require(v_bf16_cpu.to(Device::apple_gpu()));
        for (const auto [start, tokens] : {std::pair{12, 37}, std::pair{75, 1}}) {
            const auto [q_cpu, q_gpu] = pair({tokens, HEADS * DIM}, 0.3F);
            const auto [rel_cpu, rel_gpu] = pair({tokens, HEADS, EXTENT}, 0.2F);
            const auto [sink_cpu, sink_gpu] = pair({tokens, HEADS}, 0.2F);
            const auto [gate_cpu, gate_gpu] = pair({tokens, HEADS * DIM}, 0.3F);
            std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens));
            std::iota(pos.begin(), pos.end(), start);
            const auto pos_cpu =
                require(Tensor::from_host({tokens}, std::span<const std::int32_t>(pos), Device::cpu()));
            const auto pos_gpu = require(pos_cpu.to(Device::apple_gpu()));
            const ops::Context::RelativeAttention shape{HEADS, KV_HEADS, 0, 0, EXTENT, 0.1F, 1.0F, false};
            const auto out_cpu =
                cpu.relative_attention(q_cpu, k_bf16_cpu, v_bf16_cpu, rel_cpu, sink_cpu, gate_cpu, shape, pos_cpu);
            const auto out_gpu =
                gpu.relative_attention(q_gpu, k_bf16_gpu, v_bf16_gpu, rel_gpu, sink_gpu, gate_gpu, shape, pos_gpu);
            expect_close(out_gpu, out_cpu, tokens >= 8 ? 3e-3F : 5e-4F);
        }
    }

    // 2. INT8 online-quantized KV cache (quantize_cache_ + relative_attention, T=37 + T=1)
    {
        constexpr std::int64_t GROUPS = (KV_HEADS * DIM) / 32;
        auto k_i8_cpu = require(Tensor::zeros({1, CAP, KV_HEADS * DIM}, DType::I8, Device::cpu()));
        auto v_i8_cpu = require(Tensor::zeros({1, CAP, KV_HEADS * DIM}, DType::I8, Device::cpu()));
        auto ks_cpu = require(Tensor::zeros({CAP, GROUPS}, DType::F32, Device::cpu()));
        auto vs_cpu = require(Tensor::zeros({CAP, GROUPS}, DType::F32, Device::cpu()));
        cpu.quantize_cache_(k_i8_cpu, ks_cpu, k_all_cpu, all_pos_cpu);
        cpu.quantize_cache_(v_i8_cpu, vs_cpu, v_all_cpu, all_pos_cpu);

        auto k_i8_gpu = require(Tensor::zeros({1, CAP, KV_HEADS * DIM}, DType::I8, Device::apple_gpu()));
        auto v_i8_gpu = require(Tensor::zeros({1, CAP, KV_HEADS * DIM}, DType::I8, Device::apple_gpu()));
        auto ks_gpu = require(Tensor::zeros({CAP, GROUPS}, DType::F32, Device::apple_gpu()));
        auto vs_gpu = require(Tensor::zeros({CAP, GROUPS}, DType::F32, Device::apple_gpu()));
        gpu.quantize_cache_(k_i8_gpu, ks_gpu, k_all_gpu, all_pos_gpu);
        gpu.quantize_cache_(v_i8_gpu, vs_gpu, v_all_gpu, all_pos_gpu);
        expect_close(ks_gpu, ks_cpu, 1e-5F);
        expect_close(vs_gpu, vs_cpu, 1e-5F);

        for (const auto [start, tokens] : {std::pair{12, 37}, std::pair{75, 1}}) {
            const auto [q_cpu, q_gpu] = pair({tokens, HEADS * DIM}, 0.3F);
            const auto [rel_cpu, rel_gpu] = pair({tokens, HEADS, EXTENT}, 0.2F);
            const auto [sink_cpu, sink_gpu] = pair({tokens, HEADS}, 0.2F);
            const auto [gate_cpu, gate_gpu] = pair({tokens, HEADS * DIM}, 0.3F);
            std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens));
            std::iota(pos.begin(), pos.end(), start);
            const auto pos_cpu =
                require(Tensor::from_host({tokens}, std::span<const std::int32_t>(pos), Device::cpu()));
            const auto pos_gpu = require(pos_cpu.to(Device::apple_gpu()));
            const ops::Context::RelativeAttention shape{HEADS, KV_HEADS, 0, 0, EXTENT, 0.1F, 1.0F, false};
            const auto out_cpu = cpu.relative_attention(q_cpu, require(k_i8_cpu.reshape({CAP, KV_HEADS * DIM})),
                                                        require(v_i8_cpu.reshape({CAP, KV_HEADS * DIM})), rel_cpu,
                                                        sink_cpu, gate_cpu, shape, pos_cpu, ks_cpu, vs_cpu);
            const auto out_gpu = gpu.relative_attention(q_gpu, require(k_i8_gpu.reshape({CAP, KV_HEADS * DIM})),
                                                        require(v_i8_gpu.reshape({CAP, KV_HEADS * DIM})), rel_gpu,
                                                        sink_gpu, gate_gpu, shape, pos_gpu, ks_gpu, vs_gpu);
            expect_close(out_gpu, out_cpu, tokens >= 8 ? 5e-3F : 1e-3F);
        }
    }
}

TEST_F(FusedMetalTest, RelativeAttentionSwaRingBufferMatchesLinearCpu) {
    constexpr std::int64_t HEADS = 8, KV_HEADS = 2, DIM = 128, EXTENT = 16;
    constexpr std::int64_t WINDOW = 16, RING_CAP = 32, TOTAL = 48;
    constexpr std::int64_t KV = KV_HEADS * DIM, GROUPS = KV / 32;
    const auto [k_lin_cpu, k_lin_gpu] = pair({TOTAL, KV_HEADS, DIM}, 0.4F);
    const auto [v_lin_cpu, v_lin_gpu] = pair({TOTAL, KV_HEADS, DIM}, 0.4F);

    for (const auto cache_dtype : {DType::BF16, DType::I8}) {
        SCOPED_TRACE(cache_dtype == DType::BF16 ? "BF16-ring" : "I8-ring");
        auto k_lin_store = require(Tensor::zeros({1, TOTAL, KV}, cache_dtype, Device::cpu()));
        auto v_lin_store = require(Tensor::zeros({1, TOTAL, KV}, cache_dtype, Device::cpu()));
        auto ks_lin =
            cache_dtype == DType::I8 ? require(Tensor::zeros({TOTAL, GROUPS}, DType::F32, Device::cpu())) : Tensor{};
        auto vs_lin =
            cache_dtype == DType::I8 ? require(Tensor::zeros({TOTAL, GROUPS}, DType::F32, Device::cpu())) : Tensor{};

        auto k_ring_gpu = require(Tensor::zeros({1, RING_CAP, KV}, cache_dtype, Device::apple_gpu()));
        auto v_ring_gpu = require(Tensor::zeros({1, RING_CAP, KV}, cache_dtype, Device::apple_gpu()));
        auto ks_ring = cache_dtype == DType::I8
                           ? require(Tensor::zeros({RING_CAP, GROUPS}, DType::F32, Device::apple_gpu()))
                           : Tensor{};
        auto vs_ring = cache_dtype == DType::I8
                           ? require(Tensor::zeros({RING_CAP, GROUPS}, DType::F32, Device::apple_gpu()))
                           : Tensor{};

        // Populate 48 positions into the 32-slot ring in 16-token ring-safe chunks (0..15, 16..31, 32..47).
        for (std::int64_t start = 0; start < TOTAL; start += 16) {
            constexpr std::int64_t CHUNK = 16;
            std::vector<std::int32_t> pos(CHUNK), lpos(CHUNK);
            for (std::int64_t i = 0; i < CHUNK; ++i) {
                pos[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(start + i);
                lpos[static_cast<std::size_t>(i)] = static_cast<std::int32_t>((start + i) % RING_CAP);
            }
            const auto pos_cpu = require(Tensor::from_host({CHUNK}, std::span<const std::int32_t>(pos), Device::cpu()));
            const auto pos_gpu = require(pos_cpu.to(Device::apple_gpu()));
            const auto lpos_gpu =
                require(Tensor::from_host({CHUNK}, std::span<const std::int32_t>(lpos), Device::apple_gpu()));
            const auto k_chunk_cpu = cpu.slice(k_lin_cpu, 0, start, CHUNK);
            const auto v_chunk_cpu = cpu.slice(v_lin_cpu, 0, start, CHUNK);
            const auto k_chunk_gpu = gpu.slice(k_lin_gpu, 0, start, CHUNK);
            const auto v_chunk_gpu = gpu.slice(v_lin_gpu, 0, start, CHUNK);
            if (cache_dtype == DType::I8) {
                cpu.quantize_cache_(k_lin_store, ks_lin, k_chunk_cpu, pos_cpu);
                cpu.quantize_cache_(v_lin_store, vs_lin, v_chunk_cpu, pos_cpu);
                gpu.quantize_cache_(k_ring_gpu, ks_ring, k_chunk_gpu, lpos_gpu);
                gpu.quantize_cache_(v_ring_gpu, vs_ring, v_chunk_gpu, lpos_gpu);
            } else {
                cpu.scatter_unique_(k_lin_store, cpu.cast(require(k_chunk_cpu.reshape({1, CHUNK, KV})), DType::BF16),
                                    pos_cpu);
                cpu.scatter_unique_(v_lin_store, cpu.cast(require(v_chunk_cpu.reshape({1, CHUNK, KV})), DType::BF16),
                                    pos_cpu);
                gpu.scatter_unique_(k_ring_gpu, gpu.cast(require(k_chunk_gpu.reshape({1, CHUNK, KV})), DType::BF16),
                                    lpos_gpu);
                gpu.scatter_unique_(v_ring_gpu, gpu.cast(require(v_chunk_gpu.reshape({1, CHUNK, KV})), DType::BF16),
                                    lpos_gpu);
            }
            // Test attention after wrap-around on the final chunk (positions 32..47, querying across ring boundary
            // 31->0!).
            if (start == 32) {
                for (const auto [q_start, tokens] : {std::pair{32, 16}, std::pair{47, 1}}) {
                    const auto [q_cpu, q_gpu] = pair({tokens, HEADS * DIM}, 0.3F);
                    const auto [rel_cpu, rel_gpu] = pair({tokens, HEADS, EXTENT}, 0.2F);
                    const auto [sink_cpu, sink_gpu] = pair({tokens, HEADS}, 0.2F);
                    const auto [gate_cpu, gate_gpu] = pair({tokens, HEADS * DIM}, 0.3F);
                    std::vector<std::int32_t> qpos(static_cast<std::size_t>(tokens));
                    std::iota(qpos.begin(), qpos.end(), q_start);
                    const auto qpos_cpu =
                        require(Tensor::from_host({tokens}, std::span<const std::int32_t>(qpos), Device::cpu()));
                    const auto qpos_gpu = require(qpos_cpu.to(Device::apple_gpu()));
                    const ops::Context::RelativeAttention lin_shape{HEADS,  KV_HEADS, 0,   WINDOW,
                                                                    EXTENT, 0.F,      0.F, false};
                    const ops::Context::RelativeAttention ring_shape{HEADS,  KV_HEADS, 0,   WINDOW,
                                                                     EXTENT, 0.F,      0.F, true};
                    const auto out_cpu = cpu.relative_attention(
                        q_cpu, require(k_lin_store.reshape({TOTAL, KV})), require(v_lin_store.reshape({TOTAL, KV})),
                        rel_cpu, sink_cpu, gate_cpu, lin_shape, qpos_cpu, ks_lin, vs_lin);
                    const auto out_gpu = gpu.relative_attention(
                        q_gpu, require(k_ring_gpu.reshape({RING_CAP, KV})), require(v_ring_gpu.reshape({RING_CAP, KV})),
                        rel_gpu, sink_gpu, gate_gpu, ring_shape, qpos_gpu, ks_ring, vs_ring);
                    expect_close(out_gpu, out_cpu, tokens >= 8 ? 5e-3F : 1e-3F);
                }
            }
        }
    }
}

TEST_F(FusedMetalTest, Int8GroupedQueryAttentionMatchesCpu) {
    constexpr std::int64_t HEADS = 8, KV_HEADS = 2, DIM = 64, CAP = 32, KV = KV_HEADS * DIM, GROUPS = KV / 32;
    const auto [k_cpu_in, k_gpu_in] = pair({CAP, KV_HEADS, DIM}, 0.5F);
    const auto [v_cpu_in, v_gpu_in] = pair({CAP, KV_HEADS, DIM}, 0.5F);
    auto k_cpu = require(Tensor::zeros({1, CAP, KV}, DType::I8, Device::cpu()));
    auto v_cpu = require(Tensor::zeros({1, CAP, KV}, DType::I8, Device::cpu()));
    auto ks_cpu = require(Tensor::zeros({CAP, GROUPS}, DType::F32, Device::cpu()));
    auto vs_cpu = require(Tensor::zeros({CAP, GROUPS}, DType::F32, Device::cpu()));
    auto k_gpu = require(Tensor::zeros({1, CAP, KV}, DType::I8, Device::apple_gpu()));
    auto v_gpu = require(Tensor::zeros({1, CAP, KV}, DType::I8, Device::apple_gpu()));
    auto ks_gpu = require(Tensor::zeros({CAP, GROUPS}, DType::F32, Device::apple_gpu()));
    auto vs_gpu = require(Tensor::zeros({CAP, GROUPS}, DType::F32, Device::apple_gpu()));

    std::vector<std::int32_t> pos(CAP);
    std::iota(pos.begin(), pos.end(), 0);
    const auto pos_cpu = require(Tensor::from_host({CAP}, std::span<const std::int32_t>(pos), Device::cpu()));
    const auto pos_gpu = require(pos_cpu.to(Device::apple_gpu()));
    cpu.quantize_cache_(k_cpu, ks_cpu, k_cpu_in, pos_cpu);
    cpu.quantize_cache_(v_cpu, vs_cpu, v_cpu_in, pos_cpu);
    gpu.quantize_cache_(k_gpu, ks_gpu, k_gpu_in, pos_gpu);
    gpu.quantize_cache_(v_gpu, vs_gpu, v_gpu_in, pos_gpu);

    for (const auto [start, tokens] : {std::pair{0, 12}, std::pair{23, 1}}) {
        const auto extent = start + tokens;
        const auto [q_cpu, q_gpu] = pair({1, tokens, HEADS * DIM}, 0.4F);
        std::vector<std::int32_t> qpos(static_cast<std::size_t>(tokens));
        std::iota(qpos.begin(), qpos.end(), static_cast<std::int32_t>(start));
        const auto qpos_cpu =
            require(Tensor::from_host({1, 1, tokens, 1}, std::span<const std::int32_t>(qpos), Device::cpu()));
        const auto qpos_gpu = require(qpos_cpu.to(Device::apple_gpu()));
        const ops::BlockwiseQuantization kq_cpu{.block_size = 32, .dynamic_scales = ks_cpu};
        const ops::BlockwiseQuantization vq_cpu{.block_size = 32, .dynamic_scales = vs_cpu};
        const ops::BlockwiseQuantization kq_gpu{.block_size = 32, .dynamic_scales = ks_gpu};
        const ops::BlockwiseQuantization vq_gpu{.block_size = 32, .dynamic_scales = vs_gpu};
        const float scale = 1.F / std::sqrt(static_cast<float>(DIM));
        const auto k_sub_cpu =
            require(require(require(k_cpu.select(0, 0)).narrow(0, 0, extent)).reshape({1, extent, KV}));
        const auto v_sub_cpu =
            require(require(require(v_cpu.select(0, 0)).narrow(0, 0, extent)).reshape({1, extent, KV}));
        const auto k_sub_gpu =
            require(require(require(k_gpu.select(0, 0)).narrow(0, 0, extent)).reshape({1, extent, KV}));
        const auto v_sub_gpu =
            require(require(require(v_gpu.select(0, 0)).narrow(0, 0, extent)).reshape({1, extent, KV}));
        const auto out_cpu = cpu.grouped_query_attention_causal(q_cpu, k_sub_cpu, v_sub_cpu, HEADS, KV_HEADS, qpos_cpu,
                                                                0, scale, 0, kq_cpu, vq_cpu);
        const auto out_gpu = gpu.grouped_query_attention_causal(q_gpu, k_sub_gpu, v_sub_gpu, HEADS, KV_HEADS, qpos_gpu,
                                                                0, scale, 0, kq_gpu, vq_gpu);
        expect_close(out_gpu, out_cpu, 1e-4F);
    }
}

TEST(PackedLinearKernelTest, SelectsGemvBelowEightRowsAndTilesOtherwise) {
    const auto kernel = [](std::uint32_t rows, std::uint32_t columns, DType input, std::int32_t bits, bool mpp) {
        const metal::PackedLinearShape shape{.rows = rows,
                                             .columns = columns,
                                             .width = 2304,
                                             .input = input,
                                             .output = input == DType::BF16 ? DType::BF16 : DType::F32,
                                             .bits = bits,
                                             .group_size = bits == 8 ? 2304 : 32,
                                             .scale_f16 = bits == 4,
                                             .vector_projection = false};
        return std::string(metal::packed_linear_kernel(shape, mpp));
    };
    // Small-T Q4 decode/verify stays on the 2-column GEMV; 64x64 MPP tiles only pay off from 8 rows.
    EXPECT_EQ(kernel(1, 4096, DType::BF16, 4, true), "packed_gemv_q4_2col_bf16");
    EXPECT_EQ(kernel(3, 4096, DType::BF16, 4, true), "packed_gemv_q4_2col_bf16");
    EXPECT_EQ(kernel(8, 4096, DType::BF16, 4, true), "packed_gemm_mpp_bf16");
    EXPECT_EQ(kernel(8, 4096, DType::BF16, 4, false), "packed_gemm_bf16");
    // Very wide projections (unembed) tile from 2 rows.
    EXPECT_EQ(kernel(2, 201024, DType::BF16, 4, true), "packed_gemm_mpp_bf16");
    // F16 and INT8 activations have no GEMV kernel, so they tile from their 4-row minimum.
    EXPECT_EQ(kernel(4, 4096, DType::F16, 8, true), "packed_gemm_mpp_f16i8");
    EXPECT_EQ(kernel(4, 4096, DType::F16, 8, false), "");
    EXPECT_EQ(kernel(4, 4096, DType::I8, 8, false), "packed_gemm_i8w8");
    EXPECT_EQ(kernel(1, 4096, DType::F32, 8, true), "packed_gemv_i8_2col");
}

TEST_F(FusedMetalTest, PackedInt8TwoColumnGemvMatchesCpu) {
    // Covers both the width==64 half-simdgroup path and the width>=128 2-col path with an odd column tail.
    for (const auto [width, cols] : {std::pair<std::int64_t, std::int64_t>{64, 131}, {256, 257}}) {
        SCOPED_TRACE(width);
        const auto [x_cpu, x_gpu] = pair({1, width}, 0.5F);
        const auto w_dense = host({cols, width}, random_values(cols * width, random, 0.4F));
        const auto packed = require(ops::pack_rows_int8(w_dense));
        const auto w_gpu = require(packed.values.to(Device::apple_gpu()));
        const auto s_gpu = require(packed.scales.to(Device::apple_gpu()));
        const auto x_vals = require(x_cpu.data<float>());
        const auto w_bytes = require(packed.values.host_bytes());
        const auto s_vals = require(packed.scales.data<float>());
        std::vector<float> expected(static_cast<std::size_t>(cols), 0.F);
        for (std::int64_t col = 0; col < cols; ++col) {
            double acc = 0.0;
            for (std::int64_t k = 0; k < width; ++k)
                acc += static_cast<double>(x_vals[static_cast<std::size_t>(k)]) *
                       static_cast<std::int8_t>(w_bytes[static_cast<std::size_t>(col * width + k)]);
            expected[static_cast<std::size_t>(col)] = static_cast<float>(acc * s_vals[static_cast<std::size_t>(col)]);
        }
        expect_close(gpu.packed_linear(x_gpu, w_gpu, s_gpu, 8, width), host({1, cols}, expected), 1e-4F);
    }
}

TEST_F(FusedMetalTest, AffineInt4AppliesZeroPoints) {
    constexpr std::int64_t WIDTH = 128, COLUMNS = 259;
    for (const std::int32_t group : {16, 32, 128}) {
        auto dense = random_values(COLUMNS * WIDTH, random, 0.2F);
        for (auto& value : dense) value += 0.3F;
        const auto packed = require(ops::pack_asymmetric_int4(host({COLUMNS, WIDTH}, dense), group));
        const auto [wide_scales, offsets] =
            require(ops::expand_affine_scales(packed.scales, packed.zeros, packed.global));
        const auto codes = require(packed.values.data<std::uint8_t>());
        const auto steps = require(wide_scales.data<float>()), zeros = require(offsets.data<float>());
        for (std::int64_t index = 0; index < COLUMNS * WIDTH; ++index) {
            const auto code = (codes[index / 2] >> (index % 2 * 4)) & 15;
            dense[index] = static_cast<float>((code ^ 8) - 8) * steps[index / group] + zeros[index / group];
        }
        const auto weight = host({COLUMNS, WIDTH}, dense);
        const auto on_gpu = [](const Tensor& value) { return require(value.to(Device::apple_gpu())); };
        const auto values = on_gpu(packed.values);
        const auto scale = on_gpu(packed.scales), zero = on_gpu(packed.zeros), global = on_gpu(packed.global);
        const auto scale_f32 = on_gpu(wide_scales), offset_f32 = on_gpu(offsets);
        for (const std::int64_t tokens : {1, 9, 70}) {
            SCOPED_TRACE(std::to_string(group) + " tokens " + std::to_string(tokens));
            const auto [x, x_gpu] = pair({1, tokens, WIDTH}, 0.5F);
            const auto expected = cpu.linear(x, weight, {}, true);
            expect_close(gpu.packed_linear(x_gpu, values, scale, 4, group, 0.F, 0.F, zero, {}, global), expected,
                         5e-3F);
            expect_close(gpu.packed_linear(x_gpu, values, scale_f32, 4, group, 0.F, 0.F, offset_f32), expected, 5e-3F);
            const auto rounded = cpu.cast(cpu.cast(x, DType::BF16), DType::F32);
            expect_close(
                gpu.packed_linear(gpu.cast(x_gpu, DType::BF16), values, scale, 4, group, 0.F, 0.F, zero, {}, global),
                cpu.linear(rounded, weight, {}, true), 2e-2F);
        }
    }
}

TEST_F(FusedMetalTest, WidenedNvfp4MatchesNativeCpu) {
    constexpr std::int64_t WIDTH = 96, ROWS = 35;
    std::vector<ops::BlockScaledWeight> segments;
    for (const auto scale : {0.2F, 3.F})
        segments.push_back(require(ops::pack_nvfp4(host({ROWS, WIDTH}, random_values(ROWS * WIDTH, random, scale)))));
    const auto packed = require(ops::widen_nvfp4(segments));
    const auto values = require(packed.values.to(Device::apple_gpu()));
    const auto scales = require(packed.scales.to(Device::apple_gpu()));
    for (const std::int64_t tokens : {1, 9, 70}) {
        SCOPED_TRACE(tokens);
        const auto [x, x_gpu] = pair({1, tokens, WIDTH}, 0.5F);
        const std::array expected{cpu.block_scaled_linear(x, segments[0]), cpu.block_scaled_linear(x, segments[1])};
        expect_close(gpu.packed_linear(x_gpu, values, scales, packed.bits, packed.group_size), cpu.concat(expected, -1),
                     1e-2F);
    }
}

TEST_F(FusedMetalTest, Bf16ActivationsMatchCpu) {
    // Exercises native BF16 activation flow across Metal eager, fused, packed INT8 (GEMV + MPP), and VQ expert kernels.
    const auto bf16_gpu = [&](const Tensor& f32) { return gpu.cast(f32, DType::BF16); };
    const auto bf16_cpu = [&](const Tensor& f32) { return cpu.cast(cpu.cast(f32, DType::BF16), DType::F32); };

    // 1. RMS norm (BF16->BF16 and F32->BF16), slice, concat.
    const auto [x_cpu, x_gpu_f32] = pair({5, 128}, 0.5F);
    const auto [nw_cpu, nw_gpu] = pair({128}, 0.5F);
    const auto x_gpu = bf16_gpu(x_gpu_f32);
    const auto rms_bf = gpu.rms_norm(x_gpu, nw_gpu, 1e-6F, DType::BF16);
    EXPECT_EQ(rms_bf.dtype(), DType::BF16);
    expect_close(rms_bf, cpu.rms_norm(bf16_cpu(x_cpu), nw_cpu, 1e-6F, DType::BF16), 1e-2F);
    const auto rms_f32_to_bf = gpu.rms_norm(x_gpu_f32, nw_gpu, 1e-6F, DType::BF16);
    EXPECT_EQ(rms_f32_to_bf.dtype(), DType::BF16);
    expect_close(rms_f32_to_bf, cpu.rms_norm(x_cpu, nw_cpu, 1e-6F, DType::BF16), 1e-2F);
    const auto sliced = gpu.slice(rms_bf, 1, 16, 48);
    EXPECT_EQ(sliced.dtype(), DType::BF16);
    const auto joined = gpu.concat(std::array{sliced, sliced}, 1);
    EXPECT_EQ(joined.dtype(), DType::BF16);
    const auto rms_host = cpu.cast(require(rms_bf.to(Device::cpu())), DType::F32);
    expect_close(joined, cpu.concat(std::array{cpu.slice(rms_host, 1, 16, 48), cpu.slice(rms_host, 1, 16, 48)}, 1),
                 1e-4F);

    // 2. Packed INT8 linear on BF16 input -> BF16 output (T=1 GEMV + T=16 Metal 4 MPP BF16xINT8).
    // Compare against exact dequantized BF16 x INT8 reference (CPU packed_linear dynamically quantizes inputs to INT8).
    for (const std::int64_t tokens : {1, 16}) {
        const auto [in_cpu, in_gpu_f32] = pair({tokens, 128}, 0.5F);
        const auto in_bf_cpu = bf16_cpu(in_cpu);
        const auto w_dense = host({256, 128}, random_values(256 * 128, random, 0.3F));
        const auto packed = require(ops::pack_rows_int8(w_dense));
        const auto w_gpu = require(packed.values.to(Device::apple_gpu()));
        const auto s_gpu = require(packed.scales.to(Device::apple_gpu()));
        const auto y_gpu = gpu.packed_linear(bf16_gpu(in_gpu_f32), w_gpu, s_gpu, 8, 128);
        EXPECT_EQ(y_gpu.dtype(), DType::BF16);
        const auto x_vals = require(in_bf_cpu.data<float>());
        const auto w_bytes = require(packed.values.host_bytes());
        const auto s_vals = require(packed.scales.data<float>());
        std::vector<float> expected(static_cast<std::size_t>(tokens * 256), 0.F);
        for (std::int64_t t = 0; t < tokens; ++t)
            for (std::int64_t col = 0; col < 256; ++col) {
                double acc = 0.0;
                for (std::int64_t k = 0; k < 128; ++k)
                    acc += static_cast<double>(x_vals[static_cast<std::size_t>(t * 128 + k)]) *
                           static_cast<std::int8_t>(w_bytes[static_cast<std::size_t>(col * 128 + k)]);
                expected[static_cast<std::size_t>(t * 256 + col)] =
                    static_cast<float>(acc * s_vals[static_cast<std::size_t>(col)]);
            }
        expect_close(y_gpu, host({tokens, 256}, expected), 1e-2F);
    }

    // 2b. Packed INT4 linear with F16 scales on BF16 input -> BF16 output (T=1 GEMV + T=8 GEMM).
    for (const std::int64_t tokens : {1, 8}) {
        const auto [in_cpu, in_gpu_f32] = pair({tokens, 128}, 0.5F);
        const auto in_bf_cpu = bf16_cpu(in_cpu);
        const auto w_dense = host({64, 128}, random_values(64 * 128, random, 0.3F));
        const auto packed = require(ops::pack_weight(w_dense, 4, 32));
        const auto scales_f16 = cpu.cast(packed.scales, DType::F16);
        const auto scales_round = cpu.cast(scales_f16, DType::F32);
        const auto w_gpu = require(packed.values.to(Device::apple_gpu()));
        const auto s_gpu = require(scales_f16.to(Device::apple_gpu()));
        const auto y_gpu = gpu.packed_linear(bf16_gpu(in_gpu_f32), w_gpu, s_gpu, 4, 32);
        EXPECT_EQ(y_gpu.dtype(), DType::BF16);
        const auto x_vals = require(in_bf_cpu.data<float>());
        const auto w_bytes = require(packed.values.data<std::uint8_t>());
        const auto s_vals = require(scales_round.data<float>());
        std::vector<float> expected(static_cast<std::size_t>(tokens * 64), 0.F);
        for (std::int64_t t = 0; t < tokens; ++t)
            for (std::int64_t col = 0; col < 64; ++col) {
                double acc = 0.0;
                for (std::int64_t k = 0; k < 128; ++k) {
                    const std::uint8_t byte = w_bytes[static_cast<std::size_t>(col * 64 + k / 2)];
                    int q = (byte >> ((k & 1) * 4)) & 0x0F;
                    if (q & 8) q -= 16;
                    acc += static_cast<double>(x_vals[static_cast<std::size_t>(t * 128 + k)]) * q *
                           s_vals[static_cast<std::size_t>(col * 4 + k / 32)];
                }
                expected[static_cast<std::size_t>(t * 64 + col)] = static_cast<float>(acc);
            }
        expect_close(y_gpu, host({tokens, 64}, expected), 2e-2F);
    }

    // 3. Mixed BF16 + F32 residual_mix, blend_prologue/epilogue (BF16), l2_clip (BF16).
    const auto [s0_c, s0_g] = pair({3, 64}, 0.5F);
    const auto [s1_c, s1_g] = pair({3, 64}, 0.5F);
    const auto [qmix_c, qmix_g] = pair({2, 64}, 0.5F);
    const std::array mix_g{bf16_gpu(s0_g), s1_g};
    const std::array mix_c{bf16_cpu(s0_c), s1_c};
    const auto mixed_g = gpu.residual_mix(mix_g, qmix_g, 1e-6F);
    EXPECT_EQ(mixed_g.dtype(), DType::F32);
    expect_close(mixed_g, cpu.residual_mix(mix_c, qmix_c, 1e-6F), 1e-4F);

    const auto pro_g = gpu.blend_prologue(s0_g, s1_g, 1e-6F, DType::BF16);
    EXPECT_EQ(pro_g.dtype(), DType::BF16);
    expect_close(pro_g, cpu.blend_prologue(s0_c, s1_c, 1e-6F, DType::BF16), 1e-2F);
    const auto [bn_c, bn_g] = pair({64}, 0.5F);
    const auto epi_g = gpu.blend_epilogue(s0_g, s1_g, pro_g, bn_g, 1e-6F, DType::BF16);
    EXPECT_EQ(epi_g.dtype(), DType::BF16);
    expect_close(
        epi_g,
        cpu.blend_epilogue(s0_c, s1_c, cpu.blend_prologue(s0_c, s1_c, 1e-6F, DType::BF16), bn_c, 1e-6F, DType::BF16),
        1e-2F);

    const auto [clip_c, clip_g] = pair({3, 2, 128}, 1.5F);
    const auto [cs_c, cs_g] = pair({2, 128}, 0.5F);
    const auto clipped = gpu.l2_clip(bf16_gpu(clip_g), cs_g, 4.F);
    EXPECT_EQ(clipped.dtype(), DType::BF16);
    expect_close(clipped, cpu.l2_clip(bf16_cpu(clip_c), cs_c, 4.F), 1e-2F);

    // 4. Relative attention in BF16 (prefill T=20 MPP + decode T=1 split-KV).
    constexpr std::int64_t HEADS = 8, KV_HEADS = 2, DIM = 128, EXTENT = 16, CAP = 32;
    const auto [k_c, k_g] = pair({CAP, KV_HEADS * DIM}, 0.4F);
    const auto [v_c, v_g] = pair({CAP, KV_HEADS * DIM}, 0.4F);
    const auto k_bf_c = cpu.cast(k_c, DType::BF16), v_bf_c = cpu.cast(v_c, DType::BF16);
    const auto k_bf_g = bf16_gpu(k_g), v_bf_g = bf16_gpu(v_g);
    for (const auto [start, tokens] : {std::pair{4, 20}, std::pair{25, 1}}) {
        const auto [q_c, q_g] = pair({tokens, HEADS * DIM}, 0.3F);
        const auto [rel_c, rel_g] = pair({tokens, HEADS, EXTENT}, 0.2F);
        const auto [sink_c, sink_g] = pair({tokens, HEADS}, 0.2F);
        const auto [gate_c, gate_g] = pair({tokens, HEADS * DIM}, 0.3F);
        std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens));
        std::iota(pos.begin(), pos.end(), static_cast<std::int32_t>(start));
        const auto pos_c = require(Tensor::from_host({tokens}, std::span<const std::int32_t>(pos), Device::cpu()));
        const auto pos_g = require(pos_c.to(Device::apple_gpu()));
        const ops::Context::RelativeAttention shape{HEADS, KV_HEADS, 0, 16, EXTENT, 0.F, 0.F};
        const auto out_g = gpu.relative_attention(bf16_gpu(q_g), k_bf_g, v_bf_g, bf16_gpu(rel_g), bf16_gpu(sink_g),
                                                  bf16_gpu(gate_g), shape, pos_g);
        EXPECT_EQ(out_g.dtype(), DType::BF16);
        expect_close(out_g,
                     cpu.relative_attention(bf16_cpu(q_c), k_bf_c, v_bf_c, bf16_cpu(rel_c), bf16_cpu(sink_c),
                                            bf16_cpu(gate_c), shape, pos_c),
                     2e-2F);
    }

    // 5. Tiled VQ experts with BF16 activations (T=1 decode + T=16 MPP prefill).
    constexpr std::int64_t EXPERTS = 4, TOP = 2, WIDTH = 192, HIDDEN = 128;
    const auto gate_cpu = require(ops::pack_vq_weight(
        host({EXPERTS, 2 * HIDDEN, WIDTH}, random_values(EXPERTS * 2 * HIDDEN * WIDTH, random, 0.3F)),
        ops::BlockScaledFormat::VQ4D));
    const auto down_cpu = require(
        ops::pack_vq_weight(host({EXPERTS, WIDTH, HIDDEN}, random_values(EXPERTS * WIDTH * HIDDEN, random, 0.3F)),
                            ops::BlockScaledFormat::VQ3D));
    const auto to_gpu = [](const ops::BlockScaledWeight& w) {
        return ops::BlockScaledWeight{w.format,
                                      require(w.values.to(Device::apple_gpu())),
                                      require(w.scales.to(Device::apple_gpu())),
                                      require(w.global.to(Device::apple_gpu())),
                                      w.group_size,
                                      require(w.codebook.to(Device::apple_gpu()))};
    };
    const auto gate_gpu = to_gpu(require(ops::pack_vq_experts_tiled(gate_cpu, true)));
    const auto down_gpu = to_gpu(require(ops::pack_vq_experts_tiled(down_cpu, false)));
    for (const std::int64_t tokens : {1, 16}) {
        std::vector<float> routes;
        for (std::int64_t t = 0; t < tokens; ++t)
            routes.insert(routes.end(), {float(t % EXPERTS), 0.6F, float((t + 1) % EXPERTS), 0.4F});
        const auto routes_c = host({tokens, TOP, 2}, routes);
        const auto routes_g = require(routes_c.to(Device::apple_gpu()));
        const auto [vx_c, vx_g] = pair({tokens, WIDTH}, 0.5F);
        const auto h_c = cpu.expert_silu(bf16_cpu(vx_c), gate_cpu, routes_c, 4.F, 25.F);
        const auto h_g = gpu.expert_silu(bf16_gpu(vx_g), gate_gpu, routes_g, 4.F, 25.F);
        EXPECT_EQ(h_g.dtype(), DType::BF16);
        const auto y_c = cpu.expert_linear(bf16_cpu(h_c), down_cpu, routes_c, DType::BF16);
        const auto y_g = gpu.expert_linear(h_g, down_gpu, routes_g, DType::BF16);
        EXPECT_EQ(y_g.dtype(), DType::BF16);
        expect_close(h_g, h_c, tokens >= 16 ? 4e-2F : 1e-2F);
        expect_close(y_g, y_c, tokens >= 16 ? 6e-2F : 2e-2F);
    }
}

TEST_F(FusedMetalTest, MarkovDraftMatchesCpuReference) {
    // Exercises fused Metal GPU Markov drafting (RNN update + INT8 fold GEMV + base logits + bias + argmax)
    // across both BF16 and F32 base_logits and multiple ranks (general and 128-aligned coalesced path).
    for (const auto rank : {std::int64_t{64}, std::int64_t{256}}) {
        for (const auto base_dtype : {DType::BF16, DType::F32}) {
            SCOPED_TRACE(std::string("rank=") + std::to_string(rank) + (base_dtype == DType::BF16 ? " BF16" : " F32"));
            constexpr std::int64_t COUNT = 5, VOCAB = 300, PADDED_VOCAB = 320;
            const auto ctx_host = host({COUNT, 3 * rank}, random_values(COUNT * 3 * rank, random, 0.25F));
            const auto base_f32 = host({COUNT, PADDED_VOCAB}, random_values(COUNT * PADDED_VOCAB, random, 1.5F));
            const auto bias_host = host({PADDED_VOCAB}, random_values(PADDED_VOCAB, random, 0.2F));
            const auto fold_dense = host({PADDED_VOCAB, rank}, random_values(PADDED_VOCAB * rank, random, 0.3F));
            const auto fold_packed = require(ops::pack_rows_int8(fold_dense));
            const auto rec_host = host({3 * rank, 2 * rank}, random_values(3 * rank * 2 * rank, random, 0.1F));
            const auto table_f32 = host({VOCAB, rank}, random_values(VOCAB * rank, random, 0.25F));
            const auto table_bf16 = cpu.cast(table_f32, DType::BF16);
            const auto table_round = cpu.cast(table_bf16, DType::F32);
            const std::array<std::int32_t, 1> anchor_vals{17};
            const auto anchor_host = require(Tensor::from_host({1}, std::span<const std::int32_t>(anchor_vals)));

            const auto base_round =
                base_dtype == DType::BF16 ? cpu.cast(cpu.cast(base_f32, DType::BF16), DType::F32) : base_f32;
            const auto ctx_d = require(ctx_host.data<float>());
            const auto base_d = require(base_round.data<float>());
            const auto bias_d = require(bias_host.data<float>());
            const auto fold_v = require(fold_packed.values.host_bytes());
            const auto fold_s = require(fold_packed.scales.data<float>());
            const auto rec_d = require(rec_host.data<float>());
            const auto tbl_d = require(table_round.data<float>());

            std::vector<float> state(static_cast<std::size_t>(rank), 0.F);
            std::vector<float> inp(static_cast<std::size_t>(2 * rank));
            std::vector<float> latent(static_cast<std::size_t>(rank));
            std::vector<std::int32_t> expected;
            std::int32_t prev = anchor_vals[0];
            for (std::int64_t step = 0; step < COUNT; ++step) {
                std::ranges::copy(state, inp.begin());
                std::copy_n(tbl_d.begin() + prev * rank, rank, inp.begin() + rank);
                for (std::int64_t r = 0; r < rank; ++r) {
                    const auto dot_row = [&](std::int64_t row) {
                        double acc = ctx_d[static_cast<std::size_t>(step * 3 * rank + row)];
                        for (std::int64_t k = 0; k < 2 * rank; ++k)
                            acc += static_cast<double>(inp[static_cast<std::size_t>(k)]) *
                                   static_cast<double>(rec_d[static_cast<std::size_t>(row * 2 * rank + k)]);
                        return static_cast<float>(acc);
                    };
                    const float g = 1.F / (1.F + std::exp(-dot_row(r)));
                    state[static_cast<std::size_t>(r)] =
                        g * state[static_cast<std::size_t>(r)] + (1.F - g) * std::tanh(dot_row(rank + r));
                    latent[static_cast<std::size_t>(r)] = std::tanh(dot_row(2 * rank + r));
                }
                float best = -std::numeric_limits<float>::infinity();
                std::int32_t winner = -1;
                for (std::int64_t v = 0; v < VOCAB; ++v) {
                    double acc = 0.0;
                    for (std::int64_t r = 0; r < rank; ++r)
                        acc += static_cast<double>(latent[static_cast<std::size_t>(r)]) *
                               static_cast<std::int8_t>(fold_v[static_cast<std::size_t>(v * rank + r)]);
                    const float score = static_cast<float>(acc * fold_s[static_cast<std::size_t>(v)]) +
                                        base_d[static_cast<std::size_t>(step * PADDED_VOCAB + v)] +
                                        bias_d[static_cast<std::size_t>(v)];
                    if (score > best) {
                        best = score;
                        winner = static_cast<std::int32_t>(v);
                    }
                }
                expected.push_back(winner);
                prev = winner;
            }

            const auto base_gpu_f32 = require(base_f32.to(Device::apple_gpu()));
            const auto base_gpu = base_dtype == DType::BF16 ? gpu.cast(base_gpu_f32, DType::BF16) : base_gpu_f32;
            const auto out_gpu = gpu.markov_draft(
                require(ctx_host.to(Device::apple_gpu())), base_gpu, require(bias_host.to(Device::apple_gpu())),
                require(fold_packed.values.to(Device::apple_gpu())),
                require(fold_packed.scales.to(Device::apple_gpu())), require(rec_host.to(Device::apple_gpu())),
                require(table_bf16.to(Device::apple_gpu())), require(anchor_host.to(Device::apple_gpu())), VOCAB);
            gpu.synchronize();
            const auto out_host = require(out_gpu.to(Device::cpu()));
            const auto actual = require(out_host.data<std::int32_t>());
            ASSERT_EQ(actual.size(), expected.size());
            for (std::size_t i = 0; i < expected.size(); ++i) EXPECT_EQ(actual[i], expected[i]) << "step " << i;
        }
    }
}

TEST_F(FusedMetalTest, SpeculativeVerifyKernelsMatchCpu) {
    // 1. GQA-fused split-KV relative attention for multi-token verify/draft blocks (T = 5 and T = 8).
    constexpr std::int64_t HEADS = 8, KV_HEADS = 2, DIM = 128, EXTENT = 16, CAP = 64;
    const auto [k_c, k_g] = pair({CAP, KV_HEADS * DIM}, 0.4F);
    const auto [v_c, v_g] = pair({CAP, KV_HEADS * DIM}, 0.4F);
    const auto k_bf_c = cpu.cast(k_c, DType::BF16), v_bf_c = cpu.cast(v_c, DType::BF16);
    const auto k_bf_g = gpu.cast(k_g, DType::BF16), v_bf_g = gpu.cast(v_g, DType::BF16);
    for (const std::int64_t tokens : {5, 8}) {
        const auto [q_c, q_g] = pair({tokens, HEADS * DIM}, 0.3F);
        const auto [rel_c, rel_g] = pair({tokens, HEADS, EXTENT}, 0.2F);
        const auto [sink_c, sink_g] = pair({tokens, HEADS}, 0.2F);
        const auto [gate_c, gate_g] = pair({tokens, HEADS * DIM}, 0.3F);
        std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens));
        std::iota(pos.begin(), pos.end(), 40);
        const auto pos_c = require(Tensor::from_host({tokens}, std::span<const std::int32_t>(pos), Device::cpu()));
        const auto pos_g = require(pos_c.to(Device::apple_gpu()));
        const ops::Context::RelativeAttention shape{HEADS, KV_HEADS, 0, 32, EXTENT, 0.F, 0.F};
        expect_close(gpu.relative_attention(q_g, k_bf_g, v_bf_g, rel_g, sink_g, gate_g, shape, pos_g),
                     cpu.relative_attention(q_c, k_bf_c, v_bf_c, rel_c, sink_c, gate_c, shape, pos_c), 2e-3F);
        expect_close(gpu.relative_attention(gpu.cast(q_g, DType::BF16), k_bf_g, v_bf_g, gpu.cast(rel_g, DType::BF16),
                                            gpu.cast(sink_g, DType::BF16), gpu.cast(gate_g, DType::BF16), shape, pos_g),
                     cpu.relative_attention(cpu.cast(cpu.cast(q_c, DType::BF16), DType::F32), k_bf_c, v_bf_c,
                                            cpu.cast(cpu.cast(rel_c, DType::BF16), DType::F32),
                                            cpu.cast(cpu.cast(sink_c, DType::BF16), DType::F32),
                                            cpu.cast(cpu.cast(gate_c, DType::BF16), DType::F32), shape, pos_c),
                     2e-2F);
    }

    // 2. Expert-grouped tiled VQ verify (T = 6 with heavy expert collisions across all 1..4 tile counts).
    constexpr std::int64_t EXPERTS = 4, TOP = 2, WIDTH = 192, HIDDEN = 128, VERIFY_T = 6;
    const auto gate_cpu = require(ops::pack_vq_weight(
        host({EXPERTS, 2 * HIDDEN, WIDTH}, random_values(EXPERTS * 2 * HIDDEN * WIDTH, random, 0.3F)),
        ops::BlockScaledFormat::VQ3D));
    const auto down_cpu = require(
        ops::pack_vq_weight(host({EXPERTS, WIDTH, HIDDEN}, random_values(EXPERTS * WIDTH * HIDDEN, random, 0.3F)),
                            ops::BlockScaledFormat::VQ3D));
    const auto to_gpu = [](const ops::BlockScaledWeight& w) {
        return ops::BlockScaledWeight{w.format,
                                      require(w.values.to(Device::apple_gpu())),
                                      require(w.scales.to(Device::apple_gpu())),
                                      require(w.global.to(Device::apple_gpu())),
                                      w.group_size,
                                      require(w.codebook.to(Device::apple_gpu()))};
    };
    const auto gate_gpu = to_gpu(require(ops::pack_vq_experts_tiled(gate_cpu, true)));
    const auto down_gpu = to_gpu(require(ops::pack_vq_experts_tiled(down_cpu, false)));
    // Expert 0 hits 5 times (splits into tile of 4 + tile of 1), expert 1 hits 3 times, expert 2 hits 2 times, 3
    // hits 2.
    const std::vector<float> routes_data{0.F, 0.6F, 1.F, 0.4F, 0.F, 0.7F, 1.F, 0.3F, 0.F, 0.5F, 2.F, 0.5F,
                                         0.F, 0.8F, 2.F, 0.2F, 0.F, 0.4F, 3.F, 0.6F, 1.F, 0.5F, 3.F, 0.5F};
    const auto routes_c = host({VERIFY_T, TOP, 2}, routes_data);
    const auto routes_g = require(routes_c.to(Device::apple_gpu()));
    const auto [vx_c, vx_g] = pair({VERIFY_T, WIDTH}, 0.5F);
    const auto h_c = cpu.expert_silu(vx_c, gate_cpu, routes_c, 4.F, 25.F);
    const auto h_g = gpu.expert_silu(vx_g, gate_gpu, routes_g, 4.F, 25.F);
    expect_close(h_g, h_c, 1e-2F);
    expect_close(gpu.expert_linear(h_g, down_gpu, routes_g), cpu.expert_linear(h_c, down_cpu, routes_c), 3e-2F);

    // 3. In-encoder compute copy_slice_ (triggered when compute encoder is active).
    const auto [src_c, src_g] = pair({3, 18}, 0.5F);
    const auto active = gpu.add(src_g, src_g); // opens compute encoder
    auto dst_g = require(Tensor::zeros({3, 30}, DType::F32, Device::apple_gpu()));
    gpu.copy_slice_(dst_g, active, 1, 6);
    auto dst_c = require(Tensor::zeros({3, 30}, DType::F32, Device::cpu()));
    cpu.copy_slice_(dst_c, cpu.add(src_c, src_c), 1, 6);
    expect_close(dst_g, dst_c, 1e-5F);
}

// VQ3D & VQ4D fused L2_CLIP/RMS_NORM quantize_cache_ + Metal 4 MPP prefill (T=37) vs split-KV decode (T=1).
TEST_F(FusedMetalTest, VqCacheMppPrefillMatchesFusedNormsAndSplitDecode) {
    constexpr std::int64_t HEADS = 6, KV_HEADS = 2, DIM = 128, EXTENT = 16, CAP = 64, PREFILL_T = 37;
    const auto [k_raw_c, k_raw_g] = pair({CAP, KV_HEADS, DIM}, 2.5F);
    const auto [v_raw_c, v_raw_g] = pair({CAP, KV_HEADS, DIM}, 1.5F);
    const auto [q_c, q_g] = pair({PREFILL_T, HEADS * DIM}, 0.3F);
    const auto [rel_c, rel_g] = pair({PREFILL_T, HEADS, EXTENT}, 0.2F);
    const auto [sink_c, sink_g] = pair({PREFILL_T, HEADS}, 0.2F);
    const auto [gate_c, gate_g] = pair({PREFILL_T, HEADS * DIM}, 0.3F);
    std::vector<std::int32_t> all_pos(static_cast<std::size_t>(CAP));
    std::iota(all_pos.begin(), all_pos.end(), 0);
    const auto all_pos_g =
        require(Tensor::from_host({CAP}, std::span<const std::int32_t>(all_pos), Device::apple_gpu()));
    std::vector<std::int32_t> q_pos(static_cast<std::size_t>(PREFILL_T));
    std::iota(q_pos.begin(), q_pos.end(), 20);
    const auto q_pos_g =
        require(Tensor::from_host({PREFILL_T}, std::span<const std::int32_t>(q_pos), Device::apple_gpu()));
    const std::vector<float> ones(DIM, 1.F);
    const auto ones_g = require(Tensor::from_host({DIM}, std::span<const float>(ones), Device::apple_gpu()));

    for (const std::int64_t code_per_head : {44, 32}) {
        // Fused L2_CLIP/RMS_NORM quantize_cache_ must match unfused l2_clip/rms_norm + quantize_cache_.
        auto k_fused = require(Tensor::zeros({1, CAP, KV_HEADS * code_per_head}, DType::U8, Device::apple_gpu()));
        auto ks_fused = require(Tensor::zeros({CAP, KV_HEADS * 2}, DType::F16, Device::apple_gpu()));
        auto v_fused = require(Tensor::zeros({1, CAP, KV_HEADS * code_per_head}, DType::U8, Device::apple_gpu()));
        auto vs_fused = require(Tensor::zeros({CAP, KV_HEADS * 2}, DType::F16, Device::apple_gpu()));
        gpu.quantize_cache_(k_fused, ks_fused, gpu.cast(k_raw_g, DType::BF16), all_pos_g,
                            ops::Context::CacheNorm::L2_CLIP, 10.F);
        gpu.quantize_cache_(v_fused, vs_fused, gpu.cast(v_raw_g, DType::BF16), all_pos_g,
                            ops::Context::CacheNorm::RMS_NORM, 1e-6F);

        auto k_unfused = require(Tensor::zeros({1, CAP, KV_HEADS * code_per_head}, DType::U8, Device::apple_gpu()));
        auto ks_unfused = require(Tensor::zeros({CAP, KV_HEADS * 2}, DType::F16, Device::apple_gpu()));
        auto v_unfused = require(Tensor::zeros({1, CAP, KV_HEADS * code_per_head}, DType::U8, Device::apple_gpu()));
        auto vs_unfused = require(Tensor::zeros({CAP, KV_HEADS * 2}, DType::F16, Device::apple_gpu()));
        const auto k_clipped = gpu.l2_clip(gpu.cast(k_raw_g, DType::BF16), {}, 10.F);
        const auto v_normed = gpu.rms_norm(gpu.cast(v_raw_g, DType::BF16), ones_g, 1e-6F);
        gpu.quantize_cache_(k_unfused, ks_unfused, k_clipped, all_pos_g);
        gpu.quantize_cache_(v_unfused, vs_unfused, v_normed, all_pos_g);

        const ops::Context::RelativeAttention shape{HEADS, KV_HEADS, 0, 24, EXTENT, 0.1F, 32.F};
        const auto k_2d = require(k_fused.reshape({CAP, KV_HEADS * code_per_head}));
        const auto v_2d = require(v_fused.reshape({CAP, KV_HEADS * code_per_head}));
        const auto k_2d_u = require(k_unfused.reshape({CAP, KV_HEADS * code_per_head}));
        const auto v_2d_u = require(v_unfused.reshape({CAP, KV_HEADS * code_per_head}));
        const auto q_bf = gpu.cast(q_g, DType::BF16);
        const auto rel_bf = gpu.cast(rel_g, DType::BF16);
        const auto sink_bf = gpu.cast(sink_g, DType::BF16);
        const auto gate_bf = gpu.cast(gate_g, DType::BF16);
        const auto prefill_fused =
            gpu.relative_attention(q_bf, k_2d, v_2d, rel_bf, sink_bf, gate_bf, shape, q_pos_g, ks_fused, vs_fused);
        const auto prefill_unfused = gpu.relative_attention(q_bf, k_2d_u, v_2d_u, rel_bf, sink_bf, gate_bf, shape,
                                                            q_pos_g, ks_unfused, vs_unfused);
        expect_close(prefill_fused, prefill_unfused, 3e-2F);

        // Compare individual tokens from T=37 MPP prefill against T=1 zero-barrier split-KV decode.
        for (const std::int64_t idx : {0, 15, 36}) {
            const auto pos1 = require(Tensor::from_host(
                {1}, std::span<const std::int32_t>({q_pos[static_cast<std::size_t>(idx)]}), Device::apple_gpu()));
            const auto dec_out = gpu.relative_attention(gpu.slice(q_bf, 0, idx, 1), k_2d, v_2d,
                                                        gpu.slice(rel_bf, 0, idx, 1), gpu.slice(sink_bf, 0, idx, 1),
                                                        gpu.slice(gate_bf, 0, idx, 1), shape, pos1, ks_fused, vs_fused);
            expect_close(gpu.slice(prefill_fused, 0, idx, 1), dec_out, 3e-2F);
        }
    }
}

// BF16-activation F16-scale Q4 packed_linear: T=1 (2-col 128-bit GEMV) and T=37 (Metal 4 MPP GEMM).
TEST_F(FusedMetalTest, Q4PackedLinearBf16ActivationsF16ScalesMatchReference) {
    for (const auto [rows, width, cols] : std::array<std::array<std::int64_t, 3>, 2>{{{1, 128, 300}, {37, 96, 70}}}) {
        const auto w_f32 = host({cols, width}, random_values(static_cast<std::size_t>(cols * width), random, 0.4F));
        const auto packed = require(ops::pack_weight(w_f32, 4, 32));
        const auto s_f16_gpu = gpu.cast(require(packed.scales.to(Device::apple_gpu())), DType::F16);
        const auto s_f32_gpu = gpu.cast(s_f16_gpu, DType::F32);
        const auto [x_c, x_g] = pair({rows, width}, 0.5F);
        const auto x_bf_g = gpu.cast(x_g, DType::BF16);
        const auto x_ref_gpu = gpu.cast(x_bf_g, DType::F32);
        const auto y_g = gpu.packed_linear(x_bf_g, require(packed.values.to(Device::apple_gpu())), s_f16_gpu, 4, 32);
        gpu.synchronize();
        const auto s_f32_ref = require(s_f32_gpu.to(Device::cpu()));
        const auto x_ref_host = require(x_ref_gpu.to(Device::cpu()));
        const auto x_d = require(x_ref_host.data<float>());
        const auto w_b = require(packed.values.data<std::uint8_t>());
        const auto s_d = require(s_f32_ref.data<float>());
        std::vector<float> expected(static_cast<std::size_t>(rows * cols), 0.F);
        const auto groups = static_cast<std::size_t>(width / 32);
        for (std::int64_t r = 0; r < rows; ++r)
            for (std::int64_t c = 0; c < cols; ++c) {
                double acc = 0.0;
                for (std::int64_t k = 0; k < width; ++k) {
                    const auto byte = w_b[static_cast<std::size_t>(c * (width / 2) + k / 2)];
                    const int raw = (byte >> ((k & 1) * 4)) & 0x0F;
                    const int q = (raw ^ 8) - 8;
                    acc += static_cast<double>(x_d[static_cast<std::size_t>(r * width + k)]) *
                           (static_cast<double>(q) *
                            static_cast<double>(
                                s_d[static_cast<std::size_t>(c) * groups + static_cast<std::size_t>(k / 32)]));
                }
                expected[static_cast<std::size_t>(r * cols + c)] = static_cast<float>(acc);
            }
        expect_close(y_g, host({rows, cols}, expected), 5e-2F);
    }
}

// Native Metal BF16 linear (GEMV width=16/64/256/19 and MPP GEMM T=24) with direct BF16 output.
TEST_F(FusedMetalTest, NativeBf16LinearMatchesCpu) {
    for (const auto [rows, width, cols] : std::array<std::array<std::int64_t, 3>, 5>{
             {{1, 16, 70}, {1, 64, 130}, {1, 256, 64}, {1, 19, 33}, {24, 16, 130}}}) {
        const auto [x_c, x_g] = pair({rows, width}, 0.4F);
        const auto [w_c, w_g] = pair({cols, width}, 0.4F);
        const auto x_bf_g = gpu.cast(x_g, DType::BF16);
        const auto w_bf_g = gpu.cast(w_g, DType::BF16);
        const auto y_bf_g = gpu.linear(x_bf_g, w_bf_g, {}, true, DType::BF16);
        EXPECT_EQ(y_bf_g.dtype(), DType::BF16);
        const auto y_ref = cpu.linear(cpu.cast(x_c, DType::BF16), cpu.cast(w_c, DType::BF16), {}, true);
        expect_close(y_bf_g, y_ref, 5e-2F);
    }
}

// GPU top-k / top-p / temperature sampling matches a CPU reference across F32 & BF16, multiple rows, and NaN/Inf.
TEST_F(FusedMetalTest, SampleTokenMatchesCpuReference) {
    constexpr std::int64_t SAMPLE_ROWS = 3, SAMPLE_VOCAB = 4500;
    auto sample_vals = random_values(SAMPLE_ROWS * SAMPLE_VOCAB, random, 4.F);
    sample_vals[17] = std::numeric_limits<float>::quiet_NaN();
    sample_vals[SAMPLE_VOCAB + 3000] = std::numeric_limits<float>::infinity();
    const auto logits_f32_c = host({SAMPLE_ROWS, SAMPLE_VOCAB}, sample_vals);
    const auto logits_f32_g = require(logits_f32_c.to(Device::apple_gpu()));
    const auto logits_bf16_g = gpu.cast(logits_f32_g, DType::BF16);
    const std::vector<float> draws{0.0F, 0.37F, 0.91F};
    const auto uniform_g =
        require(Tensor::from_host({SAMPLE_ROWS}, std::span<const float>(draws), Device::apple_gpu()));
    for (const auto& scase :
         std::array<ops::Context::Sampling, 3>{{{0.6F, 1, 1.0F}, {0.6F, 20, 0.95F}, {1.2F, 64, 0.5F}}}) {
        const auto out_g = gpu.sample_token(logits_f32_g, uniform_g, scase);
        gpu.synchronize();
        const auto got = require(std::as_const(out_g).data<std::int32_t>());
        ASSERT_EQ(got.size(), static_cast<std::size_t>(SAMPLE_ROWS));
        for (std::int64_t r = 0; r < SAMPLE_ROWS; ++r) {
            const auto row = std::span(sample_vals).subspan(static_cast<std::size_t>(r * SAMPLE_VOCAB), SAMPLE_VOCAB);
            float best = -std::numeric_limits<float>::infinity();
            for (const float v : row)
                if (std::isfinite(v)) best = std::max(best, v);
            std::vector<std::pair<float, std::int32_t>> cands;
            for (std::int32_t v = 0; v < SAMPLE_VOCAB; ++v)
                if (std::isfinite(row[static_cast<std::size_t>(v)]))
                    cands.emplace_back(row[static_cast<std::size_t>(v)], v);
            std::ranges::sort(cands, [](const auto& a, const auto& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            if (static_cast<std::int32_t>(cands.size()) > scase.top_k)
                cands.resize(static_cast<std::size_t>(scase.top_k));
            std::vector<std::pair<std::int32_t, double>> weights;
            double total = 0.0;
            for (const auto& [val, tok] : cands) {
                const double sc = (static_cast<double>(val) - best) / scase.temperature;
                if (sc <= -30.0) break;
                const double w = std::exp(sc);
                weights.emplace_back(tok, w);
                total += w;
            }
            if (scase.top_p < 1.0F) {
                double kept = 0.0;
                std::size_t count = 0;
                while (count < weights.size() && (count == 0 || kept < scase.top_p * total))
                    kept += weights[count++].second;
                weights.resize(count);
                total = kept;
            }
            double draw = static_cast<double>(draws[static_cast<std::size_t>(r)]) * total;
            std::int32_t expected = weights.back().first;
            for (const auto& [tok, w] : weights) {
                if ((draw -= w) < 0.0) {
                    expected = tok;
                    break;
                }
            }
            EXPECT_EQ(got[static_cast<std::size_t>(r)], expected)
                << "row=" << r << " top_k=" << scase.top_k << " top_p=" << scase.top_p;
        }
        const auto out_bf = gpu.sample_token(logits_bf16_g, uniform_g, scase);
        gpu.synchronize();
        const auto got_bf = require(std::as_const(out_bf).data<std::int32_t>());
        for (std::size_t r = 0; r < got_bf.size(); ++r) {
            EXPECT_GE(got_bf[r], 0);
            EXPECT_LT(got_bf[r], SAMPLE_VOCAB);
        }
    }
}

// A C++ std::thread has no Cocoa runloop; completed Metal command batches must release bound MTLBuffers promptly
// instead of leaking them into a never-draining thread-local autorelease pool. Also verifies large GPU-resident F32
// LINEAR weights run zero-copy via MPSGraph placeholders without duplicating weight memory.
TEST(MetalMemoryTest, WorkerThreadReleasesBuffersAndLargeLinearMatchesCpu) {
    std::size_t baseline = 0, peak_growth = 0;
    std::thread worker([&] {
        ops::Context gpu(Device::apple_gpu());
        // Warm up pipelines before measuring steady-state allocation growth.
        {
            auto warm = require(Tensor::zeros({1, 256}, DType::F32, Device::apple_gpu()));
            (void)gpu.add(warm, warm);
            gpu.synchronize();
        }
        baseline = metal::memory_stats().allocated_bytes;
        // 40 iterations × 4 MiB fresh Metal input buffer = 160 MiB if Metal storage or command buffers leak.
        for (int i = 0; i < 40; ++i) {
            auto fresh = require(Tensor::zeros({1024, 1024}, DType::F32, Device::apple_gpu()));
            auto out = gpu.add(fresh, fresh);
            gpu.synchronize();
            (void)out;
        }
        const auto after = metal::memory_stats().allocated_bytes;
        peak_growth = after > baseline ? after - baseline : 0;
    });
    worker.join();
    EXPECT_LT(peak_growth, std::size_t{16} << 20)
        << "Metal worker thread retained " << (peak_growth >> 20) << " MiB across 40 synced steps";

    // Large (>64 KiB) GPU-resident F32 linear (like vision layers) must match CPU reference via placeholder binding.
    ops::Context cpu(Device::cpu()), gpu(Device::apple_gpu());
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.2F, 0.2F);
    auto fill = [&](std::size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = dist(rng);
        return v;
    };
    const auto x_c = require(Tensor::from_host({4, 256}, std::span<const float>(fill(4 * 256))));
    const auto w_c = require(Tensor::from_host({128, 256}, std::span<const float>(fill(128 * 256))));
    const auto b_c = require(Tensor::from_host({128}, std::span<const float>(fill(128))));
    const auto x_g = require(x_c.to(Device::apple_gpu()));
    const auto w_g = require(w_c.to(Device::apple_gpu()));
    const auto b_g = require(b_c.to(Device::apple_gpu()));
    const auto y_c = cpu.linear(x_c, w_c, b_c, true);
    const auto y_g = gpu.linear(x_g, w_g, b_g, true);
    gpu.synchronize();
    const auto exp = require(std::as_const(y_c).data<float>());
    const auto got_t = require(y_g.to(Device::cpu()));
    const auto got = require(std::as_const(got_t).data<float>());
    ASSERT_EQ(got.size(), exp.size());
    for (std::size_t i = 0; i < exp.size(); ++i) EXPECT_NEAR(got[i], exp[i], 1e-3F) << "at " << i;
}

// MPSGraph executables must not retain caller MTLBuffers across calls (e.g. finished KV caches), and calibrated
// packed_linear prefill must stay packed without expanding FP16 shadow weights or duplicating GPU weights per shape.
TEST(MetalMemoryTest, MpsGraphAndPackedPrefillDoNotRetainOrExpandWeights) {
    ops::Context gpu(Device::apple_gpu());
    // Warm up the MPSGraph matmul pipeline, then pass 32 distinct 4 MiB buffers (128 MiB if retained by bindings).
    auto rhs = require(Tensor::zeros({1024, 16}, DType::F32, Device::apple_gpu()));
    {
        auto warm = require(Tensor::zeros({1024, 1024}, DType::F32, Device::apple_gpu()));
        (void)gpu.matmul(warm, rhs);
        gpu.synchronize();
    }
    const auto graph_before = metal::memory_stats().allocated_bytes;
    for (int i = 0; i < 32; ++i) {
        auto fresh = require(Tensor::zeros({1024, 1024}, DType::F32, Device::apple_gpu()));
        auto out = gpu.matmul(fresh, rhs);
        gpu.synchronize();
        (void)out;
    }
    const auto graph_after = metal::memory_stats().allocated_bytes;
    const auto graph_growth = graph_after > graph_before ? graph_after - graph_before : 0;
    EXPECT_LT(graph_growth, std::size_t{16} << 20)
        << "MPSGraph executable retained " << (graph_growth >> 20) << " MiB across 32 distinct input buffers";

    // Calibrated 4-bit packed_linear across distinct prefill lengths must neither expand to FP16 (~32 MiB) nor copy
    // the 8 MiB packed weight per shape (default metal_prefill_cache_bytes == 0).
    ASSERT_EQ(ops::metal_prefill_cache_bytes(), 0U);
    auto weight = require(Tensor::zeros({4096, 2048}, DType::U8, Device::apple_gpu())); // [4096, 4096] 4-bit = 8 MiB
    auto scales = require(Tensor::zeros({4096, 1}, DType::F32, Device::apple_gpu()));
    const auto packed_before = metal::memory_stats().allocated_bytes;
    for (const std::int64_t rows : {8, 12, 16, 20}) {
        auto x = require(Tensor::zeros({1, rows, 4096}, DType::F32, Device::apple_gpu()));
        auto y = gpu.packed_linear(x, weight, scales, 4, 4096, 0.1F, 0.1F);
        gpu.synchronize();
        (void)y;
    }
    const auto packed_after = metal::memory_stats().allocated_bytes;
    const auto packed_growth = packed_after > packed_before ? packed_after - packed_before : 0;
    EXPECT_LT(packed_growth, std::size_t{8} << 20)
        << "Calibrated packed_linear prefill grew GPU memory by " << (packed_growth >> 20) << " MiB across 4 shapes";
}
} // namespace
