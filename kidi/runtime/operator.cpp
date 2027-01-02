#include "kidi/runtime/operator.h"

#include <algorithm>
#include <array>

#include "kidi/ops/context.h"

namespace kidi::runtime {

auto OperatorBackend::stage_inputs(std::span<const tensor::Tensor> inputs, tensor::Device device)
    -> std::vector<tensor::Tensor> {
    std::vector<tensor::Tensor> staged;
    staged.reserve(inputs.size());
    for (const auto& input : inputs) staged.push_back(ops::require(input.to(device)));
    return staged;
}

auto Operator::run_into(TensorInputs, std::span<tensor::Tensor>) -> void {
    throw ops::Failure({ErrorCode::UNSUPPORTED, "this backend cannot replay captured steps"});
}
auto operation_name(Operation operation) -> std::string_view {
    constexpr std::array names{"add",
                               "multiply",
                               "cast",
                               "matmul",
                               "linear",
                               "quantized_linear",
                               "gelu",
                               "layer_norm",
                               "softmax",
                               "log_softmax",
                               "transpose",
                               "slice",
                               "gather",
                               "concat",
                               "scatter",
                               "attention",
                               "residual_norm",
                               "rms_norm",
                               "tanh",
                               "rotary",
                               "packed_linear",
                               "rms_norm_residual",
                               "static_round",
                               "greedy_token",
                               "rms_rotary",
                               "gelu_multiply",
                               "silu_multiply",
                               "silu_gate",
                               "embedding",
                               "gated_feed_forward",
                               "diffusion_candidates",
                               "diffusion_update",
                               "embedding_sum",
                               "conv1d",
                               "snake_conv1d",
                               "snake_quantized_linear",
                               "conv_transpose_fold",
                               "snake",
                               "gelu_gate",
                               "residual_mix",
                               "short_convolution",
                               "l2_clip",
                               "relative_attention",
                               "dequantize_experts",
                               "block_scaled_linear",
                               "route_experts",
                               "expert_linear",
                               "scatter_kv",
                               "quantize_cache",
                               "blend_prologue",
                               "blend_epilogue",
                               "sigmoid_multiply",
                               "causal_convolution",
                               "gated_delta_rule",
                               "stream_norm",
                               "stream_mix",
                               "stream_add",
                               "ngram_lookup",
                               "ngram_gate",
                               "rms_norm_sigmoid_gate",
                               "markov_draft",
                               "sample_token"};
    return names.at(static_cast<std::size_t>(operation));
}

auto OutputPool::acquire(std::span<const std::int64_t> shape, tensor::DType dtype, tensor::Device device)
    -> tensor::Tensor {
    std::size_t elements = 1;
    for (const auto extent : shape) elements *= static_cast<std::size_t>(extent);
    const auto needed_bytes = elements * tensor::element_size(dtype);
    // Cap reuse ratio so a huge free buffer (e.g. full-vocab logits) is not hijacked by a tiny scalar/norm tensor.
    const auto max_bytes = std::max<std::size_t>(needed_bytes * 4, 4096);
    const tensor::Tensor* best = nullptr;
    for (const auto& buffer : buffers_) {
        if (!buffer.owns_unique_storage() || buffer.device() != device) continue;
        const auto capacity = buffer.nbytes();
        if (capacity < needed_bytes || capacity > max_bytes) continue;
        if (!best || capacity < best->nbytes()) best = &buffer;
    }
    if (best) return ops::require(best->view_as(shape, dtype));
    auto output = ops::require(arena_ ? arena_->allocate(shape, dtype)
                                      : tensor::Tensor::empty({shape.begin(), shape.end()}, dtype, device));
    ++allocations_.count;
    allocations_.bytes += output.nbytes();
    buffers_.push_back(output);
    return output;
}

} // namespace kidi::runtime