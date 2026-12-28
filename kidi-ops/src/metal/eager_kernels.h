#pragma once

#include "kidi/runtime/operator.h"
#include "metal/command_batch.h"

namespace kidi::metal {
auto encode_greedy_token(CommandBatch& batch, const tensor::Tensor& input, tensor::Tensor& scratch,
                         tensor::Tensor& output) -> Result<void>;
auto encode_sample_token(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor& uniform,
                         tensor::Tensor& scratch, tensor::Tensor& output, float temperature, std::uint32_t top_k,
                         float top_p) -> Result<void>;
auto encode_markov_draft(CommandBatch& batch, runtime::TensorInputs inputs, tensor::Tensor& state_latent,
                         tensor::Tensor& partials, tensor::Tensor& output, std::int64_t vocabulary) -> Result<void>;
auto encode_quantize_int8(CommandBatch& batch, float scale, const tensor::Tensor& input, tensor::Tensor& output)
    -> Result<void>;
auto encode_quantize_cache_i8(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor& positions,
                              tensor::Tensor& cache, tensor::Tensor& scales,
                              std::span<const std::int64_t> attributes = {}) -> Result<void>;
auto encode_eager(CommandBatch& batch, runtime::Operation operation, float epsilon, runtime::TensorInputs inputs,
                  tensor::Tensor& output, std::span<const std::int64_t> attributes = {}) -> Result<void>;
/// Inkling-style fused operators (expert routing, residual mix, short convolution, L2 clip, relative attention and
/// blend prologue/epilogue) over F32 operands, with the same attributes as the CUDA kernels.
auto encode_fused(CommandBatch& batch, runtime::Operation operation, std::span<const std::int64_t> attributes,
                  float epsilon, runtime::TensorInputs inputs, tensor::Tensor& output,
                  tensor::Tensor* scratch = nullptr) -> Result<void>;
auto encode_audio_unfold(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor* alpha,
                         tensor::Tensor& output, std::int32_t kernel, std::int32_t stride, std::int32_t padding,
                         std::int32_t dilation) -> Result<void>;
auto encode_snake(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor& alpha, tensor::Tensor& output)
    -> Result<void>;
auto encode_conv_transpose_fold(CommandBatch& batch, const tensor::Tensor& projected, const tensor::Tensor& bias,
                                tensor::Tensor& output, std::int32_t kernel, std::int32_t stride, std::int32_t padding,
                                std::int32_t dilation) -> Result<void>;
} // namespace kidi::metal