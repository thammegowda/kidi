#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include "kidi/tensor/tensor.h"
#include "kidi/runtime/operator.h"
#include "metal/command_batch.h"
#include "metal/geometry.h"

namespace kidi::metal {
auto encode_expand_packed_weight(CommandBatch& batch, const tensor::Tensor& weight, const tensor::Tensor& scales,
                                 tensor::Tensor& output, std::int32_t bits, std::int32_t group_size) -> Result<void>;
/// Operand shape of a packed-weight linear projection, used to pick its Metal kernel.
struct PackedLinearShape {
    std::uint32_t rows, columns, width;
    tensor::DType input, output;
    std::int32_t bits, group_size;
    bool scale_f16, vector_projection;
};
/// Name of the kernel encode_packed_linear dispatches for `shape`; empty when no kernel supports it.
auto packed_linear_kernel(const PackedLinearShape& shape, bool mpp_available) -> std::string_view;
auto encode_packed_linear(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor& weight,
                          const tensor::Tensor& scales, tensor::Tensor& output, std::int32_t bits,
                          std::int32_t group_size, float input_scale = 0.F, float output_scale = 0.F,
                          bool vector_projection = false) -> Result<void>;
/// Adds the affine zero-point term of a packed projection to its F32 `output`, then applies the row factors `global`
/// of U8 scales, if any. `sums` is F32 [rows, groups] scratch.
auto encode_packed_zero_points(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor& zeros,
                               const tensor::Tensor& scales, const tensor::Tensor& global, tensor::Tensor& sums,
                               tensor::Tensor& output, std::int32_t group_size) -> Result<void>;
auto encode_bf16_linear(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor& weight,
                        tensor::Tensor& output) -> Result<void>;
auto encode_packed_gate_up(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor& weight,
                           const tensor::Tensor& scales, tensor::Tensor& output, float input_scale, float output_scale,
                           float hidden_scale) -> Result<void>;
/// Registers a checkpoint VQ3D/VQ4D codebook (F32 [128, 4]) and returns the ID to pass to encode_vq_experts.
auto vq_codebook(std::int32_t dim, const float (*table)[4]) -> Result<std::uint32_t>;
/// Scratch words for interleaved VQ prefill, or zero for the GEMV path.
auto vq_expert_route_words(std::size_t tokens, std::size_t top, std::size_t experts) -> std::int64_t;
/// VQ3D/VQ4D routed MoE projection (`gated=true` computes softcapped SiLU(gate)*up*route_weight;
/// `gated=false` computes and sums across routed experts in rotated space before a single output Hadamard).
auto encode_vq_experts(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor& values,
                       const tensor::Tensor& scales, const tensor::Tensor& global, const tensor::Tensor& routes,
                       tensor::Tensor& x_rot_scratch, tensor::Tensor& interleaved, tensor::Tensor& pair_scratch,
                       tensor::Tensor& route_scratch, tensor::Tensor& output, std::int32_t dim, std::uint32_t codebook,
                       bool gated, float gate_cap, float up_cap) -> Result<void>;
/// Quantizes 128-dim KV heads into Hadamard-rotated VQ3D/VQ4D U8 codes and F16/F32 scales.
auto encode_quantize_cache_vq(CommandBatch& batch, const tensor::Tensor& input, const tensor::Tensor& positions,
                              tensor::Tensor& cache, tensor::Tensor& scales,
                              std::span<const std::int64_t> attributes = {}) -> Result<void>;
/// Relative attention over Hadamard-rotated VQ3D/VQ4D U8 KV caches (width == 128) when Metal 4 MPP does not apply:
/// 16-way split-KV decode for 1..15 tokens, otherwise the per-token kernel.
auto encode_relative_attention_vq(CommandBatch& batch, std::span<const std::int64_t> attributes,
                                  runtime::TensorInputs inputs, tensor::Tensor& output, tensor::Tensor* scratch)
    -> Result<void>;
/// Kernel arguments for RELATIVE_ATTENTION operands (query, key, value, rel, sink, gate[, positions][, k/v scales]).
auto relative_attention_geometry(std::span<const std::int64_t> attributes, runtime::TensorInputs inputs)
    -> RelativeAttentionGeometry;
/// Metal 4 Flash-style tiled relative attention (head width 128, tokens >= 16); returns false when it does not
/// apply (fewer tokens, other widths, no Metal 4) so callers fall back to the Metal 3 kernels.
auto encode_relative_attention_mpp(CommandBatch& batch, std::span<const std::int64_t> attributes,
                                   runtime::TensorInputs inputs, tensor::Tensor& output) -> Result<bool>;
auto encode_attention_i8_mpp(CommandBatch& batch, const AttentionI8Geometry& geometry, runtime::TensorInputs inputs,
                             tensor::Tensor& output) -> Result<bool>;
auto supports_mpp() -> bool;

class QuantizedLinear {
public:
    QuantizedLinear(QuantizedLinear&&) noexcept;
    auto operator=(QuantizedLinear&&) noexcept -> QuantizedLinear&;
    ~QuantizedLinear();
    static auto create(const tensor::Tensor& weights, const tensor::Tensor& scales, const tensor::Tensor& bias)
        -> Result<QuantizedLinear>;
    auto prepare(const tensor::Tensor& input) -> Result<void>;
    auto encode(CommandBatch& batch, const tensor::Tensor& input, tensor::Tensor& output) -> Result<void>;
    auto run(const tensor::Tensor& input, tensor::Tensor& output) -> Result<void>;

private:
    struct Impl;
    explicit QuantizedLinear(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};
} // namespace kidi::metal