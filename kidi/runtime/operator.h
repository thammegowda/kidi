#pragma once
#include <algorithm>
#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <utility>
#include <string_view>
#include <vector>
#include <initializer_list>
#include "kidi/tensor/tensor.h"
#include "kidi/tensor/arena.h"
#include "kidi/ops/quantization.h"

namespace kidi::graph {
class Compiler;
}

namespace kidi::runtime {
/// Borrowed operands, either a contiguous tensor span or a list of tensor addresses.
class TensorInputs {
public:
    TensorInputs(std::span<const tensor::Tensor> inputs) : contiguous_(inputs.data()), size_(inputs.size()) {}
    TensorInputs(std::initializer_list<const tensor::Tensor*> inputs) : indirect_(inputs), size_(inputs.size()) {}
    template <std::size_t Size>
    TensorInputs(const std::array<tensor::Tensor, Size>& inputs)
        : TensorInputs(std::span<const tensor::Tensor>(inputs)) {}
    TensorInputs(const std::vector<tensor::Tensor>& inputs) : TensorInputs(std::span<const tensor::Tensor>(inputs)) {}
    auto operator[](std::size_t index) const -> const tensor::Tensor& {
        return indirect_.size() != 0 ? *indirect_.begin()[index] : contiguous_[index];
    }
    auto front() const -> const tensor::Tensor& { return (*this)[0]; }
    auto back() const -> const tensor::Tensor& { return (*this)[size_ - 1]; }
    auto size() const noexcept -> std::size_t { return size_; }
    auto first(std::size_t count) const -> TensorInputs {
        auto result = *this;
        result.size_ = count;
        return result;
    }

private:
    const tensor::Tensor* contiguous_ = nullptr;
    std::initializer_list<const tensor::Tensor*> indirect_;
    std::size_t size_;
};

enum class Operation {
    ADD,
    MULTIPLY,
    CAST,
    MATMUL,
    LINEAR,
    QUANTIZED_LINEAR,
    GELU,
    LAYER_NORM,
    SOFTMAX,
    LOG_SOFTMAX,
    TRANSPOSE,
    SLICE,
    GATHER,
    CONCAT,
    SCATTER,
    ATTENTION,
    RESIDUAL_NORM,
    RMS_NORM,
    TANH,
    ROTARY,
    PACKED_LINEAR,
    RMS_NORM_RESIDUAL,
    STATIC_ROUND,
    GREEDY_TOKEN,
    RMS_ROTARY,
    GELU_MULTIPLY,
    SILU_MULTIPLY,
    SILU_GATE,
    EMBEDDING,
    GATED_FEED_FORWARD,
    DIFFUSION_CANDIDATES,
    DIFFUSION_UPDATE,
    EMBEDDING_SUM,
    CONV1D,
    SNAKE_CONV1D,
    SNAKE_QUANTIZED_LINEAR,
    CONV_TRANSPOSE_FOLD,
    SNAKE,
    GELU_GATE,
    RESIDUAL_MIX,
    SHORT_CONVOLUTION,
    L2_CLIP,
    RELATIVE_ATTENTION,
    DEQUANTIZE_EXPERTS,
    BLOCK_SCALED_LINEAR,
    ROUTE_EXPERTS,
    EXPERT_LINEAR,
    SCATTER_KV,
    QUANTIZE_CACHE,
    BLEND_PROLOGUE,
    BLEND_EPILOGUE,
    SIGMOID_MULTIPLY,
    CAUSAL_CONVOLUTION,
    GATED_DELTA_RULE,
    STREAM_NORM,
    STREAM_MIX,
    STREAM_ADD,
    NGRAM_LOOKUP,
    NGRAM_GATE,
    RMS_NORM_SIGMOID_GATE,
    MARKOV_DRAFT,
    SAMPLE_TOKEN
};
struct BlockwiseQuantizationSpec {
    std::span<const float> scales;
    std::span<const std::int32_t> zero_points;
    std::size_t block_size = 0;
};
struct OperatorSpec {
    Operation operation;
    std::span<const std::int64_t> attributes;
    tensor::DType dtype = tensor::DType::F32;
    float epsilon = 0;
    bool dynamic_parameters = false;
    bool packed_prefill = false;
    bool vector_projection = false; // Preserve per-row decode arithmetic in projections and CPU attention.
    std::array<BlockwiseQuantizationSpec, 2> quantization;
};

struct AllocationStats {
    std::uint64_t count = 0;
    std::uint64_t bytes = 0;
};

class Operator {
public:
    virtual ~Operator() = default;
    virtual auto run(TensorInputs inputs) -> tensor::Tensor = 0;
    virtual auto run_(TensorInputs inputs, tensor::Tensor& destination) -> tensor::Tensor = 0;
    virtual auto run_pair(TensorInputs inputs) -> std::array<tensor::Tensor, 2> {
        return {tensor::Tensor{}, run(inputs)};
    }
    /// Writes into caller-owned outputs with the prepared shapes; `run_pair` order for paired results.
    /// Used to replay captured steps without allocating.
    virtual auto run_into(TensorInputs inputs, std::span<tensor::Tensor> outputs) -> void;
    virtual auto allocations() const -> AllocationStats { return {}; }
    virtual auto release_workspaces() -> void {}
};
class OperatorBackend {
public:
    virtual ~OperatorBackend() = default;
    virtual auto prepare(const OperatorSpec&, TensorInputs) -> std::unique_ptr<Operator> = 0;
    virtual auto synchronize() -> void = 0;
    virtual auto release_cached_buffers() -> void {}
    virtual auto configure_cache(const std::filesystem::path&, const std::filesystem::path&) -> void {}
    virtual auto activation_dtype(tensor::DType) const noexcept -> tensor::DType { return tensor::DType::F32; }
    /// True when every prepared operator implements `run_into`, so captured steps can replay.
    virtual auto supports_replay() const noexcept -> bool { return false; }
    virtual auto graph_compiler() -> std::shared_ptr<graph::Compiler> { return {}; }
    virtual auto stage_inputs(std::span<const tensor::Tensor> inputs, tensor::Device device)
        -> std::vector<tensor::Tensor>;
    virtual auto device_address(const tensor::Tensor&) const noexcept -> std::uint64_t { return 0; }
    /// Device-side ops::pack_weight with identical results, as (values, scales) on the backend device; nullopt when
    /// the backend has no packer and the caller should pack on the host.
    virtual auto pack_weight(const tensor::Tensor&, std::int32_t /*bits*/, std::int32_t /*group_size*/)
        -> std::optional<std::pair<tensor::Tensor, tensor::Tensor>> {
        return std::nullopt;
    }
    virtual auto pack_asymmetric_int4(const tensor::Tensor&, std::int32_t)
        -> std::optional<ops::PackedWeight> { return std::nullopt; }
    virtual auto pack_nvfp4(const tensor::Tensor&, float)
        -> std::optional<ops::BlockScaledWeight> { return std::nullopt; }
    virtual auto copy_slice_(tensor::Tensor& destination, const tensor::Tensor& source, std::size_t outer,
                             std::size_t source_bytes, std::size_t destination_bytes, std::size_t offset_bytes)
        -> void = 0;
};
class OutputPool {
public:
    explicit OutputPool(tensor::Arena* arena = nullptr) : arena_(arena) { buffers_.reserve(32); }
    auto acquire(std::span<const std::int64_t> shape, tensor::DType dtype, tensor::Device device) -> tensor::Tensor;
    auto allocations() const -> AllocationStats { return allocations_; }
    auto clear() -> void { buffers_.clear(); }

private:
    tensor::Arena* arena_;
    std::vector<tensor::Tensor> buffers_;
    AllocationStats allocations_;
};
auto cpu_operators() -> std::unique_ptr<OperatorBackend>;
auto cuda_operators(tensor::Device device) -> std::unique_ptr<OperatorBackend>;
auto metal_operators() -> std::unique_ptr<OperatorBackend>;
auto web_gpu_operators() -> std::unique_ptr<OperatorBackend>;
auto vulkan_operators() -> std::unique_ptr<OperatorBackend>;
auto operation_name(Operation operation) -> std::string_view;

} // namespace kidi::runtime