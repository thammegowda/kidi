#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace kidi::cuda {

enum class Type { BOOL, U8, I8, U16, I16, U32, I32, U64, I64, F16, BF16, F32, F64, E4M3, E5M2 };
enum class Op {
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
    RMS_NORM_SIGMOID_GATE
};

// Optional work a PACKED_LINEAR applies to its input inside the activation quantization (attributes[3]).
enum class ProjectionPrologue { NONE, RMS_NORM, GELU_GATE };

struct Tensor {
    void* data = nullptr;
    Type type = Type::F32;
    int rank = 0;
    std::array<std::int64_t, 8> shape{};
    int device = 0;
    std::size_t elements() const;
};

class ProjectionCache;
std::shared_ptr<ProjectionCache> make_projection_cache();

/// Most operands one operation takes: INT8 relative attention reads a query, key and value caches, relative logits,
/// sinks, gates, positions and the two cache scales.
inline constexpr int MAX_INPUTS = 10;

struct Descriptor {
    Op operation = Op::ADD;
    std::array<Tensor, MAX_INPUTS> inputs{};
    int input_count = 0;
    Tensor output;
    std::array<std::int64_t, 32> attributes{};
    int attribute_count = 0;
    float epsilon = 0;
    bool reference_projection = false;
    bool reference_attention = false;
    bool immutable_weights = false;
    std::shared_ptr<ProjectionCache> projection_cache;
};

int device_count() noexcept;
int current_device();
bool available(int device = 0) noexcept;
std::string device_name(int device = 0);
std::size_t free_bytes(int device = 0) noexcept;
void* allocate(std::size_t bytes, int device = 0);
void release(void* pointer) noexcept;
void copy_to_device(void* destination, const void* source, std::size_t bytes, int device = 0);
struct HostToDeviceCopy {
    void* destination;
    const void* source;
    std::size_t bytes;
};
void copy_batch_to_device(const HostToDeviceCopy* copies, std::size_t count, int device = 0);
void copy_to_host(void* destination, const void* source, std::size_t bytes, int device = 0);
void copy_device(void* destination, const void* source, std::size_t bytes, int device = 0);
void copy_device_batch(void* const* destinations, const void* const* sources, const std::size_t* bytes,
                       std::size_t count, int device = 0);
void clear(void* pointer, std::size_t bytes, int device = 0);
void synchronize(int device = 0);
/// Quantizes a row-major [rows, width] F32, BF16 or F16 weight exactly like ops::pack_weight: symmetric codes per
/// `group` columns (4-bit picks the MSE-best of nine clipped scales), packed low bits first. Returns false on a
/// non-finite weight or a scale underflow.
bool pack_weight(const void* weight, Type type, std::int64_t rows, std::int64_t width, int bits, int group,
                 std::uint8_t* values, float* scales, int device = 0);
bool pack_asymmetric_int4(const void* weight, Type type, std::int64_t rows, std::int64_t width, int group,
                          std::uint8_t* values, std::uint8_t* scales, std::uint8_t* zeros, float* global,
                          int device = 0);
bool pack_nvfp4(const void* weight, Type type, std::int64_t rows, std::int64_t width, float global,
                std::uint8_t* values, std::uint8_t* scales, int device = 0);
/// Copies compressed-tensors offset-128 INT8 bytes to a device slice and converts them to signed bytes in place.
void copy_offset_int8(void* destination, const void* source, std::size_t bytes, int device = 0);
void start_profiler();
void stop_profiler();
/// Registers the 128-centroid VQ3D and VQ4D codebooks (four floats per centroid) read by VQ expert projections.
void set_vq_codebooks(const float (*vq3d)[4], const float (*vq4d)[4]);
std::size_t allocated_bytes(int device = -1) noexcept;
std::size_t peak_allocated_bytes(int device = -1) noexcept;

// A bound operand is read through its device-side slot; only scatter and single-query attention accept one.
struct TensorBinding {
    const void* data;
    std::size_t bytes;
    void* const* slot;
};

class BindingScope {
public:
    BindingScope(const TensorBinding* bindings, std::size_t count) noexcept;
    ~BindingScope();
    BindingScope(const BindingScope&) = delete;
    BindingScope& operator=(const BindingScope&) = delete;

private:
    const TensorBinding* previous_;
    std::size_t previous_count_;
};

class StreamScope {
public:
    explicit StreamScope(void* stream) noexcept;
    ~StreamScope();
    StreamScope(const StreamScope&) = delete;
    StreamScope& operator=(const StreamScope&) = delete;

private:
    void* previous_;
};

class Program {
public:
    explicit Program(Descriptor descriptor, int device = 0);
    ~Program();
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
    const Tensor& output() const;
    void run(const Tensor* inputs, int count, void* output, float* updated_streams = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace kidi::cuda