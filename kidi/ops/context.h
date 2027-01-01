#pragma once

#include <filesystem>
#include <memory>
#include <array>
#include <functional>
#include <stdexcept>
#include <string_view>
#include "kidi/core/precision.h"
#include "kidi/ops/quantization.h"
#include "kidi/tensor/tensor.h"

namespace kidi::graph {
class Compiler;
}

namespace kidi::ops {
enum class TokenOutput { HOST, DEVICE };
class DecodeScope {
public:
    explicit DecodeScope(bool enabled);
    DecodeScope(bool attention, bool projections);
    ~DecodeScope();
    DecodeScope(const DecodeScope&) = delete;
    auto operator=(const DecodeScope&) -> DecodeScope& = delete;

private:
    bool previous_attention_, previous_projections_;
};
/// Attaches `compiler` to CPU contexts constructed on this thread while the scope is alive, so their captured
/// steps run on an accelerator. Scopes nest and restore the previous compiler.
class StepCompilerScope {
public:
    explicit StepCompilerScope(std::shared_ptr<graph::Compiler> compiler);
    ~StepCompilerScope();
    StepCompilerScope(const StepCompilerScope&) = delete;
    auto operator=(const StepCompilerScope&) -> StepCompilerScope& = delete;

private:
    std::shared_ptr<graph::Compiler> previous_;
};
/// Contexts constructed on this thread while the scope is alive run captured steps eagerly, even with an attached
/// step compiler; tests use them as the reference for replayed steps.
class EagerScope {
public:
    EagerScope();
    ~EagerScope();
    EagerScope(const EagerScope&) = delete;
    auto operator=(const EagerScope&) -> EagerScope& = delete;

private:
    bool previous_;
};
using tensor::Tensor;

struct BlockwiseQuantization {
    std::vector<float> scales;
    std::vector<std::int32_t> zero_points;
    std::size_t block_size = 0;
    /// Per-position F32 group scales [capacity, key_heads * groups_per_head] for dynamically quantized KV caches;
    /// CUDA batched decode uses U64 [requests] tables of those scale buffers.
    Tensor dynamic_scales;
};

/// Work applied to a projection's input before it is quantized. CUDA prefill fuses it into the projection's
/// activation quantization; other paths run it as a separate operation first.
struct ProjectionPrologue {
    enum class Kind { NONE, RMS_NORM, GELU_GATE };
    Kind kind = Kind::NONE;
    const Tensor* scale = nullptr; ///< RMS-norm weight.
    float epsilon = 0;             ///< RMS-norm epsilon.
};

/// Execution mode for the current call; public operations scope and restore it.
extern thread_local bool is_inplace;

class Failure : public std::runtime_error {
public:
    explicit Failure(Error error) : std::runtime_error(error.message), error_(std::move(error)) {}
    auto error() const noexcept -> const Error& { return error_; }

private:
    Error error_;
};

template <typename Type>
auto require(Result<Type> result) -> Type {
    if (!result) throw Failure(std::move(result.error()));
    return std::move(*result);
}
inline auto require(Result<void> result) -> void {
    if (!result) throw Failure(std::move(result.error()));
}

/// Operator profiling for developer tools; profiles print to stderr. HOST times operators as dispatched, SYNC also
/// waits for each operator, and CUDA adds GRAPH (captured-step phases) and EVENTS (per-node captured-step events).
enum class ProfileMode : std::uint8_t { OFF, HOST, SYNC, GRAPH, EVENTS };
struct ProfileOptions {
    ProfileMode mode = ProfileMode::OFF;
    std::size_t skip_requests = 0;   ///< Leading requests, such as warm-ups, excluded from HOST and SYNC profiles.
    bool log_graph_captures = false; ///< Reports each CUDA graph capture on stderr.
};
/// Process-wide; set before creating contexts.
auto set_profile_options(ProfileOptions options) -> void;
auto profile_options() -> ProfileOptions;
auto parse_profile_mode(std::string_view name) -> std::optional<ProfileMode>;
/// Upper bound on expanded FP16 weights Metal keeps for faster prefill (default: unlimited). Process-wide; set
/// before creating contexts. Projections beyond the bound use the slower packed path.
auto set_metal_prefill_cache_bytes(std::size_t bytes) -> void;
auto metal_prefill_cache_bytes() -> std::size_t;

/// Eager tensor operations: func preserves inputs; func_ mutates and returns the first tensor.
/// In-place calls preserve shape, dtype, and storage. Synchronize before host reads on Metal.
class Context {
public:
    /// One fixed-shape step body: ordinary eager operations over `inputs`, returning the step outputs.
    using Step = std::function<std::vector<Tensor>(std::span<const Tensor> inputs)>;

    explicit Context(tensor::Device device = tensor::Device::cpu(), bool packed_prefill = false,
                     std::optional<bool> replay_enabled = std::nullopt,
                     tensor::DType parameter_dtype = tensor::DType::F32);
    ~Context();
    Context(Context&&) noexcept;
    auto operator=(Context&&) noexcept -> Context&;
    Context(const Context&) = delete;
    auto operator=(const Context&) -> Context& = delete;
    auto device() const noexcept -> tensor::Device;
    auto activation_dtype() const noexcept -> tensor::DType;
    auto stage_inputs(std::span<const Tensor> inputs) -> std::vector<Tensor>;
    auto execution() const -> std::string;
    auto synchronize() -> void;
    auto preparation_ns() const noexcept -> std::uint64_t;
    auto configure_cache(const std::filesystem::path& directory, const std::filesystem::path& source) -> void;
    auto set_precision(core::InferencePrecision precision) noexcept -> void;
    auto precision() const noexcept -> core::InferencePrecision;
    auto profile_phase(std::string_view phase) -> void;

    /// Runs `step`, normally capturing its operators twice to validate structure before replay.
    /// A step reads only `inputs`, parameters, and tensors whose storage stays fixed; values that change per call
    /// are written into `inputs` before calling. The two captures must match, which rejects host-computed
    /// temporaries and per-call operator arguments. Replay may rebind inputs of the same shape and dtype. Outputs
    /// belong to the captured step and are overwritten by the next call with the same key. Backends without replay,
    /// or `KIDI_REPLAY=0`, run `step` eagerly on every call. Trusted operator-only steps may disable validation.
    /// Keys starting with `prefill:` or `decode:` mark whole transformer steps: the NPU compiler lowers only those, and
    /// CUDA runs `prefill:` steps eagerly. Other keys should start with a prefix of their own.
    auto replay(std::string_view key, std::span<const Tensor> inputs, const Step& step, bool validate_structure = true)
        -> std::span<const Tensor>;
    auto replay_enabled() const noexcept -> bool;
    auto set_replay_capacity(std::size_t capacity) -> void;
    auto clear_replays() -> void;
    auto release_workspaces() -> void;
    /// Drops unreferenced output caches while retaining bounded prepared operators and captured graphs.
    auto trim_workspaces() -> void;
    /// Evicts captured steps whose key begins with `prefix`, for example completed prefill shapes before decode.
    auto clear_replays(std::string_view prefix) -> void;
    /// Name of the accelerator compiling captured steps, or empty when steps replay on this context's device.
    auto accelerator() const noexcept -> std::string_view;
    /// The attached step compiler, e.g. to keep it when a model re-creates its context.
    auto step_compiler() const noexcept -> std::shared_ptr<graph::Compiler>;
    /// Attention key extent for a captured step needing `required` keys from a cache of `capacity`.
    auto step_extent(std::size_t required, std::size_t capacity) const -> std::size_t;
    /// Whether captured steps may crop local-attention keys (each crop offset is a separate step shape).
    auto crop_local_attention() const noexcept -> bool;
    auto prefill_chunk_size(std::size_t requested) const -> std::size_t;
    auto prepare_linear_weights(const Tensor& weight, std::int32_t bits, std::int32_t group_size = 128,
                                bool packed_prefill = true, bool eager = false) -> void;
    /// ops::pack_weight with the result on this context's device; packs on the device when the backend can.
    auto pack_linear_weight(const Tensor& weight, std::int32_t bits, std::int32_t group_size) -> PackedWeight;
    auto pack_weight_format(const Tensor& weight, WeightFormat format, std::int32_t group_size = 128,
                            std::optional<float> global_scale = {}) -> QuantizedWeight;
    auto bind_packed_zero(const Tensor& scales, Tensor zeros) -> void;
    auto add(const Tensor& left, const Tensor& right) -> Tensor;
    auto add_(Tensor& left, const Tensor& right) -> Tensor&;
    auto multiply(const Tensor& left, const Tensor& right) -> Tensor;
    auto multiply_(Tensor& left, const Tensor& right) -> Tensor&;
    auto cast(const Tensor& input, tensor::DType dtype, float scale = 0) -> Tensor;
    auto matmul(const Tensor& left, const Tensor& right, bool transpose_right = false) -> Tensor;
    auto scaled_dot_product_attention(const Tensor& query, const Tensor& key, const Tensor& value, std::int32_t heads,
                                      const Tensor& mask = {}) -> Tensor;
    auto grouped_query_attention(const Tensor& query, const Tensor& key, const Tensor& value, std::int32_t heads,
                                 std::int32_t key_value_heads, const Tensor& mask, float scale = 1.F,
                                 std::int64_t key_start = 0, const BlockwiseQuantization& key_quantization = {},
                                 const BlockwiseQuantization& value_quantization = {}) -> Tensor;
    /// Whether grouped_query_attention_causal runs on this context. It needs no mask buffer, so models prefer it.
    auto supports_causal_positions() const noexcept -> bool;
    /// Causal attention: query i attends to absolute key positions <= query_positions[i] (I32 [1, 1, queries, 1]),
    /// limited to the last `window` positions when window > 0. Costs 4 bytes per query, not a queries x keys mask.
    auto grouped_query_attention_causal(const Tensor& query, const Tensor& key, const Tensor& value, std::int32_t heads,
                                        std::int32_t key_value_heads, const Tensor& query_positions,
                                        std::int64_t window, float scale = 1.F, std::int64_t key_start = 0,
                                        const BlockwiseQuantization& key_quantization = {},
                                        const BlockwiseQuantization& value_quantization = {}) -> Tensor;
    /// Batched CUDA decode: row r of `query` [1, rows, heads * width] attends to positions <= query_positions[r] (I32
    /// [rows]) of its own request. `keys` and `values` are U64 [rows] tables of BF16 or INT8 cache addresses; INT8
    /// also needs U64 scale tables in `key_quantization` and `value_quantization`. No position may reach `cache_rows`.
    auto grouped_query_attention_batched(const Tensor& query, const Tensor& keys, const Tensor& values,
                                         std::int32_t heads, std::int32_t key_value_heads,
                                         const Tensor& query_positions, std::int64_t cache_rows, float scale,
                                         const BlockwiseQuantization& key_quantization = {},
                                         const BlockwiseQuantization& value_quantization = {}) -> Tensor;
    /// Rotates the first `width` channels of each head, preserving the tail. Zero rotates the full head.
    auto rotary(const Tensor& input, const Tensor& cosine, const Tensor& sine, std::int64_t width = 0) -> Tensor;
    auto linear(const Tensor& input, const Tensor& weight, const Tensor& bias, bool transpose_weight = false,
                std::optional<tensor::DType> output_dtype = std::nullopt) -> Tensor;
    auto quantized_linear(const Tensor& input, const Tensor& weight, const Tensor& scale, const Tensor& bias,
                          bool transpose_weight = false) -> Tensor;
    auto packed_linear(const Tensor& input, const Tensor& weight, const Tensor& scales, std::int32_t bits,
                       std::int32_t group_size, float input_scale = 0.F, float output_scale = 0.F,
                       const Tensor& zeros = {}, const ProjectionPrologue& prologue = {}, const Tensor& global = {})
        -> Tensor;
    /// True when packed projections of `input` can fuse `prologue`; otherwise each one runs it separately.
    auto fuses(const Tensor& input, const ProjectionPrologue& prologue) const -> bool;
    /// Runs a projection prologue as its own operation.
    auto apply(const Tensor& input, const ProjectionPrologue& prologue) -> Tensor;
    auto gelu(const Tensor& input, bool approximate = false) -> Tensor;
    auto gelu_multiply(const Tensor& gate, const Tensor& value) -> Tensor;
    auto silu_multiply(const Tensor& gate, const Tensor& value) -> Tensor;
    auto gelu_gate(const Tensor& gate_up) -> Tensor;
    auto silu_gate(const Tensor& gate_up, float gate_cap = 0.F, float up_cap = 0.F, const Tensor& row_weights = {})
        -> Tensor;
    /// value * sigmoid(gate) for same-shaped operands. On CUDA, `value` may also be one element.
    /// On CUDA, nonzero `width` applies the operation only to the prefix of each rank-two row.
    auto sigmoid_multiply(const Tensor& gate, const Tensor& value, std::int64_t width = 0) -> Tensor;
    /// CUDA: casts FP32 input to the gate dtype, applies RMSNorm, then multiplies by sigmoid(gate).
    /// The matching input and gate rows must have at most 256 channels.
    auto rms_norm_sigmoid_gate(const Tensor& input, const Tensor& scale, const Tensor& gate, float epsilon) -> Tensor;
    /// Depthwise causal convolution + SiLU of `input` [..., tokens, channels] with `weight` [channels, kernel];
    /// `state` (F32 [kernel - 1, channels]) supplies earlier rows and is advanced in place. Returns F32.
    /// On CUDA, a U64 [tokens] `state` table of per-request addresses decodes one token per request instead.
    auto causal_convolution_silu(const Tensor& input, const Tensor& weight, Tensor& state) -> Tensor;
    /// Gated DeltaNet recurrence (see cpu::gated_delta_rule) over `mixed` [..., tokens, 2 * key_heads * key_width +
    /// value_heads * value_width] with `a`/`b` [..., tokens, value_heads] and per-head `a_log`/`dt_bias`. `state`
    /// (F32 [value_heads, key_width, value_width]) is advanced in place. Returns F32 [1, tokens, value_heads *
    /// value_width]. On CUDA, a U64 [tokens] `state` table of per-request addresses decodes one token per request.
    auto gated_delta_rule(const Tensor& mixed, const Tensor& a, const Tensor& b, const Tensor& a_log,
                          const Tensor& dt_bias, Tensor& state, std::int64_t key_heads, std::int64_t key_width)
        -> Tensor;
    /// Expands NVFP4 (U8, E4M3 block scales and FP32 expert scales) or MXFP8 (E4M3, U8 exponents) to
    /// BF16 [experts, rows, columns] for reference comparisons. Native inference does not expand or rearrange weights.
    auto dequantize_experts(const Tensor& values, const Tensor& scales, const Tensor& global = {},
                            bool interleaved = false) -> Tensor;
    /// Packs decoded expert weights directly to signed INT8 with FP32 per-row scales, without BF16 expansion.
    /// Uses pack_weight's rounding convention and rejects non-finite values. CPU or CUDA.
    auto pack_experts(const Tensor& values, const Tensor& scales, const Tensor& global = {}, bool interleaved = false)
        -> PackedWeight;
    /// CPU/CUDA projection from unchanged FP4 E2M1, FP8 E4M3 or symmetric signed INT4 block-scaled weights.
    /// Values have shape [rows, columns / 2] for 4-bit formats, [rows, columns] for FP8.
    /// Group size is configurable; a scalar FP32 global scale is optional. No persistent floating expansion.
    auto block_scaled_linear(const Tensor& input, const BlockScaledWeight& weight) -> Tensor;
    /// Consumes adjacent gate/up row pairs directly and fuses softcapped SiLU and per-token routing weights.
    auto block_scaled_silu(const Tensor& input, const BlockScaledWeight& weight, const Tensor& row_weights,
                           float gate_cap, float up_cap) -> Tensor;
    /// CUDA top-k routing without a host round trip: ranks sigmoid(logits) + bias and normalizes the selected
    /// sigmoid scores to sum to `scale`. Returns [tokens, top, 2] FP32 rows of (expert index, routing weight).
    auto route_experts(const Tensor& logits, const Tensor& bias, std::int32_t top, float scale) -> Tensor;
    /// Same result layout for softmax routers: the top logits, weighted by their softmax renormalized to sum to 1.
    /// CUDA only.
    auto route_experts_softmax(const Tensor& logits, std::int32_t top) -> Tensor;
    /// Routed gate/up projection over stacked experts (values [experts, rows, packed]): CUDA block-scaled formats or
    /// CPU/Metal VQ3D/VQ4D. Reads each selected expert's interleaved gate/up row pairs in place. Returns
    /// [tokens, slots, rows / 2] activations that include the softcapped SiLU gate and routing weight. The global
    /// scale, when present, holds one FP32 per expert (one per expert row for VQ formats).
    auto expert_silu(const Tensor& input, const BlockScaledWeight& weight, const Tensor& routes, float gate_cap,
                     float up_cap) -> Tensor;
    /// Routed down projection (CUDA block-scaled formats or CPU/Metal VQ3D/VQ4D) of [tokens, slots, width]
    /// activations; returns [tokens, rows] summed over slots (FP32 by default, or BF16 when requested).
    auto expert_linear(const Tensor& input, const BlockScaledWeight& weight, const Tensor& routes,
                       std::optional<tensor::DType> output_dtype = {}) -> Tensor;
    /// Hyper-connected residual streams, F32 [tokens, streams, hidden]. CUDA only.
    /// RMS-normalizes every stream row, scales it by `weight` [streams * hidden] and the constant `scale`, and returns
    /// [tokens, streams * hidden] in the activation dtype.
    auto stream_norm(const Tensor& streams, const Tensor& weight, float epsilon, float scale) -> Tensor;
    /// Returns the updated FP32 streams and their flattened RMS-normalized rows, in that order.
    auto stream_add_norm(const Tensor& streams, const Tensor& update, const Tensor& shares, const Tensor& weight,
                         float epsilon, float scale) -> std::array<Tensor, 2>;
    /// Sums sigmoid(gate) * normed over the streams of two [tokens, streams * hidden] tensors: [1, tokens, hidden].
    auto stream_mix(const Tensor& gate, const Tensor& normed, std::int64_t streams) -> Tensor;
    /// Projects `low` through a transposed weight and mixes the normalized residual streams.
    auto stream_project_mix(const Tensor& low, const Tensor& weight, const Tensor& normed, std::int64_t streams)
        -> Tensor;
    /// Returns streams + 2 * sigmoid(shares[token, stream]) * update[token].
    /// Uses the last `streams.size(1)` logits in each row of `shares`.
    auto stream_add(const Tensor& streams, const Tensor& update, const Tensor& shares) -> Tensor;
    /// Hashed n-gram embeddings. CUDA only.
    struct NgramHash {
        std::int64_t size, eos;
        float scale;                ///< FP32 global factor for the resident table.
        std::int64_t row_width = 0; ///< Unpadded NVFP4 row width; zero uses all packed columns.
    };
    /// Hashes each I32 token with up to size - 1 predecessors and concatenates one table row per head. The table is
    /// E4M3 [rows, width], or U8 [rows, padded_width / 2] with E4M3 [rows, padded_width / 16] for NVFP4.
    /// `parameters` (I64) holds `size` multipliers, then every head's row count, then every head's first
    /// row. `history` (I32 [size - 1]) keeps the latest tokens relative to EOS, so zeros mean no context; it is
    /// advanced in place. A U64 [tokens] `history` table of addresses decodes one token per request.
    auto ngram_lookup(const Tensor& tokens, Tensor& history, const Tensor& table, const Tensor& parameters,
                      NgramHash hash, const Tensor& scales = {}) -> Tensor;
    /// Scales `values` [tokens, hidden] for each stream by a sigmoid of the signed root of its key/query similarity.
    /// Keys and queries are [tokens, streams * hidden]; returns F32 [tokens, streams, hidden].
    auto ngram_gate(const Tensor& keys, const Tensor& queries, const Tensor& values) -> Tensor;
    auto gated_feed_forward(const Tensor& input, const Tensor& gate_up_weight, const Tensor& gate_up_scales,
                            const Tensor& down_weight, const Tensor& down_scales, std::int32_t bits,
                            std::int32_t input_size, std::int32_t intermediate_size, float gate_up_input_scale,
                            float gate_up_output_scale, float down_input_scale, float down_output_scale,
                            bool silu = false) -> Tensor;
    auto gelu_(Tensor& input, bool approximate = false) -> Tensor&;
    auto tanh(const Tensor& input) -> Tensor;
    auto static_round(const Tensor& input, float scale) -> Tensor;
    auto greedy_token(const Tensor& logits, TokenOutput output = TokenOutput::HOST) -> Tensor;
    struct Sampling {
        float temperature;  // > 0
        std::int32_t top_k; // 1..64
        float top_p;        // (0, 1]
    };
    /// Samples one token per row on device with per-row uniform draws `uniform` (F32 [rows] in [0, 1)).
    /// Returns I32 [rows] (-1 if a row has no finite logits).
    auto sample_token(const Tensor& logits, const Tensor& uniform, const Sampling& sampling) -> Tensor;
    /// Runs `count` recurrent DSpark Markov drafting steps on device (RNN update + folded INT8 logit correction +
    /// argmax), returning `I32 [count]` drafted tokens without intermediate host synchronization.
    auto markov_draft(const Tensor& context_rows, const Tensor& base_logits, const Tensor& fold_bias,
                      const Tensor& fold_values, const Tensor& fold_scales, const Tensor& recurrent,
                      const Tensor& markov_table, const Tensor& anchor, std::int64_t vocabulary) -> Tensor;
    auto embedding(const Tensor& indices, const Tensor& weight, const Tensor& scales, std::int32_t width,
                   std::int32_t bits, float multiplier, bool unsigned_packed = false) -> Tensor;
    auto embedding_sum(const Tensor& tokens, const Tensor& weight, const Tensor& scales, std::int32_t width,
                       std::int32_t bits, float multiplier) -> Tensor;
    auto diffusion_candidates(const Tensor& logits, std::size_t target, std::int32_t codebooks, std::int32_t vocabulary,
                              std::int32_t mask, float guidance) -> Tensor;
    auto diffusion_update(const Tensor& tokens, const Tensor& candidates, const Tensor& noise, std::size_t count,
                          std::int32_t mask, float penalty, float temperature) -> Tensor;
    auto conv1d(const Tensor& input, const Tensor& weight, const Tensor& scales, const Tensor& bias,
                std::int32_t kernel, std::int32_t stride, std::int32_t padding, std::int32_t dilation) -> Tensor;
    auto snake_conv1d(const Tensor& input, const Tensor& alpha, const Tensor& weight, const Tensor& scales,
                      const Tensor& bias, std::int32_t kernel, std::int32_t stride, std::int32_t padding,
                      std::int32_t dilation) -> Tensor;
    auto snake_quantized_linear(const Tensor& input, const Tensor& alpha, const Tensor& weight, const Tensor& scale,
                                const Tensor& bias, bool transpose_weight = false) -> Tensor;
    auto conv_transpose_fold(const Tensor& projected, const Tensor& bias, std::int32_t kernel, std::int32_t stride,
                             std::int32_t padding, std::int32_t output_padding, std::int32_t dilation) -> Tensor;
    auto snake(const Tensor& input, const Tensor& alpha) -> Tensor;

    /// Specialized operations with CPU and CUDA implementations.
    /// Positions are `start + row` unless a device I32 [tokens] `positions` tensor supplies them; then `start` is
    /// ignored. A positive `log_floor` multiplies each query's logits by 1 + log_alpha * log(max(1, (position + 1) /
    /// log_floor)). On CUDA and Metal, `ring_mode` windowed attention with positions reads key `p` from cache row `p %
    /// rows`. Batched CUDA decode passes U64 [tokens] tables of per-request cache pointers with `cache_rows` rows each.
    struct RelativeAttention {
        std::int64_t heads, key_heads, start, window, extent;
        float log_alpha = 0, log_floor = 0;
        bool ring_mode = false;
        std::int64_t cache_rows = 0;
        std::int32_t kv_mode = 0; // Batched U64 CUDA caches: 0 = BF16/INT8, 2 = VQ4D (F16), 3 = VQ3D (F16).
    };
    /// RMS-normalizes each [tokens, width] source and mixes them per token with softmax weights from the
    /// [queries, width] pseudo-queries; returns FP32 [queries, tokens, width].
    auto residual_mix(std::span<const Tensor> sources, const Tensor& queries, float epsilon) -> Tensor;
    /// Causal depthwise convolution of `input` [tokens, channels] with lag-0-first `weight` [W, channels] and
    /// optional per-token `taps` [tokens, groups * W]. Prior rows come from `state` [ring, channels] before `slot`
    /// (I32 [1], index of input row 0 in the ring). Returns (convolution + input) * scale, plus optional `residual`.
    /// Updates `state[slot]` when `tokens == 1 && update_state`. On CUDA, a U64 [tokens] `state` table of per-request
    /// BF16 [4, channels] rings with I32 [tokens] `slot` decodes one token per request in one launch.
    auto short_convolution(const Tensor& input, const Tensor& state, const Tensor& weight, const Tensor& taps,
                           const Tensor& slot, float scale, const Tensor& residual = {},
                           std::optional<tensor::DType> output_dtype = {}, bool update_state = false) -> Tensor;
    /// Multiplies [..., heads, width] rows by the optional [heads, width] scale and caps each row's L2 norm.
    auto l2_clip(const Tensor& input, const Tensor& scale, float threshold) -> Tensor;
    /// Causal attention of [tokens, heads * width] queries over [capacity, key_heads * width] caches, with relative
    /// logits [tokens, heads, extent], sink logits [tokens, heads] and sigmoid `gate`. I8 caches require F32 scales
    /// [capacity, key_heads * groups_per_head]; scale groups must divide each head's width (32 columns on CUDA, up to
    /// 32 on Metal, both of which also require `positions`).
    auto relative_attention(const Tensor& query, const Tensor& key, const Tensor& value, const Tensor& relative,
                            const Tensor& sink, const Tensor& gate, RelativeAttention shape,
                            const Tensor& positions = {}, const Tensor& key_scales = {},
                            const Tensor& value_scales = {}) -> Tensor;
    /// Quantizes [tokens, heads, width] into I8 cache [1, capacity, heads * width] at cache rows `positions`, with F32
    /// scales [capacity, heads * groups_per_head] (32 columns per group on CUDA, up to 32 on Metal). Other rows are
    /// unchanged.
    /// On CUDA, U64 [tokens] `cache`/`scales` tables write each token into its own request's cache.
    enum class CacheNorm : std::uint8_t { NONE, L2_CLIP, RMS_NORM };
    auto quantize_cache_(Tensor& cache, Tensor& scales, const Tensor& input, const Tensor& positions,
                         CacheNorm norm = CacheNorm::NONE, float norm_param = 0.F, std::int32_t kv_mode = 0) -> void;
    /// Scatters BF16 key and value updates [1, tokens, width] into per-request CUDA caches `key_ptrs` and `value_ptrs`
    /// (U64 [tokens] tables of `capacity`-row caches) at rows `indices` (I32 [tokens]).
    auto scatter_kv_batched_(const Tensor& key_ptrs, const Tensor& value_ptrs, const Tensor& key_updates,
                             const Tensor& value_updates, const Tensor& indices, std::int64_t capacity) -> void;
    /// Returns the raw device address of a contiguous device tensor (CUDA), or 0 when unsupported.
    auto device_address(const Tensor& tensor) const noexcept -> std::uint64_t;
    /// Unit-RMS-normalizes `destination` and `message` [tokens, width] and writes concatenated [tokens, 2 * width]
    /// (defaults to BF16).
    auto blend_prologue(const Tensor& destination, const Tensor& message, float epsilon,
                        std::optional<tensor::DType> output_dtype = std::nullopt) -> Tensor;
    /// Computes mixed = destination * (1 + tanh(forget)) + message * tanh(gain) from [tokens, 2 * width]
    /// `gain_forget`, RMS-normalizes by `norm` [width], and writes [tokens, width] (defaults to BF16).
    auto blend_epilogue(const Tensor& destination, const Tensor& message, const Tensor& gain_forget, const Tensor& norm,
                        float epsilon, std::optional<tensor::DType> output_dtype = std::nullopt) -> Tensor;
    auto rms_norm(const Tensor& input, const Tensor& scale, float epsilon,
                  std::optional<tensor::DType> output_dtype = std::nullopt) -> Tensor;
    auto rms_rotary(const Tensor& input, const Tensor& scale, const Tensor& cosine, const Tensor& sine, float epsilon)
        -> Tensor;
    auto rms_rotary_slice(const Tensor& input, const Tensor& scale, const Tensor& cosine, const Tensor& sine,
                          float epsilon, std::int64_t heads, std::int64_t width, std::int64_t channel_offset,
                          std::int64_t sequence_offset, std::int64_t sequence_length) -> Tensor;
    auto rms_axial_rotary(const Tensor& input, const Tensor& scale, const Tensor& cosine, const Tensor& sine,
                          float epsilon) -> Tensor;
    auto rms_norm_residual(const Tensor& input, const Tensor& scale, const Tensor& residual, float epsilon,
                           const Tensor& output_scale = {}) -> Tensor;
    auto layer_norm(const Tensor& input, const Tensor& scale, const Tensor& bias, float epsilon) -> Tensor;
    auto layer_norm_(Tensor& input, const Tensor& scale, const Tensor& bias, float epsilon) -> Tensor&;
    auto residual_layer_norm(const Tensor& input, const Tensor& residual, const Tensor& scale, const Tensor& bias,
                             float epsilon) -> std::array<Tensor, 2>;
    auto softmax(const Tensor& input, bool logarithmic = false) -> Tensor;
    auto softmax_(Tensor& input, bool logarithmic = false) -> Tensor&;
    auto transpose(const Tensor& input, std::span<const std::int64_t> axes) -> Tensor;
    auto slice(const Tensor& input, std::int64_t axis, std::int64_t start, std::int64_t length) -> Tensor;
    auto gather(const Tensor& input, const Tensor& indices, std::int64_t axis = 0) -> Tensor;
    auto concat(std::span<const Tensor> inputs, std::int64_t axis) -> Tensor;
    auto scatter(const Tensor& input, const Tensor& updates, const Tensor& indices) -> Tensor;
    auto scatter_(Tensor& input, const Tensor& updates, const Tensor& indices) -> Tensor&;
    /// In-place scatter for index tensors known to contain unique positions.
    auto scatter_unique_(Tensor& input, const Tensor& updates, const Tensor& indices) -> Tensor&;
    auto copy_slice_(Tensor& destination, const Tensor& source, std::int64_t axis, std::int64_t start) -> Tensor&;
    auto reshape(const Tensor& input, std::vector<std::int64_t> shape) -> Tensor;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace kidi::ops