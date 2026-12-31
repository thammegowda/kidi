#include "kidi/runtime/operator.h"
#include "metal/graph.h"
#include "metal/quantized_linear.h"
#include "metal/eager_kernels.h"
#include "kidi/ops/context.h"
#include "metal/storage.h"
#include <array>
#include <bit>
#include <map>
#include <tuple>
#include <cmath>
#include <optional>
#include <algorithm>
#include <iostream>
#include <unordered_set>

namespace kidi::metal {
namespace {
using ops::require;
using runtime::AllocationStats;
using runtime::Operation;
using runtime::Operator;
using runtime::OperatorBackend;
using runtime::OperatorSpec;
using runtime::OutputPool;
using runtime::TensorInputs;
using tensor::DType;
using tensor::Tensor;
auto input_major_weight(const Tensor& weight) -> Tensor {
    const auto output = weight.size(0), input = weight.size(1);
    const auto bytes = require(weight.copy_to_host());
    const auto source = std::span(reinterpret_cast<const std::int8_t*>(bytes.data()), weight.numel());
    std::vector<std::int8_t> values(input * output);
    for (std::size_t row = 0; row < output; ++row)
        for (std::size_t column = 0; column < input; ++column)
            values[column * output + row] = source[row * input + column];
    return require(Tensor::from_host({static_cast<std::int64_t>(input), static_cast<std::int64_t>(output)},
                                     std::span<const std::int8_t>(values)));
}
struct Stream {
    std::optional<metal::CommandBatch> batch;
    std::vector<Tensor> pending;
    std::vector<const void*> pool_storages;
    std::vector<const void*> retained_storages;
    OutputPool outputs;
    AllocationStats output_allocations;
    Tensor packed_input_buf;
    Tensor packed_intermediate_buf;
    Tensor half_input_buf;
    const void* packed_input_source = nullptr;
    std::size_t packed_input_source_offset = 0;
    std::size_t packed_input_nbytes = 0;
    float packed_input_scale = 0;
    const void* half_input_source = nullptr;
    std::size_t half_input_source_offset = 0;
    std::size_t half_input_nbytes = 0;
    std::size_t half_input_numel = 0;
    std::size_t prefill_cache_limit = ops::metal_prefill_cache_bytes();
    bool profile_memory = ops::profile_options().mode != ops::ProfileMode::OFF;
    std::size_t observed_device_bytes = 0, recommended_working_set_bytes = 0;
    std::size_t peak_pending = 0, expanded_bytes = 0;
    Stream() {
        pending.reserve(256);
        pool_storages.reserve(128);
        retained_storages.reserve(256);
    }
    ~Stream() {
        if (profile_memory)
            std::cerr << "kidi_metal_memory|prefill_cache_limit=" << prefill_cache_limit
                      << "|output_allocations=" << output_allocations.count
                      << "|output_allocated_bytes=" << output_allocations.bytes
                      << "|expanded_weight_bytes=" << expanded_bytes << "|peak_external_owner_slots=" << peak_pending
                      << "|observed_peak_device_bytes=" << observed_device_bytes
                      << "|recommended_working_set_bytes=" << recommended_working_set_bytes << '\n';
    }
    static auto byte_offset(const Tensor& tensor) noexcept -> std::size_t {
        return static_cast<std::size_t>(tensor.storage_offset()) * tensor::element_size(tensor.dtype());
    }
    static auto overlaps(std::size_t a_off, std::size_t a_len, std::size_t b_off, std::size_t b_len) noexcept -> bool {
        return a_off < b_off + b_len && b_off < a_off + a_len;
    }
    auto invalidate_cached_source(const Tensor& tensor) noexcept -> void {
        if (!packed_input_source && !half_input_source) return;
        const auto* id = tensor.storage_identity();
        const auto off = byte_offset(tensor), len = tensor.nbytes();
        if (id == packed_input_source && overlaps(off, len, packed_input_source_offset, packed_input_nbytes))
            packed_input_source = nullptr;
        if (id == half_input_source && overlaps(off, len, half_input_source_offset, half_input_nbytes))
            half_input_source = nullptr;
    }
    auto acquire(std::span<const std::int64_t> shape, DType dtype) -> Tensor {
        const auto before = outputs.allocations();
        auto output = outputs.acquire(shape, dtype, tensor::Device::apple_gpu());
        if (outputs.allocations().count != before.count) {
            output_allocations.count += outputs.allocations().count - before.count;
            output_allocations.bytes += outputs.allocations().bytes - before.bytes;
            pool_storages.push_back(output.storage_identity());
        }
        invalidate_cached_source(output);
        return output;
    }
    auto retain(const Tensor& tensor) -> void {
        const auto* id = tensor.storage_identity();
        if (!id || std::ranges::contains(pool_storages, id)) return;
        if (std::ranges::contains(retained_storages, id)) return;
        retained_storages.push_back(id);
        pending.push_back(tensor);
        peak_pending = std::max(peak_pending, pending.size());
    }
    auto scratch(Tensor& slot, std::span<const std::int64_t> shape, DType dtype) -> std::pair<Tensor, bool> {
        std::size_t elements = 1;
        for (const auto extent : shape) elements *= static_cast<std::size_t>(extent);
        const auto needed = elements * tensor::element_size(dtype);
        if (slot.defined() && slot.nbytes() >= needed) return {require(slot.view_as(shape, dtype)), false};
        if (slot.defined()) {
            std::erase(pool_storages, slot.storage_identity());
            pending.push_back(slot);
        }
        slot = require(Tensor::empty({shape.begin(), shape.end()}, dtype, tensor::Device::apple_gpu()));
        pool_storages.push_back(slot.storage_identity());
        return {slot, true};
    }
    auto packed_input(const Tensor& input, float scale) -> std::pair<Tensor, bool> {
        auto [output, reallocated] = scratch(packed_input_buf, input.shape(), DType::I8);
        const auto* id = input.storage_identity();
        const auto off = byte_offset(input);
        const auto nbytes = input.nbytes();
        const bool reusable = !reallocated && packed_input_source == id && packed_input_source_offset == off &&
                              packed_input_nbytes == nbytes && packed_input_scale == scale;
        packed_input_source = id;
        packed_input_source_offset = off;
        packed_input_nbytes = nbytes;
        packed_input_scale = scale;
        return {std::move(output), reusable};
    }
    auto packed_intermediate(std::span<const std::int64_t> shape) -> Tensor {
        return scratch(packed_intermediate_buf, shape, DType::I8).first;
    }
    auto half_input(const Tensor& input) -> std::pair<Tensor, bool> {
        auto [output, reallocated] = scratch(half_input_buf, input.shape(), DType::F16);
        const auto* id = input.storage_identity();
        const auto off = byte_offset(input);
        const auto nbytes = input.nbytes();
        const bool reusable = !reallocated && half_input_source == id && half_input_source_offset == off &&
                              half_input_nbytes == nbytes && half_input_numel == input.numel();
        half_input_source = id;
        half_input_source_offset = off;
        half_input_nbytes = nbytes;
        half_input_numel = input.numel();
        return {std::move(output), reusable};
    }
    auto invalidate_packed_input(const Tensor& tensor) -> void { invalidate_cached_source(tensor); }
    auto commands() -> metal::CommandBatch& {
        if (!batch)
            batch = require(metal::CommandBatch::create());
        else
            require(batch->restart());
        return *batch;
    }
    auto synchronize() -> void {
        if (batch) require(batch->finish());
        if (profile_memory) {
            const auto memory = metal::memory_stats();
            observed_device_bytes = std::max(observed_device_bytes, memory.allocated_bytes);
            recommended_working_set_bytes = memory.recommended_working_set_bytes;
        }
        pending.clear();
        retained_storages.clear();
        packed_input_source = nullptr;
        half_input_source = nullptr;
    }
};
class MetalOperator final : public Operator {
public:
    Stream& stream;
    std::optional<metal::Executable> executable;
    std::optional<metal::QuantizedLinear> quantized;
    Tensor packed_weight, packed_scales, packed_zeros, packed_global;
    Tensor ffn_gate_up_weight, ffn_gate_up_scales, ffn_down_weight, ffn_down_scales;
    float ffn_gate_up_output_scale = 0;
    float ffn_down_input_scale = 0, ffn_down_output_scale = 0;
    Tensor prefill_weight;
    Tensor audio_constant;
    std::shared_ptr<const metal::Executable> prefill_executable;
    std::int32_t packed_bits = 0, packed_group = 0;
    float packed_input_scale = 0, packed_output_scale = 0;
    std::vector<std::int64_t> shape;
    std::vector<std::int64_t> audio_intermediate_shape;
    DType dtype;
    std::size_t dynamic_count;
    // Which encoder run() uses. GRAPH runs the compiled MPSGraph `executable`; SCATTER also routes run_() to an
    // in-place scatter.
    enum class Kind {
        GRAPH,
        SCATTER,
        GREEDY,
        SAMPLE_TOKEN,
        MARKOV_DRAFT,
        QUANTIZE_INT8,
        EAGER,
        FUSED,
        VQ_EXPERTS,
        AUDIO,
        QUANTIZED_LINEAR,
        GATED_FEED_FORWARD,
        PACKED_LINEAR,
        BF16_LINEAR,
    } kind = Kind::GRAPH;
    bool vector_projection = false;
    bool vq_gated = false;
    std::int32_t vq_dim = 0;
    float gate_cap = 0, up_cap = 0;
    std::vector<std::int64_t> attributes;
    const Operation operation;
    std::array<std::int32_t, 4> audio_attributes{};
    float epsilon = 0;
    MetalOperator(Stream& owner, Operation op) : stream(owner), operation(op) {}
    auto run(TensorInputs inputs) -> Tensor override {
        const metal::AutoreleasePool pool;
        auto output = stream.acquire(shape, dtype);
        auto& commands = stream.commands();
        switch (kind) {
            case Kind::GREEDY: {
                const std::array scratch_shape{static_cast<std::int64_t>(output.numel()),
                                               static_cast<std::int64_t>((inputs[0].size(-1) + 1023) / 1024),
                                               std::int64_t{2}};
                auto scratch = stream.acquire(scratch_shape, DType::F32);
                require(metal::encode_greedy_token(commands, inputs[0], scratch, output));
                break;
            }
            case Kind::SAMPLE_TOKEN:
                run_sample_token(inputs, output);
                break;
            case Kind::MARKOV_DRAFT: {
                const auto vocab = attributes[0];
                const auto rank = static_cast<std::int64_t>(inputs[3].size(1));
                auto state_latent = stream.acquire(std::array{2 * rank}, DType::F32);
                auto partials = stream.acquire(std::array{(vocab + 127) / 128, std::int64_t{2}}, DType::F32);
                require(metal::encode_markov_draft(commands, inputs, state_latent, partials, output, vocab));
                break;
            }
            case Kind::QUANTIZE_INT8:
                require(metal::encode_quantize_int8(commands, epsilon, inputs[0], output));
                break;
            case Kind::EAGER:
                require(metal::encode_eager(commands, operation, epsilon, inputs, output, attributes));
                break;
            case Kind::FUSED:
                run_fused(inputs, output);
                break;
            case Kind::VQ_EXPERTS:
                run_vq_experts(inputs, output);
                break;
            case Kind::AUDIO:
                run_audio(inputs, output);
                break;
            case Kind::QUANTIZED_LINEAR:
                require(quantized->encode(commands, inputs[0], output));
                break;
            case Kind::GATED_FEED_FORWARD:
                run_gated_feed_forward(inputs, output);
                break;
            case Kind::PACKED_LINEAR:
                run_packed_linear(inputs, output);
                break;
            case Kind::BF16_LINEAR:
                require(metal::encode_bf16_linear(commands, inputs[0], inputs[1], output));
                break;
            case Kind::GRAPH:
            case Kind::SCATTER: {
                std::array outputs{output};
                require(executable->encode(commands, inputs.first(dynamic_count), outputs));
                break;
            }
        }
        for (std::size_t index = 0; index < dynamic_count; ++index) stream.retain(inputs[index]);
        stream.retain(output);
        return output;
    }
    auto run_sample_token(TensorInputs inputs, Tensor& output) -> void {
        const auto top_k = static_cast<std::uint32_t>(attributes[0]);
        const auto top_p = std::bit_cast<float>(static_cast<std::int32_t>(attributes[1]));
        const auto parts = static_cast<std::int64_t>((inputs[0].size(-1) + 2047) / 2048);
        const std::array scratch_shape{static_cast<std::int64_t>(output.numel()),
                                       parts * static_cast<std::int64_t>(top_k), std::int64_t{2}};
        auto scratch = stream.acquire(scratch_shape, DType::F32);
        require(metal::encode_sample_token(stream.commands(), inputs[0], inputs[1], scratch, output, epsilon, top_k,
                                           top_p));
    }
    auto run_audio(TensorInputs inputs, Tensor& output) -> void {
        auto& commands = stream.commands();
        switch (operation) {
            case Operation::CONV1D:
            case Operation::SNAKE_CONV1D: {
                auto columns = stream.acquire(audio_intermediate_shape, DType::F32);
                const auto* alpha = operation == Operation::SNAKE_CONV1D ? &audio_constant : nullptr;
                require(metal::encode_audio_unfold(commands, inputs[0], alpha, columns, audio_attributes[0],
                                                   audio_attributes[1], audio_attributes[2], audio_attributes[3]));
                require(quantized->encode(commands, columns, output));
                break;
            }
            case Operation::SNAKE_QUANTIZED_LINEAR: {
                auto activated = stream.acquire(inputs[0].shape(), DType::F32);
                require(metal::encode_snake(commands, inputs[0], audio_constant, activated));
                require(quantized->encode(commands, activated, output));
                break;
            }
            case Operation::CONV_TRANSPOSE_FOLD:
                require(metal::encode_conv_transpose_fold(commands, inputs[0], audio_constant, output,
                                                          audio_attributes[0], audio_attributes[1], audio_attributes[2],
                                                          audio_attributes[3]));
                break;
            case Operation::SNAKE:
                require(metal::encode_snake(commands, inputs[0], audio_constant, output));
                break;
            default:
                throw ops::Failure({ErrorCode::RUNTIME, "unsupported Metal audio operation"});
        }
    }
    auto run_fused(TensorInputs inputs, Tensor& output) -> void {
        auto& commands = stream.commands();
        if (operation == Operation::QUANTIZE_CACHE) {
            auto cache = inputs[2];
            auto scales = inputs[3];
            if (cache.dtype() == DType::U8)
                require(metal::encode_quantize_cache_vq(commands, inputs[0], inputs[1], cache, scales, attributes));
            else
                require(metal::encode_quantize_cache_i8(commands, inputs[0], inputs[1], cache, scales, attributes));
            return;
        }
        Tensor scratch;
        const auto tokens = static_cast<std::int64_t>(inputs[0].size(0));
        if (operation == Operation::RELATIVE_ATTENTION && tokens >= 1 && tokens <= 15 &&
            inputs[0].size(1) == attributes[0] * 128) {
            const std::array scratch_shape{tokens * attributes[0] * metal::REL_SPLIT_PARTS * metal::REL_SPLIT_STRIDE};
            scratch = stream.acquire(scratch_shape, DType::F32);
        }
        require(metal::encode_fused(commands, operation, attributes, epsilon, inputs, output,
                                    scratch.defined() ? &scratch : nullptr));
    }
    auto run_vq_experts(TensorInputs inputs, Tensor& output) -> void {
        const bool gated = vq_gated;
        const bool tiled = inputs[1].dimensions() == 4;
        const auto& routes = inputs[4];
        const auto tokens = static_cast<std::size_t>(routes.size(0));
        const auto top = static_cast<std::size_t>(routes.size(1));
        const auto cols = static_cast<std::size_t>(inputs[0].size(-1));
        const auto group = vq_dim == 3 ? std::size_t{48} : std::size_t{64};
        const auto k_pad = ((cols + group - 1) / group) * group;
        const auto in_rows = gated ? tokens : (tokens * top);
        const std::array x_shape{static_cast<std::int64_t>(in_rows), static_cast<std::int64_t>(k_pad)};
        Tensor route_scratch, pair_scratch, interleaved;
        const auto rows = tiled ? inputs[1].size(1) * 64 : inputs[1].size(1);
        bool use_mpp = false;
        if (tiled) {
            constexpr std::size_t MAX_PREFILL_HALVES = (64 << 20) / sizeof(std::uint16_t);
            if (tokens >= 16 && metal::supports_mpp() && inputs[1].storage_offset() % 16 == 0 &&
                (gated || tokens * top <= MAX_PREFILL_HALVES / rows)) {
                const auto pairs = tokens * top;
                const auto experts = static_cast<std::size_t>(inputs[1].size(0));
                const auto route_words = (tokens <= 2048 && top <= 16 && experts && experts <= 256)
                                             ? static_cast<std::int64_t>(pairs + 1 + 3 * ((pairs + 31) / 32 + experts))
                                             : std::int64_t{0};
                if (route_words) {
                    route_scratch = stream.acquire(std::array{route_words}, DType::I32);
                    if (gated) {
                        const std::array sorted_shape{static_cast<std::int64_t>(pairs),
                                                      static_cast<std::int64_t>(k_pad)};
                        interleaved = stream.acquire(sorted_shape, DType::F16);
                    } else {
                        const std::array projection_shape{static_cast<std::int64_t>(pairs),
                                                          static_cast<std::int64_t>(rows)};
                        pair_scratch = stream.acquire(projection_shape, DType::F16);
                    }
                    use_mpp = true;
                }
            } else if (tokens >= 2 && tokens < 16 && inputs[1].storage_offset() % 16 == 0) {
                const auto pairs = tokens * top;
                const auto experts = static_cast<std::size_t>(inputs[1].size(0));
                if (top <= 16 && experts && experts <= 256) {
                    const auto route_words = static_cast<std::int64_t>(pairs + 1 + 3 * ((pairs + 3) / 4 + experts));
                    route_scratch = stream.acquire(std::array{route_words}, DType::I32);
                    if (!gated) {
                        const std::array projection_shape{static_cast<std::int64_t>(pairs),
                                                          static_cast<std::int64_t>(rows)};
                        pair_scratch = stream.acquire(projection_shape, DType::F32);
                    }
                }
            }
        } else {
            if (k_pad >= 1024 && inputs[1].storage_offset() % 16 == 0) {
                const auto packed_width = k_pad / group * 64;
                constexpr std::size_t MAX_PREFILL_FLOATS = (64 << 20) / sizeof(float);
                if (in_rows <= MAX_PREFILL_FLOATS / packed_width && tokens * top <= MAX_PREFILL_FLOATS / rows) {
                    const auto route_words = metal::vq_expert_route_words(tokens, top, inputs[1].size(0));
                    if (route_words) {
                        route_scratch = stream.acquire(std::array{route_words}, DType::I32);
                        interleaved =
                            stream.acquire(std::array{x_shape[0], static_cast<std::int64_t>(packed_width)}, DType::F32);
                    }
                }
            }
            if (gated || interleaved.defined()) {
                const std::array projection_shape{static_cast<std::int64_t>(tokens * top),
                                                  static_cast<std::int64_t>(rows)};
                pair_scratch = stream.acquire(projection_shape, DType::F32);
            }
        }
        auto x_rot = stream.acquire(x_shape, use_mpp ? DType::F16 : DType::F32);
        const auto codebook = require(
            metal::vq_codebook(vq_dim, reinterpret_cast<const float (*)[4]>(require(inputs[5].data<float>()).data())));
        require(metal::encode_vq_experts(stream.commands(), inputs[0], inputs[1], inputs[2], inputs[3], routes, x_rot,
                                         interleaved, pair_scratch, route_scratch, output, vq_dim, codebook, gated,
                                         gate_cap, up_cap));
    }
    auto run_gated_feed_forward(TensorInputs inputs, Tensor& output) -> void {
        auto [packed, reusable] = stream.packed_input(inputs[0], packed_input_scale);
        if (!reusable) require(metal::encode_quantize_int8(stream.commands(), packed_input_scale, inputs[0], packed));
        auto hidden_shape = std::vector<std::int64_t>(inputs[0].shape().begin(), inputs[0].shape().end());
        hidden_shape.back() = ffn_gate_up_weight.size(0) / 2;
        auto hidden = stream.packed_intermediate(hidden_shape);
        require(metal::encode_packed_gate_up(stream.commands(), packed, ffn_gate_up_weight, ffn_gate_up_scales, hidden,
                                             packed_input_scale, ffn_gate_up_output_scale, ffn_down_input_scale));
        require(metal::encode_packed_linear(stream.commands(), hidden, ffn_down_weight, ffn_down_scales, output,
                                            packed_bits, static_cast<std::int32_t>(hidden.size(-1)),
                                            ffn_down_input_scale, ffn_down_output_scale, false));
    }
    auto run_packed_linear(TensorInputs inputs, Tensor& output) -> void {
        const auto rows = inputs[0].numel() / inputs[0].size(-1);
        const bool integer_w8 = !prefill_executable && !vector_projection && rows >= 4 && packed_bits == 8 &&
                                packed_group == inputs[0].size(-1) && packed_input_scale > 0;
        const bool mpp_f16_i8 = !prefill_executable && !vector_projection && rows >= 4 && packed_bits == 8 &&
                                packed_group == inputs[0].size(-1) && packed_input_scale == 0.F &&
                                inputs[0].dtype() == DType::F32 && metal::supports_mpp();
        Tensor calibrated_input;
        if (integer_w8) {
            auto [packed, reusable] = stream.packed_input(inputs[0], packed_input_scale);
            calibrated_input = std::move(packed);
            if (!reusable)
                require(
                    metal::encode_quantize_int8(stream.commands(), packed_input_scale, inputs[0], calibrated_input));
        } else if (mpp_f16_i8) {
            auto [half, reusable] = stream.half_input(inputs[0]);
            calibrated_input = std::move(half);
            if (!reusable)
                require(
                    metal::encode_eager(stream.commands(), Operation::CAST, 0.F, inputs.first(1), calibrated_input));
        } else if (packed_input_scale > 0) {
            calibrated_input = stream.acquire(inputs[0].shape(), prefill_executable ? DType::F16 : DType::F32);
            require(metal::encode_eager(stream.commands(), Operation::STATIC_ROUND, packed_input_scale, inputs.first(1),
                                        calibrated_input));
        }
        if (prefill_executable) {
            const std::array feeds{calibrated_input.defined() ? calibrated_input : inputs[0], prefill_weight};
            auto projected = packed_output_scale > 0 ? stream.acquire(shape, DType::F32) : output;
            std::array outputs{projected};
            require(prefill_executable->encode(stream.commands(), feeds, outputs));
            if (packed_output_scale > 0)
                require(metal::encode_eager(stream.commands(), Operation::STATIC_ROUND, packed_output_scale,
                                            {&projected}, output));
        } else {
            require(metal::encode_packed_linear(
                stream.commands(), calibrated_input.defined() ? calibrated_input : inputs[0], packed_weight,
                packed_scales, output, packed_bits, packed_group, integer_w8 ? packed_input_scale : 0.F,
                packed_output_scale, vector_projection));
        }
        if (packed_zeros.defined()) {
            auto sums = stream.acquire(
                std::array{static_cast<std::int64_t>(rows), static_cast<std::int64_t>(packed_zeros.size(1))},
                DType::F32);
            require(metal::encode_packed_zero_points(stream.commands(), inputs[0], packed_zeros, packed_scales,
                                                     packed_global, sums, output, packed_group));
        }
    }
    auto run_(TensorInputs inputs, Tensor& destination) -> Tensor override {
        const metal::AutoreleasePool pool;
        if (destination.dtype() != dtype || !std::ranges::equal(destination.shape(), shape))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "in-place operation cannot change shape or dtype"});
        stream.invalidate_packed_input(destination);
        if (kind == Kind::SCATTER) {
            require(stream.commands().scatter_(destination, inputs[1], inputs[2]));
            for (std::size_t index = 0; index < inputs.size(); ++index) stream.retain(inputs[index]);
            return destination;
        }
        const auto output = run(inputs);
        require(stream.commands().copy_(output, destination));
        return destination;
    }
    auto run_pair(TensorInputs inputs) -> std::array<Tensor, 2> override {
        const metal::AutoreleasePool pool;
        auto normalized = stream.acquire(shape, dtype);
        auto residual = stream.acquire(shape, dtype);
        std::array outputs{normalized, residual};
        require(executable->encode(stream.commands(), inputs.first(dynamic_count), outputs));
        for (std::size_t index = 0; index < dynamic_count; ++index) stream.retain(inputs[index]);
        for (const auto& output : outputs) stream.retain(output);
        return {std::move(residual), std::move(normalized)};
    }
    auto allocations() const -> AllocationStats override { return stream.output_allocations; }
};
class MetalBackend final : public OperatorBackend {
public:
    auto synchronize() -> void override {
        const metal::AutoreleasePool pool;
        stream_.synchronize();
    }
    auto release_cached_buffers() -> void override {
        const metal::AutoreleasePool pool;
        stream_.packed_input_buf = {};
        stream_.packed_intermediate_buf = {};
        stream_.half_input_buf = {};
        stream_.outputs = OutputPool{};
        stream_.pool_storages.clear();
        stream_.retained_storages.clear();
        stream_.packed_input_source = nullptr;
        stream_.half_input_source = nullptr;
        prefill_programs_.clear();
    }
    auto copy_slice_(Tensor& destination, const Tensor& source, std::size_t outer, std::size_t source_bytes,
                     std::size_t destination_bytes, std::size_t offset_bytes) -> void override {
        const metal::AutoreleasePool pool;
        stream_.invalidate_packed_input(destination);
        require(
            stream_.commands().copy_slice_(source, destination, outer, source_bytes, destination_bytes, offset_bytes));
        stream_.retain(source);
        stream_.retain(destination);
    }
    // Fused Inkling operators and VQ experts; null when the spec belongs to another Metal path.
    auto prepare_inkling(const OperatorSpec& spec, TensorInputs inputs) -> std::unique_ptr<MetalOperator> {
        const auto operation = spec.operation;
        const bool vq = operation == Operation::EXPERT_LINEAR && spec.attributes.size() == 7 &&
                        (spec.attributes[3] == static_cast<std::int64_t>(ops::BlockScaledFormat::VQ3D) ||
                         spec.attributes[3] == static_cast<std::int64_t>(ops::BlockScaledFormat::VQ4D));
        const bool dynamic_i8_attention = operation == Operation::ATTENTION && inputs.size() == 6 &&
                                          inputs[1].dtype() == DType::I8 && spec.attributes.size() > 5 &&
                                          spec.attributes[5] == 1;
        const bool fused = operation == Operation::ROUTE_EXPERTS || operation == Operation::RESIDUAL_MIX ||
                           operation == Operation::SHORT_CONVOLUTION || operation == Operation::L2_CLIP ||
                           operation == Operation::RELATIVE_ATTENTION || operation == Operation::QUANTIZE_CACHE ||
                           operation == Operation::BLEND_PROLOGUE || operation == Operation::BLEND_EPILOGUE ||
                           operation == Operation::CAUSAL_CONVOLUTION || operation == Operation::GATED_DELTA_RULE ||
                           dynamic_i8_attention;
        if (!vq && !fused) return nullptr;
        const auto invalid = [](bool condition, const char* message) {
            if (condition) throw ops::Failure({ErrorCode::INVALID_ARGUMENT, message});
        };
        for (std::size_t index = 0; index < inputs.size(); ++index)
            invalid(inputs[index].device() != tensor::Device::apple_gpu() || !inputs[index].is_contiguous() ||
                        !inputs[index].numel(),
                    "Metal fused operands must be nonempty contiguous Apple GPU tensors");
        const auto float_activation = [](DType dt) { return dt == DType::F32 || dt == DType::BF16; };
        const bool bf16_capable = vq || operation == Operation::ROUTE_EXPERTS || operation == Operation::RESIDUAL_MIX ||
                                  operation == Operation::SHORT_CONVOLUTION || operation == Operation::L2_CLIP ||
                                  operation == Operation::RELATIVE_ATTENTION ||
                                  operation == Operation::QUANTIZE_CACHE || operation == Operation::BLEND_PROLOGUE ||
                                  operation == Operation::BLEND_EPILOGUE;
        if (bf16_capable) {
            if (!float_activation(spec.dtype) || !float_activation(inputs[0].dtype()))
                throw ops::Failure({ErrorCode::UNSUPPORTED, std::string("Metal ") +
                                                                std::string(runtime::operation_name(operation)) +
                                                                " requires F32 or BF16 activations"});
        } else if (spec.dtype != DType::F32 || inputs[0].dtype() != DType::F32) {
            throw ops::Failure({ErrorCode::UNSUPPORTED, std::string("Metal ") +
                                                            std::string(runtime::operation_name(operation)) +
                                                            " requires F32 activations"});
        }
        if (fused)
            for (std::size_t index = 0; index < inputs.size(); ++index) {
                const bool integer =
                    (operation == Operation::SHORT_CONVOLUTION && spec.attributes.size() > 1 && index == 3) ||
                    (operation == Operation::RELATIVE_ATTENTION && index == 6) ||
                    (operation == Operation::QUANTIZE_CACHE && index == 1) || (dynamic_i8_attention && index == 3);
                const bool kv_cache =
                    (operation == Operation::RELATIVE_ATTENTION || dynamic_i8_attention) && (index == 1 || index == 2);
                const bool qcache_dst = operation == Operation::QUANTIZE_CACHE && index == 2;
                const bool kv_scale = (operation == Operation::RELATIVE_ATTENTION && (index == 7 || index == 8)) ||
                                      (operation == Operation::QUANTIZE_CACHE && index == 3);
                const bool act_operand =
                    bf16_capable &&
                    ((operation == Operation::RESIDUAL_MIX && index + 1 < inputs.size()) ||
                     (operation == Operation::SHORT_CONVOLUTION &&
                      (index == 0 || (spec.attributes.size() > 1 && index == 1) ||
                       (spec.attributes.size() == 1 && index == 2) || (spec.attributes.size() > 1 && index >= 4))) ||
                     (operation == Operation::RELATIVE_ATTENTION &&
                      (index == 0 || index == 3 || index == 4 || index == 5)) ||
                     (operation == Operation::BLEND_EPILOGUE && index == 2) ||
                     ((operation == Operation::ROUTE_EXPERTS || operation == Operation::L2_CLIP ||
                       operation == Operation::QUANTIZE_CACHE) &&
                      index == 0));
                if (kv_cache) {
                    invalid(inputs[index].dtype() != DType::BF16 && inputs[index].dtype() != DType::I8 &&
                                inputs[index].dtype() != DType::U8,
                            "invalid Metal attention KV cache dtype (BF16, I8, or U8 required)");
                } else if (qcache_dst) {
                    invalid(inputs[index].dtype() != DType::I8 && inputs[index].dtype() != DType::U8,
                            "Metal cache quantization expects I8 or U8 cache");
                } else if (kv_scale) {
                    invalid(inputs[index].dtype() != DType::F32 && inputs[index].dtype() != DType::F16,
                            "Metal KV cache scales must be F32 or F16");
                } else if (act_operand) {
                    invalid(!float_activation(inputs[index].dtype()), "invalid Metal fused activation dtype");
                } else {
                    invalid(inputs[index].dtype() != (integer ? DType::I32 : DType::F32),
                            "invalid Metal fused operand dtype");
                }
            }
        auto result = std::make_unique<MetalOperator>(stream_, operation);
        result->dtype = spec.dtype;
        result->epsilon = spec.epsilon;
        result->attributes.assign(spec.attributes.begin(), spec.attributes.end());
        result->dynamic_count = inputs.size();
        const auto& input = inputs[0];
        auto& shape = result->shape;
        shape.assign(input.shape().begin(), input.shape().end());
        if (vq) {
            const auto& routes = inputs[4];
            const bool gated = spec.attributes[0] != 0;
            const std::int32_t dim =
                static_cast<ops::BlockScaledFormat>(spec.attributes[3]) == ops::BlockScaledFormat::VQ3D ? 3 : 4;
            const bool tiled = inputs.size() == 6 && inputs[1].dimensions() == 4 && inputs[2].dimensions() == 4;
            invalid(inputs.size() != 6 || inputs[1].dtype() != DType::U8 || inputs[2].dtype() != DType::U8 ||
                        inputs[3].dtype() != DType::F32 ||
                        (!tiled && (inputs[1].dimensions() != 3 || inputs[2].dimensions() != 3)) ||
                        input.dimensions() != (gated ? 2U : 3U) || routes.dimensions() != 3 ||
                        routes.dtype() != DType::F32 || inputs[5].dtype() != DType::F32 ||
                        inputs[5].dimensions() != 2 || inputs[5].size(0) != 128 || inputs[5].size(1) != 4,
                    "invalid Metal VQ expert operands");
            const auto width = input.size(-1), experts = inputs[1].size(0);
            const std::size_t groups = (width + (dim == 3 ? 47 : 63)) / (dim == 3 ? 48 : 64);
            std::size_t rows = 0;
            if (tiled) {
                const auto blocks = inputs[1].size(1);
                rows = blocks * 64;
                invalid(blocks == 0 || routes.size(2) != 2 || routes.size(1) > experts ||
                            input.size(0) != routes.size(0) || inputs[1].size(2) != groups ||
                            inputs[1].size(3) != 1024 || inputs[2].size(0) != experts || inputs[2].size(1) != blocks ||
                            inputs[2].size(2) != groups || inputs[2].size(3) != 64 ||
                            inputs[3].numel() != experts * rows ||
                            (gated ? blocks % 2 != 0 : input.size(1) != routes.size(1)),
                        "invalid Metal VQ expert geometry");
            } else {
                rows = inputs[1].size(1);
                invalid(routes.size(2) != 2 || routes.size(1) > experts || input.size(0) != routes.size(0) ||
                            inputs[1].size(2) != groups * 16 || inputs[2].size(0) != experts ||
                            inputs[2].size(1) != rows || inputs[2].size(2) != groups ||
                            inputs[3].numel() != experts * rows ||
                            (gated ? rows % 2 != 0 : input.size(1) != routes.size(1)),
                        "invalid Metal VQ expert geometry");
            }
            result->vq_dim = dim;
            if (gated) {
                result->kind = MetalOperator::Kind::VQ_EXPERTS;
                result->vq_gated = true;
                result->gate_cap = std::bit_cast<float>(static_cast<std::int32_t>(spec.attributes[1]));
                result->up_cap = std::bit_cast<float>(static_cast<std::int32_t>(spec.attributes[2]));
                invalid(!std::isfinite(result->gate_cap) || !std::isfinite(result->up_cap) || result->gate_cap <= 0.F ||
                            result->up_cap <= 0.F,
                        "invalid Metal VQ gate caps");
                shape = {static_cast<std::int64_t>(routes.size(0)), static_cast<std::int64_t>(routes.size(1)),
                         static_cast<std::int64_t>(rows / 2)};
            } else {
                result->kind = MetalOperator::Kind::VQ_EXPERTS;
                shape = {static_cast<std::int64_t>(input.size(0)), static_cast<std::int64_t>(rows)};
            }
            return result;
        }
        result->kind = MetalOperator::Kind::FUSED;
        switch (operation) {
            case Operation::ROUTE_EXPERTS:
                invalid(inputs.size() != 2 || input.dimensions() != 2 || inputs[1].dtype() != DType::F32 ||
                            inputs[1].numel() != input.size(1) || spec.attributes.size() != 2 ||
                            spec.attributes[0] <= 0,
                        "invalid Metal expert routing geometry");
                shape = {static_cast<std::int64_t>(input.size(0)), spec.attributes[0], 2};
                break;
            case Operation::RESIDUAL_MIX: {
                const auto& queries = inputs[inputs.size() - 1];
                invalid(inputs.size() < 2 || queries.dtype() != DType::F32 || queries.dimensions() != 2 ||
                            input.dimensions() != 2 || queries.size(1) != input.size(1),
                        "invalid Metal residual mix geometry");
                for (std::size_t index = 0; index + 1 < inputs.size(); ++index)
                    invalid(!float_activation(inputs[index].dtype()) ||
                                !std::ranges::equal(inputs[index].shape(), input.shape()),
                            "Metal residual mix source shapes and dtypes must match");
                shape = {static_cast<std::int64_t>(queries.size(0)), static_cast<std::int64_t>(input.size(0)),
                         static_cast<std::int64_t>(queries.size(1))};
                break;
            }
            case Operation::SHORT_CONVOLUTION:
                if (spec.attributes.size() == 1) {
                    invalid(input.dimensions() != 2 || inputs[1].dimensions() != 2 ||
                                input.size(1) != inputs[1].size(1) || shape[0] < spec.attributes[0],
                            "invalid Metal padded short convolution geometry");
                    shape[0] -= spec.attributes[0] - 1;
                }
                break;
            case Operation::BLEND_PROLOGUE:
                shape.back() *= 2;
                break;
            case Operation::QUANTIZE_CACHE:
                shape = {1};
                break;
            case Operation::GATED_DELTA_RULE:
                shape = {1, static_cast<std::int64_t>(input.numel() / input.size(-1)),
                         static_cast<std::int64_t>(inputs[5].size(0) * inputs[5].size(2))};
                break;
            default:
                break;
        }
        return result;
    }
    auto prepare(const OperatorSpec& spec, TensorInputs inputs) -> std::unique_ptr<Operator> override {
        const metal::AutoreleasePool pool;
        auto result = std::make_unique<MetalOperator>(stream_, spec.operation);
        if (spec.operation == Operation::SCATTER) result->kind = MetalOperator::Kind::SCATTER;
        result->dtype = spec.dtype;
        if (spec.operation == Operation::GREEDY_TOKEN) {
            result->kind = MetalOperator::Kind::GREEDY;
            result->dynamic_count = 1;
            result->shape = {static_cast<std::int64_t>(inputs[0].numel() / inputs[0].size(-1))};
            return result;
        }
        if (spec.operation == Operation::SAMPLE_TOKEN) {
            result->kind = MetalOperator::Kind::SAMPLE_TOKEN;
            result->epsilon = spec.epsilon;
            result->attributes.assign(spec.attributes.begin(), spec.attributes.end());
            result->dynamic_count = 2;
            result->shape = {static_cast<std::int64_t>(inputs[0].numel() / inputs[0].size(-1))};
            return result;
        }
        if (spec.operation == Operation::MARKOV_DRAFT) {
            result->kind = MetalOperator::Kind::MARKOV_DRAFT;
            result->dynamic_count = inputs.size();
            result->attributes.assign(spec.attributes.begin(), spec.attributes.end());
            result->shape = {static_cast<std::int64_t>(inputs[0].size(0))};
            return result;
        }
        if (spec.operation == Operation::CAST && spec.dtype == DType::I8 && spec.epsilon > 0) {
            result->kind = MetalOperator::Kind::QUANTIZE_INT8;
            result->epsilon = spec.epsilon;
            result->dynamic_count = 1;
            result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
            return result;
        }
        if (spec.operation == Operation::CAST && inputs.size() == 1 &&
            inputs[0].device() == tensor::Device::apple_gpu() && inputs[0].is_contiguous() && inputs[0].numel() > 0 &&
            ((inputs[0].dtype() == DType::BF16 && spec.dtype == DType::F32) ||
             (inputs[0].dtype() == DType::F32 && spec.dtype == DType::BF16) ||
             (inputs[0].dtype() == DType::F16 && spec.dtype == DType::F32) ||
             (inputs[0].dtype() == DType::F32 && spec.dtype == DType::F16))) {
            result->kind = MetalOperator::Kind::EAGER;
            result->dynamic_count = 1;
            result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
            return result;
        }
        if (auto fused = prepare_inkling(spec, inputs)) return fused;
        bool device_fp32 = true;
        bool device_same_float = inputs.size() > 0 &&
                                 (inputs[0].dtype() == DType::F32 || inputs[0].dtype() == DType::BF16) &&
                                 spec.dtype == inputs[0].dtype();
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            device_fp32 &= inputs[index].dtype() == DType::F32 && inputs[index].device() == tensor::Device::apple_gpu();
            device_same_float &=
                inputs[index].dtype() == inputs[0].dtype() && inputs[index].device() == tensor::Device::apple_gpu();
        }
        if (device_same_float && spec.operation == Operation::SLICE && inputs.size() == 1 &&
            inputs[0].is_contiguous() && spec.attributes.size() == 3 && spec.attributes[0] >= 0 &&
            static_cast<std::size_t>(spec.attributes[0]) < inputs[0].dimensions() && spec.attributes[1] >= 0 &&
            spec.attributes[2] > 0 &&
            static_cast<std::uint64_t>(spec.attributes[1]) + static_cast<std::uint64_t>(spec.attributes[2]) <=
                inputs[0].size(static_cast<std::size_t>(spec.attributes[0]))) {
            result->kind = MetalOperator::Kind::EAGER;
            result->attributes.assign(spec.attributes.begin(), spec.attributes.end());
            result->dynamic_count = 1;
            result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
            result->shape[static_cast<std::size_t>(spec.attributes[0])] = spec.attributes[2];
            return result;
        }
        if (device_same_float && spec.operation == Operation::CONCAT && inputs.size() >= 1 && inputs.size() <= 4 &&
            spec.attributes.size() == 1 && spec.attributes[0] >= 0 &&
            static_cast<std::size_t>(spec.attributes[0]) < inputs[0].dimensions()) {
            const auto axis = static_cast<std::size_t>(spec.attributes[0]);
            bool ok = true;
            std::int64_t total = 0;
            for (std::size_t i = 0; i < inputs.size() && ok; ++i) {
                ok &= inputs[i].is_contiguous() && inputs[i].dimensions() == inputs[0].dimensions();
                for (std::size_t d = 0; d < inputs[0].dimensions() && ok; ++d)
                    if (d != axis) ok &= inputs[i].size(d) == inputs[0].size(d);
                total += static_cast<std::int64_t>(inputs[i].size(axis));
            }
            if (ok && total > 0) {
                result->kind = MetalOperator::Kind::EAGER;
                result->attributes.assign(spec.attributes.begin(), spec.attributes.end());
                result->dynamic_count = inputs.size();
                result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
                result->shape[axis] = total;
                return result;
            }
        }
        const bool eager_rms_bf16 = spec.operation == Operation::RMS_NORM && inputs.size() == 2 &&
                                    inputs[0].device() == tensor::Device::apple_gpu() &&
                                    inputs[1].device() == tensor::Device::apple_gpu() &&
                                    inputs[1].dtype() == DType::F32 &&
                                    ((inputs[0].dtype() == DType::BF16 && spec.dtype == DType::BF16) ||
                                     (inputs[0].dtype() == DType::F32 && spec.dtype == DType::BF16));
        const bool simple_binary =
            (spec.operation == Operation::ADD || spec.operation == Operation::MULTIPLY) &&
            (std::ranges::equal(inputs[0].shape(), inputs[1].shape()) || inputs[1].numel() == 1 ||
             (inputs[0].dimensions() > 0 && inputs[1].dimensions() == 1 && inputs[1].size(0) == inputs[0].size(-1)));
        if (eager_rms_bf16 ||
            (device_fp32 &&
             (spec.operation == Operation::RMS_NORM || spec.operation == Operation::RMS_NORM_RESIDUAL ||
              spec.operation == Operation::RMS_ROTARY || spec.operation == Operation::ROTARY ||
              spec.operation == Operation::GELU_MULTIPLY || spec.operation == Operation::SILU_MULTIPLY ||
              spec.operation == Operation::SILU_GATE || spec.operation == Operation::TANH ||
              spec.operation == Operation::SIGMOID_MULTIPLY || spec.operation == Operation::STATIC_ROUND ||
              (spec.operation == Operation::GELU && spec.attributes[0]) || simple_binary))) {
            result->kind = MetalOperator::Kind::EAGER;
            result->epsilon = spec.epsilon;
            result->attributes.assign(spec.attributes.begin(), spec.attributes.end());
            result->dynamic_count = inputs.size();
            result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
            if (spec.operation == Operation::SILU_GATE) result->shape.back() /= 2;
            return result;
        }
        if (result->kind == MetalOperator::Kind::SCATTER && ops::is_inplace) {
            result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
            return result;
        }
        if (spec.operation == Operation::CONV1D || spec.operation == Operation::SNAKE_CONV1D) {
            const bool snake = spec.operation == Operation::SNAKE_CONV1D;
            const auto weight_index = snake ? std::size_t{2} : std::size_t{1};
            if (spec.attributes.size() != 4 || inputs.size() != weight_index + 3 ||
                inputs[0].device() != tensor::Device::apple_gpu() || inputs[0].dtype() != DType::F32 ||
                inputs[0].dimensions() != 3 || inputs[0].size(0) != 1 || inputs[weight_index].dtype() != DType::I8)
                throw ops::Failure({ErrorCode::UNSUPPORTED, "unsupported Metal Conv1d geometry"});
            const auto kernel = spec.attributes[0], stride = spec.attributes[1], padding = spec.attributes[2],
                       dilation = spec.attributes[3];
            const auto receptive = dilation * (kernel - 1) + 1;
            const auto numerator = static_cast<std::int64_t>(inputs[0].size(1)) + 2 * padding - receptive;
            if (kernel <= 0 || stride <= 0 || padding < 0 || dilation <= 0 || numerator < 0)
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Metal Conv1d dimensions"});
            const auto output_length = numerator / stride + 1;
            result->kind = MetalOperator::Kind::AUDIO;
            result->audio_attributes = {static_cast<std::int32_t>(kernel), static_cast<std::int32_t>(stride),
                                        static_cast<std::int32_t>(padding), static_cast<std::int32_t>(dilation)};
            result->audio_intermediate_shape = {1, output_length,
                                                static_cast<std::int64_t>(inputs[0].size(2)) * kernel};
            result->shape = {1, output_length, static_cast<std::int64_t>(inputs[weight_index].size(0))};
            result->dtype = DType::F32;
            result->dynamic_count = 1;
            if (snake) result->audio_constant = require(inputs[1].to(tensor::Device::apple_gpu()));
            const auto weight = input_major_weight(inputs[weight_index]);
            result->quantized =
                require(metal::QuantizedLinear::create(weight, inputs[weight_index + 1], inputs[weight_index + 2]));
            auto prepared =
                require(Tensor::empty(result->audio_intermediate_shape, DType::F32, tensor::Device::apple_gpu()));
            require(result->quantized->prepare(prepared));
            return result;
        }
        if (spec.operation == Operation::SNAKE_QUANTIZED_LINEAR) {
            if (spec.attributes.size() != 1 || inputs.size() != 5 ||
                inputs[0].device() != tensor::Device::apple_gpu() || inputs[0].dtype() != DType::F32 ||
                inputs[2].dtype() != DType::I8 || !spec.attributes[0])
                throw ops::Failure({ErrorCode::UNSUPPORTED, "unsupported Metal Snake projection"});
            result->kind = MetalOperator::Kind::AUDIO;
            result->audio_constant = require(inputs[1].to(tensor::Device::apple_gpu()));
            result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
            result->shape.back() = inputs[2].size(0);
            result->dtype = DType::F32;
            result->dynamic_count = 1;
            const auto weight = input_major_weight(inputs[2]);
            result->quantized = require(metal::QuantizedLinear::create(weight, inputs[3], inputs[4]));
            require(result->quantized->prepare(inputs[0]));
            return result;
        }
        if (spec.operation == Operation::CONV_TRANSPOSE_FOLD) {
            if (spec.attributes.size() != 5 || inputs.size() != 2 ||
                inputs[0].device() != tensor::Device::apple_gpu() || inputs[0].dtype() != DType::F32 ||
                inputs[0].dimensions() != 3 || inputs[0].size(0) != 1)
                throw ops::Failure({ErrorCode::UNSUPPORTED, "unsupported Metal transposed convolution"});
            const auto kernel = spec.attributes[0], stride = spec.attributes[1], padding = spec.attributes[2],
                       output_padding = spec.attributes[3], dilation = spec.attributes[4];
            const auto output_length = (static_cast<std::int64_t>(inputs[0].size(1)) - 1) * stride - 2 * padding +
                                       dilation * (kernel - 1) + output_padding + 1;
            if (kernel <= 0 || stride <= 0 || padding < 0 || output_padding < 0 || output_padding >= stride ||
                dilation <= 0 || output_length <= 0 || inputs[0].size(2) % kernel)
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid Metal transposed convolution dimensions"});
            result->kind = MetalOperator::Kind::AUDIO;
            result->audio_attributes = {static_cast<std::int32_t>(kernel), static_cast<std::int32_t>(stride),
                                        static_cast<std::int32_t>(padding), static_cast<std::int32_t>(dilation)};
            result->shape = {1, output_length, static_cast<std::int64_t>(inputs[0].size(2) / kernel)};
            result->dtype = DType::F32;
            result->dynamic_count = 1;
            result->audio_constant = require(inputs[1].to(tensor::Device::apple_gpu()));
            return result;
        }
        if (spec.operation == Operation::SNAKE) {
            if (inputs.size() != 2 || inputs[0].device() != tensor::Device::apple_gpu() ||
                inputs[0].dtype() != DType::F32 || inputs[0].dimensions() != 3)
                throw ops::Failure({ErrorCode::UNSUPPORTED, "unsupported Metal Snake activation"});
            result->kind = MetalOperator::Kind::AUDIO;
            result->audio_constant = require(inputs[1].to(tensor::Device::apple_gpu()));
            result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
            result->dtype = DType::F32;
            result->dynamic_count = 1;
            return result;
        }
        if (spec.operation == Operation::QUANTIZED_LINEAR) {
            const auto rows = inputs[0].numel() / inputs[0].size(-1);
            const auto bias = inputs[3].data<float>();
            const auto use_fp16 = rows >= 4 && spec.attributes[0] && bias &&
                                  std::ranges::all_of(*bias, [](float value) { return value == 0.F; });
            if (use_fp16) {
                const std::array<std::int64_t, 2> matrix_shape{static_cast<std::int64_t>(inputs[1].size(0)),
                                                               static_cast<std::int64_t>(inputs[0].size(-1))};
                const auto key =
                    std::tuple{require(inputs[1].host_bytes()).data(), require(inputs[2].host_bytes()).data(),
                               std::int32_t{8}, static_cast<std::int32_t>(inputs[0].size(-1))};
                auto found = prefill_weights_.find(key);
                const auto matrix_bytes =
                    static_cast<std::size_t>(matrix_shape[0]) * matrix_shape[1] * sizeof(_Float16);
                if (found != prefill_weights_.end() ||
                    (stream_.prefill_cache_limit >= stream_.expanded_bytes &&
                     matrix_bytes <= stream_.prefill_cache_limit - stream_.expanded_bytes)) {
                    result->kind = MetalOperator::Kind::PACKED_LINEAR;
                    result->dynamic_count = 1;
                    result->packed_bits = 8;
                    result->packed_group = inputs[0].size(-1);
                    result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
                    result->shape.back() = inputs[1].size(0);
                    if (found == prefill_weights_.end()) {
                        auto expanded = require(Tensor::empty({matrix_shape.begin(), matrix_shape.end()}, DType::F16,
                                                              tensor::Device::apple_gpu()));
                        auto device_weight = require(inputs[1].to(tensor::Device::apple_gpu()));
                        auto device_scales = require(inputs[2].to(tensor::Device::apple_gpu()));
                        stream_.retain(device_weight);
                        stream_.retain(device_scales);
                        stream_.retain(expanded);
                        require(metal::encode_expand_packed_weight(stream_.commands(), device_weight, device_scales,
                                                                   expanded, 8, result->packed_group));
                        found = prefill_weights_.emplace(key, PrefillWeight{inputs[1], inputs[2], std::move(expanded)})
                                    .first;
                        stream_.expanded_bytes += found->second.value.nbytes();
                    }
                    result->prefill_weight = found->second.value;
                    std::vector<std::int64_t> program_key(inputs[0].shape().begin(), inputs[0].shape().end());
                    program_key.push_back(matrix_shape[0]);
                    program_key.push_back(-8);
                    auto program = prefill_programs_.find(program_key);
                    if (program == prefill_programs_.end()) {
                        auto graph = require(metal::Graph::create());
                        const std::array feeds{graph.placeholder(inputs[0].shape(), DType::F32),
                                               graph.placeholder(matrix_shape, DType::F16)};
                        const auto hidden = graph.matmul(graph.cast(feeds[0], DType::F16), feeds[1], false, true);
                        const std::array outputs{graph.cast(hidden, DType::F32)};
                        auto executable = std::make_shared<metal::Executable>(require(graph.compile(feeds, outputs)));
                        if (prefill_programs_.size() >= 128) prefill_programs_.clear();
                        program = prefill_programs_.emplace(std::move(program_key), std::move(executable)).first;
                    }
                    result->prefill_executable = program->second;
                    return result;
                }
            }
            result->kind = MetalOperator::Kind::QUANTIZED_LINEAR;
            result->dynamic_count = 1;
            const auto weight = spec.attributes[0] ? input_major_weight(inputs[1]) : inputs[1];
            result->quantized = require(metal::QuantizedLinear::create(weight, inputs[2], inputs[3]));
            require(result->quantized->prepare(inputs[0]));
            result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
            result->shape.back() = inputs[1].size(spec.attributes[0] ? 0 : 1);
            return result;
        }
        if (spec.operation == Operation::GATED_FEED_FORWARD && inputs.size() == 5 && spec.attributes[0] == 8) {
            result->kind = MetalOperator::Kind::GATED_FEED_FORWARD;
            result->packed_bits = spec.attributes[0];
            result->packed_input_scale = spec.epsilon;
            result->dynamic_count = 1;
            result->ffn_gate_up_weight = require(inputs[1].to(tensor::Device::apple_gpu()));
            result->ffn_gate_up_scales = require(inputs[2].to(tensor::Device::apple_gpu()));
            result->ffn_down_weight = require(inputs[3].to(tensor::Device::apple_gpu()));
            result->ffn_down_scales = require(inputs[4].to(tensor::Device::apple_gpu()));
            result->ffn_gate_up_output_scale = std::bit_cast<float>(static_cast<std::int32_t>(spec.attributes[3]));
            result->ffn_down_input_scale = std::bit_cast<float>(static_cast<std::int32_t>(spec.attributes[4]));
            result->ffn_down_output_scale = std::bit_cast<float>(static_cast<std::int32_t>(spec.attributes[5]));
            result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
            result->shape.back() = inputs[3].size(0);
            return result;
        }
        if (spec.operation == Operation::PACKED_LINEAR) {
            result->kind = MetalOperator::Kind::PACKED_LINEAR;
            result->vector_projection = spec.vector_projection;
            result->dynamic_count = 1;
            result->packed_bits = spec.attributes[0];
            result->packed_group = spec.attributes[1];
            result->packed_input_scale = spec.epsilon;
            result->packed_output_scale = std::bit_cast<float>(static_cast<std::int32_t>(spec.attributes[2]));
            result->packed_weight = require(inputs[1].to(tensor::Device::apple_gpu()));
            result->packed_scales = require(inputs[2].to(tensor::Device::apple_gpu()));
            if (inputs.size() >= 4) {
                if (!std::ranges::equal(inputs[3].shape(), inputs[2].shape()) || spec.dtype != DType::F32 ||
                    result->packed_input_scale > 0 || result->packed_output_scale > 0)
                    throw ops::Failure({ErrorCode::UNSUPPORTED, "unsupported Metal affine packed projection"});
                result->packed_zeros = require(inputs[3].to(tensor::Device::apple_gpu()));
                if (inputs.size() == 5) result->packed_global = require(inputs[4].to(tensor::Device::apple_gpu()));
            }
            result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
            result->shape.back() = inputs[1].size(0);
            if (!spec.packed_prefill && !spec.vector_projection && inputs[0].numel() / inputs[0].size(-1) >= 4 &&
                (result->packed_input_scale > 0 || result->packed_output_scale > 0)) {
                const std::array<std::int64_t, 2> matrix_shape{static_cast<std::int64_t>(inputs[1].size(0)),
                                                               static_cast<std::int64_t>(inputs[0].size(-1))};
                const auto key =
                    std::tuple{require(inputs[1].host_bytes()).data(), require(inputs[2].host_bytes()).data(),
                               result->packed_bits, result->packed_group};
                auto found = prefill_weights_.find(key);
                const auto matrix_bytes =
                    static_cast<std::size_t>(matrix_shape[0]) * matrix_shape[1] * sizeof(_Float16);
                if (found != prefill_weights_.end() ||
                    (stream_.prefill_cache_limit >= stream_.expanded_bytes &&
                     matrix_bytes <= stream_.prefill_cache_limit - stream_.expanded_bytes)) {
                    if (found == prefill_weights_.end()) {
                        const auto columns = inputs[1].size(0), width = inputs[0].size(-1);
                        auto expanded = require(
                            Tensor::empty({static_cast<std::int64_t>(columns), static_cast<std::int64_t>(width)},
                                          DType::F16, tensor::Device::apple_gpu()));
                        stream_.retain(result->packed_weight);
                        stream_.retain(result->packed_scales);
                        stream_.retain(expanded);
                        require(metal::encode_expand_packed_weight(stream_.commands(), result->packed_weight,
                                                                   result->packed_scales, expanded, result->packed_bits,
                                                                   result->packed_group));
                        found = prefill_weights_.emplace(key, PrefillWeight{inputs[1], inputs[2], std::move(expanded)})
                                    .first;
                        stream_.expanded_bytes += found->second.value.nbytes();
                    }
                    result->prefill_weight = found->second.value;
                    std::vector<std::int64_t> program_key(inputs[0].shape().begin(), inputs[0].shape().end());
                    program_key.push_back(matrix_shape[0]);
                    program_key.push_back(spec.epsilon > 0);
                    auto program = prefill_programs_.find(program_key);
                    if (program == prefill_programs_.end()) {
                        auto graph = require(metal::Graph::create());
                        const std::array feeds{
                            graph.placeholder(inputs[0].shape(), spec.epsilon > 0 ? DType::F16 : DType::F32),
                            graph.placeholder(matrix_shape, DType::F16)};
                        const auto hidden = graph.matmul(graph.cast(feeds[0], DType::F16), feeds[1], false, true);
                        const std::array outputs{graph.cast(hidden, DType::F32)};
                        auto executable = std::make_shared<metal::Executable>(require(graph.compile(feeds, outputs)));
                        if (prefill_programs_.size() >= 128) prefill_programs_.clear();
                        program = prefill_programs_.emplace(std::move(program_key), std::move(executable)).first;
                    }
                    result->prefill_executable = program->second;
                }
            }
            return result;
        }
        if (spec.operation == Operation::LINEAR && inputs.size() == 2 && spec.attributes.size() == 1 &&
            spec.attributes[0] != 0 && inputs[0].device() == tensor::Device::apple_gpu() &&
            inputs[1].device() == tensor::Device::apple_gpu() && inputs[0].is_contiguous() &&
            inputs[1].is_contiguous() && inputs[0].dtype() == DType::BF16 && inputs[1].dtype() == DType::BF16 &&
            (spec.dtype == DType::BF16 || spec.dtype == DType::F32) && inputs[0].dimensions() >= 2 &&
            inputs[1].dimensions() == 2 && inputs[0].size(-1) == inputs[1].size(1) && inputs[0].numel() <= UINT32_MAX &&
            inputs[1].numel() <= UINT32_MAX) {
            const auto rows = inputs[0].numel() / inputs[0].size(-1);
            if (rows <= UINT32_MAX / inputs[1].size(0) && (rows < 16 || metal::supports_mpp())) {
                result->kind = MetalOperator::Kind::BF16_LINEAR;
                result->dynamic_count = 2;
                result->shape.assign(inputs[0].shape().begin(), inputs[0].shape().end());
                result->shape.back() = inputs[1].size(0);
                return result;
            }
        }
        auto graph = require(metal::Graph::create());
        std::vector<metal::Value> operands, feeds;
        const bool paired = spec.operation == Operation::RESIDUAL_NORM;
        const std::size_t parameter_start = paired ? 2 : 1;
        // Bind large GPU-resident linear weights as placeholders instead of graph constants so MPSGraph reads the
        // existing Metal buffer zero-copy instead of duplicating ~1.1 GiB of vision weights per compilation.
        const auto zero_copy_gpu_linear = [&] {
            if (spec.operation != Operation::LINEAR || inputs.size() < 2 || inputs[1].nbytes() <= 64 * 1024)
                return false;
            for (std::size_t index = parameter_start; index < inputs.size(); ++index) {
                if (inputs[index].device() != tensor::Device::apple_gpu() || !inputs[index].is_contiguous() ||
                    inputs[index].storage_offset() != 0)
                    return false;
            }
            return true;
        }();
        const auto constant = !spec.dynamic_parameters && !zero_copy_gpu_linear &&
                              (spec.operation == Operation::LINEAR || spec.operation == Operation::LAYER_NORM ||
                               spec.operation == Operation::RMS_NORM || paired);
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            if (constant && index >= parameter_start)
                operands.push_back(graph.constant(inputs[index]));
            else {
                auto value = graph.placeholder(inputs[index].shape(), inputs[index].dtype());
                operands.push_back(value);
                feeds.push_back(value);
            }
        }
        result->dynamic_count = feeds.size();
        metal::Value output;
        metal::Value residual;
        const std::array<std::int64_t, 1> axis{static_cast<std::int64_t>(inputs[0].dimensions()) - 1};
        switch (spec.operation) {
            case Operation::GELU_MULTIPLY:
                throw ops::Failure({ErrorCode::UNSUPPORTED, "GELU multiplication requires direct kernel"});
            case Operation::SILU_MULTIPLY:
                throw ops::Failure({ErrorCode::UNSUPPORTED, "SiLU multiplication is not implemented on Metal"});
            case Operation::SILU_GATE:
                throw ops::Failure({ErrorCode::UNSUPPORTED, "split SiLU is not implemented on Metal"});
            case Operation::RMS_ROTARY:
                throw ops::Failure({ErrorCode::UNSUPPORTED, "RMS rotary requires direct kernel"});
            case Operation::GATED_FEED_FORWARD:
                throw ops::Failure({ErrorCode::UNSUPPORTED, "gated feed-forward requires direct kernels"});
            case Operation::GREEDY_TOKEN:
                throw ops::Failure({ErrorCode::UNSUPPORTED, "greedy selection must use the direct kernel"});
            case Operation::ADD:
                output = graph.add(operands[0], operands[1]);
                break;
            case Operation::MULTIPLY:
                output = graph.multiply(operands[0], operands[1]);
                break;
            case Operation::ATTENTION: {
                const auto heads = spec.attributes[0];
                const auto head_width = static_cast<std::int64_t>(inputs[0].size(2)) / heads;
                if (spec.attributes.size() >= 2) {
                    const auto key_heads = spec.attributes[1];
                    const auto queries = static_cast<std::int64_t>(inputs[0].size(1));
                    const bool sliced = spec.attributes.size() >= 4;
                    const auto key_start = sliced ? spec.attributes[2] : 0;
                    const auto key_length = sliced ? spec.attributes[3] : static_cast<std::int64_t>(inputs[1].size(1));
                    // Keys or values restricted to cache slots [key_start, key_start + key_length).
                    const auto keys = [&](std::size_t index) {
                        return key_start || key_length != static_cast<std::int64_t>(inputs[index].size(1))
                                   ? graph.slice(operands[index], 1, key_start, key_length)
                                   : operands[index];
                    };
                    const auto kv_dtype = inputs[1].dtype();
                    const bool mixed_kv = kv_dtype != inputs[0].dtype();
                    // Additive mask padded to `rank`. Causal attention (attributes[5]) builds it on the device from
                    // the I32 query positions in operand 3.
                    const auto mask = [&](std::size_t rank, DType mask_dtype) {
                        const bool causal = spec.attributes.size() >= 7 && spec.attributes[5] == 1;
                        std::vector<std::int64_t> shape{1, 1, queries, key_length};
                        if (!causal) shape.assign(inputs[3].shape().begin(), inputs[3].shape().end());
                        const auto given = shape.size();
                        shape.insert(shape.begin(), rank - given, 1);
                        if (rank == 5 && given == 4) shape[0] = std::exchange(shape[1], 1);
                        auto value =
                            causal
                                ? graph.causal_mask(operands[3], key_length, key_start, spec.attributes[6], mask_dtype)
                                : (inputs[3].dtype() == mask_dtype ? operands[3] : graph.cast(operands[3], mask_dtype));
                        return graph.reshape(value, shape);
                    };
                    if (sliced && queries >= 128 && inputs[3].dimensions() <= 4 && (mixed_kv || heads == key_heads)) {
                        const std::array<std::int64_t, 4> axes{0, 2, 1, 3};
                        const auto split = [&](std::size_t index, metal::Value operand, std::int64_t length) {
                            const auto batch = static_cast<std::int64_t>(inputs[index].size(0));
                            const auto h = index == 0 ? heads : key_heads;
                            return graph.transpose(graph.reshape(operand, {batch, length, h, head_width}), axes);
                        };
                        auto q = mixed_kv ? graph.cast(operands[0], kv_dtype) : operands[0];
                        auto hidden = graph.scaled_dot_product_attention(
                            split(0, q, queries), split(1, keys(1), key_length), split(2, keys(2), key_length),
                            mask(4, kv_dtype), spec.epsilon);
                        if (mixed_kv) hidden = graph.cast(hidden, inputs[0].dtype());
                        output = graph.reshape(graph.transpose(hidden, axes), inputs[0].shape());
                        break;
                    }
                    const std::array<std::int64_t, 5> axes{0, 2, 3, 1, 4};
                    const auto split = [&](std::size_t index, metal::Value operand, std::int64_t length) {
                        const auto batch = static_cast<std::int64_t>(inputs[index].size(0));
                        const auto group = index == 0 ? heads / key_heads : 1;
                        return graph.transpose(graph.reshape(operand, {batch, length, key_heads, group, head_width}),
                                               axes);
                    };
                    // Keep K/V in their storage dtype (e.g. BF16) to avoid widening the full cache; keep softmax in
                    // F32.
                    const auto query = split(0, mixed_kv ? graph.cast(operands[0], kv_dtype) : operands[0], queries);
                    auto scores = graph.matmul(query, split(1, keys(1), key_length), false, true);
                    if (mixed_kv) scores = graph.cast(scores, DType::F32);
                    scores =
                        graph.add(graph.multiply(scores, graph.scalar(spec.epsilon, DType::F32)), mask(5, DType::F32));
                    auto weights = graph.softmax(scores, 4);
                    if (mixed_kv) weights = graph.cast(weights, kv_dtype);
                    auto hidden = graph.matmul(weights, split(2, keys(2), key_length));
                    if (mixed_kv) hidden = graph.cast(hidden, inputs[0].dtype());
                    const std::array<std::int64_t, 5> merge{0, 3, 1, 2, 4};
                    output = graph.reshape(graph.transpose(hidden, merge), inputs[0].shape());
                    break;
                }
                const auto kv_dtype = inputs[1].dtype();
                const bool mixed_kv = kv_dtype != inputs[0].dtype();
                const std::array<std::int64_t, 4> axes{0, 2, 1, 3};
                const auto split = [&](std::size_t index) {
                    auto value = index == 0 && mixed_kv ? graph.cast(operands[0], kv_dtype) : operands[index];
                    return graph.transpose(
                        graph.reshape(value, {static_cast<std::int64_t>(inputs[index].size(0)),
                                              static_cast<std::int64_t>(inputs[index].size(1)), heads, head_width}),
                        axes);
                };
                auto scores = graph.matmul(split(0), split(1), false, true);
                if (mixed_kv) scores = graph.cast(scores, DType::F32);
                const auto scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(head_width)));
                scores = graph.multiply(scores, graph.scalar(scale, DType::F32));
                if (inputs.size() == 4) scores = graph.add(scores, operands[3]);
                auto weights = graph.softmax(scores, 3);
                if (mixed_kv) weights = graph.cast(weights, kv_dtype);
                auto hidden = graph.matmul(weights, split(2));
                if (mixed_kv) hidden = graph.cast(hidden, inputs[0].dtype());
                output = graph.reshape(graph.transpose(hidden, axes), inputs[0].shape());
                break;
            }
            case Operation::CAST:
                output = graph.cast(operands[0], spec.dtype);
                break;
            case Operation::MATMUL:
            case Operation::LINEAR:
                output = graph.matmul(operands[0], operands[1], false, spec.attributes[0]);
                if (spec.operation == Operation::LINEAR && operands.size() == 3) {
                    output = graph.cast(output, DType::F32);
                    output = graph.add(output, operands[2]);
                } else {
                    output = graph.cast(output, spec.dtype);
                }
                break;
            case Operation::GELU: {
                if (spec.attributes[0]) {
                    auto square = graph.multiply(operands[0], operands[0]);
                    auto cubic = graph.multiply(square, operands[0]);
                    auto inner = graph.add(operands[0], graph.multiply(cubic, graph.scalar(0.044715F, DType::F32)));
                    auto probability =
                        graph.add(graph.scalar(1.F, DType::F32),
                                  graph.tanh(graph.multiply(
                                      inner, graph.scalar(std::sqrt(2.F / 3.14159265358979323846F), DType::F32))));
                    output = graph.multiply(graph.multiply(operands[0], graph.scalar(0.5F, DType::F32)), probability);
                    break;
                }
                auto normalized = graph.multiply(operands[0], graph.scalar(std::sqrt(2.0F) / 2.0F, DType::F32));
                auto half = graph.scalar(0.5F, DType::F32);
                output = graph.multiply(operands[0], graph.add(graph.multiply(graph.erf(normalized), half), half));
                break;
            }
            case Operation::ROTARY: {
                const auto width = static_cast<std::int64_t>(inputs[0].size(3) / 2);
                auto first = graph.slice(operands[0], 3, 0, width);
                auto second = graph.slice(operands[0], 3, width, width);
                const std::array parts{
                    graph.subtract(graph.multiply(first, operands[1]), graph.multiply(second, operands[2])),
                    graph.add(graph.multiply(second, operands[1]), graph.multiply(first, operands[2]))};
                output = graph.concat(parts, 3);
                break;
            }
            case Operation::TANH:
                output = graph.tanh(operands[0]);
                break;
            case Operation::RMS_NORM: {
                auto square = graph.multiply(operands[0], operands[0]);
                auto mean_square =
                    graph.multiply(graph.reduce_sum(square, axis), graph.scalar(1.F / inputs[0].size(-1), DType::F32));
                auto zero = graph.scalar(0.F, DType::F32);
                output = graph.normalize(operands[0], zero, mean_square, operands[1], zero, spec.epsilon);
                break;
            }
            case Operation::RESIDUAL_NORM:
            case Operation::LAYER_NORM: {
                auto input = paired ? graph.add(operands[0], operands[1]) : operands[0];
                if (paired) residual = input;
                auto reciprocal = graph.scalar(1.0F / inputs[0].size(-1), DType::F32);
                auto mean = graph.multiply(graph.reduce_sum(input, axis), reciprocal);
                auto centered = graph.subtract(input, mean);
                auto variance = graph.multiply(graph.reduce_sum(graph.multiply(centered, centered), axis), reciprocal);
                output = graph.normalize(input, mean, variance, operands[parameter_start],
                                         operands[parameter_start + 1], spec.epsilon);
                break;
            }
            case Operation::SOFTMAX:
                output = graph.softmax(operands[0], axis[0]);
                break;
            case Operation::LOG_SOFTMAX: {
                auto shifted = graph.subtract(operands[0], graph.reduce_max(operands[0], axis));
                output = graph.subtract(shifted, graph.log(graph.reduce_sum(graph.exp(shifted), axis)));
                break;
            }
            case Operation::TRANSPOSE:
                output = graph.transpose(operands[0], spec.attributes);
                break;
            case Operation::SLICE:
                output = graph.slice(operands[0], spec.attributes[0], spec.attributes[1], spec.attributes[2]);
                break;
            case Operation::GATHER:
                output = graph.gather(operands[0], operands[1], spec.attributes[0]);
                break;
            case Operation::CONCAT:
                output = graph.concat(operands, spec.attributes[0]);
                break;
            case Operation::SCATTER:
                output = graph.scatter(
                    operands[0],
                    inputs[1].dtype() == inputs[0].dtype() ? operands[1] : graph.cast(operands[1], inputs[0].dtype()),
                    operands[2], 1);
                break;
            default:
                throw ops::Failure({ErrorCode::UNSUPPORTED, "unsupported eager Metal operation"});
        }
        const std::array outputs{output, residual};
        result->executable = require(graph.compile(feeds, std::span(outputs).first(paired ? 2 : 1)));
        result->shape = require(result->executable->output_shapes()).front();
        return result;
    }

private:
    struct PrefillWeight {
        Tensor source, scale, value;
    };
    std::map<std::tuple<const std::byte*, const std::byte*, std::int32_t, std::int32_t>, PrefillWeight>
        prefill_weights_;
    std::map<std::vector<std::int64_t>, std::shared_ptr<const metal::Executable>> prefill_programs_;
    Stream stream_;
};
} // namespace
} // namespace kidi::metal

auto kidi::runtime::metal_operators() -> std::unique_ptr<OperatorBackend> {
    return std::make_unique<metal::MetalBackend>();
}