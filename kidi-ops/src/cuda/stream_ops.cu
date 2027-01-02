#include "cuda/stream_ops.h"
#include "cuda/block_float.cuh"
#include "cuda/dense_gemm.h"

namespace kidi::cuda {
namespace {
namespace kernel {

constexpr int THREADS = 256;

/// Sums one value per thread across the block and returns the total to every thread.
__device__ float block_sum(float value, float* shared) {
    for (int offset = 16; offset; offset >>= 1) value += __shfl_xor_sync(0xffffffffU, value, offset);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = value;
    __syncthreads();
    float total = 0.F;
#pragma unroll
    for (int warp = 0; warp < THREADS / 32; ++warp) total += shared[warp];
    return total;
}

__device__ float sigmoid(float value) { return 1.F / (1.F + expf(-value)); }

__device__ float stream_share(const View& shares, std::int64_t token, std::int64_t index, std::int64_t streams) {
    return 2.F * sigmoid(read(shares, index + (token + 1) * (shares.shape[1] - streams)));
}

/// Block (token, stream): output = streams * weight * scale / rms(streams), flattened to [tokens, streams * hidden].
__global__ void __launch_bounds__(THREADS) stream_norm(const __grid_constant__ Launch plan) {
    __shared__ float shared[THREADS / 32];
    const auto streams = plan.inputs[0].shape[1], hidden = plan.inputs[0].shape[2];
    const auto base = (static_cast<std::int64_t>(blockIdx.x) * streams + blockIdx.y) * hidden;
    const auto* weight = static_cast<const float*>(address(plan.inputs[1])) + blockIdx.y * hidden;
    float sum = 0.F;
    for (std::int64_t column = threadIdx.x; column < hidden; column += THREADS) {
        const float value = read(plan.inputs[0], base + column);
        sum = fmaf(value, value, sum);
    }
    const float factor = __int_as_float(static_cast<int>(plan.attributes[0])) *
                         rsqrtf(block_sum(sum, shared) / static_cast<float>(hidden) + plan.epsilon);
    for (std::int64_t column = threadIdx.x; column < hidden; column += THREADS)
        write(plan.output, base + column, read(plan.inputs[0], base + column) * factor * weight[column]);
}

/// One block updates and normalizes one stream row, retaining Qwen4's 2048 values across the reduction in registers.
template <int Width, bool Bfloat = false>
__global__ void __launch_bounds__(THREADS) stream_add_norm(const __grid_constant__ Launch plan, float* updated) {
    __shared__ float shared[THREADS / 32];
    const auto streams = plan.inputs[0].shape[1], hidden = Width ? Width : plan.inputs[0].shape[2];
    const auto token = static_cast<std::int64_t>(blockIdx.x), row = token * streams + blockIdx.y;
    const auto base = row * hidden;
    const auto* old = static_cast<const float*>(address(plan.inputs[0])) + base;
    const auto* weight = static_cast<const float*>(address(plan.inputs[1])) + blockIdx.y * hidden;
    const float share = stream_share(plan.inputs[3], token, row, streams);
    const auto columns = [&](auto fn) {
        if constexpr (Width) {
#pragma unroll
            for (int item = 0; item < Width / THREADS; ++item) fn(threadIdx.x + item * THREADS, item);
        } else {
            for (std::int64_t column = threadIdx.x; column < hidden; column += THREADS) fn(column, 0);
        }
    };
    float saved[Width ? Width / THREADS : 1];
    float sum = 0.F;
    columns([&](auto column, int item) {
        const auto at = token * hidden + column;
        const float delta = Bfloat ? __bfloat162float(static_cast<const __nv_bfloat16*>(address(plan.inputs[2]))[at])
                                   : read(plan.inputs[2], at);
        const float value = fmaf(share, delta, old[column]);
        updated[base + column] = value;
        if constexpr (Width) saved[item] = value;
        sum = fmaf(value, value, sum);
    });
    const float factor = __int_as_float(static_cast<int>(plan.attributes[0])) *
                         rsqrtf(block_sum(sum, shared) / static_cast<float>(hidden) + plan.epsilon);
    columns([&](auto column, int item) {
        const float value = Width ? saved[item] : updated[base + column];
        const float normed = value * factor * weight[column];
        if constexpr (Bfloat)
            static_cast<__nv_bfloat16*>(address(plan.output))[base + column] = __float2bfloat16(normed);
        else
            write(plan.output, base + column, normed);
    });
}

/// output[token, h] = sum over streams of sigmoid(gate) * normed.
__global__ void stream_mix(const __grid_constant__ Launch plan) {
    const auto index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<std::int64_t>(plan.elements)) return;
    const auto hidden = plan.output.shape[2], streams = plan.attributes[0];
    const auto token = index / hidden, column = index % hidden;
    float sum = 0.F;
    for (std::int64_t stream = 0; stream < streams; ++stream) {
        const auto source = (token * streams + stream) * hidden + column;
        sum = fmaf(sigmoid(read(plan.inputs[0], source)), read(plan.inputs[1], source), sum);
    }
    write(plan.output, index, sum);
}

/// output[token, s, h] = streams + 2 * sigmoid(share[token, s]) * update[token, h].
__global__ void stream_add(const __grid_constant__ Launch plan) {
    const auto index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= static_cast<std::int64_t>(plan.elements)) return;
    const auto streams = plan.output.shape[1], hidden = plan.output.shape[2];
    const auto row = index / hidden, token = row / streams;
    const float share = stream_share(plan.inputs[2], token, row, streams);
    static_cast<float*>(address(plan.output))[index] =
        fmaf(share, read(plan.inputs[1], token * hidden + index % hidden),
             static_cast<const float*>(address(plan.inputs[0]))[index]);
}

/// Block (token, head) hashes the token with its predecessors and decodes that head's table row. `history` holds the
/// previous ngram_size - 1 tokens, oldest first, relative to the EOS token so that zeros mean an empty context.
template <bool Packed>
__global__ void __launch_bounds__(THREADS) ngram_lookup(const __grid_constant__ Launch plan) {
    const auto size = plan.attributes[0], eos = plan.attributes[1];
    const auto stored_width = plan.inputs[2].shape[1];
    const auto width = Packed ? plan.attributes[3] : stored_width, heads = plan.output.shape[1] / width;
    const auto token = static_cast<std::int64_t>(blockIdx.x), head = static_cast<std::int64_t>(blockIdx.y);
    const auto* tokens = static_cast<const int*>(address(plan.inputs[0]));
    const auto* history = request_base<const int>(plan.inputs[1], token);
    const auto* multipliers = static_cast<const long long*>(address(plan.inputs[3]));
    const auto *sizes = multipliers + size, *offsets = sizes + heads;
    const bool batched = is_table(plan.inputs[1]);
    const auto lags = head / (heads / (size - 1)) + 1;
    auto hash = static_cast<unsigned long long>(tokens[token]) * static_cast<unsigned long long>(multipliers[0]);
    bool ended = false; // an EOS token hides everything before it
    for (std::int64_t lag = 1; lag <= lags; ++lag) {
        const auto source = (batched ? 0 : token) - lag;
        const auto previous = source >= 0 ? tokens[source] : history[size - 1 + source] + eos;
        ended = ended || previous == eos;
        hash ^=
            static_cast<unsigned long long>(ended ? eos : previous) * static_cast<unsigned long long>(multipliers[lag]);
    }
    const auto row = static_cast<std::int64_t>(hash % static_cast<unsigned long long>(sizes[head])) + offsets[head];
    const auto* codes = static_cast<const unsigned char*>(address(plan.inputs[2])) + row * stored_width;
    const float scale = __int_as_float(static_cast<int>(plan.attributes[2]));
    const auto output = (token * heads + head) * width;
    if constexpr (Packed) {
        const auto* scales = static_cast<const unsigned char*>(address(plan.inputs[4])) + row * (stored_width / 8);
        for (std::int64_t byte = threadIdx.x; 2 * byte < width; byte += THREADS) {
            const float factor = decode_e4m3(scales[byte / 8]) * scale;
            const auto packed = codes[byte];
            write(plan.output, output + 2 * byte, decode_e2m1(packed & 15) * factor);
            if (2 * byte + 1 < width) write(plan.output, output + 2 * byte + 1, decode_e2m1(packed >> 4) * factor);
        }
    } else {
        for (std::int64_t column = threadIdx.x; column < width; column += THREADS)
            write(plan.output, output + column, decode_e4m3(codes[column]) * scale);
    }
}

/// Keeps each request's last tokens; runs after ngram_lookup has read them.
__global__ void ngram_history(const __grid_constant__ Launch plan) {
    const auto kept = plan.attributes[0] - 1, eos = plan.attributes[1];
    const auto* tokens = static_cast<const int*>(address(plan.inputs[0]));
    const bool batched = is_table(plan.inputs[1]);
    const auto count = batched ? 1 : plan.inputs[0].shape[0];
    const auto request = static_cast<std::int64_t>(blockIdx.x);
    auto* history = request_base<int>(plan.inputs[1], request);
    for (std::int64_t slot = 0; slot < kept; ++slot) {
        const auto source = count - kept + slot;
        history[slot] = source < 0 ? history[slot + count] : tokens[request + source] - static_cast<int>(eos);
    }
}

/// Block (token, stream): gate = signed_sqrt(keys . queries / sqrt(hidden)); output = sigmoid(gate) * values[token].
__global__ void __launch_bounds__(THREADS) ngram_gate(const __grid_constant__ Launch plan) {
    __shared__ float shared[THREADS / 32];
    const auto streams = plan.output.shape[1], hidden = plan.output.shape[2];
    const auto token = static_cast<std::int64_t>(blockIdx.x);
    const auto base = (token * streams + blockIdx.y) * hidden;
    float sum = 0.F;
    for (std::int64_t column = threadIdx.x; column < hidden; column += THREADS)
        sum = fmaf(read(plan.inputs[0], base + column), read(plan.inputs[1], base + column), sum);
    const float similarity = block_sum(sum, shared) * rsqrtf(static_cast<float>(hidden));
    const float root = similarity == 0.F ? 0.F : copysignf(sqrtf(fmaxf(fabsf(similarity), 1e-6F)), similarity);
    const float gate = sigmoid(root);
    for (std::int64_t column = threadIdx.x; column < hidden; column += THREADS)
        write(plan.output, base + column, gate * read(plan.inputs[2], token * hidden + column));
}

} // namespace kernel

auto fail(bool invalid, const char* what) -> void {
    if (invalid) throw std::runtime_error(std::string("CUDA: invalid ") + what);
}

auto floating(const Tensor& tensor) -> bool { return tensor.type == Type::F32 || tensor.type == Type::BF16; }

auto valid_stream_add(const Tensor& streams, const Tensor& update, const Tensor& shares) -> bool {
    return streams.rank == 3 && streams.type == Type::F32 && floating(update) && floating(shares) &&
           static_cast<std::int64_t>(update.elements()) == streams.shape[0] * streams.shape[2] && shares.rank == 2 &&
           shares.shape[0] == streams.shape[0] && shares.shape[1] >= streams.shape[1];
}

auto blocks(std::size_t elements) -> unsigned {
    return static_cast<unsigned>((elements + kernel::THREADS - 1) / kernel::THREADS);
}

} // namespace

auto is_stream_operation(Op operation) -> bool {
    return operation == Op::STREAM_NORM || operation == Op::STREAM_MIX || operation == Op::STREAM_ADD ||
           operation == Op::NGRAM_LOOKUP || operation == Op::NGRAM_GATE;
}

auto infer_stream_operation(Descriptor& descriptor, Type requested) -> void {
    const auto& inputs = descriptor.inputs;
    auto& output = descriptor.output;
    const auto count = descriptor.input_count;
    output.type = requested == Type::BF16 ? Type::BF16 : Type::F32;
    switch (descriptor.operation) {
        case Op::STREAM_NORM:
            fail((count != 2 && count != 4) || descriptor.attribute_count != 1 || inputs[0].rank != 3 ||
                     !floating(inputs[0]) || inputs[1].type != Type::F32 ||
                     static_cast<std::int64_t>(inputs[1].elements()) != inputs[0].shape[1] * inputs[0].shape[2] ||
                     !(descriptor.epsilon > 0),
                 "stream norm");
            fail(count == 4 && !valid_stream_add(inputs[0], inputs[2], inputs[3]), "stream add before norm");
            output.rank = 2;
            output.shape = {inputs[0].shape[0], inputs[0].shape[1] * inputs[0].shape[2]};
            return;
        case Op::STREAM_MIX: {
            const auto streams = descriptor.attribute_count == 1 ? descriptor.attributes[0] : 0;
            if (count == 3) {
                const auto& low = inputs[0];
                const auto& weight = inputs[1];
                const auto& normed = inputs[2];
                fail(streams != 4 || requested != Type::BF16 || low.rank != 2 || weight.rank != 2 || normed.rank != 2 ||
                         low.type != Type::BF16 || weight.type != Type::BF16 || normed.type != Type::BF16 ||
                         low.shape[0] != normed.shape[0] || low.shape[0] > INT32_MAX || low.shape[1] <= 0 ||
                         low.shape[1] % 8 || low.shape[1] > INT32_MAX || weight.shape[0] <= 0 || weight.shape[0] % 4 ||
                         weight.shape[0] > INT32_MAX || weight.shape[1] != low.shape[1] ||
                         normed.shape[1] != weight.shape[0],
                     "projected stream mix");
                output.rank = 3;
                output.shape = {1, low.shape[0], weight.shape[0] / 4};
                return;
            }
            fail(count != 2 || streams <= 0 || inputs[0].rank != 2 || inputs[1].rank != 2 || !floating(inputs[0]) ||
                     !floating(inputs[1]) || inputs[0].shape[0] != inputs[1].shape[0] ||
                     inputs[0].shape[1] != inputs[1].shape[1] || inputs[0].shape[1] % streams,
                 "stream mix");
            output.rank = 3;
            output.shape = {1, inputs[0].shape[0], inputs[0].shape[1] / streams};
            return;
        }
        case Op::STREAM_ADD:
            fail(count != 3 || requested != Type::F32 || !valid_stream_add(inputs[0], inputs[1], inputs[2]),
                 "stream add");
            output = inputs[0];
            output.data = nullptr;
            return;
        case Op::NGRAM_LOOKUP: {
            const bool packed = count == 5;
            const auto size = descriptor.attribute_count == (packed ? 4 : 3) ? descriptor.attributes[0] : 0;
            fail((count != 4 && !packed) || size < 2 || inputs[0].rank != 1 || inputs[0].type != Type::I32 ||
                     inputs[1].rank != 1 || inputs[2].rank != 2 || inputs[2].shape[1] <= 0 ||
                     inputs[2].type != (packed ? Type::U8 : Type::E4M3) || inputs[3].rank != 1 ||
                     inputs[3].type != Type::I64,
                 "n-gram lookup operands");
            if (packed)
                fail(inputs[2].shape[1] % 8 || inputs[4].type != Type::E4M3 || inputs[4].rank != 2 ||
                         inputs[4].shape[0] != inputs[2].shape[0] || inputs[4].shape[1] != inputs[2].shape[1] / 8,
                     "NVFP4 n-gram scales");
            const auto width = packed ? descriptor.attributes[3] : inputs[2].shape[1];
            fail(packed && (width <= 0 || width > 2 * inputs[2].shape[1] || 2 * inputs[2].shape[1] - width >= 16),
                 "NVFP4 n-gram row width");
            const auto heads = (inputs[3].shape[0] - size) / 2;
            fail(heads <= 0 || size + 2 * heads != inputs[3].shape[0] || heads % (size - 1) ||
                     (inputs[1].type == Type::U64 ? inputs[1].shape[0] != inputs[0].shape[0]
                                                  : inputs[1].type != Type::I32 || inputs[1].shape[0] != size - 1),
                 "n-gram lookup geometry");
            output.rank = 2;
            output.shape = {inputs[0].shape[0], heads * width};
            return;
        }
        case Op::NGRAM_GATE: {
            fail(count != 3 || inputs[0].rank != 2 || inputs[1].rank != 2 || inputs[2].rank != 2 ||
                     !floating(inputs[0]) || !floating(inputs[1]) || !floating(inputs[2]) ||
                     inputs[0].shape[0] != inputs[1].shape[0] || inputs[0].shape[1] != inputs[1].shape[1] ||
                     inputs[2].shape[0] != inputs[0].shape[0] || inputs[0].shape[1] % inputs[2].shape[1],
                 "n-gram gate");
            const auto hidden = inputs[2].shape[1], streams = inputs[0].shape[1] / hidden;
            output.rank = 3;
            output.shape = {inputs[0].shape[0], streams, hidden};
            return;
        }
        default:
            fail(true, "stream operation");
    }
}

auto stream_operation(const Launch& plan, Op operation, cudaStream_t stream, float* updated_streams) -> void {
    const auto rows = static_cast<unsigned>(plan.inputs[0].shape[0]);
    switch (operation) {
        case Op::STREAM_NORM: {
            const dim3 grid(rows, static_cast<unsigned>(plan.inputs[0].shape[1]));
            if (!updated_streams)
                kernel::stream_norm<<<grid, kernel::THREADS, 0, stream>>>(plan);
            else if (plan.inputs[0].shape[2] == 2048 && plan.inputs[2].type == static_cast<int>(Type::BF16) &&
                     plan.output.type == static_cast<int>(Type::BF16))
                kernel::stream_add_norm<2048, true><<<grid, kernel::THREADS, 0, stream>>>(plan, updated_streams);
            else if (plan.inputs[0].shape[2] == 2048)
                kernel::stream_add_norm<2048><<<grid, kernel::THREADS, 0, stream>>>(plan, updated_streams);
            else
                kernel::stream_add_norm<0><<<grid, kernel::THREADS, 0, stream>>>(plan, updated_streams);
            break;
        }
        case Op::STREAM_MIX:
            if (plan.count == 3) {
                fail((reinterpret_cast<std::uintptr_t>(plan.inputs[0].data) |
                      reinterpret_cast<std::uintptr_t>(plan.inputs[1].data)) %
                             16 !=
                         0,
                     "projected stream mix alignment");
                bfloat_stream_mix_gemm(static_cast<int>(rows), static_cast<int>(plan.inputs[1].shape[0]),
                                       static_cast<int>(plan.inputs[0].shape[1]), plan.inputs[0].data,
                                       plan.inputs[1].data, plan.inputs[2].data, plan.output.data, stream);
            } else {
                kernel::stream_mix<<<blocks(plan.elements), kernel::THREADS, 0, stream>>>(plan);
            }
            break;
        case Op::STREAM_ADD:
            kernel::stream_add<<<blocks(plan.elements), kernel::THREADS, 0, stream>>>(plan);
            break;
        case Op::NGRAM_LOOKUP: {
            if (plan.count == 5) {
                const auto heads = static_cast<unsigned>(plan.output.shape[1] / plan.attributes[3]);
                kernel::ngram_lookup<true><<<dim3(rows, heads), kernel::THREADS, 0, stream>>>(plan);
            } else {
                const auto heads = static_cast<unsigned>(plan.output.shape[1] / plan.inputs[2].shape[1]);
                kernel::ngram_lookup<false><<<dim3(rows, heads), kernel::THREADS, 0, stream>>>(plan);
            }
            kernel::ngram_history<<<plan.inputs[1].type == static_cast<int>(Type::U64) ? rows : 1, 1, 0, stream>>>(
                plan);
            break;
        }
        case Op::NGRAM_GATE:
            kernel::ngram_gate<<<dim3(rows, static_cast<unsigned>(plan.output.shape[1])), kernel::THREADS, 0,
                                 stream>>>(plan);
            break;
        default:
            fail(true, "stream operation");
    }
    check(cudaGetLastError());
}

} // namespace kidi::cuda
