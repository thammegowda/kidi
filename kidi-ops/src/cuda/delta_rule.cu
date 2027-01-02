#include "cuda/delta_rule.h"

#include <type_traits>

#include "cuda/ptx_mma.cuh"

// Gated DeltaNet recurrence (see cpu::gated_delta_rule). With normalized keys k, queries q, values v, decays g and
// rates b, every token advances the state S and reads it:
//
//     d_t = b_t (v_t - g_t S k_t),   S = g_t S + k_t d_t,   output_t = S q_t
//
// Short steps run token by token. Long ones run in chunks of 64 tokens: within a chunk, d = M (b v) - M (b G K) S0,
// where S0 is the state entering the chunk, G the decay since then and M the inverse of a unit triangular matrix built
// from K K^T. Only S0 depends on earlier chunks, so all else runs in parallel over chunks, on tensor cores.

namespace kidi::cuda {
namespace {
namespace kernel {

__device__ float warp_sum(float value) {
    for (int offset = 16; offset; offset >>= 1) value += __shfl_xor_sync(0xffffffffU, value, offset);
    return value;
}

__device__ float softplus(float value) { return value > 20.F ? value : log1pf(expf(value)); }
__device__ float sigmoid(float value) { return 1.F / (1.F + expf(-value)); }

/// Gated DeltaNet recurrence (see cpu::gated_delta_rule). A block owns 64 value columns of one value head; each of its
/// warps keeps 32 key rows of 32 columns in registers across tokens, and warps combine their partial dot products
/// through shared memory. Operands are staged for CHUNK tokens at a time, and the next chunk is fetched into registers
/// while the current one computes, which hides memory latency. With a U64 [tokens] table of state addresses, grid layer
/// z advances token z's own state.
constexpr int DELTA_COLUMNS = 64;

template <int GROUPS>
__global__ void __launch_bounds__(GROUPS * DELTA_COLUMNS) gated_delta_rule(const __grid_constant__ Launch plan) {
    constexpr int CHUNK = GROUPS > 4 ? 8 : 16, KEYS = GROUPS * 32, THREADS = GROUPS * DELTA_COLUMNS, WARPS = THREADS / 32;
    __shared__ __align__(16) float queries[CHUNK][KEYS], keys[CHUNK][KEYS];
    __shared__ float values[CHUNK][DELTA_COLUMNS], dots[GROUPS][DELTA_COLUMNS];
    __shared__ float outputs[CHUNK][GROUPS][DELTA_COLUMNS];
    __shared__ float query_norms[CHUNK], key_norms[CHUNK], decays[CHUNK], betas[CHUNK];
    const auto* mixed = static_cast<const float*>(address(plan.inputs[0]));
    const auto& state_view = plan.inputs[5];
    const auto key_heads = plan.attributes[0], value_heads = plan.attributes[1];
    const int key_width = static_cast<int>(plan.attributes[2]);
    const auto value_width = plan.output.shape[2] / value_heads;
    const auto head = static_cast<std::int64_t>(blockIdx.x);
    const int thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int group = warp / 2, local = (warp & 1) * 32 + lane;
    const auto first_column = static_cast<std::int64_t>(blockIdx.y) * DELTA_COLUMNS, column = first_column + local;
    const bool active = column < value_width;
    const int key_dim = static_cast<int>(key_heads * key_width);
    const int stride = static_cast<int>(2 * key_dim + value_heads * value_width);
    const int key_offset = static_cast<int>(head / (value_heads / key_heads)) * key_width;
    const int value_offset = static_cast<int>(2 * key_dim + head * value_width + first_column);
    const int columns = static_cast<int>(min(static_cast<std::int64_t>(DELTA_COLUMNS), value_width - first_column));
    const bool batched = is_table(state_view);
    const auto first = static_cast<std::int64_t>(blockIdx.z), last = batched ? first + 1 : plan.output.shape[1];
    auto* state = request_base<float>(state_view, first) + head * key_width * value_width + column;
    float s[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int row = group * 32 + i;
        s[i] = active && row < key_width ? state[row * value_width] : 0.F;
    }
    const float rate = expf(read(plan.inputs[3], head)), bias = read(plan.inputs[4], head);
    const float query_scale = rsqrtf(static_cast<float>(key_width));

    constexpr int KEY_ITEMS = CHUNK * KEYS / THREADS, VALUE_ITEMS = CHUNK * DELTA_COLUMNS / THREADS,
                  TOKEN_ITEMS = (CHUNK + WARPS - 1) / WARPS;
    float next_queries[KEY_ITEMS], next_keys[KEY_ITEMS], next_values[VALUE_ITEMS];
    float next_rates[TOKEN_ITEMS], next_betas[TOKEN_ITEMS];
    const auto fetch = [&](std::int64_t start) {
        const int count = static_cast<int>(min(static_cast<std::int64_t>(CHUNK), last - start));
        const auto* source = mixed + start * stride;
#pragma unroll
        for (int n = 0; n < KEY_ITEMS; ++n) {
            const int item = thread + n * THREADS, token = item / KEYS, index = item % KEYS;
            const bool inside = token < count && index < key_width;
            const auto* from = source + (inside ? token * stride + key_offset + index : 0);
            next_queries[n] = inside ? __ldg(from) : 0.F;
            next_keys[n] = inside ? __ldg(from + key_dim) : 0.F;
        }
#pragma unroll
        for (int n = 0; n < VALUE_ITEMS; ++n) {
            const int item = thread + n * THREADS, token = item / DELTA_COLUMNS, index = item % DELTA_COLUMNS;
            const bool inside = token < count && index < columns;
            next_values[n] = inside ? __ldg(source + token * stride + value_offset + index) : 0.F;
        }
#pragma unroll
        for (int n = 0; n < TOKEN_ITEMS; ++n) {
            const int token = warp + n * WARPS;
            if (lane || token >= count) continue;
            next_rates[n] = read(plan.inputs[1], (start + token) * value_heads + head);
            next_betas[n] = read(plan.inputs[2], (start + token) * value_heads + head);
        }
    };
    fetch(first);
    auto* output = static_cast<float*>(address(plan.output)) + head * value_width + column;
    for (auto start = first; start < last; start += CHUNK) {
        const int count = static_cast<int>(min(static_cast<std::int64_t>(CHUNK), last - start));
        __syncthreads();
#pragma unroll
        for (int n = 0; n < KEY_ITEMS; ++n) {
            const int item = thread + n * THREADS;
            queries[item / KEYS][item % KEYS] = next_queries[n];
            keys[item / KEYS][item % KEYS] = next_keys[n];
        }
#pragma unroll
        for (int n = 0; n < VALUE_ITEMS; ++n) {
            const int item = thread + n * THREADS;
            values[item / DELTA_COLUMNS][item % DELTA_COLUMNS] = next_values[n];
        }
        if (lane == 0)
#pragma unroll
            for (int n = 0; n < TOKEN_ITEMS; ++n) {
                const int token = warp + n * WARPS;
                if (token >= count) continue;
                const float x = next_rates[n] + bias;
                decays[token] = expf(-rate * (x > 20.F ? x : log1pf(expf(x))));
                betas[token] = 1.F / (1.F + expf(-next_betas[n]));
            }
        if (start + CHUNK < last) fetch(start + CHUNK);
        __syncthreads();
        for (int token = warp; token < count; token += WARPS) {
            float query_sum = 0.F, key_sum = 0.F;
#pragma unroll
            for (int part = 0; part < GROUPS; ++part) {
                const float q = queries[token][part * 32 + lane], k = keys[token][part * 32 + lane];
                query_sum = fmaf(q, q, query_sum);
                key_sum = fmaf(k, k, key_sum);
            }
            query_sum = warp_sum(query_sum);
            key_sum = warp_sum(key_sum);
            if (lane == 0) {
                query_norms[token] = query_scale * rsqrtf(query_sum + 1e-6F);
                key_norms[token] = rsqrtf(key_sum + 1e-6F);
            }
        }
        __syncthreads();
        for (int token = 0; token < count; ++token) {
            const float decay = decays[token], key_norm = key_norms[token];
            float4 k[8];
            float dot[4]{};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                k[i] = *reinterpret_cast<const float4*>(&keys[token][group * 32 + i * 4]);
                dot[0] = fmaf(s[i * 4], k[i].x, dot[0]);
                dot[1] = fmaf(s[i * 4 + 1], k[i].y, dot[1]);
                dot[2] = fmaf(s[i * 4 + 2], k[i].z, dot[2]);
                dot[3] = fmaf(s[i * 4 + 3], k[i].w, dot[3]);
            }
            float projected = dot[0] + dot[1] + dot[2] + dot[3];
            if constexpr (GROUPS > 1) {
                dots[group][local] = projected;
                __syncthreads();
                projected = 0.F;
#pragma unroll
                for (int other = 0; other < GROUPS; ++other) projected += dots[other][local];
                __syncthreads();
            }
            const float delta = (values[token][local] - decay * projected * key_norm) * betas[token] * key_norm;
            float out[4]{};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const auto q = *reinterpret_cast<const float4*>(&queries[token][group * 32 + i * 4]);
                s[i * 4] = fmaf(k[i].x, delta, s[i * 4] * decay);
                s[i * 4 + 1] = fmaf(k[i].y, delta, s[i * 4 + 1] * decay);
                s[i * 4 + 2] = fmaf(k[i].z, delta, s[i * 4 + 2] * decay);
                s[i * 4 + 3] = fmaf(k[i].w, delta, s[i * 4 + 3] * decay);
                out[0] = fmaf(s[i * 4], q.x, out[0]);
                out[1] = fmaf(s[i * 4 + 1], q.y, out[1]);
                out[2] = fmaf(s[i * 4 + 2], q.z, out[2]);
                out[3] = fmaf(s[i * 4 + 3], q.w, out[3]);
            }
            outputs[token][group][local] = out[0] + out[1] + out[2] + out[3];
        }
        __syncthreads();
        // Every group sums some of the chunk's tokens.
        for (int token = group; token < count; token += GROUPS) {
            float result = 0.F;
#pragma unroll
            for (int other = 0; other < GROUPS; ++other) result += outputs[token][other][local];
            if (active) output[(start + token) * value_heads * value_width] = result * query_norms[token];
        }
    }
    if (active)
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int row = group * 32 + i;
            if (row < key_width) state[row * value_width] = s[i];
        }
}

// Chunked kernels: CHUNK tokens, keys padded to KEYS, values in tiles of TILE columns, four warps per block.
constexpr int CHUNK = 64, KEYS = 128, TILE = 64, THREADS = 128;

using Float16 = __nv_bfloat16;
using ptx::Fragment;

/// Per-step intermediates. `updates` holds M (b v) until `advance_states` turns it into d.
struct Workspace {
    Float16* queries;   // [chunk, key head, CHUNK, KEYS], normalized and scaled
    Float16* keys;      // [chunk, key head, CHUNK, KEYS], normalized
    Float16* weights;   // [chunk, value head, CHUNK, KEYS], M (b G K)
    Float16* updates;   // [chunk, value head, CHUNK, padded value width]
    Float16* states;    // [chunk, value head, padded value width, KEYS], the state entering each chunk
    float* log_decays;  // [chunk, value head, CHUNK], accumulated within the chunk
    int value_width;    // Padded to whole tiles.
};

struct Shape {
    int key_heads, value_heads, key_width, value_width, key_dim, stride;
    __device__ explicit Shape(const Launch& plan)
        : key_heads(static_cast<int>(plan.attributes[0])),
          value_heads(static_cast<int>(plan.attributes[1])),
          key_width(static_cast<int>(plan.attributes[2])),
          value_width(static_cast<int>(plan.output.shape[2]) / value_heads),
          key_dim(key_heads * key_width),
          stride(2 * key_dim + value_heads * value_width) {}
};

/// Loads the 16 x 16 block at (row, depth) of a BF16 matrix in shared memory, or of its transpose.
template <bool TRANSPOSED>
__device__ __forceinline__ void load_block(Fragment<unsigned, 4>& block, const Float16* matrix, int stride, int row,
                                           int depth) {
    const int lane = threadIdx.x & 31, minor = lane & 7, half = (lane >> 3) & 1, side = lane >> 4;
    ptx::ldmatrix_x4<TRANSPOSED>(block, TRANSPOSED ? matrix + (depth + side * 8 + minor) * stride + row + half * 8
                                                   : matrix + (row + half * 8 + minor) * stride + depth + side * 8);
}

/// sum += A B^T for 64-column B^T; a warp owns rows [warp * ROWS * 16, +ROWS * 16) of the sum. Each operand is stored
/// as [row, depth], or as [depth, row] when transposed.
template <bool A_TRANSPOSED, bool B_TRANSPOSED, int DEPTH, int ROWS>
__device__ __forceinline__ void multiply_add(Fragment<float, 4> (&sum)[ROWS][TILE / 8], const Float16* a, int a_stride,
                                             const Float16* b, int b_stride) {
    const int first_row = (threadIdx.x >> 5) * ROWS * 16;
#pragma unroll
    for (int depth = 0; depth < DEPTH; depth += 16) {
        Fragment<unsigned, 4> left[ROWS];
#pragma unroll
        for (int m = 0; m < ROWS; ++m) load_block<A_TRANSPOSED>(left[m], a, a_stride, first_row + m * 16, depth);
#pragma unroll
        for (int n = 0; n < TILE / 16; ++n) {
            Fragment<unsigned, 4> right;
            load_block<B_TRANSPOSED>(right, b, b_stride, n * 16, depth);
            Fragment<unsigned, 2> low, high;
            low[0] = right[0], low[1] = right[2], high[0] = right[1], high[1] = right[3];
#pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                ptx::mma_bf16_m16n8k16(sum[m][2 * n], left[m], low, sum[m][2 * n]);
                ptx::mma_bf16_m16n8k16(sum[m][2 * n + 1], left[m], high, sum[m][2 * n + 1]);
            }
        }
    }
}

/// Visits this thread's share of a product as (first value of two adjacent columns, row, column).
template <int ROWS, class Visitor>
__device__ __forceinline__ void each_pair(Fragment<float, 4> (&sum)[ROWS][TILE / 8], Visitor&& visit) {
    const int lane = threadIdx.x & 31, first_row = (threadIdx.x >> 5) * ROWS * 16 + (lane >> 2);
#pragma unroll
    for (int m = 0; m < ROWS; ++m)
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
            for (int n = 0; n < TILE / 8; ++n)
                visit(&sum[m][n][half * 2], first_row + m * 16 + half * 8, n * 8 + (lane & 3) * 2);
}

template <int ROWS>
__device__ __forceinline__ void clear(Fragment<float, 4> (&sum)[ROWS][TILE / 8]) {
#pragma unroll
    for (int m = 0; m < ROWS; ++m)
#pragma unroll
        for (int n = 0; n < TILE / 8; ++n) sum[m][n].clear();
}

__device__ __forceinline__ void store_pair(Float16* target, const float* pair) {
    *reinterpret_cast<__nv_bfloat162*>(target) = __floats2bfloat162_rn(pair[0], pair[1]);
}

/// Copies a [rows, columns] BF16 matrix, 16 bytes per thread at a time.
template <int ROWS, int COLUMNS>
__device__ __forceinline__ void copy(Float16* target, int target_stride, const Float16* source, int source_stride) {
#pragma unroll
    for (int item = 0; item < ROWS * COLUMNS / 8 / THREADS; ++item) {
        const int index = item * THREADS + threadIdx.x, row = index / (COLUMNS / 8), column = index % (COLUMNS / 8) * 8;
        *reinterpret_cast<uint4*>(target + row * target_stride + column) =
            *reinterpret_cast<const uint4*>(source + row * source_stride + column);
    }
}

/// Block (value head, chunk).
__global__ void __launch_bounds__(THREADS)
    prepare_chunks(const __grid_constant__ Launch plan, const __grid_constant__ Workspace work) {
    __shared__ __align__(16) Float16 keys[CHUNK][KEYS], values[CHUNK][TILE];
    __shared__ __align__(16) float gram[CHUNK][CHUNK];
    __shared__ float log_decays[CHUNK], betas[CHUNK];
    const Shape shape(plan);
    const int head = blockIdx.x, chunk = blockIdx.y, thread = threadIdx.x, lane = thread & 31, warp = thread >> 5;
    const int ratio = shape.value_heads / shape.key_heads, key_head = head / ratio;
    const auto start = static_cast<std::int64_t>(chunk) * CHUNK;
    const int count = static_cast<int>(min(static_cast<std::int64_t>(CHUNK), plan.output.shape[1] - start));
    const auto* mixed = static_cast<const float*>(address(plan.inputs[0])) + start * shape.stride;
    const auto slot = static_cast<std::int64_t>(chunk) * shape.value_heads + head;
    const auto key_slot = static_cast<std::int64_t>(chunk) * shape.key_heads + key_head;

    const auto normalize = [&](const float* source, float scale, Float16* shared, Float16* global) {
        constexpr int ROWS = CHUNK / (THREADS / 32);
        float rows[ROWS][4];
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            const int token = warp * ROWS + i;
            float sum = 0.F;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int index = lane * 4 + n;
                rows[i][n] = token < count && index < shape.key_width ? source[token * shape.stride + index] : 0.F;
                sum = fmaf(rows[i][n], rows[i][n], sum);
            }
            const float norm = scale * rsqrtf(warp_sum(sum) + 1e-6F);
#pragma unroll
            for (int n = 0; n < 4; n += 2) {
                const float pair[2]{rows[i][n] * norm, rows[i][n + 1] * norm};
                const int target = token * KEYS + lane * 4 + n;
                if (shared) store_pair(shared + target, pair);
                if (global) store_pair(global + target, pair);
            }
        }
    };
    const bool owner = head % ratio == 0; // Value heads sharing a key head share its queries and keys.
    const auto* query = mixed + key_head * shape.key_width;
    normalize(query + shape.key_dim, 1.F, &keys[0][0], owner ? work.keys + key_slot * CHUNK * KEYS : nullptr);
    if (owner)
        normalize(query, rsqrtf(static_cast<float>(shape.key_width)), nullptr, work.queries + key_slot * CHUNK * KEYS);

    if (thread < CHUNK) {
        float log_decay = 0.F, beta = 0.F;
        if (thread < count) {
            const auto source = (start + thread) * shape.value_heads + head;
            log_decay = -expf(read(plan.inputs[3], head)) *
                        softplus(read(plan.inputs[1], source) + read(plan.inputs[4], head));
            beta = sigmoid(read(plan.inputs[2], source));
        }
#pragma unroll
        for (int offset = 1; offset < 32; offset *= 2) {
            const float before = __shfl_up_sync(~0U, log_decay, offset);
            if (lane >= offset) log_decay += before;
        }
        log_decays[thread] = log_decay;
        betas[thread] = beta;
    }
    __syncthreads();
    if (warp == 1) log_decays[thread] += log_decays[31];
    __syncthreads();
    if (thread < CHUNK) work.log_decays[slot * CHUNK + thread] = log_decays[thread];

    Fragment<float, 4> product[1][TILE / 8];
    clear(product);
    multiply_add<false, false, KEYS>(product, &keys[0][0], KEYS, &keys[0][0], KEYS);
    each_pair(product, [&](const float* pair, int row, int column) {
#pragma unroll
        for (int n = 0; n < 2; ++n)
            gram[row][column + n] =
                row > column + n ? pair[n] * betas[row] * expf(log_decays[row] - log_decays[column + n]) : 0.F;
    });
    __syncthreads();

    // Thread c solves column c of the inverse by forward substitution.
    float inverse[CHUNK];
    if (thread < CHUNK) {
#pragma unroll
        for (int row = 0; row < CHUNK; ++row) {
            float sum = row == thread ? 1.F : 0.F;
#pragma unroll
            for (int past = 0; past < row; ++past) sum = fmaf(-gram[row][past], inverse[past], sum);
            inverse[row] = sum;
        }
    }
    __syncthreads();
    // The inverse scaled for the values, then for the keys, replaces the matrix it came from.
    auto* scaled = reinterpret_cast<Float16*>(gram);
    if (thread < CHUNK) {
        const float beta = betas[thread], decay = expf(log_decays[thread]);
#pragma unroll
        for (int row = 0; row < CHUNK; ++row) {
            scaled[row * CHUNK + thread] = __float2bfloat16(inverse[row] * beta);
            scaled[(CHUNK + row) * CHUNK + thread] = __float2bfloat16(inverse[row] * beta * decay);
        }
    }
    __syncthreads();
    auto* weights = work.weights + slot * CHUNK * KEYS;
#pragma unroll
    for (int first = 0; first < KEYS; first += TILE) {
        clear(product);
        multiply_add<false, true, CHUNK>(product, scaled + CHUNK * CHUNK, CHUNK, &keys[0][first], KEYS);
        each_pair(product, [&](const float* pair, int row, int column) {
            store_pair(weights + row * KEYS + first + column, pair);
        });
    }
    const auto* value = mixed + 2 * shape.key_dim + head * shape.value_width;
    auto* updates = work.updates + slot * CHUNK * work.value_width;
    for (int first = 0; first < work.value_width; first += TILE) {
        __syncthreads();
#pragma unroll
        for (int item = 0; item < CHUNK * TILE / THREADS; ++item) {
            const int index = item * THREADS + thread, token = index / TILE, column = index % TILE;
            const bool inside = token < count && first + column < shape.value_width;
            values[token][column] = __float2bfloat16(inside ? value[token * shape.stride + first + column] : 0.F);
        }
        __syncthreads();
        clear(product);
        multiply_add<false, true, CHUNK>(product, scaled, CHUNK, &values[0][0], TILE);
        each_pair(product, [&](const float* pair, int row, int column) {
            store_pair(updates + row * work.value_width + first + column, pair);
        });
    }
}

/// Block (value head, value tile) walks the chunks in order, with its part of the state in accumulator registers.
__global__ void __launch_bounds__(THREADS)
    advance_states(const __grid_constant__ Launch plan, const __grid_constant__ Workspace work) {
    __shared__ __align__(16) Float16 left[CHUNK][KEYS], right[TILE * KEYS];
    const Shape shape(plan);
    const int head = blockIdx.x, first_column = blockIdx.y * TILE, lane = threadIdx.x & 31;
    const int chunks = static_cast<int>((plan.output.shape[1] + CHUNK - 1) / CHUNK);
    auto* stored = static_cast<float*>(address(plan.inputs[5])) +
                   static_cast<std::int64_t>(head) * shape.key_width * shape.value_width + first_column;
    Fragment<float, 4> state[2][TILE / 8], product[1][TILE / 8];
    each_pair(state, [&](float* pair, int row, int column) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const bool inside = row < shape.key_width && first_column + column + n < shape.value_width;
            pair[n] = inside ? stored[row * shape.value_width + column + n] : 0.F;
        }
    });
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const auto slot = static_cast<std::int64_t>(chunk) * shape.value_heads + head;
        const auto key_slot = static_cast<std::int64_t>(chunk) * shape.key_heads +
                              head / (shape.value_heads / shape.key_heads);
        const auto* log_decays = work.log_decays + slot * CHUNK;
        __syncthreads();
        each_pair(state, [&](const float* pair, int row, int column) {
            right[column * KEYS + row] = __float2bfloat16(pair[0]);
            right[(column + 1) * KEYS + row] = __float2bfloat16(pair[1]);
        });
        copy<CHUNK, KEYS>(&left[0][0], KEYS, work.weights + slot * CHUNK * KEYS, KEYS);
        __syncthreads();
        copy<TILE, KEYS>(work.states + (slot * work.value_width + first_column) * KEYS, KEYS, right, KEYS);
        clear(product);
        multiply_add<false, false, KEYS>(product, &left[0][0], KEYS, right, KEYS);
        auto* updates = work.updates + slot * CHUNK * work.value_width + first_column;
        each_pair(product, [&](float* pair, int row, int column) {
            auto* update = updates + row * work.value_width + column;
            const auto before = *reinterpret_cast<const __nv_bfloat162*>(update);
            pair[0] = __bfloat162float(before.x) - pair[0];
            pair[1] = __bfloat162float(before.y) - pair[1];
            store_pair(update, pair);
        });
        __syncthreads();
        const float last = log_decays[CHUNK - 1];
        const int row = (threadIdx.x >> 5) * 16 + (lane >> 2);
        const float remaining[2]{expf(last - log_decays[row]), expf(last - log_decays[row + 8])};
        each_pair(product, [&](const float* pair, int token, int column) {
            const float decay = remaining[(token >> 3) & 1];
            right[column * CHUNK + token] = __float2bfloat16(pair[0] * decay);
            right[(column + 1) * CHUNK + token] = __float2bfloat16(pair[1] * decay);
        });
        copy<CHUNK, KEYS>(&left[0][0], KEYS, work.keys + key_slot * CHUNK * KEYS, KEYS);
        __syncthreads();
        const float decay = expf(last);
        each_pair(state, [&](float* pair, int, int) { pair[0] *= decay, pair[1] *= decay; });
        multiply_add<true, false, CHUNK>(state, &left[0][0], KEYS, right, CHUNK);
    }
    each_pair(state, [&](const float* pair, int row, int column) {
#pragma unroll
        for (int n = 0; n < 2; ++n)
            if (row < shape.key_width && first_column + column + n < shape.value_width)
                stored[row * shape.value_width + column + n] = pair[n];
    });
}

/// Block (value head, chunk): output = G q S0 + the chunk's own updates seen through Q K^T.
__global__ void __launch_bounds__(THREADS)
    chunk_outputs(const __grid_constant__ Launch plan, const __grid_constant__ Workspace work) {
    __shared__ __align__(16) Float16 queries[CHUNK][KEYS], right[CHUNK][KEYS], scores[CHUNK][CHUNK], updates[CHUNK][TILE];
    const Shape shape(plan);
    const int head = blockIdx.x, chunk = blockIdx.y;
    const auto start = static_cast<std::int64_t>(chunk) * CHUNK;
    const int count = static_cast<int>(min(static_cast<std::int64_t>(CHUNK), plan.output.shape[1] - start));
    const auto slot = static_cast<std::int64_t>(chunk) * shape.value_heads + head;
    const auto key_slot =
        static_cast<std::int64_t>(chunk) * shape.key_heads + head / (shape.value_heads / shape.key_heads);
    const auto* log_decays = work.log_decays + slot * CHUNK;
    auto* output = static_cast<float*>(address(plan.output)) +
                   (start * shape.value_heads + head) * shape.value_width;
    copy<CHUNK, KEYS>(&queries[0][0], KEYS, work.queries + key_slot * CHUNK * KEYS, KEYS);
    copy<CHUNK, KEYS>(&right[0][0], KEYS, work.keys + key_slot * CHUNK * KEYS, KEYS);
    __syncthreads();
    Fragment<float, 4> product[1][TILE / 8];
    clear(product);
    multiply_add<false, false, KEYS>(product, &queries[0][0], KEYS, &right[0][0], KEYS);
    each_pair(product, [&](const float* pair, int row, int column) {
        const float decay = log_decays[row];
        const float seen[2]{row >= column ? pair[0] * expf(decay - log_decays[column]) : 0.F,
                            row > column ? pair[1] * expf(decay - log_decays[column + 1]) : 0.F};
        store_pair(&scores[row][column], seen);
    });
    for (int first = 0; first < work.value_width; first += TILE) {
        __syncthreads();
        copy<TILE, KEYS>(&right[0][0], KEYS, work.states + (slot * work.value_width + first) * KEYS, KEYS);
        copy<CHUNK, TILE>(&updates[0][0], TILE, work.updates + slot * CHUNK * work.value_width + first,
                          work.value_width);
        __syncthreads();
        clear(product);
        multiply_add<false, false, KEYS>(product, &queries[0][0], KEYS, &right[0][0], KEYS);
        each_pair(product, [&](float* pair, int row, int) {
            const float decay = expf(log_decays[row]);
            pair[0] *= decay, pair[1] *= decay;
        });
        multiply_add<false, true, CHUNK>(product, &scores[0][0], CHUNK, &updates[0][0], TILE);
        each_pair(product, [&](const float* pair, int row, int column) {
#pragma unroll
            for (int n = 0; n < 2; ++n)
                if (row < count && first + column + n < shape.value_width)
                    output[static_cast<std::int64_t>(row) * shape.value_heads * shape.value_width + first + column + n] =
                        pair[n];
        });
    }
}

} // namespace kernel

/// Below this many tokens the token-by-token kernel is as fast.
constexpr std::int64_t CHUNKED_TOKENS = 32;

auto round_up(std::int64_t value, std::int64_t unit) -> std::int64_t { return (value + unit - 1) / unit * unit; }

/// Lays the intermediates out in `base` and returns their total size.
auto partition(kernel::Workspace& work, unsigned char* base, std::int64_t tokens, std::int64_t key_heads,
               std::int64_t value_heads, std::int64_t value_width) -> std::size_t {
    const auto chunks = round_up(tokens, kernel::CHUNK) / kernel::CHUNK;
    const auto width = round_up(value_width, kernel::TILE);
    std::size_t used = 0;
    const auto take = [&](auto*& pointer, std::int64_t elements) {
        pointer = reinterpret_cast<std::remove_reference_t<decltype(pointer)>>(base + used);
        used += static_cast<std::size_t>(round_up(elements * static_cast<std::int64_t>(sizeof(*pointer)), 256));
    };
    take(work.queries, chunks * key_heads * kernel::CHUNK * kernel::KEYS);
    take(work.keys, chunks * key_heads * kernel::CHUNK * kernel::KEYS);
    take(work.weights, chunks * value_heads * kernel::CHUNK * kernel::KEYS);
    take(work.updates, chunks * value_heads * kernel::CHUNK * width);
    take(work.states, chunks * value_heads * width * kernel::KEYS);
    take(work.log_decays, chunks * value_heads * kernel::CHUNK);
    work.value_width = static_cast<int>(width);
    return used;
}

} // namespace

auto delta_rule_workspace_bytes(const Descriptor& descriptor) -> std::size_t {
    const auto& input = descriptor.inputs[0];
    const auto width = input.shape[input.rank - 1], tokens = static_cast<std::int64_t>(input.elements()) / width;
    const auto key_heads = descriptor.attributes[0], value_heads = descriptor.attributes[1],
               key_width = descriptor.attributes[2];
    if (tokens < CHUNKED_TOKENS || key_width > kernel::KEYS || descriptor.inputs[5].type == Type::U64) return 0;
    kernel::Workspace work;
    return partition(work, nullptr, tokens, key_heads, value_heads, (width - 2 * key_heads * key_width) / value_heads);
}

auto delta_rule(const Launch& plan, void* workspace, cudaStream_t stream) -> void {
    const auto key_heads = plan.attributes[0], value_heads = plan.attributes[1], key_width = plan.attributes[2];
    const auto tokens = plan.output.shape[1], value_width = plan.output.shape[2] / value_heads;
    const auto heads = static_cast<unsigned>(value_heads);
    const auto tiles = static_cast<unsigned>(round_up(value_width, kernel::TILE) / kernel::TILE);
    if (workspace) {
        kernel::Workspace work;
        partition(work, static_cast<unsigned char*>(workspace), tokens, key_heads, value_heads, value_width);
        const dim3 chunks(heads, static_cast<unsigned>(round_up(tokens, kernel::CHUNK) / kernel::CHUNK));
        kernel::prepare_chunks<<<chunks, kernel::THREADS, 0, stream>>>(plan, work);
        kernel::advance_states<<<dim3(heads, tiles), kernel::THREADS, 0, stream>>>(plan, work);
        kernel::chunk_outputs<<<chunks, kernel::THREADS, 0, stream>>>(plan, work);
    } else {
        const dim3 grid(heads, tiles, is_table(plan.inputs[5]) ? static_cast<unsigned>(tokens) : 1);
        const auto launch = [&](auto groups) {
            constexpr int GROUPS = decltype(groups)::value;
            kernel::gated_delta_rule<GROUPS><<<grid, GROUPS * kernel::DELTA_COLUMNS, 0, stream>>>(plan);
        };
        if (key_width <= 32)
            launch(std::integral_constant<int, 1>{});
        else if (key_width <= 64)
            launch(std::integral_constant<int, 2>{});
        else if (key_width <= 128)
            launch(std::integral_constant<int, 4>{});
        else
            launch(std::integral_constant<int, 8>{});
    }
    check(cudaGetLastError());
}

} // namespace kidi::cuda
