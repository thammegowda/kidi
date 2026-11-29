#include "cuda/vq_experts.h"
#include "cuda/ptx_mma.cuh"

#include <array>
#include <cstring>
#include <limits>
#include <mma.h>
#include <mutex>
#include <unordered_map>

namespace kidi::cuda {
namespace {

// Rows and activation widths are staged whole in shared memory for the block Hadamard transforms.
constexpr std::int64_t MAX_VQ_WIDTH = 48 * 1024 / sizeof(float);
constexpr int THREADS = 256, ROW_WARPS = THREADS / 32;
constexpr unsigned MAX_GRID_Y = 65535;
constexpr int PREFILL_TOKENS = 16, TILE_M_SMALL = 16, TILE_M_LARGE = 32, TILE_N = 64, PREFILL_THREADS = 128;

std::mutex codebook_mutex;
std::array<float, VQ_CODEBOOK_FLOATS> codebook_table{};
std::unordered_map<int, float*> device_codebooks;
bool codebook_registered = false;

struct Geometry {
    std::int64_t tokens, top, experts, rows, cols, k_pad, n_groups, dim, group;
    bool gated;
};

template <class Shape>
auto geometry(const std::int64_t* attributes, const Shape& input, const Shape& values, const Shape& routes) -> Geometry {
    Geometry g{};
    g.dim = attributes[3] == VQ3D_FORMAT ? 3 : 4;
    g.group = g.dim == 3 ? 48 : 64;
    g.gated = attributes[0] != 0;
    g.tokens = routes.shape[0];
    g.top = routes.shape[1];
    g.experts = values.shape[0];
    g.rows = values.shape[1];
    g.cols = input.shape[input.rank - 1];
    g.k_pad = (g.cols + g.group - 1) / g.group * g.group;
    g.n_groups = g.k_pad / g.group;
    return g;
}

constexpr auto hadamard_block(std::int64_t width, bool rows) -> int {
    return width % 64 == 0 ? 64 : (!rows && width % 32 == 0 ? 32 : 0);
}

constexpr auto align(std::size_t bytes) -> std::size_t { return (bytes + 255) / 256 * 256; }

constexpr auto prefill_tile_m(const Geometry& g, bool bf16) -> int {
    return bf16 && g.tokens >= 256 ? TILE_M_LARGE : TILE_M_SMALL;
}

struct Workspace {
    std::size_t projected, counts, pairs, tiles, bytes;
};

auto workspace_layout(const Geometry& g, bool bf16) -> Workspace {
    const auto input_rows = g.gated ? g.tokens : g.tokens * g.top;
    const bool prefill = g.tokens >= PREFILL_TOKENS;
    const auto items = g.gated || prefill ? g.tokens * g.top : g.tokens;
    const std::size_t rotated_elem = prefill && bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
    const int tile_m = prefill_tile_m(g, bf16);
    Workspace w{};
    w.projected = align(static_cast<std::size_t>(input_rows * g.k_pad) * rotated_elem);
    w.counts = w.projected + align(static_cast<std::size_t>(items * g.rows) * sizeof(float));
    w.pairs = w.counts + align(static_cast<std::size_t>(g.experts + 1) * sizeof(int));
    w.tiles = w.pairs + align(static_cast<std::size_t>(g.experts * g.tokens * g.top) * sizeof(int));
    const auto max_tiles = (g.tokens * g.top + tile_m - 1) / tile_m + g.experts;
    w.bytes = prefill ? w.tiles + align(static_cast<std::size_t>(max_tiles) * 2 * sizeof(int)) : w.counts;
    return w;
}

namespace kernel {

__device__ float warp_sum(float value) {
    for (int offset = 16; offset; offset >>= 1) value += __shfl_xor_sync(0xffffffffU, value, offset);
    return value;
}

// In-place normalized Walsh-Hadamard transform of each `block`-wide slice of `values` (shared memory).
__device__ void hadamard(float* values, int width, int block) {
    if (!block) return;
    for (int distance = 1; distance < block; distance <<= 1) {
        for (int pair = threadIdx.x; pair < width / 2; pair += blockDim.x) {
            const int i = pair / distance * 2 * distance + pair % distance;
            const float a = values[i], b = values[i + distance];
            values[i] = a + b;
            values[i + distance] = a - b;
        }
        __syncthreads();
    }
    const float scale = block == 64 ? 0.125F : rsqrtf(static_cast<float>(block));
    for (int i = threadIdx.x; i < width; i += blockDim.x) values[i] *= scale;
    __syncthreads();
}

// One block per activation row: rotate the columns, then zero-pad them to whole code groups.
template <class Out>
__global__ void __launch_bounds__(THREADS) rotate_columns(const __grid_constant__ View input, Out* rotated, int cols,
                                                          int k_pad, int block) {
    extern __shared__ float row[];
    const auto source = static_cast<std::size_t>(blockIdx.x) * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) row[c] = read(input, source + c);
    __syncthreads();
    hadamard(row, cols, block);
    auto* target = rotated + static_cast<std::size_t>(blockIdx.x) * k_pad;
    for (int c = threadIdx.x; c < k_pad; c += blockDim.x) {
        const float value = c < cols ? row[c] : 0.F;
        if constexpr (std::is_same_v<Out, __nv_bfloat16>)
            target[c] = __float2bfloat16_rn(value);
        else
            target[c] = value;
    }
}

// One warp per (row, item). Gated items are (token, slot) pairs; down items are tokens summing their slots in rotated
// space, which is linear, so the row rotation runs once per token afterward.
template <int DIM, bool GATED>
__global__ void __launch_bounds__(THREADS)
    vq_rows(const float* rotated, const __grid_constant__ View values_view, const __grid_constant__ View scales_view,
            const __grid_constant__ View global_view, const __grid_constant__ View routes_view, const float4* codebook,
            float* projected, Geometry g) {
    constexpr int GROUP = DIM * 16;
    const auto* values = static_cast<const unsigned char*>(address(values_view));
    const auto* scales = static_cast<const unsigned char*>(address(scales_view));
    const auto* global = static_cast<const float*>(address(global_view));
    const auto* routes = static_cast<const float*>(address(routes_view));
    __shared__ float4 lut[128];
    if (threadIdx.x < 128) lut[threadIdx.x] = codebook[threadIdx.x];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const auto row = static_cast<std::int64_t>(blockIdx.x) * ROW_WARPS + (threadIdx.x >> 5);
    if (row >= g.rows) return;
    const auto row_codes = g.n_groups * 16;
    const auto items = GATED ? g.tokens * g.top : g.tokens;
    for (auto item = static_cast<std::int64_t>(blockIdx.y); item < items; item += gridDim.y) {
        float output = 0.F;
        for (std::int64_t slot = 0; slot < (GATED ? 1 : g.top); ++slot) {
            const auto pair = GATED ? item : item * g.top + slot;
            const float id = routes[pair * 2];
            if (!(id >= 0.F && id < static_cast<float>(g.experts) && id == truncf(id))) {
                output = nanf("");
                break;
            }
            const auto r = static_cast<std::int64_t>(id) * g.rows + row;
            const auto* codes = values + r * row_codes;
            const auto* group_scales = scales + r * g.n_groups;
            const auto* x = rotated + (GATED ? pair / g.top : pair) * g.k_pad;
            float total = 0.F;
            for (auto group = static_cast<std::int64_t>(lane); group < g.n_groups; group += 32) {
                const float scale = group_scales[group];
                if (scale == 0.F) continue;
                const uint4 packed = __ldg(reinterpret_cast<const uint4*>(codes + group * 16));
                const unsigned words[4] = {packed.x, packed.y, packed.z, packed.w};
                const float* xb = x + group * GROUP;
                float sum = 0.F;
#pragma unroll
                for (int v = 0; v < 16; ++v) {
                    const unsigned code = (words[v >> 2] >> ((v & 3) * 8)) & 255U;
                    const float4 w = lut[code & 127U];
                    float d;
                    if constexpr (DIM == 3) {
                        d = fmaf(xb[3 * v], w.x, fmaf(xb[3 * v + 1], w.y, xb[3 * v + 2] * w.z));
                    } else {
                        const float4 a = *reinterpret_cast<const float4*>(xb + 4 * v);
                        d = fmaf(a.x, w.x, fmaf(a.y, w.y, fmaf(a.z, w.z, a.w * w.w)));
                    }
                    sum += code & 128U ? -d : d;
                }
                total = fmaf(sum, scale, total);
            }
            output += warp_sum(total) * global[r];
        }
        if (lane == 0) projected[item * g.rows + row] = output;
    }
}

__global__ void bucket_pairs(const __grid_constant__ View routes_view, int* counts, int* pairs, float* projected,
                             Geometry g) {
    const auto pair = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto total = g.tokens * g.top;
    if (pair >= total) return;
    const auto* routes = static_cast<const float*>(address(routes_view));
    const float id = routes[pair * 2];
    if (!(id >= 0.F && id < static_cast<float>(g.experts) && id == truncf(id))) {
        for (std::int64_t r = 0; r < g.rows; ++r) projected[pair * g.rows + r] = nanf("");
        return;
    }
    const int expert = static_cast<int>(id);
    const int slot = atomicAdd(counts + expert, 1);
    pairs[static_cast<std::int64_t>(expert) * total + slot] = static_cast<int>(pair);
}

__global__ void bucket_tiles(int* counts, int* tiles, int experts, int tile_m) {
    const int expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (expert >= experts) return;
    const int count = counts[expert];
    const int size = (count + tile_m - 1) / tile_m;
    const int start = atomicAdd(counts + experts, size);
    for (int i = 0; i < size; ++i) {
        tiles[(start + i) * 2] = expert;
        tiles[(start + i) * 2 + 1] = i * tile_m;
    }
}

// Group-aligned BF16 prefill kernel: stages 2 code groups (32 B = 1 full HBM3 sector per row) and their BF16
// activations via double-buffered cp.async. The 256-entry signed BF16 LUT lets warps load MMA B-fragments with
// zero FP32 math or float->bf16 conversions in the inner loop; group scales apply once per group in FP32.
template <int DIM, bool GATED, int TILE_M>
__global__ void __launch_bounds__(PREFILL_THREADS)
    vq_prefill_bf16(const __nv_bfloat16* __restrict__ rotated, const __grid_constant__ View values_view,
                    const __grid_constant__ View scales_view, const __grid_constant__ View global_view,
                    const float4* __restrict__ codebook, const int* __restrict__ counts, const int* __restrict__ pairs,
                    const int* __restrict__ tiles, float* __restrict__ projected, Geometry g) {
    constexpr int GROUP = DIM * 16;
    constexpr int BATCH_G = 2;
    constexpr int STAGE_K = BATCH_G * GROUP;
    constexpr int A_STRIDE = STAGE_K + 8;
    constexpr int K_STEPS = GROUP / 16;
    constexpr int ROW_MMAS = TILE_M / 16;
    constexpr int COL_MMAS = 2;
    constexpr int STAGES = 2;
    if (blockIdx.y >= static_cast<unsigned>(counts[g.experts])) return;

    const auto* values = static_cast<const unsigned char*>(address(values_view));
    const auto* scales = static_cast<const unsigned char*>(address(scales_view));
    const auto* global = static_cast<const float*>(address(global_view));

    struct alignas(16) Shared {
        uint2 lut_bf16[256];
        uint4 codes[STAGES][TILE_N][BATCH_G];
        __nv_bfloat16 a[STAGES][TILE_M][A_STRIDE];
        unsigned char scales[STAGES][TILE_N][BATCH_G];
        int routed_act[TILE_M];
        int routed_pair[TILE_M];
    };
    __shared__ Shared smem;

    for (int code = threadIdx.x; code < 256; code += PREFILL_THREADS) {
        const float4 v = codebook[code & 127];
        const float sign = (code & 128) ? -1.F : 1.F;
        const __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x * sign, v.y * sign);
        const __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z * sign, v.w * sign);
        smem.lut_bf16[code] = make_uint2(reinterpret_cast<const unsigned&>(p0), reinterpret_cast<const unsigned&>(p1));
    }
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_n_base = warp * 16;
    const int group_lane = lane >> 2, tid = lane & 3;
    const int sub = lane >> 3, sub_row = (sub & 1) * 8 + (lane & 7), sub_col = sub >> 1;
    const int row_start = static_cast<int>(blockIdx.x) * TILE_N;
    const int total_tiles = counts[g.experts];
    const int n_groups = static_cast<int>(g.n_groups);
    const auto* lut_u32 = reinterpret_cast<const unsigned*>(smem.lut_bf16);
    const auto* lut_u16 = reinterpret_cast<const std::uint16_t*>(smem.lut_bf16);

    for (int tile = static_cast<int>(blockIdx.y); tile < total_tiles; tile += static_cast<int>(gridDim.y)) {
        const int expert = tiles[tile * 2], origin = tiles[tile * 2 + 1], count = counts[expert];
        const auto* routed = pairs + static_cast<std::int64_t>(expert) * g.tokens * g.top;
        if (threadIdx.x < TILE_M) {
            if (origin + threadIdx.x < count) {
                const int pair = routed[origin + threadIdx.x];
                smem.routed_pair[threadIdx.x] = pair;
                smem.routed_act[threadIdx.x] = GATED ? static_cast<int>(pair / g.top) : pair;
            } else {
                smem.routed_pair[threadIdx.x] = -1;
                smem.routed_act[threadIdx.x] = -1;
            }
        }
        __syncthreads();

        const auto stage_pair = [&](int stage, int g_base) {
            constexpr int CHUNKS_PER_GROUP = GROUP / 8;
            constexpr int CHUNKS_PER_ROW = BATCH_G * CHUNKS_PER_GROUP;
            constexpr int TOTAL_A_CHUNKS = TILE_M * CHUNKS_PER_ROW;
#pragma unroll
            for (int idx = threadIdx.x; idx < TOTAL_A_CHUNKS; idx += PREFILL_THREADS) {
                const int m = idx / CHUNKS_PER_ROW, c8 = idx % CHUNKS_PER_ROW;
                const int act_row = smem.routed_act[m];
                const int col = g_base * GROUP + c8 * 8;
                const bool valid = act_row >= 0 && col < g.k_pad;
                const auto* src = valid ? rotated + static_cast<std::int64_t>(act_row) * g.k_pad + col : rotated;
                ptx::cp_async_zfill_16<false>(&smem.a[stage][m][c8 * 8], src, valid);
            }
            const int n = threadIdx.x >> 1, gi = threadIdx.x & 1;
            const int group = g_base + gi;
            const bool valid = row_start + n < g.rows && group < n_groups;
            const auto r = static_cast<std::int64_t>(expert) * g.rows + row_start + n;
            const auto* src = valid ? values + (r * g.n_groups + group) * 16 : values;
            ptx::cp_async_zfill_16<true>(&smem.codes[stage][n][gi], src, valid);
            smem.scales[stage][n][gi] = valid ? __ldg(scales + r * g.n_groups + group) : 0;
            ptx::cp_async_fence();
        };

        ptx::Fragment<float, 4> acc[ROW_MMAS][COL_MMAS];
#pragma unroll
        for (int mi = 0; mi < ROW_MMAS; ++mi)
#pragma unroll
            for (int ni = 0; ni < COL_MMAS; ++ni) acc[mi][ni].clear();

        stage_pair(0, 0);
        for (int g_base = 0, stage_idx = 0; g_base < n_groups; g_base += BATCH_G, ++stage_idx) {
            const int cur = stage_idx & 1, next = cur ^ 1;
            if (g_base + BATCH_G < n_groups) {
                stage_pair(next, g_base + BATCH_G);
                ptx::cp_async_wait<1>();
            } else {
                ptx::cp_async_wait<0>();
            }
            __syncthreads();

#pragma unroll
            for (int gi = 0; gi < BATCH_G; ++gi) {
                if (g_base + gi >= n_groups) break;
                ptx::Fragment<float, 4> group_acc[ROW_MMAS][COL_MMAS];
#pragma unroll
                for (int mi = 0; mi < ROW_MMAS; ++mi)
#pragma unroll
                    for (int ni = 0; ni < COL_MMAS; ++ni) group_acc[mi][ni].clear();

#pragma unroll
                for (int step = 0; step < K_STEPS; ++step) {
                    const int k_base = gi * GROUP + step * 16;
                    ptx::Fragment<unsigned, 4> frag_a[ROW_MMAS];
#pragma unroll
                    for (int mi = 0; mi < ROW_MMAS; ++mi)
                        ptx::ldmatrix_x4<false>(frag_a[mi], &smem.a[cur][mi * 16 + sub_row][k_base + sub_col * 8]);

                    ptx::Fragment<unsigned, 2> frag_b[COL_MMAS];
#pragma unroll
                    for (int ni = 0; ni < COL_MMAS; ++ni) {
                        const int b_row = warp_n_base + ni * 8 + group_lane;
                        if constexpr (DIM == 4) {
                            const unsigned word =
                                reinterpret_cast<const unsigned*>(&smem.codes[cur][b_row][gi])[step];
                            const unsigned c0 = (word >> ((tid >> 1) * 8)) & 255U;
                            const unsigned c1 = (word >> (16 + (tid >> 1) * 8)) & 255U;
                            frag_b[ni][0] = lut_u32[c0 * 2 + (tid & 1)];
                            frag_b[ni][1] = lut_u32[c1 * 2 + (tid & 1)];
                        } else {
                            const auto* cb = reinterpret_cast<const unsigned char*>(&smem.codes[cur][b_row][gi]);
                            const auto decode_u16 = [&](int col) -> unsigned {
                                const int q = (col * 43) >> 7;
                                return lut_u16[cb[q] * 4 + (col - 3 * q)];
                            };
                            const int c_lo = step * 16 + tid * 2;
                            const int c_hi = c_lo + 8;
                            frag_b[ni][0] = decode_u16(c_lo) | (decode_u16(c_lo + 1) << 16);
                            frag_b[ni][1] = decode_u16(c_hi) | (decode_u16(c_hi + 1) << 16);
                        }
                    }
#pragma unroll
                    for (int mi = 0; mi < ROW_MMAS; ++mi)
#pragma unroll
                        for (int ni = 0; ni < COL_MMAS; ++ni)
                            ptx::mma_bf16_m16n8k16(group_acc[mi][ni], frag_a[mi], frag_b[ni], group_acc[mi][ni]);
                }

#pragma unroll
                for (int ni = 0; ni < COL_MMAS; ++ni) {
                    const int col0 = warp_n_base + ni * 8 + tid * 2;
                    const float s0 = static_cast<float>(smem.scales[cur][col0][gi]);
                    const float s1 = static_cast<float>(smem.scales[cur][col0 + 1][gi]);
#pragma unroll
                    for (int mi = 0; mi < ROW_MMAS; ++mi) {
                        acc[mi][ni][0] = fmaf(group_acc[mi][ni][0], s0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(group_acc[mi][ni][1], s1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(group_acc[mi][ni][2], s0, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(group_acc[mi][ni][3], s1, acc[mi][ni][3]);
                    }
                }
            }
            __syncthreads();
        }

        const auto expert_global = global + static_cast<std::int64_t>(expert) * g.rows;
#pragma unroll
        for (int ni = 0; ni < COL_MMAS; ++ni) {
            const int c0 = row_start + warp_n_base + ni * 8 + tid * 2;
            const int c1 = c0 + 1;
            const float g0 = c0 < g.rows ? __ldg(expert_global + c0) : 0.F;
            const float g1 = c1 < g.rows ? __ldg(expert_global + c1) : 0.F;
#pragma unroll
            for (int mi = 0; mi < ROW_MMAS; ++mi) {
                const int m0 = mi * 16 + group_lane, m1 = m0 + 8;
                const int p0 = smem.routed_pair[m0];
                if (p0 >= 0) {
                    const auto base0 = static_cast<std::int64_t>(p0) * g.rows;
                    if (c0 < g.rows) projected[base0 + c0] = acc[mi][ni][0] * g0;
                    if (c1 < g.rows) projected[base0 + c1] = acc[mi][ni][1] * g1;
                }
                const int p1 = smem.routed_pair[m1];
                if (p1 >= 0) {
                    const auto base1 = static_cast<std::int64_t>(p1) * g.rows;
                    if (c0 < g.rows) projected[base1 + c0] = acc[mi][ni][2] * g0;
                    if (c1 < g.rows) projected[base1 + c1] = acc[mi][ni][3] * g1;
                }
            }
        }
        __syncthreads();
    }
}

// High-precision F32 prefill path: three TF32 products per K-group retain FP32 residuals (< 1e-5 relative error).
template <int DIM, bool GATED>
__global__ void __launch_bounds__(PREFILL_THREADS)
    vq_prefill_f32(const float* rotated, const __grid_constant__ View values_view,
                   const __grid_constant__ View scales_view, const __grid_constant__ View global_view,
                   const float4* codebook, const int* counts, const int* pairs, const int* tiles, float* projected,
                   Geometry g) {
    namespace wmma = nvcuda::wmma;
    constexpr int TILE_M = TILE_M_SMALL;
    constexpr int StageK = 32, Stride = StageK + 8;
    if (blockIdx.y >= static_cast<unsigned>(counts[g.experts])) return;
    const auto* values = static_cast<const unsigned char*>(address(values_view));
    const auto* scales = static_cast<const unsigned char*>(address(scales_view));
    const auto* global = static_cast<const float*>(address(global_view));
    __shared__ float4 lut[128];
    __shared__ __align__(32) float a[TILE_M][Stride], a_lo[TILE_M][Stride];
    __shared__ __align__(32) float b[TILE_N][Stride], b_lo[TILE_N][Stride];
    __shared__ __align__(32) float result[TILE_M][TILE_N];
    lut[threadIdx.x] = codebook[threadIdx.x];
    __syncthreads();
    const int row_start = static_cast<int>(blockIdx.x) * TILE_N, warp = threadIdx.x / 32;
    const auto row_codes = g.n_groups * 16;
    for (auto tile = static_cast<std::int64_t>(blockIdx.y); tile < counts[g.experts]; tile += gridDim.y) {
        const int expert = tiles[tile * 2], origin = tiles[tile * 2 + 1], count = counts[expert];
        const auto* routed = pairs + static_cast<std::int64_t>(expert) * g.tokens * g.top;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> total;
        wmma::fill_fragment(total, 0.F);
        for (int depth = 0; depth < g.k_pad; depth += StageK) {
            wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc, correction;
            wmma::fill_fragment(acc, 0.F);
            wmma::fill_fragment(correction, 0.F);
            for (int i = threadIdx.x; i < TILE_M * StageK; i += blockDim.x) {
                const int m = i / StageK, k = i % StageK;
                float x = 0.F;
                if (origin + m < count && depth + k < g.k_pad) {
                    const int pair = routed[origin + m];
                    x = rotated[static_cast<std::int64_t>(GATED ? pair / g.top : pair) * g.k_pad + depth + k];
                }
                a[m][k] = wmma::__float_to_tf32(x);
                a_lo[m][k] = wmma::__float_to_tf32(x - a[m][k]);
            }
            for (int i = threadIdx.x; i < TILE_N * StageK; i += blockDim.x) {
                const int n = i / StageK, k = i % StageK, column = depth + k;
                float weight = 0.F;
                if (row_start + n < g.rows && column < g.k_pad) {
                    const auto r = static_cast<std::int64_t>(expert) * g.rows + row_start + n;
                    const unsigned code = values[r * row_codes + column / DIM];
                    const int component = column % DIM;
                    weight = reinterpret_cast<const float*>(lut)[(code & 127U) * 4 + component];
                    weight *= static_cast<float>(scales[r * g.n_groups + column / (DIM * 16)]);
                    if (code & 128U) weight = -weight;
                }
                b[n][k] = wmma::__float_to_tf32(weight);
                b_lo[n][k] = wmma::__float_to_tf32(weight - b[n][k]);
            }
            __syncthreads();
#pragma unroll
            for (int k = 0; k < StageK; k += 8) {
                wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> ah, al;
                wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> bh, bl;
                wmma::load_matrix_sync(ah, &a[0][k], Stride);
                wmma::load_matrix_sync(al, &a_lo[0][k], Stride);
                wmma::load_matrix_sync(bh, &b[warp * 16][k], Stride);
                wmma::load_matrix_sync(bl, &b_lo[warp * 16][k], Stride);
                wmma::mma_sync(correction, al, bh, correction);
                wmma::mma_sync(correction, ah, bl, correction);
                wmma::mma_sync(acc, ah, bh, acc);
            }
            for (int i = 0; i < total.num_elements; ++i) total.x[i] += acc.x[i] + correction.x[i];
            __syncthreads();
        }
        wmma::store_matrix_sync(&result[0][warp * 16], total, TILE_N, wmma::mem_row_major);
        __syncthreads();
        for (int i = threadIdx.x; i < TILE_M * TILE_N; i += blockDim.x) {
            const int m = i / TILE_N, row = row_start + i % TILE_N;
            if (origin + m < count && row < g.rows) {
                const auto r = static_cast<std::int64_t>(expert) * g.rows + row;
                projected[static_cast<std::int64_t>(routed[origin + m]) * g.rows + row] =
                    result[m][i % TILE_N] * global[r];
            }
        }
        __syncthreads();
    }
}

// One block per item: un-rotate the projected row, then apply the softcapped SiLU gate and routing weight.
template <bool GATED, bool PAIRED = false>
__global__ void __launch_bounds__(THREADS) finish_rows(const float* projected,
                                                       const __grid_constant__ View routes_view,
                                                       const __grid_constant__ View output, Geometry g, int block,
                                                       float gate_cap, float up_cap) {
    extern __shared__ float row[];
    const auto* routes = static_cast<const float*>(address(routes_view));
    const auto item = static_cast<std::int64_t>(blockIdx.x);
    const int rows = static_cast<int>(g.rows);
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        float value = 0.F;
        if constexpr (PAIRED && !GATED) {
            for (int slot = 0; slot < g.top; ++slot) value += projected[(item * g.top + slot) * rows + r];
        } else {
            value = projected[item * rows + r];
        }
        row[r] = value;
    }
    __syncthreads();
    hadamard(row, rows, block);
    if constexpr (GATED) {
        const int hidden = rows / 2;
        const float weight = routes[item * 2 + 1];
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            const float gate = row[i], up = row[hidden + i];
            const float capped_gate = tanhf(gate / gate_cap) * gate_cap;
            const float capped_up = tanhf(up / up_cap) * up_cap;
            write(output, item * hidden + i, capped_gate / (1.F + expf(-gate)) * capped_up * weight);
        }
    } else {
        for (int r = threadIdx.x; r < rows; r += blockDim.x) write(output, item * rows + r, row[r]);
    }
}

} // namespace kernel

template <int DIM, bool GATED>
auto launch_rows(const Launch& plan, void* workspace, const float* codebook, float* projected, const Geometry& g,
                 bool bf16, cudaStream_t stream) -> void {
    const auto items = GATED ? g.tokens * g.top : g.tokens;
    if (g.tokens >= PREFILL_TOKENS) {
        const auto layout = workspace_layout(g, bf16);
        auto* base = static_cast<unsigned char*>(workspace);
        auto* counts = reinterpret_cast<int*>(base + layout.counts);
        auto* pairs = reinterpret_cast<int*>(base + layout.pairs);
        auto* tiles = reinterpret_cast<int*>(base + layout.tiles);
        const int tile_m = prefill_tile_m(g, bf16);
        check(cudaMemsetAsync(counts, 0, static_cast<std::size_t>(g.experts + 1) * sizeof(int), stream));
        const auto pair_blocks = static_cast<unsigned>((g.tokens * g.top + THREADS - 1) / THREADS);
        kernel::bucket_pairs<<<pair_blocks, THREADS, 0, stream>>>(plan.inputs[4], counts, pairs, projected, g);
        kernel::bucket_tiles<<<static_cast<unsigned>((g.experts + 127) / 128), 128, 0, stream>>>(
            counts, tiles, static_cast<int>(g.experts), tile_m);
        const auto max_tiles = (g.tokens * g.top + tile_m - 1) / tile_m + g.experts;
        const dim3 prefill_grid(static_cast<unsigned>((g.rows + TILE_N - 1) / TILE_N),
                                static_cast<unsigned>(std::min<std::int64_t>(max_tiles, MAX_GRID_Y)));
        if (bf16 && tile_m == TILE_M_LARGE) {
            kernel::vq_prefill_bf16<DIM, GATED, TILE_M_LARGE><<<prefill_grid, PREFILL_THREADS, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(workspace), plan.inputs[1], plan.inputs[2], plan.inputs[3],
                reinterpret_cast<const float4*>(codebook), counts, pairs, tiles, projected, g);
        } else if (bf16) {
            kernel::vq_prefill_bf16<DIM, GATED, TILE_M_SMALL><<<prefill_grid, PREFILL_THREADS, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(workspace), plan.inputs[1], plan.inputs[2], plan.inputs[3],
                reinterpret_cast<const float4*>(codebook), counts, pairs, tiles, projected, g);
        } else {
            kernel::vq_prefill_f32<DIM, GATED><<<prefill_grid, PREFILL_THREADS, 0, stream>>>(
                static_cast<const float*>(workspace), plan.inputs[1], plan.inputs[2], plan.inputs[3],
                reinterpret_cast<const float4*>(codebook), counts, pairs, tiles, projected, g);
        }
        return;
    }
    const dim3 grid(static_cast<unsigned>((g.rows + ROW_WARPS - 1) / ROW_WARPS),
                    static_cast<unsigned>(std::min<std::int64_t>(items, MAX_GRID_Y)));
    kernel::vq_rows<DIM, GATED><<<grid, THREADS, 0, stream>>>(
        static_cast<const float*>(workspace), plan.inputs[1], plan.inputs[2], plan.inputs[3], plan.inputs[4],
        reinterpret_cast<const float4*>(codebook), projected, g);
}

} // namespace

void set_vq_codebooks(const float (*vq3d)[4], const float (*vq4d)[4]) {
    std::lock_guard lock(codebook_mutex);
    std::array<float, VQ_CODEBOOK_FLOATS> next{};
    std::memcpy(next.data(), vq3d, VQ_CODEBOOK_FLOATS / 2 * sizeof(float));
    std::memcpy(next.data() + VQ_CODEBOOK_FLOATS / 2, vq4d, VQ_CODEBOOK_FLOATS / 2 * sizeof(float));
    if (codebook_registered && next == codebook_table) return;
    codebook_table = next;
    codebook_registered = true;
    for (const auto& [device, pointer] : device_codebooks) {
        DeviceScope scope(device);
        check(cudaMemcpy(pointer, codebook_table.data(), VQ_CODEBOOK_FLOATS * sizeof(float), cudaMemcpyHostToDevice));
    }
}

const float* vq_codebooks() noexcept {
    std::lock_guard lock(codebook_mutex);
    return codebook_registered ? codebook_table.data() : nullptr;
}

const float* vq_device_codebook(int device) {
    std::lock_guard lock(codebook_mutex);
    if (!codebook_registered) throw std::runtime_error("CUDA: VQ codebooks are not registered");
    const auto found = device_codebooks.find(device);
    if (found != device_codebooks.end()) return found->second;
    DeviceScope scope(device);
    float* pointer = nullptr;
    check(cudaMalloc(&pointer, VQ_CODEBOOK_FLOATS * sizeof(float)));
    check(cudaMemcpy(pointer, codebook_table.data(), VQ_CODEBOOK_FLOATS * sizeof(float), cudaMemcpyHostToDevice));
    device_codebooks.emplace(device, pointer);
    return pointer;
}

void infer_vq_experts(Descriptor& descriptor, Type requested_type) {
    const auto fail = [](bool condition, const char* message) {
        if (condition) throw std::runtime_error(std::string("CUDA: invalid ") + message);
    };
    const auto& input = descriptor.inputs[0];
    const auto& values = descriptor.inputs[1];
    const auto& scales = descriptor.inputs[2];
    const auto& global = descriptor.inputs[3];
    const auto& routes = descriptor.inputs[4];
    const auto* attributes = descriptor.attributes.data();
    fail(descriptor.attribute_count != 7 || descriptor.input_count != 5 || attributes[5] != 1 ||
             attributes[0] < 0 || attributes[0] > 1 || !vq_format(attributes[3]),
         "VQ expert projection attributes");
    const bool gated = attributes[0] != 0;
    fail(input.rank != (gated ? 2 : 3) || (input.type != Type::F32 && input.type != Type::BF16) || values.rank != 3 ||
             values.type != Type::U8 || values.shape[0] <= 0 || values.shape[1] <= 0 || (gated && values.shape[1] % 2),
         "VQ expert projection values");
    fail(routes.type != Type::F32 || routes.rank != 3 || routes.shape[0] != input.shape[0] || routes.shape[2] != 2 ||
             routes.shape[1] <= 0 || routes.shape[1] > 32 || (!gated && routes.shape[1] != input.shape[1]),
         "VQ expert projection routes");
    const auto g = geometry(attributes, input, values, routes);
    fail(g.tokens <= 0 || g.tokens > (std::numeric_limits<int>::max() - TILE_M_LARGE) / g.top ||
             g.experts > std::numeric_limits<int>::max() - 128,
         "VQ expert projection routing capacity");
    fail(attributes[4] != g.group || g.cols <= 0 || g.k_pad > MAX_VQ_WIDTH || g.rows > MAX_VQ_WIDTH ||
             values.shape[2] != g.k_pad / g.dim || scales.type != Type::U8 || scales.rank != 3 ||
             scales.shape[0] != g.experts || scales.shape[1] != g.rows || scales.shape[2] != g.n_groups ||
             global.type != Type::F32 || global.elements() != static_cast<std::size_t>(g.experts * g.rows),
         "VQ expert projection geometry");
    if (gated) {
        float gate_cap, up_cap;
        const auto gate_bits = static_cast<std::int32_t>(attributes[1]);
        const auto up_bits = static_cast<std::int32_t>(attributes[2]);
        std::memcpy(&gate_cap, &gate_bits, sizeof(gate_cap));
        std::memcpy(&up_cap, &up_bits, sizeof(up_cap));
        fail(!std::isfinite(gate_cap) || gate_cap <= 0 || !std::isfinite(up_cap) || up_cap <= 0,
             "VQ expert projection gate caps");
    }
    auto& output = descriptor.output;
    if (gated) {
        output.rank = 3;
        output.shape = {g.tokens, g.top, g.rows / 2};
        output.type = input.type;
    } else {
        output.rank = 2;
        output.shape = {g.tokens, g.rows};
        output.type = requested_type == Type::BF16 ? Type::BF16 : Type::F32;
    }
}

auto vq_expert_workspace_bytes(const Descriptor& descriptor) -> std::size_t {
    const auto g = geometry(descriptor.attributes.data(), descriptor.inputs[0], descriptor.inputs[1],
                            descriptor.inputs[4]);
    return workspace_layout(g, descriptor.inputs[0].type == Type::BF16).bytes;
}

auto vq_expert_linear(const Launch& plan, const float* codebook, void* workspace, cudaStream_t stream) -> void {
    if (!codebook || !workspace) throw std::runtime_error("CUDA: VQ expert projection is not prepared");
    const auto values_addr =
        plan.inputs[1].binding ? plan.inputs[1].binding_offset : reinterpret_cast<std::uintptr_t>(plan.inputs[1].data);
    if (values_addr & 15) throw std::runtime_error("CUDA: VQ expert codes must be 16-byte aligned");
    const auto& input = plan.inputs[0];
    const bool bf16 = input.type == static_cast<int>(Type::BF16);
    const auto g = geometry(plan.attributes, input, plan.inputs[1], plan.inputs[4]);
    const auto input_rows = g.gated ? g.tokens : g.tokens * g.top;
    const auto items = g.gated ? g.tokens * g.top : g.tokens;
    const auto layout = workspace_layout(g, bf16);
    auto* projected = reinterpret_cast<float*>(static_cast<unsigned char*>(workspace) + layout.projected);
    if (g.tokens >= PREFILL_TOKENS && bf16) {
        kernel::rotate_columns<__nv_bfloat16>
            <<<static_cast<unsigned>(input_rows), THREADS, g.cols * sizeof(float), stream>>>(
                input, static_cast<__nv_bfloat16*>(workspace), static_cast<int>(g.cols), static_cast<int>(g.k_pad),
                hadamard_block(g.cols, false));
    } else {
        kernel::rotate_columns<float><<<static_cast<unsigned>(input_rows), THREADS, g.cols * sizeof(float), stream>>>(
            input, static_cast<float*>(workspace), static_cast<int>(g.cols), static_cast<int>(g.k_pad),
            hadamard_block(g.cols, false));
    }
    const auto* table = codebook + (g.dim == 3 ? 0 : VQ_CODEBOOK_FLOATS / 2);
    if (g.dim == 3 && g.gated)
        launch_rows<3, true>(plan, workspace, table, projected, g, bf16, stream);
    else if (g.dim == 3)
        launch_rows<3, false>(plan, workspace, table, projected, g, bf16, stream);
    else if (g.gated)
        launch_rows<4, true>(plan, workspace, table, projected, g, bf16, stream);
    else
        launch_rows<4, false>(plan, workspace, table, projected, g, bf16, stream);
    float gate_cap = 0, up_cap = 0;
    const auto gate_bits = static_cast<std::int32_t>(plan.attributes[1]);
    const auto up_bits = static_cast<std::int32_t>(plan.attributes[2]);
    std::memcpy(&gate_cap, &gate_bits, sizeof(gate_cap));
    std::memcpy(&up_cap, &up_bits, sizeof(up_cap));
    const auto shared = static_cast<std::size_t>(g.rows) * sizeof(float);
    const auto block = hadamard_block(g.rows, true);
    if (g.gated)
        kernel::finish_rows<true><<<static_cast<unsigned>(items), THREADS, shared, stream>>>(
            projected, plan.inputs[4], plan.output, g, block, gate_cap, up_cap);
    else if (g.tokens >= PREFILL_TOKENS)
        kernel::finish_rows<false, true><<<static_cast<unsigned>(items), THREADS, shared, stream>>>(
            projected, plan.inputs[4], plan.output, g, block, gate_cap, up_cap);
    else
        kernel::finish_rows<false><<<static_cast<unsigned>(items), THREADS, shared, stream>>>(
            projected, plan.inputs[4], plan.output, g, block, gate_cap, up_cap);
}

} // namespace kidi::cuda
