#include "cuda/dense_gemm.h"
#include "cuda/launch.h"
#include "cuda/ptx_mma.cuh"

#include <cuda_bf16.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace kidi::cuda {
namespace {

constexpr int FloatRows = 32, FloatColumns = 64, FloatDepth = 32, FloatStages = 3, FloatThreads = 128;
using Bfloat = __nv_bfloat16;
using BfloatA = ptx::Fragment<unsigned, 4>;
using BfloatB = ptx::Fragment<unsigned, 2>;
using BfloatC = ptx::Fragment<float, 4>;

constexpr int W8Depth = 64, W8WeightStride = 80, W8Stages = 3;

__device__ __forceinline__ std::uint32_t convert_int8_pair_to_bfloat2(std::uint16_t pair) {
    std::uint32_t unpacked = 0, positive = 0, negative = 0;
    asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(unpacked) : "r"(static_cast<std::uint32_t>(pair)));
    constexpr std::uint32_t imm = (0xf0U & 0xccU) ^ 0xaaU;
    asm("lop3.b32 %0, %1, 0x007f007f, 0x43004300, %2;" : "=r"(positive) : "r"(unpacked), "n"(imm));
    asm("lop3.b32 %0, %1, 0x00800080, 0x43004300, %2;" : "=r"(negative) : "r"(unpacked), "n"(imm));
    const __nv_bfloat162 result =
        __hsub2(reinterpret_cast<const __nv_bfloat162&>(positive), reinterpret_cast<const __nv_bfloat162&>(negative));
    return reinterpret_cast<const std::uint32_t&>(result);
}

template <int TileRows, int TileCols, int Stages>
struct alignas(16) W8Shared {
    __nv_bfloat16 activations[Stages][TileRows][W8Depth];
    std::int8_t parameters[Stages][TileCols][W8WeightStride];
};

template <int TileRows, int Threads>
__device__ void stage_w8a16_activations(__nv_bfloat16 (*shared)[W8Depth], const __nv_bfloat16* input, int rows,
                                        int width, int origin, int depth) {
#pragma unroll
    for (int vector = threadIdx.x; vector < TileRows * (W8Depth / 8); vector += Threads) {
        const int row = vector >> 3, chunk = vector & 7;
        const bool valid = origin + row < rows && depth + chunk * 8 < width;
        const auto* source =
            valid ? input + static_cast<std::int64_t>(origin + row) * width + depth + chunk * 8 : input;
        ptx::cp_async_zfill_16<false>(&shared[row][(chunk ^ (row & 3)) * 8], source, valid);
    }
}

template <int TileCols, int Threads>
__device__ void stage_w8a16_weights(std::int8_t (*shared)[W8WeightStride], const std::int8_t* weights, int columns,
                                    int width, int origin, int depth) {
#pragma unroll
    for (int vector = threadIdx.x; vector < TileCols * (W8Depth / 16); vector += Threads) {
        const int column = vector >> 2, chunk = vector & 3;
        const bool valid = origin + column < columns && depth + chunk * 16 < width;
        const auto* source =
            valid ? weights + static_cast<std::int64_t>(origin + column) * width + depth + chunk * 16 : weights;
        ptx::cp_async_zfill_16<true>(&shared[column][chunk * 16], source, valid);
    }
}

template <int TileRows, int TileCols, int MWarps, int NWarps, bool Grouped, int Stages>
__global__ void __launch_bounds__(MWarps * NWarps * 32)
    pipelined_w8a16_gemm(int rows, int columns, int width, int group_size, const __nv_bfloat16* __restrict__ input,
                         const std::int8_t* __restrict__ weights, const float* __restrict__ scales, void* output) {
    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto& shared = *reinterpret_cast<W8Shared<TileRows, TileCols, Stages>*>(dynamic_shared);
    constexpr int Threads = MWarps * NWarps * 32;
    constexpr int WarpRows = TileRows / MWarps, RowMmas = WarpRows / 16, ColMmas = (TileCols / NWarps) / 8;
    const int row_start = blockIdx.y * TileRows, col_start = blockIdx.x * TileCols;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp / NWarps, warp_n = warp % NWarps;
    const int group_lane = lane >> 2, tid = lane & 3;
    const int groups = width / group_size, group_tiles = group_size / W8Depth;

    const int total_tiles = width / W8Depth;
    int start = 0, tiles = total_tiles, start_group = 0;
    if constexpr (Grouped) {
        if (gridDim.z > 1) {
            start_group = groups * blockIdx.z / gridDim.z;
            const int end_group = groups * (blockIdx.z + 1) / gridDim.z;
            start = start_group * group_tiles;
            tiles = (end_group - start_group) * group_tiles;
        }
    } else if (gridDim.z > 1) {
        start = total_tiles * blockIdx.z / gridDim.z;
        tiles = total_tiles * (blockIdx.z + 1) / gridDim.z - start;
    }
    if (tiles <= 0) return;

    BfloatC accumulators[RowMmas][ColMmas];
    BfloatC totals[Grouped ? RowMmas : 1][Grouped ? ColMmas : 1];
#pragma unroll
    for (int mi = 0; mi < RowMmas; ++mi)
#pragma unroll
        for (int ni = 0; ni < ColMmas; ++ni) {
            accumulators[mi][ni].clear();
            if constexpr (Grouped) totals[mi][ni].clear();
        }

    for (int tile = 0; tile < Stages - 1; ++tile) {
        if (tile < tiles) {
            stage_w8a16_activations<TileRows, Threads>(shared.activations[tile], input, rows, width, row_start,
                                                       (start + tile) * W8Depth);
            stage_w8a16_weights<TileCols, Threads>(shared.parameters[tile], weights, columns, width, col_start,
                                                   (start + tile) * W8Depth);
        }
        ptx::cp_async_fence();
    }

    const int sub = lane >> 3, sub_row = (sub & 1) * 8 + (lane & 7), sub_col = sub >> 1;
    for (int tile = 0; tile < tiles; ++tile) {
        const int next = tile + Stages - 1, next_slot = next % Stages;
        if (next < tiles) {
            stage_w8a16_activations<TileRows, Threads>(shared.activations[next_slot], input, rows, width, row_start,
                                                       (start + next) * W8Depth);
            stage_w8a16_weights<TileCols, Threads>(shared.parameters[next_slot], weights, columns, width, col_start,
                                                   (start + next) * W8Depth);
        }
        ptx::cp_async_fence();
        ptx::cp_async_wait<Stages - 1>();
        __syncthreads();
        const int slot = tile % Stages;

#pragma unroll
        for (int step = 0; step < 4; ++step) {
            BfloatA frag_a[RowMmas];
#pragma unroll
            for (int mi = 0; mi < RowMmas; ++mi) {
                const int r = warp_m * WarpRows + mi * 16 + sub_row;
                const int c8 = (step * 2 + sub_col) ^ (r & 3);
                ptx::ldmatrix_x4<false>(frag_a[mi], &shared.activations[slot][r][c8 * 8]);
            }
            BfloatB frag_b[ColMmas];
#pragma unroll
            for (int ni = 0; ni < ColMmas; ++ni) {
                const int n = warp_n * (TileCols / NWarps) + ni * 8 + group_lane;
                const auto* row_b = &shared.parameters[slot][n][step * 16];
                frag_b[ni][0] =
                    convert_int8_pair_to_bfloat2(*reinterpret_cast<const std::uint16_t*>(row_b + tid * 2));
                frag_b[ni][1] =
                    convert_int8_pair_to_bfloat2(*reinterpret_cast<const std::uint16_t*>(row_b + 8 + tid * 2));
            }
#pragma unroll
            for (int mi = 0; mi < RowMmas; ++mi)
#pragma unroll
                for (int ni = 0; ni < ColMmas; ++ni)
                    ptx::mma_bf16_m16n8k16(accumulators[mi][ni], frag_a[mi], frag_b[ni], accumulators[mi][ni]);
        }
        __syncthreads();

        if constexpr (Grouped) {
            if ((tile + 1) % group_tiles == 0) {
                const int group = start_group + tile / group_tiles;
#pragma unroll
                for (int ni = 0; ni < ColMmas; ++ni) {
                    const int col0 = col_start + warp_n * (TileCols / NWarps) + ni * 8 + tid * 2;
                    const float s0 = col0 < columns ? scales[static_cast<std::int64_t>(col0) * groups + group] : 0.F;
                    const float s1 =
                        col0 + 1 < columns ? scales[static_cast<std::int64_t>(col0 + 1) * groups + group] : 0.F;
#pragma unroll
                    for (int mi = 0; mi < RowMmas; ++mi) {
                        totals[mi][ni][0] = fmaf(accumulators[mi][ni][0], s0, totals[mi][ni][0]);
                        totals[mi][ni][1] = fmaf(accumulators[mi][ni][1], s1, totals[mi][ni][1]);
                        totals[mi][ni][2] = fmaf(accumulators[mi][ni][2], s0, totals[mi][ni][2]);
                        totals[mi][ni][3] = fmaf(accumulators[mi][ni][3], s1, totals[mi][ni][3]);
                        accumulators[mi][ni].clear();
                    }
                }
            }
        }
    }

    if (gridDim.z > 1) {
        auto* partial = static_cast<float*>(output) + static_cast<std::int64_t>(blockIdx.z) * rows * columns;
#pragma unroll
        for (int mi = 0; mi < RowMmas; ++mi) {
            const int r0 = row_start + warp_m * WarpRows + mi * 16 + group_lane;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < ColMmas; ++ni) {
                const auto& src = Grouped ? totals[mi][ni] : accumulators[mi][ni];
                const int c0 = col_start + warp_n * (TileCols / NWarps) + ni * 8 + tid * 2;
                if (c0 + 1 < columns) {
                    if (r0 < rows) {
                        partial[static_cast<std::int64_t>(r0) * columns + c0] = src[0];
                        partial[static_cast<std::int64_t>(r0) * columns + c0 + 1] = src[1];
                    }
                    if (r1 < rows) {
                        partial[static_cast<std::int64_t>(r1) * columns + c0] = src[2];
                        partial[static_cast<std::int64_t>(r1) * columns + c0 + 1] = src[3];
                    }
                }
            }
        }
        return;
    }

    auto* destination = static_cast<__nv_bfloat16*>(output);
#pragma unroll
    for (int ni = 0; ni < ColMmas; ++ni) {
        const int c0 = col_start + warp_n * (TileCols / NWarps) + ni * 8 + tid * 2;
        if (c0 >= columns) continue;
        const bool pair = c0 + 1 < columns;
        const float s0 = Grouped ? 1.F : scales[c0];
        const float s1 = Grouped || !pair ? 1.F : scales[c0 + 1];
        // With an odd column count, such as an output head over a tokenizer vocabulary, rows may start misaligned.
        const auto store = [&](int row, float first, float second) {
            const auto index = static_cast<std::int64_t>(row) * columns + c0;
            if (pair && index % 2 == 0) {
                *reinterpret_cast<__nv_bfloat162*>(destination + index) =
                    __halves2bfloat162(__float2bfloat16(first * s0), __float2bfloat16(second * s1));
            } else {
                destination[index] = __float2bfloat16(first * s0);
                if (pair) destination[index + 1] = __float2bfloat16(second * s1);
            }
        };
#pragma unroll
        for (int mi = 0; mi < RowMmas; ++mi) {
            const auto& src = Grouped ? totals[mi][ni] : accumulators[mi][ni];
            const int r0 = row_start + warp_m * WarpRows + mi * 16 + group_lane;
            const int r1 = r0 + 8;
            if (r0 < rows) store(r0, src[0], src[1]);
            if (r1 < rows) store(r1, src[2], src[3]);
        }
    }
}

__global__ void reduce_w8a16_partials(const float* __restrict__ workspace, const float* __restrict__ scales,
                                      __nv_bfloat16* __restrict__ output, int rows, int columns, int slices) {
    const auto pair_index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto total_pairs = static_cast<std::size_t>(rows) * (columns / 2);
    if (pair_index >= total_pairs) return;
    const auto element = pair_index * 2;
    const int col = static_cast<int>(element % columns);
    const std::size_t stride = static_cast<std::size_t>(rows) * columns;
    float sum0 = 0.F, sum1 = 0.F;
    for (int slice = 0; slice < slices; ++slice) {
        const float2 values = *reinterpret_cast<const float2*>(workspace + slice * stride + element);
        sum0 += values.x;
        sum1 += values.y;
    }
    const float s0 = scales ? scales[col] : 1.F;
    const float s1 = scales ? scales[col + 1] : 1.F;
    *reinterpret_cast<__nv_bfloat162*>(output + element) =
        __halves2bfloat162(__float2bfloat16(sum0 * s0), __float2bfloat16(sum1 * s1));
}

template <int TileRows>
__device__ void stage_float_tile(float (*shared)[FloatDepth], const float* operand, int rows, int width, int origin,
                                 int depth) {
    for (int vector = threadIdx.x; vector < TileRows * (FloatDepth / 4); vector += FloatThreads) {
        const int row = vector / (FloatDepth / 4), column = (vector % (FloatDepth / 4)) * 4;
        const bool valid = origin + row < rows && depth + column < width;
        const auto* source =
            valid ? operand + static_cast<std::int64_t>(origin + row) * width + depth + column : operand;
        ptx::cp_async_zfill_16<true>(&shared[row][column ^ ((row & 7) * 4)], source, valid);
    }
}

__global__ void pipelined_float_gemm(int rows, int columns, int width, const float* input, const float* weights,
                                     float* output) {
    __shared__ __align__(16) float activations[FloatStages][FloatRows][FloatDepth];
    __shared__ __align__(16) float parameters[FloatStages][FloatColumns][FloatDepth];
    const int row_start = blockIdx.y * FloatRows, column_start = blockIdx.x * FloatColumns;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row_lane = warp / 2 * 16 + lane / 8, column_lane = warp % 2 * 32 + lane % 8;
    float sums[4][4]{};
    const int total_tiles = (width - 1) / FloatDepth + 1;
    int start = 0, tiles = total_tiles;
    if (gridDim.z > 1) {
        start = total_tiles * blockIdx.z / gridDim.z;
        tiles = total_tiles * (blockIdx.z + 1) / gridDim.z - start;
        output += static_cast<std::int64_t>(blockIdx.z) * rows * columns;
    }

    for (int tile = 0; tile < FloatStages - 1; ++tile) {
        if (tile < tiles) {
            stage_float_tile<FloatRows>(activations[tile], input, rows, width, row_start, (start + tile) * FloatDepth);
            stage_float_tile<FloatColumns>(parameters[tile], weights, columns, width, column_start,
                                           (start + tile) * FloatDepth);
        }
        ptx::cp_async_fence();
    }
    for (int tile = 0; tile < tiles; ++tile) {
        const int next = tile + FloatStages - 1, next_slot = next % FloatStages;
        if (next < tiles) {
            stage_float_tile<FloatRows>(activations[next_slot], input, rows, width, row_start,
                                        (start + next) * FloatDepth);
            stage_float_tile<FloatColumns>(parameters[next_slot], weights, columns, width, column_start,
                                           (start + next) * FloatDepth);
        }
        ptx::cp_async_fence();
        ptx::cp_async_wait<FloatStages - 1>();
        __syncthreads();
        const int slot = tile % FloatStages;
#pragma unroll
        for (int depth = 0; depth < FloatDepth; depth += 4) {
            float4 left[4], right[4];
#pragma unroll
            for (int value = 0; value < 4; ++value) {
                const int row = row_lane + value * 4, column = column_lane + value * 8;
                left[value] = *reinterpret_cast<const float4*>(&activations[slot][row][depth ^ ((row & 7) * 4)]);
                right[value] = *reinterpret_cast<const float4*>(&parameters[slot][column][depth ^ ((column & 7) * 4)]);
            }
#pragma unroll
            for (int element = 0; element < 4; ++element)
#pragma unroll
                for (int row = 0; row < 4; ++row)
#pragma unroll
                    for (int column = 0; column < 4; ++column)
                        sums[row][column] =
                            fmaf(reinterpret_cast<const float*>(&left[row])[element],
                                 reinterpret_cast<const float*>(&right[column])[element], sums[row][column]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int row = 0; row < 4; ++row) {
        const int target_row = row_start + row_lane + row * 4;
#pragma unroll
        for (int column = 0; column < 4; ++column) {
            const int target_column = column_start + column_lane + column * 8;
            if (target_row < rows && target_column < columns)
                output[static_cast<std::int64_t>(target_row) * columns + target_column] = sums[row][column];
        }
    }
}

__global__ void bfloat_mma_gemm(int rows, int columns, int width, const Bfloat* input, const Bfloat* weights,
                                Bfloat* output) {
    __shared__ __align__(16) Bfloat activations[16][16];
    __shared__ __align__(16) Bfloat parameters[16][16];
    const int row_start = static_cast<int>(blockIdx.y) * 16;
    const int column_start = static_cast<int>(blockIdx.x) * 16;
    const int lane = threadIdx.x;
    BfloatC accumulators[2];
    accumulators[0].clear();
    accumulators[1].clear();

    for (int depth = 0; depth < width; depth += 16) {
        for (int index = lane; index < 16 * 16; index += 32) {
            const int row = index / 16;
            const int column = index % 16;
            const int input_row = row_start + row;
            const int input_column = depth + column;
            const int weight_row = column_start + row;
            activations[row][column] =
                input_row < rows && input_column < width ? input[input_row * width + input_column] : __float2bfloat16(0.F);
            parameters[row][column] = weight_row < columns && input_column < width
                                          ? weights[weight_row * width + input_column]
                                          : __float2bfloat16(0.F);
        }
        __syncthreads();

        BfloatA a;
        BfloatA packed_b;
        const int row = lane & 15;
        const int depth_chunk = (lane >> 4) * 8;
        ptx::ldmatrix_x4<false>(a, &activations[row][depth_chunk]);
        const int weight_row = (lane >> 4) * 8 + (lane & 7);
        const int weight_depth_chunk = ((lane >> 3) & 1) * 8;
        ptx::ldmatrix_x4<false>(packed_b, &parameters[weight_row][weight_depth_chunk]);
        const BfloatB b0{{packed_b[0], packed_b[1]}};
        const BfloatB b1{{packed_b[2], packed_b[3]}};
        ptx::mma_bf16_m16n8k16(accumulators[0], a, b0, accumulators[0]);
        ptx::mma_bf16_m16n8k16(accumulators[1], a, b1, accumulators[1]);
        __syncthreads();
    }

    const int lane_row = lane >> 2;
    const int lane_column = (lane & 3) * 2;
    const int row0 = row_start + lane_row;
    const int row1 = row0 + 8;
    const int column0 = column_start + lane_column;
    const int column1 = column0 + 8;
    if (row0 < rows) {
        if (column0 < columns) output[row0 * columns + column0] = __float2bfloat16(accumulators[0][0]);
        if (column0 + 1 < columns) output[row0 * columns + column0 + 1] = __float2bfloat16(accumulators[0][1]);
        if (column1 < columns) output[row0 * columns + column1] = __float2bfloat16(accumulators[1][0]);
        if (column1 + 1 < columns) output[row0 * columns + column1 + 1] = __float2bfloat16(accumulators[1][1]);
    }
    if (row1 < rows) {
        if (column0 < columns) output[row1 * columns + column0] = __float2bfloat16(accumulators[0][2]);
        if (column0 + 1 < columns) output[row1 * columns + column0 + 1] = __float2bfloat16(accumulators[0][3]);
        if (column1 < columns) output[row1 * columns + column1] = __float2bfloat16(accumulators[1][2]);
        if (column1 + 1 < columns) output[row1 * columns + column1 + 1] = __float2bfloat16(accumulators[1][3]);
    }
}

// 64x64 output tiles over 64-column depth steps: 4 warps of 32x32 tensor-core tiles. 16-byte loads of the next
// step are issued before the current one multiplies. With split-K (gridDim.z > 1), each slice covers a depth range
// and writes FP32 partials summed by sum_bfloat_partials.
constexpr int BFLOAT_TILE = 64, BFLOAT_STRIDE = BFLOAT_TILE + 8, BFLOAT_THREADS = 128;

__global__ void __launch_bounds__(BFLOAT_THREADS)
    bfloat_tile_gemm(int rows, int columns, int width, int depth_per_slice, const Bfloat* input, const Bfloat* weights,
                     Bfloat* output, float* partials) {
    using namespace nvcuda;
    __shared__ __align__(32) Bfloat activations[BFLOAT_TILE][BFLOAT_STRIDE];
    __shared__ __align__(32) Bfloat parameters[BFLOAT_TILE][BFLOAT_STRIDE];
    __shared__ __align__(32) float results[BFLOAT_TILE][BFLOAT_TILE + 4];
    const int row_start = static_cast<int>(blockIdx.y) * BFLOAT_TILE;
    const int column_start = static_cast<int>(blockIdx.x) * BFLOAT_TILE;
    const int depth_start = static_cast<int>(blockIdx.z) * depth_per_slice;
    const int depth_end = min(width, depth_start + depth_per_slice);
    const int warp = threadIdx.x / 32, warp_row = warp / 2 * 32, warp_column = warp % 2 * 32;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accumulators[2][2];
#pragma unroll
    for (auto& pair : accumulators)
#pragma unroll
        for (auto& accumulator : pair) wmma::fill_fragment(accumulator, 0.F);
    uint4 next_input[4], next_weights[4];
    const auto load = [&](int depth) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int item = static_cast<int>(threadIdx.x) + i * BFLOAT_THREADS;
            const int row = item >> 3, column = depth + (item & 7) * 8;
            const bool inside = column < depth_end;
            next_input[i] = inside && row_start + row < rows
                                ? __ldg(reinterpret_cast<const uint4*>(
                                      input + static_cast<std::int64_t>(row_start + row) * width + column))
                                : make_uint4(0, 0, 0, 0);
            next_weights[i] = inside && column_start + row < columns
                                  ? __ldg(reinterpret_cast<const uint4*>(
                                        weights + static_cast<std::int64_t>(column_start + row) * width + column))
                                  : make_uint4(0, 0, 0, 0);
        }
    };
    load(depth_start);
    for (int depth = depth_start; depth < depth_end; depth += BFLOAT_TILE) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int item = static_cast<int>(threadIdx.x) + i * BFLOAT_THREADS;
            *reinterpret_cast<uint4*>(&activations[item >> 3][(item & 7) * 8]) = next_input[i];
            *reinterpret_cast<uint4*>(&parameters[item >> 3][(item & 7) * 8]) = next_weights[i];
        }
        __syncthreads();
        if (depth + BFLOAT_TILE < depth_end) load(depth + BFLOAT_TILE);
#pragma unroll
        for (int step = 0; step < BFLOAT_TILE; step += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, Bfloat, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, Bfloat, wmma::col_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(a[i], &activations[warp_row + i * 16][step], BFLOAT_STRIDE);
                wmma::load_matrix_sync(b[i], &parameters[warp_column + i * 16][step], BFLOAT_STRIDE);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(accumulators[i][j], a[i], b[j], accumulators[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&results[warp_row + i * 16][warp_column + j * 16], accumulators[i][j],
                                    BFLOAT_TILE + 4, wmma::mem_row_major);
    __syncthreads();
    auto* slice = partials ? partials + static_cast<std::int64_t>(blockIdx.z) * rows * columns : nullptr;
    for (int index = static_cast<int>(threadIdx.x); index < BFLOAT_TILE * BFLOAT_TILE; index += BFLOAT_THREADS) {
        const int row = index / BFLOAT_TILE, column = index % BFLOAT_TILE;
        if (row_start + row >= rows || column_start + column >= columns) continue;
        const auto at = static_cast<std::int64_t>(row_start + row) * columns + column_start + column;
        if (slice)
            slice[at] = results[row][column];
        else
            output[at] = __float2bfloat16(results[row][column]);
    }
}

constexpr int MixRows = 32, MixColumns = 64, MixDepth = 32, MixThreads = 128;

template <int Rows, bool Gates = false>
__device__ void stage_stream_mix(Bfloat (*shared)[MixDepth], const Bfloat* input, int rows, int width, int origin,
                                 int depth) {
#pragma unroll
    for (int item = threadIdx.x; item < Rows * (MixDepth / 8); item += MixThreads) {
        const int row = item / (MixDepth / 8), chunk = item % (MixDepth / 8);
        const int at = origin + row;
        // The checkpoint is stream-major; interleave gate rows in the tile without repacking the weights.
        const int source_row = Gates ? at % 4 * (rows / 4) + at / 4 : at;
        const bool valid = at < rows && depth + chunk * 8 < width;
        const auto* source = valid ? input + static_cast<std::int64_t>(source_row) * width + depth + chunk * 8 : input;
        ptx::cp_async_zfill_16<false>(&shared[row][(chunk ^ (row & 3)) * 8], source, valid);
    }
}

__global__ void __launch_bounds__(MixThreads)
    bfloat_stream_mix_tile(int rows, int columns, int width, const Bfloat* input, const Bfloat* weights,
                           const Bfloat* streams, Bfloat* output) {
    __shared__ __align__(16) Bfloat activations[2][MixRows][MixDepth], parameters[2][MixColumns][MixDepth];
    const int row_start = blockIdx.y * MixRows, col_start = blockIdx.x * MixColumns;
    const int hidden = columns / 4, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp / 2 * 16, warp_n = warp % 2 * 32;
    const int sub_row = lane & 15, sub_col = lane >> 4;
    BfloatC acc[4];
#pragma unroll
    for (auto& frag : acc) frag.clear();

    const auto stage = [&](int slot, int depth) {
        stage_stream_mix<MixRows>(activations[slot], input, rows, width, row_start, depth);
        stage_stream_mix<MixColumns, true>(parameters[slot], weights, columns, width, col_start, depth);
    };
    stage(0, 0);
    ptx::cp_async_fence();
    for (int depth = 0; depth < width; depth += MixDepth) {
        const int slot = (depth / MixDepth) & 1;
        if (depth + MixDepth < width) stage(slot ^ 1, depth + MixDepth);
        ptx::cp_async_fence();
        ptx::cp_async_wait<1>();
        __syncthreads();
#pragma unroll
        for (int k = 0; k < MixDepth / 16; ++k) {
            BfloatA a;
            const int a_row = warp_m + sub_row;
            ptx::ldmatrix_x4<false>(a, &activations[slot][a_row][((k * 2 + sub_col) ^ (a_row & 3)) * 8]);
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                BfloatA b;
                const int b_row = warp_n + n * 16 + sub_row;
                ptx::ldmatrix_x4<false>(b, &parameters[slot][b_row][((k * 2 + sub_col) ^ (b_row & 3)) * 8]);
                const BfloatB left{{b[0], b[2]}}, right{{b[1], b[3]}};
                ptx::mma_bf16_m16n8k16(acc[n * 2], a, left, acc[n * 2]);
                ptx::mma_bf16_m16n8k16(acc[n * 2 + 1], a, right, acc[n * 2 + 1]);
            }
        }
        __syncthreads();
    }

    // Adjacent lanes own two gate pairs for one channel. Only the even lane writes the mixed result.
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int channel = (col_start + warp_n + n * 8 + (lane & 3) * 2) / 4;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = row_start + warp_m + (lane >> 2) + 8 * half;
            const float a = acc[n][2 * half], b = acc[n][2 * half + 1];
            const float c = __shfl_xor_sync(0xffffffffU, a, 1), d = __shfl_xor_sync(0xffffffffU, b, 1);
            if ((lane & 1) || row >= rows || channel >= hidden) continue;
            const float gates[]{a, b, c, d};
            const auto* normed = streams + static_cast<std::int64_t>(row) * columns + channel;
            float result = 0.F;
#pragma unroll
            for (int stream = 0; stream < 4; ++stream) {
                const auto gate = __bfloat162float(__float2bfloat16(gates[stream]));
                result = fmaf(1.F / (1.F + expf(-gate)), __bfloat162float(normed[stream * hidden]), result);
            }
            output[static_cast<std::int64_t>(row) * hidden + channel] = __float2bfloat16(result);
        }
    }
}

__global__ void sum_bfloat_partials(const float* partials, Bfloat* output, std::size_t elements, int slices) {
    const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    float sum = partials[index];
    for (int slice = 1; slice < slices; ++slice) sum += partials[slice * elements + index];
    output[index] = __float2bfloat16(sum);
}

__global__ void scalar_float_gemm(int rows, int columns, int width, const float* input, const float* weights,
                                  float* output) {
    const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto elements = static_cast<std::size_t>(rows) * columns;
    if (index >= elements) return;
    const int row = static_cast<int>(index / columns);
    const int column = static_cast<int>(index % columns);
    float sum = 0.F;
    for (int depth = 0; depth < width; ++depth)
        sum = fmaf(input[static_cast<std::size_t>(row) * width + depth],
                   weights[static_cast<std::size_t>(column) * width + depth], sum);
    output[index] = sum;
}

__global__ void sum_float_partials(const float* workspace, float* output, std::size_t elements, int slices) {
    const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements) return;
    float sum = workspace[index];
    for (int slice = 1; slice < slices; ++slice) sum += workspace[slice * elements + index];
    output[index] = sum;
}

} // namespace

template <int TileRows, int TileCols, int MWarps, int NWarps, bool Grouped, int Stages = W8Stages>
void run_w8a16(dim3 grid, cudaStream_t stream, int rows, int columns, int width, int group_size,
               const __nv_bfloat16* activations, const std::int8_t* parameters, const float* scales, void* target) {
    constexpr int smem = static_cast<int>(sizeof(W8Shared<TileRows, TileCols, Stages>));
    auto* kernel = pipelined_w8a16_gemm<TileRows, TileCols, MWarps, NWarps, Grouped, Stages>;
    if constexpr (smem >= (48 << 10)) {
        const auto status =
            allow_shared_memory<pipelined_w8a16_gemm<TileRows, TileCols, MWarps, NWarps, Grouped, Stages>>(smem,
                                                                                                           stream);
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    kernel<<<grid, static_cast<unsigned int>(MWarps * NWarps * 32), smem, stream>>>(
        rows, columns, width, group_size, activations, parameters, scales, target);
}

auto dense_gemm_slices(int rows, int columns, int width, int multiprocessors, bool bfloat) -> int {
    if (rows <= 1 || rows > 256 || columns <= 0 || columns > 4096 || width < 256) return 1;
    const auto tile_rows = !bfloat ? FloatRows : (rows <= 16 ? 16 : (columns <= 512 ? 32 : 64));
    const auto tile_columns = bfloat ? 64 : FloatColumns;
    const auto tiles = ((rows - 1) / tile_rows + 1) * ((columns - 1) / tile_columns + 1);
    if (tiles >= multiprocessors) return 1;
    const std::size_t workspace_budget = (bfloat && rows > 32 ? 8 : 2) * 1024 * 1024;
    const auto workspace_slices = static_cast<int>(workspace_budget / (rows * columns * sizeof(float)));
    // Small outputs over wide rows have few tiles, so depth slices supply the parallelism.
    const int max_slices = bfloat && columns <= 512 && width >= 4096 ? 32 : bfloat && rows > 16 && columns <= 512 ? 8 : 4;
    return std::max(1,
                    std::min({max_slices, width / 256, (2 * multiprocessors + tiles - 1) / tiles, workspace_slices}));
}

auto w8a16_gemm_slices(int rows, int columns, int width, int group_size, int multiprocessors) -> int {
    if (rows <= 4 || rows > 256 || columns <= 0 || width < 1024 || group_size <= 0 || width % group_size != 0) return 1;
    const int tile_cols = columns >= 4096 ? 128 : 64;
    const int tiles = ((rows - 1) / 64 + 1) * ((columns - 1) / tile_cols + 1);
    if (tiles >= multiprocessors) return 1;
    const std::size_t workspace_budget = (rows > 32 ? 8 : 2) * 1024 * 1024;
    const auto workspace_slices = static_cast<int>(workspace_budget / (rows * columns * sizeof(float)));
    const int max_by_depth = group_size < width ? std::min(8, width / group_size) : std::min(8, width / 256);
    const int target_waves = (columns < 4096 && width >= 4096) ? 4 : 3;
    return std::max(1,
                    std::min({max_by_depth, (target_waves * multiprocessors + tiles - 1) / tiles, workspace_slices}));
}

auto bfloat_gemm(int rows, int columns, int width, const void* input, const void* weights, void* output,
                 cudaStream_t stream, void* workspace, int slices) -> void {
    // The tiled kernel loads 8-value chunks: rows must hold whole chunks (16-byte alignment is checked by callers).
    if (width % 8 == 0) {
        const int depth_tiles = (width + BFLOAT_TILE - 1) / BFLOAT_TILE;
        const int active_slices = workspace ? std::max(1, std::min(slices, depth_tiles)) : 1;
        const int depth_per_slice = (depth_tiles + active_slices - 1) / active_slices * BFLOAT_TILE;
        const dim3 grid(static_cast<unsigned int>((columns + BFLOAT_TILE - 1) / BFLOAT_TILE),
                        static_cast<unsigned int>((rows + BFLOAT_TILE - 1) / BFLOAT_TILE),
                        static_cast<unsigned int>((width + depth_per_slice - 1) / depth_per_slice));
        auto* partials = grid.z > 1 ? static_cast<float*>(workspace) : nullptr;
        bfloat_tile_gemm<<<grid, BFLOAT_THREADS, 0, stream>>>(
            rows, columns, width, depth_per_slice, static_cast<const Bfloat*>(input),
            static_cast<const Bfloat*>(weights), static_cast<Bfloat*>(output), partials);
        if (partials) {
            const auto elements = static_cast<std::size_t>(rows) * columns;
            sum_bfloat_partials<<<static_cast<unsigned int>((elements + 255) / 256), 256, 0, stream>>>(
                partials, static_cast<Bfloat*>(output), elements, static_cast<int>(grid.z));
        }
    } else {
        const dim3 grid(static_cast<unsigned int>((columns + 15) / 16), static_cast<unsigned int>((rows + 15) / 16));
        bfloat_mma_gemm<<<grid, 32, 0, stream>>>(rows, columns, width, static_cast<const Bfloat*>(input),
                                                 static_cast<const Bfloat*>(weights), static_cast<Bfloat*>(output));
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: BF16 GEMM failed: ") + cudaGetErrorString(status));
}

auto bfloat_stream_mix_gemm(int rows, int columns, int width, const void* input, const void* weights,
                            const void* streams, void* output, cudaStream_t stream) -> void {
    const dim3 grid(static_cast<unsigned>(1 + (columns - 1) / MixColumns),
                    static_cast<unsigned>(1 + (rows - 1) / MixRows));
    bfloat_stream_mix_tile<<<grid, MixThreads, 0, stream>>>(
        rows, columns, width, static_cast<const Bfloat*>(input), static_cast<const Bfloat*>(weights),
        static_cast<const Bfloat*>(streams), static_cast<Bfloat*>(output));
}

auto w8a16_gemm(int rows, int columns, int width, int group_size, const void* input, const void* weights,
                const float* scales, void* output, cudaStream_t stream, void* workspace, int slices, int major)
    -> void {
    const auto* activations = static_cast<const __nv_bfloat16*>(input);
    const auto* parameters = static_cast<const std::int8_t*>(weights);
    const bool grouped = group_size < width;
    const int active_slices = workspace ? std::max(1, slices) : 1;
    // Two stages keep the wide tile below the shared memory limit for two resident blocks on SM8x.
    if (major == 8 && !grouped && active_slices == 1 && rows >= 256 && columns >= 2048 && width >= 2048) {
        const dim3 grid(1 + (columns - 1) / 128, 1 + (rows - 1) / 64);
        run_w8a16<64, 128, 1, 4, false, 2>(grid, stream, rows, columns, width, group_size, activations, parameters,
                                           scales, output);
        check(cudaGetLastError());
        return;
    }
    const bool wide = active_slices == 1 && columns >= 4096;
    const bool small_m = rows <= 16;
    const int tile_rows = small_m ? 16 : 64;
    const int tile_cols = wide ? 128 : 64;
    const dim3 grid((columns + tile_cols - 1) / tile_cols, (rows + tile_rows - 1) / tile_rows, active_slices);
    void* target = active_slices > 1 ? workspace : output;
    const auto launch = [&](auto tile_m, auto tile_n, auto is_grouped) {
        constexpr int TileRows = decltype(tile_m)::value, TileCols = decltype(tile_n)::value;
        constexpr bool Grouped = decltype(is_grouped)::value;
        constexpr int MWarps = Grouped && TileRows == 64 ? 2 : 1;
        run_w8a16<TileRows, TileCols, MWarps, TileCols / 32, Grouped>(grid, stream, rows, columns, width, group_size,
                                                                       activations, parameters, scales, target);
    };
    const auto with_cols = [&](auto tile_m, auto is_grouped) {
        if (wide)
            launch(tile_m, std::integral_constant<int, 128>{}, is_grouped);
        else
            launch(tile_m, std::integral_constant<int, 64>{}, is_grouped);
    };
    const auto with_rows = [&](auto is_grouped) {
        if (small_m)
            with_cols(std::integral_constant<int, 16>{}, is_grouped);
        else
            with_cols(std::integral_constant<int, 64>{}, is_grouped);
    };
    if (grouped)
        with_rows(std::true_type{});
    else
        with_rows(std::false_type{});
    if (active_slices > 1) {
        const auto pairs = static_cast<std::size_t>(rows) * (columns / 2);
        reduce_w8a16_partials<<<static_cast<unsigned int>((pairs + 255) / 256), 256, 0, stream>>>(
            static_cast<const float*>(workspace), grouped ? nullptr : scales, static_cast<__nv_bfloat16*>(output), rows,
            columns, active_slices);
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

auto float_gemm(int rows, int columns, int width, const void* input, const void* weights, void* output,
                cudaStream_t stream, bool pipelined, void* workspace, int slices) -> void {
    if (pipelined && width % 4 == 0 && rows <= 65535 * FloatRows) {
        const dim3 grid((columns - 1) / FloatColumns + 1, (rows - 1) / FloatRows + 1, slices);
        pipelined_float_gemm<<<grid, FloatThreads, 0, stream>>>(rows, columns, width, static_cast<const float*>(input),
                                                                static_cast<const float*>(weights),
                                                                static_cast<float*>(slices > 1 ? workspace : output));
        if (slices > 1) {
            const auto elements = static_cast<std::size_t>(rows) * columns;
            sum_float_partials<<<(elements + 255) / 256, 256, 0, stream>>>(
                static_cast<const float*>(workspace), static_cast<float*>(output), elements, slices);
        }
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        return;
    }
    (void)workspace;
    (void)slices;
    const auto elements = static_cast<std::size_t>(rows) * columns;
    scalar_float_gemm<<<static_cast<unsigned int>((elements + 255) / 256), 256, 0, stream>>>(
        rows, columns, width, static_cast<const float*>(input), static_cast<const float*>(weights),
        static_cast<float*>(output));
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: FP32 GEMM failed: ") + cudaGetErrorString(status));
}

} // namespace kidi::cuda