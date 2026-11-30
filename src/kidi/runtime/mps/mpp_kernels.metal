#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline void store_h4(threadgroup half* dst, float4 v) {
    dst[0] = half(v.x);
    dst[1] = half(v.y);
    dst[2] = half(v.z);
    dst[3] = half(v.w);
}

struct RelativeAttentionGeometry {
    uint tokens, heads, key_heads, start, window, extent, width, key_stride, capacity, has_positions;
    float log_alpha, log_floor;
    uint kv_dtype, scale_stride, scale_group, ring_mode;
};

inline void load_kv_32_half(device const uchar* buf, device const float* scales, uint slot, uint col_base, uint stride,
                            uint kv_dtype, uint scale_stride, uint scale_group, threadgroup half* dst) {
    if (kv_dtype == 0u) {
        const device packed_float4* ptr = (const device packed_float4*)(((device const float*)buf) + ulong(slot) * stride + col_base);
#pragma unroll
        for (uint v = 0; v < 8; ++v) store_h4(dst + 4 * v, float4(ptr[v]));
    } else if (kv_dtype == 1u) {
        const device ushort* ptr = ((device const ushort*)buf) + ulong(slot) * stride + col_base;
#pragma unroll
        for (uint v = 0; v < 32; ++v) dst[v] = half(as_type<float>(uint(ptr[v]) << 16));
    } else {
        const device char* ptr = ((device const char*)buf) + ulong(slot) * stride + col_base;
        const float s = scales[ulong(slot) * scale_stride + col_base / scale_group];
#pragma unroll
        for (uint v = 0; v < 32; ++v) dst[v] = half(float(ptr[v]) * s);
    }
}

// Flash-style tiled relative attention (BQ=32, BK=32, D=128) using Metal 4 Neural Accelerators (FP16 tiles,
// FP32 online softmax & accumulation). Supports F32, BF16, and group-32 INT8 KV caches + SWA ring modulo.
kernel void relative_attention_mpp(device const float* query [[buffer(0)]], device const uchar* key [[buffer(1)]],
                                   device const uchar* value [[buffer(2)]], device const float* relative [[buffer(3)]],
                                   device const float* sink [[buffer(4)]], device const float* gate [[buffer(5)]],
                                   device const int* positions [[buffer(6)]], device float* output [[buffer(7)]],
                                   constant RelativeAttentionGeometry& geometry [[buffer(8)]],
                                   device const float* key_scales [[buffer(9)]],
                                   device const float* value_scales [[buffer(10)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint simd [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    constexpr int BQ = 32, BK = 32, D = 128;
    const uint q0 = group.x * BQ, head = group.y;
    const uint m = min(uint(BQ), geometry.tokens - q0);
    const uint key_head = head / (geometry.heads / geometry.key_heads);
    const float q_scale = precise::rsqrt(float(D));

    threadgroup half Qs[BQ * D];       // 8 KB
    threadgroup half KVs[BK * D];      // 8 KB (shared for K then V)
    threadgroup float Scores[BQ * BK]; // 4 KB
    threadgroup half Ps[BQ * BK];      // 2 KB
    threadgroup int q_pos[BQ], q_first[BQ], k_range[2];
    threadgroup float q_tau[BQ], q_peak[BQ], q_total[BQ], q_decay[BQ];

    if (tid < m) {
        const int raw_pos = geometry.has_positions ? positions[q0 + tid] : int(geometry.start + q0 + tid);
        const int pos = geometry.ring_mode ? raw_pos : min(raw_pos, int(geometry.capacity) - 1);
        q_pos[tid] = pos;
        q_first[tid] = geometry.window ? max(0, pos - int(geometry.window) + 1) : 0;
        q_tau[tid] = geometry.log_floor > 0
                         ? 1.0f + geometry.log_alpha * precise::log(max(1.0f, float(pos + 1) / geometry.log_floor))
                         : 1.0f;
        q_peak[tid] = -1e30f;
        q_total[tid] = 0.0f;
        q_decay[tid] = 1.0f;
    } else if (tid < BQ) {
        q_pos[tid] = -1;
        q_first[tid] = 0x7fffffff;
        q_tau[tid] = 1.0f;
        q_peak[tid] = -1e30f;
        q_total[tid] = 0.0f;
        q_decay[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd == 0) {
        const int mn = simd_min(q_first[lane]);
        const int mx = simd_max(q_pos[lane]);
        if (lane == 0) {
            k_range[0] = mn;
            k_range[1] = mx;
        }
    }

    // Load Q[q0..q0+m-1, head, 0..127] scaled by rsqrt(128): 128 threads x 32 floats = 4096 floats.
    {
        const uint qr = tid >> 2, qc = (tid & 3) * 32;
        if (qr < m) {
            const device packed_float4* qptr =
                (const device packed_float4*)(query + ulong((q0 + qr) * geometry.heads + head) * D + qc);
#pragma unroll
            for (uint v = 0; v < 8; ++v) store_h4(Qs + qr * D + qc + 4 * v, float4(qptr[v]) * q_scale);
        } else {
            threadgroup half* dst = Qs + qr * D + qc;
#pragma unroll
            for (uint v = 0; v < 32; ++v) dst[v] = half(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, extents<int32_t, D, BQ>, tensor_inline>(Qs, extents<int32_t, D, BQ>());
    auto tKV_k = tensor<threadgroup half, extents<int32_t, D, BK>, tensor_inline>(KVs, extents<int32_t, D, BK>());
    auto tKV_v = tensor<threadgroup half, extents<int32_t, D, BK>, tensor_inline>(KVs, extents<int32_t, D, BK>());
    auto tS = tensor<threadgroup float, extents<int32_t, BK, BQ>, tensor_inline>(Scores, extents<int32_t, BK, BQ>());
    auto tP = tensor<threadgroup half, extents<int32_t, BK, BQ>, tensor_inline>(Ps, extents<int32_t, BK, BQ>());

    constexpr auto desc_qk =
        matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv =
        matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto cO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV_v), float>();
    auto cTmp = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV_v), float>();
#pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i)
        if (cO.is_valid_element(i)) cO[i] = 0.0f;

    const int min_first = k_range[0], max_pos = k_range[1];
    const uint kr = tid >> 2, kc = (tid & 3) * 32;
    const uint kv_col_base = key_head * D + kc;

    for (int k0 = min_first; k0 <= max_pos; k0 += BK) {
        const int k_idx = k0 + int(kr);
        const bool k_valid = k_idx >= 0 && k_idx <= max_pos && (geometry.ring_mode || uint(k_idx) < geometry.capacity);
        if (k_valid) {
            const uint slot = geometry.ring_mode ? (uint(k_idx) % geometry.capacity) : uint(k_idx);
            load_kv_32_half(key, key_scales, slot, kv_col_base, geometry.key_stride, geometry.kv_dtype,
                            geometry.scale_stride, geometry.scale_group, KVs + kr * D + kc);
        } else {
            threadgroup half* dst = KVs + kr * D + kc;
#pragma unroll
            for (uint v = 0; v < 32; ++v) dst[v] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tKV_k, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_valid) {
            const uint slot = geometry.ring_mode ? (uint(k_idx) % geometry.capacity) : uint(k_idx);
            load_kv_32_half(value, value_scales, slot, kv_col_base, geometry.key_stride, geometry.kv_dtype,
                            geometry.scale_stride, geometry.scale_group, KVs + kr * D + kc);
        } else {
            threadgroup half* dst = KVs + kr * D + kc;
#pragma unroll
            for (uint v = 0; v < 32; ++v) dst[v] = half(0.0f);
        }

        const int kl = k0 + int(lane);
        for (uint q = simd * 8; q < simd * 8 + 8; ++q) {
            if (q < m) {
                const int pos = q_pos[q], first = q_first[q];
                const bool valid = kl >= first && kl <= pos;
                float logit = -1e30f;
                if (valid) {
                    logit = Scores[q * BK + lane];
                    const uint dist = uint(pos - kl);
                    if (dist < geometry.extent)
                        logit += relative[ulong((q0 + q) * geometry.heads + head) * geometry.extent + dist];
                    logit *= q_tau[q];
                }
                const float bmax = simd_max(logit);
                const float old_peak = q_peak[q];
                const float next_peak = max(old_peak, bmax);
                const float dec = precise::exp(old_peak - next_peak);
                const float w = valid ? precise::exp(logit - next_peak) : 0.0f;
                const float wsum = simd_sum(w);
                if (lane == 0) {
                    q_peak[q] = next_peak;
                    q_total[q] = q_total[q] * dec + wsum;
                    q_decay[q] = dec;
                }
                Ps[q * BK + lane] = half(w);
            } else {
                Ps[q * BK + lane] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(tP, tKV_v, cTmp);
#pragma unroll
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                const uint q = cO.get_multidimensional_index(i)[1];
                cO[i] = cO[i] * q_decay[q] + cTmp[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < m) {
        const float s_logit = sink[ulong(q0 + tid) * geometry.heads + head];
        const float combined = max(q_peak[tid], s_logit);
        const float scale_o = precise::exp(q_peak[tid] - combined);
        const float denom = q_total[tid] * scale_o + precise::exp(s_logit - combined);
        q_decay[tid] = scale_o / denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            const auto idx = cO.get_multidimensional_index(i);
            const uint col = idx[0], q = idx[1];
            if (q < m) {
                const ulong out_idx = ulong((q0 + q) * geometry.heads + head) * D + col;
                output[out_idx] = cO[i] * q_decay[q] / (1.0f + precise::exp(-gate[out_idx]));
            }
        }
    }
}

struct PackedGeometry {
    uint rows, width, columns;
    float input_scale, output_scale;
};

constant uint WEIGHT_BITS [[function_constant(0)]];
constant uint WEIGHT_GROUP [[function_constant(1)]];
constant bool CALIBRATE_OUTPUT [[function_constant(2)]];

inline float calibrate_mpp(float value, float scale) {
    return scale > 0 ? clamp(rint(value / scale), -128.0f, 127.0f) * scale : value;
}

inline float unpack_weight_mpp(device const uchar* weights, device const float* scales,
                               uint column, uint channel, constant PackedGeometry& geometry) {
    uint per_byte = 8 / WEIGHT_BITS;
    uint raw = (weights[ulong(column) * (geometry.width / per_byte) + channel / per_byte] >>
                ((channel % per_byte) * WEIGHT_BITS)) & ((1u << WEIGHT_BITS) - 1);
    uint sign = 1u << (WEIGHT_BITS - 1);
    int value = int(raw ^ sign) - int(sign);
    return float(value) * scales[ulong(column) * (geometry.width / WEIGHT_GROUP) + channel / WEIGHT_GROUP];
}

// Per-row INT8 packed projection from F16 activations using Metal 4 Neural Accelerators (device half x device int8_t -> float).
kernel void packed_gemm_mpp_f16i8(device half* input [[buffer(0)]],
                                  device int8_t* weights [[buffer(1)]],
                                  device const float* scales [[buffer(2)]],
                                  device float* output [[buffer(3)]],
                                  constant PackedGeometry& geometry [[buffer(4)]],
                                  uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr int BM = 64, BN = 64;
    const uint row_base = tgid.y * BM, col_base = tgid.x * BN;
    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>(int(geometry.width), int(geometry.rows)));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weights, dextents<int32_t, 2>(int(geometry.width), int(geometry.columns)));

    constexpr auto desc =
        matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, int(row_base));
    auto mB = B.slice(0, int(col_base));
    auto cC = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cC);

#pragma unroll
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            const auto idx = cC.get_multidimensional_index(i);
            const uint col = col_base + idx[0], row = row_base + idx[1];
            if (row < geometry.rows && col < geometry.columns) {
                float value = cC[i] * scales[col];
                output[ulong(row) * geometry.columns + col] =
                    CALIBRATE_OUTPUT ? calibrate_mpp(value, geometry.output_scale) : value;
            }
        }
    }
}

// Per-row INT8 packed projection using Metal 4 Neural Accelerators (half tile x device int8_t -> float).
kernel void packed_gemm_mpp_i8(device const float* input [[buffer(0)]],
                               device int8_t* weights [[buffer(1)]],
                               device const float* scales [[buffer(2)]],
                               device float* output [[buffer(3)]],
                               constant PackedGeometry& geometry [[buffer(4)]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BM = 64, BN = 64, BK = 64;
    const uint row_base = tgid.y * BM, col_base = tgid.x * BN;
    threadgroup half act_tile[BM * BK];
    auto tA = tensor<threadgroup half, extents<int32_t, BK, BM>, tensor_inline>(act_tile, extents<int32_t, BK, BM>());
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weights, dextents<int32_t, 2>(int(geometry.width), int(geometry.columns)));

    constexpr auto desc =
        matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto cC = op.template get_destination_cooperative_tensor<decltype(tA), decltype(B), float>();
#pragma unroll
    for (uint16_t i = 0; i < cC.get_capacity(); ++i)
        if (cC.is_valid_element(i)) cC[i] = 0.0f;

    const bool fast_a = (geometry.width & 3u) == 0u;
    for (uint base = 0; base < geometry.width; base += BK) {
        if (fast_a && base + BK <= geometry.width) {
            for (uint vec = tid; vec < 1024; vec += 128) {
                const uint r = vec >> 4, c = (vec & 15u) * 4u;
                const uint row = row_base + r, ch = base + c;
                float4 v = row < geometry.rows ? *(device const packed_float4*)(input + ulong(row) * geometry.width + ch)
                                               : float4(0.0f);
                threadgroup half* dst = act_tile + r * BK + c;
                dst[0] = half(v.x);
                dst[1] = half(v.y);
                dst[2] = half(v.z);
                dst[3] = half(v.w);
            }
        } else {
            for (uint idx = tid; idx < BM * BK; idx += 128) {
                const uint r = idx / BK, c = idx % BK;
                const uint row = row_base + r, ch = base + c;
                act_tile[idx] = row < geometry.rows && ch < geometry.width
                                    ? half(input[ulong(row) * geometry.width + ch])
                                    : half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mB = B.slice(int(base), int(col_base));
        op.run(tA, mB, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            const auto idx = cC.get_multidimensional_index(i);
            const uint col = col_base + idx[0], row = row_base + idx[1];
            if (row < geometry.rows && col < geometry.columns) {
                float value = cC[i] * scales[col];
                output[ulong(row) * geometry.columns + col] =
                    CALIBRATE_OUTPUT ? calibrate_mpp(value, geometry.output_scale) : value;
            }
        }
    }
}

// General packed projection (2/4/8-bit, any group size): unpacks 64x32 tiles to half and runs MPP matmul2d.
kernel void packed_gemm_mpp(device const float* input [[buffer(0)]],
                            device const uchar* weights [[buffer(1)]],
                            device const float* scales [[buffer(2)]],
                            device float* output [[buffer(3)]],
                            constant PackedGeometry& geometry [[buffer(4)]],
                            uint2 tgid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint row_base = tgid.y * BM, col_base = tgid.x * BN;
    threadgroup half act_tile[BM * BK];
    threadgroup half w_tile[BN * BK];

    auto tA = tensor<threadgroup half, extents<int32_t, BK, BM>, tensor_inline>(act_tile, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(w_tile, extents<int32_t, BK, BN>());

    constexpr auto desc =
        matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto cC = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
#pragma unroll
    for (uint16_t i = 0; i < cC.get_capacity(); ++i)
        if (cC.is_valid_element(i)) cC[i] = 0.0f;

    const bool fast_a = (geometry.width & 3u) == 0u;
    for (uint base = 0; base < geometry.width; base += BK) {
        if (fast_a && base + BK <= geometry.width) {
            // 128 threads * 4 float4 = 512 float4 = 2048 elements = 64 * 32.
            for (uint vec = tid; vec < 512; vec += 128) {
                const uint r = vec >> 3, c = (vec & 7u) * 4u;
                const uint row = row_base + r, ch = base + c;
                float4 v = row < geometry.rows ? *(device const packed_float4*)(input + ulong(row) * geometry.width + ch)
                                               : float4(0.0f);
                threadgroup half* dst = act_tile + r * BK + c;
                dst[0] = half(v.x);
                dst[1] = half(v.y);
                dst[2] = half(v.z);
                dst[3] = half(v.w);
            }
        } else {
            for (uint idx = tid; idx < BM * BK; idx += 128) {
                const uint r = idx / BK, c = idx % BK;
                const uint row = row_base + r, ch = base + c;
                act_tile[idx] = row < geometry.rows && ch < geometry.width
                                    ? half(input[ulong(row) * geometry.width + ch])
                                    : half(0.0f);
            }
        }
        if (WEIGHT_BITS == 8 && WEIGHT_GROUP % 4 == 0 && base + BK <= geometry.width) {
            for (uint vec = tid; vec < 512; vec += 128) {
                const uint r = vec >> 3, c = (vec & 7u) * 4u;
                const uint col = col_base + r, ch = base + c;
                if (col < geometry.columns) {
                    const char4 w = *(device const char4*)(weights + ulong(col) * geometry.width + ch);
                    const float s = scales[ulong(col) * (geometry.width / WEIGHT_GROUP) + ch / WEIGHT_GROUP];
                    threadgroup half* dst = w_tile + r * BK + c;
                    dst[0] = half(float(w.x) * s);
                    dst[1] = half(float(w.y) * s);
                    dst[2] = half(float(w.z) * s);
                    dst[3] = half(float(w.w) * s);
                } else {
                    threadgroup half* dst = w_tile + r * BK + c;
                    dst[0] = half(0.0f);
                    dst[1] = half(0.0f);
                    dst[2] = half(0.0f);
                    dst[3] = half(0.0f);
                }
            }
        } else if (WEIGHT_BITS == 4 && WEIGHT_GROUP % 8 == 0 && base + BK <= geometry.width) {
            // 128 threads * 2 uint = 256 uint = 2048 4-bit weights.
            for (uint vec = tid; vec < 256; vec += 128) {
                const uint r = vec >> 2, c = (vec & 3u) * 8u;
                const uint col = col_base + r, ch = base + c;
                threadgroup half* dst = w_tile + r * BK + c;
                if (col < geometry.columns) {
                    const uint word = *(device const uint*)(weights + ulong(col) * (geometry.width / 2) + ch / 2);
                    const float s = scales[ulong(col) * (geometry.width / WEIGHT_GROUP) + ch / WEIGHT_GROUP];
                    const int4 lo = int4(((uint4(word) >> uint4(0, 4, 8, 12)) & 15u) ^ 8u) - 8;
                    const int4 hi = int4(((uint4(word) >> uint4(16, 20, 24, 28)) & 15u) ^ 8u) - 8;
                    dst[0] = half(float(lo.x) * s);
                    dst[1] = half(float(lo.y) * s);
                    dst[2] = half(float(lo.z) * s);
                    dst[3] = half(float(lo.w) * s);
                    dst[4] = half(float(hi.x) * s);
                    dst[5] = half(float(hi.y) * s);
                    dst[6] = half(float(hi.z) * s);
                    dst[7] = half(float(hi.w) * s);
                } else {
                    for (uint k = 0; k < 8; ++k) dst[k] = half(0.0f);
                }
            }
        } else {
            for (uint idx = tid; idx < BN * BK; idx += 128) {
                const uint r = idx / BK, c = idx % BK;
                const uint col = col_base + r, ch = base + c;
                w_tile[idx] = col < geometry.columns && ch < geometry.width
                                  ? half(unpack_weight_mpp(weights, scales, col, ch, geometry))
                                  : half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            const auto idx = cC.get_multidimensional_index(i);
            const uint col = col_base + idx[0], row = row_base + idx[1];
            if (row < geometry.rows && col < geometry.columns) {
                float value = cC[i];
                output[ulong(row) * geometry.columns + col] =
                    CALIBRATE_OUTPUT ? calibrate_mpp(value, geometry.output_scale) : value;
            }
        }
    }
}

struct AttentionI8Geometry {
    uint tokens, heads, key_heads, key_start, extent, width, key_stride, scale_stride, scale_group, mask_rows,
        mask_stride;
    float scale;
};

inline void load_kv_32_i8(device const char* buf, device const float* scales, uint slot, uint col_base, uint stride,
                          uint scale_stride, uint group_idx, threadgroup half* dst) {
    const float s = scales[ulong(slot) * scale_stride + group_idx];
    const device char4* ptr = (const device char4*)(buf + ulong(slot) * stride + col_base);
#pragma unroll
    for (uint v = 0; v < 8; ++v) {
        const char4 w = ptr[v];
        dst[4 * v + 0] = half(float(w.x) * s);
        dst[4 * v + 1] = half(float(w.y) * s);
        dst[4 * v + 2] = half(float(w.z) * s);
        dst[4 * v + 3] = half(float(w.w) * s);
    }
}

// Flash-style tiled masked GQA over group-32 INT8 KV caches (BQ=32, BK=16, D=256) using Metal 4 matmul2d.
kernel void attention_i8_mpp(device const float* query [[buffer(0)]], device const char* key [[buffer(1)]],
                             device const char* value [[buffer(2)]], device const float* mask [[buffer(3)]],
                             device const float* key_scales [[buffer(4)]],
                             device const float* value_scales [[buffer(5)]], device float* output [[buffer(6)]],
                             constant AttentionI8Geometry& geometry [[buffer(7)]],
                             uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr int BQ = 32, BK = 16, D = 256;
    const uint q0 = group.x * BQ, head = group.y;
    const uint m = min(uint(BQ), geometry.tokens - q0);
    const uint key_head = head / (geometry.heads / geometry.key_heads);

    threadgroup half Qs[BQ * D];       // 16 KB
    threadgroup half KVs[BK * D];      // 8 KB
    threadgroup float Scores[BQ * BK]; // 2 KB
    threadgroup half Ps[BQ * BK];      // 1 KB
    threadgroup float q_peak[BQ], q_total[BQ], q_decay[BQ];
    threadgroup uint tile_active;

    if (tid < BQ) {
        q_peak[tid] = -1e30f;
        q_total[tid] = 0.0f;
        q_decay[tid] = 1.0f;
    }

    // Load Q[q0..q0+m-1, head, 0..255]: 128 threads x 2 groups of 32 = 256 groups = 32 x 256.
    for (uint g = tid; g < BQ * 8; g += 128) {
        const uint qr = g >> 3, qc = (g & 7u) * 32u;
        threadgroup half* dst = Qs + qr * D + qc;
        if (qr < m) {
            const device packed_float4* qptr =
                (const device packed_float4*)(query + ulong((q0 + qr) * geometry.heads + head) * D + qc);
#pragma unroll
            for (uint v = 0; v < 8; ++v) store_h4(dst + 4 * v, float4(qptr[v]) * geometry.scale);
        } else {
#pragma unroll
            for (uint v = 0; v < 32; ++v) dst[v] = half(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup half, extents<int32_t, D, BQ>, tensor_inline>(Qs, extents<int32_t, D, BQ>());
    auto tKV_k = tensor<threadgroup half, extents<int32_t, D, BK>, tensor_inline>(KVs, extents<int32_t, D, BK>());
    auto tKV_v = tensor<threadgroup half, extents<int32_t, D, BK>, tensor_inline>(KVs, extents<int32_t, D, BK>());
    auto tS = tensor<threadgroup float, extents<int32_t, BK, BQ>, tensor_inline>(Scores, extents<int32_t, BK, BQ>());
    auto tP = tensor<threadgroup half, extents<int32_t, BK, BQ>, tensor_inline>(Ps, extents<int32_t, BK, BQ>());

    constexpr auto desc_qk = matmul2d_descriptor(BQ, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(BQ, D, BK, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto cO = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV_v), float>();
    auto cTmp = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV_v), float>();
#pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i)
        if (cO.is_valid_element(i)) cO[i] = 0.0f;

    const uint kr = tid >> 3, kg = tid & 7u;
    const uint kv_col_base = key_head * D + kg * 32u;
    const uint scale_group_idx = key_head * 8u + kg;

    for (uint k0 = 0; k0 < geometry.extent; k0 += BK) {
        if (tid == 0) tile_active = 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool any = false;
        for (uint idx = tid; idx < m * BK; idx += 128) {
            const uint qr = idx / BK, kl = k0 + (idx % BK);
            if (kl < geometry.extent) {
                const float bias = mask[ulong(geometry.mask_rows ? (q0 + qr) : 0u) * geometry.mask_stride + kl];
                if (bias > -1e20f) any = true;
            }
        }
        if (simd_any(any) && lane == 0) tile_active = 1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!tile_active) continue;

        const uint k_idx = k0 + kr;
        const bool k_valid = k_idx < geometry.extent;
        if (k_valid) {
            load_kv_32_i8(key, key_scales, geometry.key_start + k_idx, kv_col_base, geometry.key_stride,
                          geometry.scale_stride, scale_group_idx, KVs + kr * D + kg * 32u);
        } else {
            threadgroup half* dst = KVs + kr * D + kg * 32u;
#pragma unroll
            for (uint v = 0; v < 32; ++v) dst[v] = half(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tKV_k, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_valid) {
            load_kv_32_i8(value, value_scales, geometry.key_start + k_idx, kv_col_base, geometry.key_stride,
                          geometry.scale_stride, scale_group_idx, KVs + kr * D + kg * 32u);
        } else {
            threadgroup half* dst = KVs + kr * D + kg * 32u;
#pragma unroll
            for (uint v = 0; v < 32; ++v) dst[v] = half(0.0f);
        }

        const uint kl = k0 + lane;
        for (uint q = simd * 8; q < simd * 8 + 8; ++q) {
            if (q < m) {
                float bias = -1e30f;
                if (lane < BK && kl < geometry.extent)
                    bias = mask[ulong(geometry.mask_rows ? (q0 + q) : 0u) * geometry.mask_stride + kl];
                const bool valid = bias > -1e20f;
                const float logit = valid ? (Scores[q * BK + lane] + bias) : -1e30f;
                const float bmax = simd_max(logit);
                const float old_peak = q_peak[q];
                const float next_peak = max(old_peak, bmax);
                const float dec = precise::exp(old_peak - next_peak);
                const float w = valid ? precise::exp(logit - next_peak) : 0.0f;
                const float wsum = simd_sum(w);
                if (lane == 0) {
                    q_peak[q] = next_peak;
                    q_total[q] = q_total[q] * dec + wsum;
                    q_decay[q] = dec;
                }
                if (lane < BK) Ps[q * BK + lane] = half(w);
            } else if (lane < BK) {
                Ps[q * BK + lane] = half(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_pv.run(tP, tKV_v, cTmp);
#pragma unroll
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                const uint q = cO.get_multidimensional_index(i)[1];
                cO[i] = cO[i] * q_decay[q] + cTmp[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            const auto idx = cO.get_multidimensional_index(i);
            const uint col = idx[0], q = idx[1];
            if (q < m) output[ulong((q0 + q) * geometry.heads + head) * D + col] = cO[i] / q_total[q];
        }
    }
}

