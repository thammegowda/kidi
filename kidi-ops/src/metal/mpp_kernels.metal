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

inline void load_kv_32_bf16(device const uchar* buf, device const float* scales, uint slot, uint col_base, uint stride,
                            uint kv_dtype, uint scale_stride, uint scale_group, threadgroup bfloat* dst) {
    threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(dst);
    const ulong base = ulong(slot) * stride + col_base;
    if (kv_dtype == 0u) {
        const device bfloat4* ptr4 =
            reinterpret_cast<const device bfloat4*>(reinterpret_cast<const device bfloat*>(buf) + base);
#pragma unroll
        for (uint v = 0u; v < 8u; ++v) dst4[v] = ptr4[v];
    } else {
        const device char4* ptr4 =
            reinterpret_cast<const device char4*>(reinterpret_cast<const device char*>(buf) + base);
        const float s = scales[ulong(slot) * scale_stride + col_base / scale_group];
#pragma unroll
        for (uint v = 0u; v < 8u; ++v) dst4[v] = bfloat4(float4(ptr4[v]) * s);
    }
}

template <typename T>
inline float4 mpp_load4(device const T* p) {
    return float4(*reinterpret_cast<const device packed_float4*>(p));
}
template <>
inline float4 mpp_load4<bfloat>(device const bfloat* p) {
    return float4(*reinterpret_cast<const device bfloat4*>(p));
}

// Flash-style tiled relative attention (BQ=32, BK=32, D=128) using Metal 4 Neural Accelerators (BF16 tiles,
// FP32 online softmax & accumulation). Supports BF16 (kv_dtype=0) and group-32 INT8 (kv_dtype=1) KV caches + SWA ring
// modulo.
template <typename T>
kernel void relative_attention_mpp_impl(device const T* query [[buffer(0)]], device const uchar* key [[buffer(1)]],
                                        device const uchar* value [[buffer(2)]], device const T* relative [[buffer(3)]],
                                        device const T* sink [[buffer(4)]], device const T* gate [[buffer(5)]],
                                        device const int* positions [[buffer(6)]], device T* output [[buffer(7)]],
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

    threadgroup bfloat Qs[BQ * D];     // 8 KB
    threadgroup bfloat KVs[BK * D];    // 8 KB (shared for K then V)
    threadgroup float Scores[BQ * BK]; // 4 KB
    threadgroup bfloat Ps[BQ * BK];    // 2 KB
    threadgroup int q_pos[BQ], q_first[BQ], k_range[2];
    threadgroup float q_tau[BQ], q_peak[BQ], q_total[BQ], q_decay[BQ];

    if (tid < m) {
        const int raw_pos = geometry.has_positions ? positions[q0 + tid] : int(geometry.start + q0 + tid);
        const int pos = geometry.ring_mode ? raw_pos : min(raw_pos, int(geometry.capacity) - 1);
        q_pos[tid] = pos;
        q_first[tid] = geometry.window ? max(0, pos - int(geometry.window) + 1) : 0;
        const float tau = geometry.log_floor > 0
                              ? 1.0f + geometry.log_alpha * precise::log(max(1.0f, float(pos + 1) / geometry.log_floor))
                              : 1.0f;
        q_tau[tid] = tau * 1.4426950408889634f; // fold log2(e) for exp2 softmax
        q_peak[tid] = -1e30f;
        q_total[tid] = 0.0f;
        q_decay[tid] = 1.0f;
    } else if (tid < BQ) {
        q_pos[tid] = -1;
        q_first[tid] = 0x7fffffff;
        q_tau[tid] = 1.4426950408889634f;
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

    // Load Q[q0..q0+m-1, head, 0..127] scaled by rsqrt(128): 128 threads x 32 elems = 4096 elems.
    {
        const uint qr = tid >> 2, qc = (tid & 3) * 32;
        threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(Qs + qr * D + qc);
        if (qr < m) {
            const device T* qptr = query + ulong((q0 + qr) * geometry.heads + head) * D + qc;
#pragma unroll
            for (uint v = 0u; v < 8u; ++v) dst4[v] = bfloat4(mpp_load4(qptr + 4u * v) * q_scale);
        } else {
#pragma unroll
            for (uint v = 0u; v < 8u; ++v) dst4[v] = bfloat4(0.0bf);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, D, BQ>, tensor_inline>(Qs, extents<int32_t, D, BQ>());
    auto tKV_k = tensor<threadgroup bfloat, extents<int32_t, D, BK>, tensor_inline>(KVs, extents<int32_t, D, BK>());
    auto tKV_v = tensor<threadgroup bfloat, extents<int32_t, D, BK>, tensor_inline>(KVs, extents<int32_t, D, BK>());
    auto tS = tensor<threadgroup float, extents<int32_t, BK, BQ>, tensor_inline>(Scores, extents<int32_t, BK, BQ>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, BK, BQ>, tensor_inline>(Ps, extents<int32_t, BK, BQ>());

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
            load_kv_32_bf16(key, key_scales, slot, kv_col_base, geometry.key_stride, geometry.kv_dtype,
                            geometry.scale_stride, geometry.scale_group, KVs + kr * D + kc);
        } else {
            threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(KVs + kr * D + kc);
#pragma unroll
            for (uint v = 0u; v < 8u; ++v) dst4[v] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op_qk.run(tQ, tKV_k, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_valid) {
            const uint slot = geometry.ring_mode ? (uint(k_idx) % geometry.capacity) : uint(k_idx);
            load_kv_32_bf16(value, value_scales, slot, kv_col_base, geometry.key_stride, geometry.kv_dtype,
                            geometry.scale_stride, geometry.scale_group, KVs + kr * D + kc);
        } else {
            threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(KVs + kr * D + kc);
#pragma unroll
            for (uint v = 0u; v < 8u; ++v) dst4[v] = bfloat4(0.0bf);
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
                        logit += float(relative[ulong((q0 + q) * geometry.heads + head) * geometry.extent + dist]);
                    logit *= q_tau[q];
                }
                const float bmax = simd_max(logit);
                const float old_peak = q_peak[q];
                const float next_peak = max(old_peak, bmax);
                const float dec = exp2(old_peak - next_peak);
                const float w = valid ? exp2(logit - next_peak) : 0.0f;
                const float wsum = simd_sum(w);
                if (lane == 0) {
                    q_peak[q] = next_peak;
                    q_total[q] = q_total[q] * dec + wsum;
                    q_decay[q] = dec;
                }
                Ps[q * BK + lane] = bfloat(w);
            } else {
                Ps[q * BK + lane] = bfloat(0.0bf);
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
        const float s_logit = float(sink[ulong(q0 + tid) * geometry.heads + head]) * 1.4426950408889634f;
        const float combined = max(q_peak[tid], s_logit);
        const float scale_o = exp2(q_peak[tid] - combined);
        const float denom = q_total[tid] * scale_o + exp2(s_logit - combined);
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
                output[out_idx] = T(cO[i] * q_decay[q] / (1.0f + precise::exp(-float(gate[out_idx]))));
            }
        }
    }
}
template [[host_name("relative_attention_mpp")]] kernel void relative_attention_mpp_impl<float>(
    device const float*, device const uchar*, device const uchar*, device const float*, device const float*,
    device const float*, device const int*, device float*, constant RelativeAttentionGeometry&, device const float*,
    device const float*, uint2, uint, uint, uint);
template [[host_name("relative_attention_mpp_bf16")]] kernel void relative_attention_mpp_impl<bfloat>(
    device const bfloat*, device const uchar*, device const uchar*, device const bfloat*, device const bfloat*,
    device const bfloat*, device const int*, device bfloat*, constant RelativeAttentionGeometry&, device const float*,
    device const float*, uint2, uint, uint, uint);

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

// Per-row INT8 packed projection from BF16 activations directly (zero cast pass) via Metal 4 Neural Accelerators.
template <typename Out>
kernel void packed_gemm_mpp_bf16i8_impl(device bfloat* input [[buffer(0)]], device int8_t* weights [[buffer(1)]],
                                        device const float* scales [[buffer(2)]], device Out* output [[buffer(3)]],
                                        constant PackedGeometry& geometry [[buffer(4)]],
                                        uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr int BM = 64, BN = 64;
    const uint row_base = tgid.y * BM, col_base = tgid.x * BN;
    auto A = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        input, dextents<int32_t, 2>(int(geometry.width), int(geometry.rows)));
    auto B = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        weights, dextents<int32_t, 2>(int(geometry.width), int(geometry.columns)));

    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply);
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
                const float value = cC[i] * scales[col];
                output[ulong(row) * geometry.columns + col] =
                    Out(CALIBRATE_OUTPUT ? calibrate_mpp(value, geometry.output_scale) : value);
            }
        }
    }
}
template [[host_name("packed_gemm_mpp_bf16i8")]] kernel void packed_gemm_mpp_bf16i8_impl<bfloat>(
    device bfloat*, device int8_t*, device const float*, device bfloat*, constant PackedGeometry&, uint2);
template [[host_name("packed_gemm_mpp_bf16i8_f32")]] kernel void packed_gemm_mpp_bf16i8_impl<float>(
    device bfloat*, device int8_t*, device const float*, device float*, constant PackedGeometry&, uint2);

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
    uint tokens, heads, key_heads, key_start, extent, width, key_stride, scale_stride, scale_group;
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

// Flash-style tiled causal GQA over group-32 INT8 KV caches (BQ=32, BK=16, D=256) using Metal 4 matmul2d.
kernel void attention_i8_mpp(device const float* query [[buffer(0)]], device const char* key [[buffer(1)]],
                             device const char* value [[buffer(2)]], device const int* positions [[buffer(3)]],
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
    threadgroup int q_max_key[BQ];
    threadgroup uint tile_limit;
    threadgroup float q_peak[BQ], q_total[BQ], q_decay[BQ];

    if (tid < BQ) {
        q_max_key[tid] = tid < m ? positions[q0 + tid] - int(geometry.key_start) : -1;
        q_peak[tid] = -1e30f;
        q_total[tid] = 0.0f;
        q_decay[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const int best = simd_max(q_max_key[lane]);
        if (lane == 0) tile_limit = best < 0 ? 0u : min(geometry.extent, uint(best) + 1u);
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

    for (uint k0 = 0; k0 < tile_limit; k0 += BK) {
        const uint k_idx = k0 + kr;
        const bool k_valid = k_idx < tile_limit;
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
                const bool valid = lane < BK && kl < tile_limit && int(kl) <= q_max_key[q];
                const float logit = valid ? Scores[q * BK + lane] : -1e30f;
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
            if (q < m)
                output[ulong((q0 + q) * geometry.heads + head) * D + col] = q_total[q] > 0.0f ? cO[i] / q_total[q] : 0.0f;
        }
    }
}

constant uint VQ_MPP_DIM [[function_constant(10)]];

struct VqMppGeometry {
    uint tokens, rows, k_pad, n_groups, row_codes, top, experts;
    float gate_cap, up_cap;
};

template <uint DIM>
inline void unpack_vq_block_tile_t(device const uchar* group_vals, device const uchar* group_scales,
                                   constant half4* lut, threadgroup half* w_tile, uint sub_tid) {
    if (DIM == 3u) {
        const uint row_in_group = sub_tid >> 2;
        const uint q = sub_tid & 3u;
#pragma unroll
        for (uint r_base = 0u; r_base < 64u; r_base += 32u) {
            const uint n = r_base + row_in_group;
            const half s = half(group_scales[n]);
            const uint word = *reinterpret_cast<const device uint*>(group_vals + n * 16ul + q * 4ul);
            const half4 w0 = lut[word & 255u] * s;
            const half4 w1 = lut[(word >> 8) & 255u] * s;
            const half4 w2 = lut[(word >> 16) & 255u] * s;
            const half4 w3 = lut[word >> 24] * s;
            threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(w_tile + n * 48u + q * 12u);
            dst[0] = half4(w0.x, w0.y, w0.z, w1.x);
            dst[1] = half4(w1.y, w1.z, w2.x, w2.y);
            dst[2] = half4(w2.z, w3.x, w3.y, w3.z);
        }
    } else {
        const uint row_in_group = sub_tid >> 4;
        const uint c = sub_tid & 15u;
#pragma unroll
        for (uint r_base = 0u; r_base < 64u; r_base += 8u) {
            const uint n = r_base + row_in_group;
            const half s = half(group_scales[n]);
            const uint code = group_vals[n * 16ul + c];
            *reinterpret_cast<threadgroup half4*>(w_tile + n * 64u + c * 4u) = lut[code] * s;
        }
    }
}

// Tilewise 4D VQ MoE gated prefill on Metal 4 Neural Accelerators (BM=32, BN=128, BK=48/64, 128 threads):
// streams expert-sorted device half activations directly into matmul2d (zero act_tile SMEM), unpacks paired
// (Gate_64, Up_64) into 12/16 KB threadgroup memory (2 TGs/core), and fuses global_scale + H_64 + softcapped SiLU.
template <uint DIM, typename Out>
inline void vq_mpp_prefill_gated_impl(device half* x_sorted, device const uchar* values, device const uchar* scales,
                                      device const float* global_scale, device const uint* work,
                                      device const float* routes, device Out* output, constant VqMppGeometry& geom,
                                      threadgroup half* w_tile, uint2 tgid, uint tid, uint lane) {
    constexpr int BM = 32, BN = 128;
    constexpr int BK = (DIM == 3u) ? 48 : 64;
    const uint half_blocks = geom.rows / 128u;
    const uint b = tgid.x;
    const uint pairs = geom.tokens * geom.top;
    const device uint* tiles = work + pairs;
    if (b >= half_blocks || tgid.y >= tiles[0]) return;

    const uint expert = tiles[1u + 3u * tgid.y + 0u];
    const uint begin = tiles[1u + 3u * tgid.y + 1u];
    const uint end = tiles[1u + 3u * tgid.y + 2u];
    const uint m_count = end - begin;
    constant half4* lut = (DIM == 3u) ? vq3d_lut_h : vq4d_lut_h;

    const uint blocks = geom.rows / 64u;
    const uint blk_g = 2u * b, blk_u = 2u * b + 1u;
    const ulong blk_g_idx = ulong(expert) * blocks + blk_g;
    const ulong blk_u_idx = ulong(expert) * blocks + blk_u;
    const device uchar* vals_g = values + blk_g_idx * ulong(geom.n_groups) * 1024ul;
    const device uchar* scales_g = scales + blk_g_idx * ulong(geom.n_groups) * 64ul;
    const device uchar* vals_u = values + blk_u_idx * ulong(geom.n_groups) * 1024ul;
    const device uchar* scales_u = scales + blk_u_idx * ulong(geom.n_groups) * 64ul;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x_sorted + ulong(begin) * geom.k_pad, dextents<int32_t, 2>(int(geom.k_pad), int(m_count)));
    auto tB = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(w_tile, extents<int32_t, BK, BN>());
    constexpr auto desc =
        matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto cOut = op.template get_destination_cooperative_tensor<decltype(A), decltype(tB), float>();
#pragma unroll
    for (uint16_t i = 0; i < cOut.get_capacity(); ++i)
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;

    for (uint g = 0u; g < geom.n_groups; ++g) {
        unpack_vq_block_tile_t<DIM>(vals_g + ulong(g) * 1024ul, scales_g + ulong(g) * 64ul, lut, w_tile, tid);
        unpack_vq_block_tile_t<DIM>(vals_u + ulong(g) * 1024ul, scales_u + ulong(g) * 64ul, lut,
                                    w_tile + 64u * uint(BK), tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mA = A.slice(int(g * uint(BK)), 0);
        op.run(mA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse w_tile (12/16 KB = 3072/4096 floats): ep[16*128] = 2048 floats, had_buf[8*128] = 1024 floats.
    threadgroup float* ep = reinterpret_cast<threadgroup float*>(w_tile);
    threadgroup float* had_buf = ep + 16u * 128u;

    const device float* g_scale_gate = global_scale + ulong(expert) * geom.rows + blk_g * 64u;
    const device float* g_scale_up = global_scale + ulong(expert) * geom.rows + blk_u * 64u;
    const uint h = geom.rows / 2u;
    const uint col64 = tid & 63u;

    for (uint m_base = 0u; m_base < m_count; m_base += 16u) {
        const uint sub_count = min(16u, m_count - m_base);
        if (m_base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (uint16_t i = 0; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                const auto idx = cOut.get_multidimensional_index(i);
                const uint c = idx[0], m = idx[1];
                if (m >= m_base && m < m_base + sub_count) {
                    const float gs = (c < 64u) ? g_scale_gate[c] : g_scale_up[c - 64u];
                    ep[(m - m_base) * 128u + c] = cOut[i] * gs;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s0 = 0u; s0 < sub_count; s0 += 8u) {
            const uint cnt = min(8u, sub_count - s0);
            if (s0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0u; k < cnt; ++k) {
                float v = ep[(s0 + k) * 128u + tid];
                for (uint dist = 1u; dist < 32u; dist <<= 1) {
                    const float partner = simd_shuffle_xor(v, dist);
                    v = (lane & dist) ? (partner - v) : (v + partner);
                }
                had_buf[k * 128u + tid] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0u; k < cnt; ++k) {
                const float v = had_buf[k * 128u + tid];
                const float other = had_buf[k * 128u + (tid ^ 32u)];
                ep[(s0 + k) * 128u + tid] = ((tid & 32u) == 0u ? (v + other) : (other - v)) * 0.125f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = (tid >> 6); s < sub_count; s += 2u) {
            const uint pair = work[begin + m_base + s];
            const float route_w = routes[ulong(pair) * 2ul + 1ul];
            const float g = ep[s * 128u + col64];
            const float u = ep[s * 128u + 64u + col64];
            const float gc = precise::tanh(g / geom.gate_cap) * geom.gate_cap;
            const float uc = precise::tanh(u / geom.up_cap) * geom.up_cap;
            output[ulong(pair) * h + b * 64u + col64] = Out((gc / (1.0f + precise::exp(-g))) * uc * route_w);
        }
    }
}

template <uint DIM, typename Out>
kernel void vq_mpp_prefill_gated_entry(device half* x_sorted [[buffer(0)]], device const uchar* values [[buffer(1)]],
                                       device const uchar* scales [[buffer(2)]],
                                       device const float* global_scale [[buffer(3)]],
                                       device const uint* work [[buffer(4)]], device const float* routes [[buffer(5)]],
                                       device Out* output [[buffer(6)]], constant VqMppGeometry& geom [[buffer(7)]],
                                       uint2 tgid [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half w_tile[128 * (DIM == 3u ? 48 : 64)];
    vq_mpp_prefill_gated_impl<DIM, Out>(x_sorted, values, scales, global_scale, work, routes, output, geom, w_tile,
                                        tgid, tid, lane);
}
template [[host_name("vq_mpp_prefill_gated_d3")]] kernel void vq_mpp_prefill_gated_entry<3u, float>(
    device half*, device const uchar*, device const uchar*, device const float*, device const uint*,
    device const float*, device float*, constant VqMppGeometry&, uint2, uint, uint);
template [[host_name("vq_mpp_prefill_gated_d4")]] kernel void vq_mpp_prefill_gated_entry<4u, float>(
    device half*, device const uchar*, device const uchar*, device const float*, device const uint*,
    device const float*, device float*, constant VqMppGeometry&, uint2, uint, uint);
template [[host_name("vq_mpp_prefill_gated_d3_bf16")]] kernel void vq_mpp_prefill_gated_entry<3u, bfloat>(
    device half*, device const uchar*, device const uchar*, device const float*, device const uint*,
    device const float*, device bfloat*, constant VqMppGeometry&, uint2, uint, uint);
template [[host_name("vq_mpp_prefill_gated_d4_bf16")]] kernel void vq_mpp_prefill_gated_entry<4u, bfloat>(
    device half*, device const uchar*, device const uchar*, device const float*, device const uint*,
    device const float*, device bfloat*, constant VqMppGeometry&, uint2, uint, uint);

// Tilewise 4D VQ MoE down prefill on Metal 4 Neural Accelerators (BM=32, BN=128, BK=48/64, 128 threads):
// streams expert-sorted device half activations directly into matmul2d (zero act_tile SMEM), processes two
// 64-row blocks per threadgroup in 12/16 KB threadgroup memory (2 TGs/core), scales by global_scale and writes half.
template <uint DIM>
inline void vq_mpp_prefill_down_impl(device half* x_sorted, device const uchar* values, device const uchar* scales,
                                     device const float* global_scale, device const uint* work,
                                     device half* partial, constant VqMppGeometry& geom,
                                     threadgroup half* w_tile, uint2 tgid, uint tid) {
    constexpr int BM = 32, BN = 128;
    constexpr int BK = (DIM == 3u) ? 48 : 64;
    constexpr uint BK4 = uint(BK) >> 2;
    const uint blocks = geom.rows / 64u;
    const uint blk0 = 2u * tgid.x;
    const uint blk1 = blk0 + 1u;
    const bool has_blk1 = blk1 < blocks;
    const uint pairs = geom.tokens * geom.top;
    const device uint* tiles = work + pairs;
    if (blk0 >= blocks || tgid.y >= tiles[0]) return;

    const uint expert = tiles[1u + 3u * tgid.y + 0u];
    const uint begin = tiles[1u + 3u * tgid.y + 1u];
    const uint end = tiles[1u + 3u * tgid.y + 2u];
    const uint m_count = end - begin;
    constant half4* lut = (DIM == 3u) ? vq3d_lut_h : vq4d_lut_h;

    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x_sorted + ulong(begin) * geom.k_pad, dextents<int32_t, 2>(int(geom.k_pad), int(m_count)));
    auto tB = tensor<threadgroup half, extents<int32_t, BK, BN>, tensor_inline>(w_tile, extents<int32_t, BK, BN>());
    constexpr auto desc =
        matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto cDown = op.template get_destination_cooperative_tensor<decltype(A), decltype(tB), float>();
#pragma unroll
    for (uint16_t i = 0; i < cDown.get_capacity(); ++i)
        if (cDown.is_valid_element(i)) cDown[i] = 0.0f;

    const ulong blk0_idx = ulong(expert) * blocks + blk0;
    const device uchar* vals0 = values + blk0_idx * ulong(geom.n_groups) * 1024ul;
    const device uchar* scales0 = scales + blk0_idx * ulong(geom.n_groups) * 64ul;
    const ulong blk1_idx = ulong(expert) * blocks + min(blk1, blocks - 1u);
    const device uchar* vals1 = values + blk1_idx * ulong(geom.n_groups) * 1024ul;
    const device uchar* scales1 = scales + blk1_idx * ulong(geom.n_groups) * 64ul;

    for (uint g = 0u; g < geom.n_groups; ++g) {
        unpack_vq_block_tile_t<DIM>(vals0 + ulong(g) * 1024ul, scales0 + ulong(g) * 64ul, lut, w_tile, tid);
        if (has_blk1) {
            unpack_vq_block_tile_t<DIM>(vals1 + ulong(g) * 1024ul, scales1 + ulong(g) * 64ul, lut,
                                        w_tile + 64u * uint(BK), tid);
        } else {
            for (uint vec = tid; vec < 64u * BK4; vec += 128u)
                *reinterpret_cast<threadgroup half4*>(w_tile + 64u * uint(BK) + vec * 4u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto mA = A.slice(int(g * uint(BK)), 0);
        op.run(mA, tB, cDown);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float* g_scale = global_scale + ulong(expert) * geom.rows + blk0 * 64u;
    const float my_gs = (tid < 64u || has_blk1) ? g_scale[tid] : 0.0f;
    threadgroup float* stage = reinterpret_cast<threadgroup float*>(w_tile);
    for (uint m_base = 0u; m_base < m_count; m_base += 16u) {
        const uint sub_count = min(16u, m_count - m_base);
        if (m_base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint16_t i = 0; i < cDown.get_capacity(); ++i) {
            if (cDown.is_valid_element(i)) {
                const auto idx = cDown.get_multidimensional_index(i);
                const uint c = idx[0], m = idx[1];
                if (m >= m_base && m < m_base + sub_count) stage[(m - m_base) * 128u + c] = cDown[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = 0u; s < sub_count; ++s) {
            if (tid < 64u || has_blk1)
                partial[ulong(work[begin + m_base + s]) * geom.rows + blk0 * 64u + tid] =
                    half(stage[s * 128u + tid] * my_gs);
        }
    }
}

kernel void vq_mpp_prefill_down_d3(device half* x_sorted [[buffer(0)]], device const uchar* values [[buffer(1)]],
                                   device const uchar* scales [[buffer(2)]],
                                   device const float* global_scale [[buffer(3)]], device const uint* work [[buffer(4)]],
                                   device half* partial [[buffer(5)]], constant VqMppGeometry& geom [[buffer(6)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup half w_tile[128 * 48];
    vq_mpp_prefill_down_impl<3u>(x_sorted, values, scales, global_scale, work, partial, geom, w_tile, tgid, tid);
}

kernel void vq_mpp_prefill_down_d4(device half* x_sorted [[buffer(0)]], device const uchar* values [[buffer(1)]],
                                   device const uchar* scales [[buffer(2)]],
                                   device const float* global_scale [[buffer(3)]], device const uint* work [[buffer(4)]],
                                   device half* partial [[buffer(5)]], constant VqMppGeometry& geom [[buffer(6)]],
                                   uint2 tgid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    alignas(16) threadgroup half w_tile[128 * 64];
    vq_mpp_prefill_down_impl<4u>(x_sorted, values, scales, global_scale, work, partial, geom, w_tile, tgid, tid);
}


