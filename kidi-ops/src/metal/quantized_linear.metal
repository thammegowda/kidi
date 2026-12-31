// common.metal and packed_weights.metal are prepended.
#include <metal_simdgroup_matrix>
kernel void quantize_rows(device const float* input [[buffer(0)]],
                          device char* quantized [[buffer(1)]],
                          device float* scales [[buffer(2)]],
                          device int* zero_points [[buffer(3)]],
                          constant LinearGeometry& geometry [[buffer(4)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float minima[256];
    threadgroup float maxima[256];
    float minimum = 0.0f, maximum = 0.0f;
    for (uint channel = lane; channel < geometry.width; channel += 256) {
        float value = input[row * geometry.width + channel];
        minimum = min(minimum, value);
        maximum = max(maximum, value);
    }
    minima[lane] = minimum;
    maxima[lane] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride /= 2) {
        if (lane < stride) {
            minima[lane] = min(minima[lane], minima[lane + stride]);
            maxima[lane] = max(maxima[lane], maxima[lane + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float range = maxima[0] - minima[0];
    float scale = range == 0.0f ? 1.0f : range / 255.0f;
    float unsigned_zero = range == 0.0f ? 0.0f : clamp(-minima[0] * (255.0f / range), 0.0f, 255.0f);
    int zero = int(unsigned_zero + 0.5f) - 128;
    if (lane == 0) { scales[row] = scale; zero_points[row] = zero; }
    float inverse_scale = 1.0f / scale;
    for (uint channel = lane; channel < geometry.width; channel += 256) {
        float value = rint(input[row * geometry.width + channel] * inverse_scale) + float(zero);
        quantized[row * geometry.width + channel] = char(clamp(value, -128.0f, 127.0f));
    }
}
kernel void linear_a8w8_packed(device const char* input [[buffer(0)]],
                        device const char* weights [[buffer(1)]],
                        device const float* input_scales [[buffer(2)]],
                        device const int* zero_points [[buffer(3)]],
                        device const float* weight_scales [[buffer(4)]],
                        device const float* bias [[buffer(5)]],
                        device float* output [[buffer(6)]],
                        constant LinearGeometry& geometry [[buffer(7)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint2 lane [[thread_position_in_threadgroup]]) {
    uint column = group.x * 4 + lane.y;
    uint row = group.y;
    uint stride = (geometry.width + 3) & ~3u;
    int sum = 0;
    if (column < geometry.columns) {
        int zero = zero_points[row];
        for (uint channel = lane.x * 4; channel < geometry.width; channel += 128) {
            if (channel + 3 < geometry.width && geometry.width % 4 == 0) {
                int4 activation = int4(*(device const char4*)(input + row * geometry.width + channel)) - zero;
                int4 weight = int4(*(device const char4*)(weights + column * stride + channel));
                int4 product = activation * weight;
                sum += product.x + product.y + product.z + product.w;
            } else {
                for (uint offset = 0; offset < 4 && channel + offset < geometry.width; ++offset)
                    sum += (int(input[row * geometry.width + channel + offset]) - zero) *
                           int(weights[column * stride + channel + offset]);
            }
        }
    }
    sum = simd_sum(sum);
    if (lane.x == 0 && column < geometry.columns)
        output[row * geometry.columns + column] = float(sum) * (input_scales[row] * weight_scales[column]) + bias[column];
}
kernel void linear_a8w8_tiled(device const char* input [[buffer(0)]],
                        device const char* weights [[buffer(1)]],
                        device const float* input_scales [[buffer(2)]],
                        device const int* zero_points [[buffer(3)]],
                        device const float* weight_scales [[buffer(4)]],
                        device const float* bias [[buffer(5)]],
                        device float* output [[buffer(6)]],
                        constant LinearGeometry& geometry [[buffer(7)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint thread_index [[thread_index_in_threadgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup half activations[32 * 32];
    threadgroup half matrix[32 * 32];
    threadgroup float partials[32 * 32];
    int totals[8];
    for (uint index = 0; index < 8; ++index) totals[index] = 0;
    uint row_base = group.y * 32;
    uint column_base = group.x * 32;
    uint local_row = (simd_group / 2) * 16;
    uint local_column = (simd_group % 2) * 16;
    for (uint chunk = 0; chunk < geometry.width; chunk += 256) {
        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint base = chunk; base < min(chunk + 256, geometry.width); base += 32) {
            for (uint index = thread_index; index < 1024; index += 128) {
                uint row = row_base + index / 32;
                uint channel = base + index % 32;
                activations[index] = row < geometry.rows && channel < geometry.width ?
                    half(int(input[row * geometry.width + channel]) - zero_points[row]) : half(0);
                channel = base + index / 32;
                uint column = column_base + index % 32;
                matrix[index] = channel < geometry.width && column < geometry.columns ?
                    half(weights[channel * geometry.columns + column]) : half(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint offset = 0; offset < 32; offset += 8) {
                simdgroup_half8x8 left0, left1, right0, right1;
                simdgroup_load(left0, activations + local_row * 32 + offset, 32);
                simdgroup_load(left1, activations + (local_row + 8) * 32 + offset, 32);
                simdgroup_load(right0, matrix + offset * 32 + local_column, 32);
                simdgroup_load(right1, matrix + offset * 32 + local_column + 8, 32);
                simdgroup_multiply_accumulate(acc00, left0, right0, acc00);
                simdgroup_multiply_accumulate(acc01, left0, right1, acc01);
                simdgroup_multiply_accumulate(acc10, left1, right0, acc10);
                simdgroup_multiply_accumulate(acc11, left1, right1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(acc00, partials + local_row * 32 + local_column, 32);
        simdgroup_store(acc01, partials + local_row * 32 + local_column + 8, 32);
        simdgroup_store(acc10, partials + (local_row + 8) * 32 + local_column, 32);
        simdgroup_store(acc11, partials + (local_row + 8) * 32 + local_column + 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint index = 0; index < 8; ++index) totals[index] += int(partials[thread_index + index * 128]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint index = 0; index < 8; ++index) {
        uint position = thread_index + index * 128;
        uint row = row_base + position / 32;
        uint column = column_base + position % 32;
        if (row < geometry.rows && column < geometry.columns)
            output[row * geometry.columns + column] = float(totals[index]) *
                (input_scales[row] * weight_scales[column]) + bias[column];
    }
}
inline float gelu_approx(float value) {
    if (value > 10.0f) return value;
    if (value < -10.0f) return 0.0f;
    return 0.5f * value *
           (1.0f + tanh(clamp(0.7978845608028654f * (value + 0.044715f * value * value * value), -10.0f, 10.0f)));
}
kernel void expand_packed_weight(device const uchar* weights [[buffer(0)]], device const uchar* scales [[buffer(1)]],
                                  device half* output [[buffer(2)]], constant PackedGeometry& geometry [[buffer(3)]],
                                  uint index [[thread_position_in_grid]]) {
    if (index < geometry.width * geometry.columns)
        output[index] = half(unpack_weight(weights, scales, index / geometry.width, index % geometry.width, geometry));
}

// Affine weights add zero(column, group) to every weight of a group, so each output gains
// sum over groups of zero(column, group) * sum(input in group).
template <typename In>
kernel void packed_group_sums_impl(device const In* input [[buffer(0)]], device float* sums [[buffer(1)]],
                                   constant PackedGeometry& geometry [[buffer(2)]],
                                   uint2 index [[thread_position_in_grid]]) {
    device const In* values = input + ulong(index.y) * geometry.width + index.x * WEIGHT_GROUP;
    float sum = 0.0f;
    for (uint channel = 0; channel < WEIGHT_GROUP; ++channel) sum += float(values[channel]);
    sums[ulong(index.y) * (geometry.width / WEIGHT_GROUP) + index.x] = sum;
}
template [[host_name("packed_group_sums")]] kernel void packed_group_sums_impl<float>(
    device const float*, device float*, constant PackedGeometry&, uint2);
template [[host_name("packed_group_sums_bf16")]] kernel void packed_group_sums_impl<bfloat>(
    device const bfloat*, device float*, constant PackedGeometry&, uint2);
inline float4 load_zeros4(device const uchar* zeros, device const uchar* scales, ulong slot) {
    if (SCALE_U8)
        return (8.0f - float4(*(device const packed_uchar4*)(zeros + slot))) *
               float4(*(device const packed_uchar4*)(scales + slot));
    if (SCALE_TYPE == 1) return float4(*(device const packed_half4*)((device const half*)zeros + slot));
    return float4(*(device const packed_float4*)((device const float*)zeros + slot));
}
// U8 zero points also apply the row factor that U8 scales leave out of `output`.
kernel void packed_zero_points(device const float* sums [[buffer(0)]], device const uchar* zeros [[buffer(1)]],
                               device const uchar* scales [[buffer(2)]], device const float* factors [[buffer(3)]],
                               device float* output [[buffer(4)]], constant PackedGeometry& geometry [[buffer(5)]],
                               uint2 index [[thread_position_in_grid]]) {
    const uint groups = geometry.width / WEIGHT_GROUP;
    device const float* row = sums + ulong(index.y) * groups;
    const ulong base = ulong(index.x) * groups;
    float sum = 0.0f;
    uint group = 0;
    for (; group + 4 <= groups; group += 4)
        sum += dot(float4(*(device const packed_float4*)(row + group)), load_zeros4(zeros, scales, base + group));
    for (; group < groups; ++group)
        sum += row[group] * (SCALE_U8 ? (8.0f - float(zeros[base + group])) * float(scales[base + group])
                                      : load_packed_scale(zeros, base + group));
    device float& result = output[ulong(index.y) * geometry.columns + index.x];
    result = SCALE_U8 ? (result + sum) * factors[index.x] : result + sum;
}

inline float dot_q4_word(float4 a_lo, float4 a_hi, uint word) {
    const int4 lo = int4(((uint4(word) >> uint4(0u, 4u, 8u, 12u)) & 15u) ^ 8u) - 8;
    const int4 hi = int4(((uint4(word) >> uint4(16u, 20u, 24u, 28u)) & 15u) ^ 8u) - 8;
    return dot(a_lo, float4(lo)) + dot(a_hi, float4(hi));
}

template <typename In, typename Out>
kernel void packed_gemv_impl(device const In* input [[buffer(0)]],
                             device const uchar* weights [[buffer(1)]],
                             device const uchar* scales [[buffer(2)]],
                             device Out* output [[buffer(3)]],
                             constant PackedGeometry& geometry [[buffer(4)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint2 lane [[thread_position_in_threadgroup]]) {
    uint column = group.x * 4 + lane.y;
    float sum = 0;
    if (column < geometry.columns) {
        device const In* act_row = input + ulong(group.y) * geometry.width;
        if (WEIGHT_BITS == 2 && WEIGHT_GROUP % 16 == 0) {
            device const uint* packed = (device const uint*)(weights + column * (geometry.width / 4));
            for (uint channel = lane.x * 16; channel < geometry.width; channel += 512) {
                uint word = packed[channel / 16];
                float partial = 0;
                for (uint part = 0; part < 4; ++part) {
                    int4 weight = int4(((uint4(word) >> (uint4(0, 2, 4, 6) + part * 8)) & 3u) ^ 2u) - 2;
                    float4 activation = load4(act_row + channel + part * 4);
                    partial += dot(activation, float4(weight));
                }
                sum += partial * load_packed_scale(scales, ulong(column) * (geometry.width / WEIGHT_GROUP) + channel / WEIGHT_GROUP);
            }
        } else if (WEIGHT_BITS == 4 && WEIGHT_GROUP % 8 == 0) {
            device const uint* packed = (device const uint*)(weights + ulong(column) * (geometry.width / 2));
            for (uint channel = lane.x * 8; channel < geometry.width; channel += 256) {
                float scale = load_packed_scale(scales, ulong(column) * (geometry.width / WEIGHT_GROUP) + channel / WEIGHT_GROUP);
                sum += dot_q4_word(load4(act_row + channel), load4(act_row + channel + 4), packed[channel / 8]) * scale;
            }
        } else if (WEIGHT_BITS == 8 && WEIGHT_GROUP % 4 == 0) {
            device const char4* packed = (device const char4*)(weights + ulong(column) * geometry.width);
            if (WEIGHT_GROUP == geometry.width && (geometry.width & 15u) == 0u) {
                float partial = 0.0f;
                for (uint c4 = lane.x * 4; c4 < geometry.width / 4; c4 += 128) {
                    partial += dot(load4(act_row + c4 * 4u), float4(packed[c4]));
                    partial += dot(load4(act_row + (c4 + 1u) * 4u), float4(packed[c4 + 1]));
                    partial += dot(load4(act_row + (c4 + 2u) * 4u), float4(packed[c4 + 2]));
                    partial += dot(load4(act_row + (c4 + 3u) * 4u), float4(packed[c4 + 3]));
                }
                sum = partial * load_packed_scale(scales, ulong(column));
            } else {
                for (uint channel = lane.x * 4; channel < geometry.width; channel += 128) {
                    float scale = load_packed_scale(scales, ulong(column) * (geometry.width / WEIGHT_GROUP) + channel / WEIGHT_GROUP);
                    sum += dot(load4(act_row + channel), float4(packed[channel / 4])) * scale;
                }
            }
        } else {
            for (uint channel = lane.x; channel < geometry.width; channel += 32) {
                float activation = float(act_row[channel]);
                sum += activation * unpack_weight(weights, scales, column, channel, geometry);
            }
        }
    }
    sum = simd_sum(sum);
    if (lane.x == 0 && column < geometry.columns)
        output[group.y * geometry.columns + column] =
            Out(CALIBRATE_OUTPUT ? calibrate(sum, geometry.output_scale) : sum);
}
template [[host_name("packed_gemv")]] kernel void packed_gemv_impl<float, float>(
    device const float*, device const uchar*, device const uchar*, device float*, constant PackedGeometry&, uint2,
    uint2);
template [[host_name("packed_gemv_bf16")]] kernel void packed_gemv_impl<bfloat, bfloat>(
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*, constant PackedGeometry&, uint2,
    uint2);
template [[host_name("packed_gemv_bf16_f32")]] kernel void packed_gemv_impl<bfloat, float>(
    device const bfloat*, device const uchar*, device const uchar*, device float*, constant PackedGeometry&, uint2,
    uint2);

// 2-column-per-simdgroup INT8 full-row GEMV (8 columns/TG): reuses float4/bfloat4 activations across 2 columns,
// and for width == 64 splits each simdgroup into two 16-lane halves for 100% SIMD lane utilization.
template <typename In, typename Out>
kernel void packed_gemv_i8_2col_impl(device const In* input [[buffer(0)]],
                                     device const uchar* weights [[buffer(1)]],
                                     device const float* scales [[buffer(2)]],
                                     device Out* output [[buffer(3)]],
                                     constant PackedGeometry& geometry [[buffer(4)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint2 lane [[thread_position_in_threadgroup]]) {
    const uint col_base = group.x * 8u + lane.y * 2u;
    device const In* act_row = input + ulong(group.y) * geometry.width;
    if (geometry.width == 64u) {
        const uint half_id = lane.x >> 4;
        const uint half_lane = lane.x & 15u;
        const uint col = col_base + half_id;
        float sum = 0.0f;
        if (col < geometry.columns) {
            const device char4* packed = reinterpret_cast<const device char4*>(weights + ulong(col) * 64ul);
            sum = dot(load4(act_row + half_lane * 4u), float4(packed[half_lane]));
        }
        sum += simd_shuffle_xor(sum, 1u);
        sum += simd_shuffle_xor(sum, 2u);
        sum += simd_shuffle_xor(sum, 4u);
        sum += simd_shuffle_xor(sum, 8u);
        if (half_lane == 0u && col < geometry.columns) {
            const float value = sum * scales[col];
            output[ulong(group.y) * geometry.columns + col] =
                Out(CALIBRATE_OUTPUT ? calibrate(value, geometry.output_scale) : value);
        }
        return;
    }
    const uint col0 = col_base;
    const uint col1 = col_base + 1u;
    const bool has0 = col0 < geometry.columns;
    const bool has1 = col1 < geometry.columns;
    float p0 = 0.0f, p1 = 0.0f;
    if (has0) {
        const device char4* w0 = reinterpret_cast<const device char4*>(weights + ulong(col0) * geometry.width);
        const device char4* w1 =
            reinterpret_cast<const device char4*>(weights + ulong(has1 ? col1 : col0) * geometry.width);
        const uint w4 = geometry.width >> 2;
        for (uint c4 = lane.x * 4u; c4 < w4; c4 += 128u) {
            const float4 a0 = load4(act_row + c4 * 4u);
            const float4 a1 = load4(act_row + (c4 + 1u) * 4u);
            const float4 a2 = load4(act_row + (c4 + 2u) * 4u);
            const float4 a3 = load4(act_row + (c4 + 3u) * 4u);
            p0 += dot(a0, float4(w0[c4])) + dot(a1, float4(w0[c4 + 1u])) + dot(a2, float4(w0[c4 + 2u])) +
                  dot(a3, float4(w0[c4 + 3u]));
            if (has1) {
                p1 += dot(a0, float4(w1[c4])) + dot(a1, float4(w1[c4 + 1u])) + dot(a2, float4(w1[c4 + 2u])) +
                      dot(a3, float4(w1[c4 + 3u]));
            }
        }
    }
    p0 = simd_sum(p0);
    p1 = simd_sum(p1);
    if (lane.x == 0u) {
        if (has0) {
            const float v0 = p0 * scales[col0];
            output[ulong(group.y) * geometry.columns + col0] =
                Out(CALIBRATE_OUTPUT ? calibrate(v0, geometry.output_scale) : v0);
        }
        if (has1) {
            const float v1 = p1 * scales[col1];
            output[ulong(group.y) * geometry.columns + col1] =
                Out(CALIBRATE_OUTPUT ? calibrate(v1, geometry.output_scale) : v1);
        }
    }
}
template [[host_name("packed_gemv_i8_2col")]] kernel void packed_gemv_i8_2col_impl<float, float>(
    device const float*, device const uchar*, device const float*, device float*, constant PackedGeometry&, uint2,
    uint2);
template [[host_name("packed_gemv_i8_2col_bf16")]] kernel void packed_gemv_i8_2col_impl<bfloat, bfloat>(
    device const bfloat*, device const uchar*, device const float*, device bfloat*, constant PackedGeometry&, uint2,
    uint2);
template [[host_name("packed_gemv_i8_2col_bf16_f32")]] kernel void packed_gemv_i8_2col_impl<bfloat, float>(
    device const bfloat*, device const uchar*, device const float*, device float*, constant PackedGeometry&, uint2,
    uint2);

// 2-column-per-simdgroup Q4 GEMV (8 columns/TG, WEIGHT_GROUP % 32 == 0): 128-bit uint4 weight loads (32 weights =
// 16 bytes per lane per iteration) with shared activation loads across 2 output columns and 1 scale load per 32 weights.
template <typename In, typename Out>
kernel void packed_gemv_q4_2col_impl(device const In* input [[buffer(0)]], device const uchar* weights [[buffer(1)]],
                                     device const uchar* scales [[buffer(2)]], device Out* output [[buffer(3)]],
                                     constant PackedGeometry& geometry [[buffer(4)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint2 lane [[thread_position_in_threadgroup]]) {
    const uint col0 = group.x * 8u + lane.y * 2u;
    const uint col1 = col0 + 1u;
    const bool has0 = col0 < geometry.columns;
    const bool has1 = col1 < geometry.columns;
    float p0 = 0.0f, p1 = 0.0f;
    if (has0) {
        device const In* act_row = input + ulong(group.y) * geometry.width;
        const uint n_chunks = geometry.width >> 5;
        const uint n_groups = geometry.width / WEIGHT_GROUP;
        const uint chunks_per_group = WEIGHT_GROUP >> 5;
        const device uint4* w0 = reinterpret_cast<const device uint4*>(weights + ulong(col0) * (geometry.width >> 1));
        const device uint4* w1 =
            reinterpret_cast<const device uint4*>(weights + ulong(has1 ? col1 : col0) * (geometry.width >> 1));
        for (uint g = lane.x; g < n_chunks; g += 32u) {
            const uint ch = g << 5;
            const uint sg = g / chunks_per_group;
            const uint4 ww0 = w0[g];
            const uint4 ww1 = has1 ? w1[g] : uint4(0u);
            const float s0 = load_packed_scale(scales, ulong(col0) * n_groups + sg);
            const float s1 = has1 ? load_packed_scale(scales, ulong(col1) * n_groups + sg) : 0.0f;
            float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const float4 a_lo = load4(act_row + ch + q * 8u);
                const float4 a_hi = load4(act_row + ch + q * 8u + 4u);
                acc0 += dot_q4_word(a_lo, a_hi, ww0[q]);
                if (has1) acc1 += dot_q4_word(a_lo, a_hi, ww1[q]);
            }
            p0 = fma(acc0, s0, p0);
            if (has1) p1 = fma(acc1, s1, p1);
        }
    }
    p0 = simd_sum(p0);
    p1 = simd_sum(p1);
    if (lane.x == 0u) {
        if (has0)
            output[ulong(group.y) * geometry.columns + col0] =
                Out(CALIBRATE_OUTPUT ? calibrate(p0, geometry.output_scale) : p0);
        if (has1)
            output[ulong(group.y) * geometry.columns + col1] =
                Out(CALIBRATE_OUTPUT ? calibrate(p1, geometry.output_scale) : p1);
    }
}
template [[host_name("packed_gemv_q4_2col")]] kernel void packed_gemv_q4_2col_impl<float, float>(
    device const float*, device const uchar*, device const uchar*, device float*, constant PackedGeometry&, uint2,
    uint2);
template [[host_name("packed_gemv_q4_2col_bf16")]] kernel void packed_gemv_q4_2col_impl<bfloat, bfloat>(
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*, constant PackedGeometry&, uint2,
    uint2);
template [[host_name("packed_gemv_q4_2col_bf16_f32")]] kernel void packed_gemv_q4_2col_impl<bfloat, float>(
    device const bfloat*, device const uchar*, device const uchar*, device float*, constant PackedGeometry&, uint2,
    uint2);

template <typename In, typename Out>
kernel void packed_gemm_impl(device const In* input [[buffer(0)]],
                             device const uchar* weights [[buffer(1)]],
                             device const uchar* scales [[buffer(2)]],
                             device Out* output [[buffer(3)]],
                             constant PackedGeometry& geometry [[buffer(4)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup half activations[32 * 32];
    threadgroup half matrix[32 * 32];
    threadgroup float result[32 * 32];
    uint row_base = group.y * 32, column_base = group.x * 32;
    uint local_row = (simd_group / 2) * 16, local_column = (simd_group % 2) * 16;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint base = 0; base < geometry.width; base += 32) {
        for (uint index = thread_index; index < 1024; index += 128) {
            uint row = row_base + index / 32, channel = base + index % 32;
            float activation =
                row < geometry.rows && channel < geometry.width ? float(input[row * geometry.width + channel]) : 0.0f;
            activations[index] = half(activation);
            channel = base + index / 32;
            uint column = column_base + index % 32;
            matrix[index] = column < geometry.columns && channel < geometry.width ?
                half(unpack_weight(weights, scales, column, channel, geometry)) : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint offset = 0; offset < 32; offset += 8) {
            simdgroup_half8x8 left0, left1, right0, right1;
            simdgroup_load(left0, activations + local_row * 32 + offset, 32);
            simdgroup_load(left1, activations + (local_row + 8) * 32 + offset, 32);
            simdgroup_load(right0, matrix + offset * 32 + local_column, 32);
            simdgroup_load(right1, matrix + offset * 32 + local_column + 8, 32);
            simdgroup_multiply_accumulate(acc00, left0, right0, acc00);
            simdgroup_multiply_accumulate(acc01, left0, right1, acc01);
            simdgroup_multiply_accumulate(acc10, left1, right0, acc10);
            simdgroup_multiply_accumulate(acc11, left1, right1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc00, result + local_row * 32 + local_column, 32);
    simdgroup_store(acc01, result + local_row * 32 + local_column + 8, 32);
    simdgroup_store(acc10, result + (local_row + 8) * 32 + local_column, 32);
    simdgroup_store(acc11, result + (local_row + 8) * 32 + local_column + 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = thread_index; index < 1024; index += 128) {
        uint row = row_base + index / 32, column = column_base + index % 32;
        if (row < geometry.rows && column < geometry.columns)
            output[row * geometry.columns + column] =
                Out(CALIBRATE_OUTPUT ? calibrate(result[index], geometry.output_scale) : result[index]);
    }
}
template [[host_name("packed_gemm")]] kernel void packed_gemm_impl<float, float>(
    device const float*, device const uchar*, device const uchar*, device float*, constant PackedGeometry&, uint2, uint,
    uint);
template [[host_name("packed_gemm_bf16")]] kernel void packed_gemm_impl<bfloat, bfloat>(
    device const bfloat*, device const uchar*, device const uchar*, device bfloat*, constant PackedGeometry&, uint2,
    uint, uint);
template [[host_name("packed_gemm_bf16_f32")]] kernel void packed_gemm_impl<bfloat, float>(
    device const bfloat*, device const uchar*, device const uchar*, device float*, constant PackedGeometry&, uint2,
    uint, uint);
kernel void packed_gemm_i8w8(device const char* input [[buffer(0)]], device const char* weights [[buffer(1)]],
                             device const float* scales [[buffer(2)]], device float* output [[buffer(3)]],
                             constant PackedGeometry& geometry [[buffer(4)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup half activations[64 * 64];
    threadgroup half matrix[64 * 64];
    threadgroup float result[64 * 64];
    uint row_base = group.y * 64, column_base = group.x * 64;
    uint local_row = (simd_group / 4) * 16, local_column = (simd_group % 4) * 16;
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint base = 0; base < geometry.width; base += 64) {
        for (uint index = thread_index; index < 4096; index += 512) {
            uint row = row_base + index / 64, channel = base + index % 64;
            activations[index] =
                row < geometry.rows && channel < geometry.width ? half(input[row * geometry.width + channel]) : half(0);
            channel = base + index / 64;
            uint column = column_base + index % 64;
            matrix[index] = column < geometry.columns && channel < geometry.width
                                ? half(weights[column * geometry.width + channel])
                                : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint offset = 0; offset < 64; offset += 8) {
            simdgroup_half8x8 left0, left1, right0, right1;
            simdgroup_load(left0, activations + local_row * 64 + offset, 64);
            simdgroup_load(left1, activations + (local_row + 8) * 64 + offset, 64);
            simdgroup_load(right0, matrix + offset * 64 + local_column, 64);
            simdgroup_load(right1, matrix + offset * 64 + local_column + 8, 64);
            simdgroup_multiply_accumulate(acc00, left0, right0, acc00);
            simdgroup_multiply_accumulate(acc01, left0, right1, acc01);
            simdgroup_multiply_accumulate(acc10, left1, right0, acc10);
            simdgroup_multiply_accumulate(acc11, left1, right1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(acc00, result + local_row * 64 + local_column, 64);
    simdgroup_store(acc01, result + local_row * 64 + local_column + 8, 64);
    simdgroup_store(acc10, result + (local_row + 8) * 64 + local_column, 64);
    simdgroup_store(acc11, result + (local_row + 8) * 64 + local_column + 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = thread_index; index < 4096; index += 512) {
        uint row = row_base + index / 64, column = column_base + index % 64;
        if (row < geometry.rows && column < geometry.columns) {
            float value = (result[index] * scales[column]) * geometry.input_scale;
            output[row * geometry.columns + column] = calibrate(value, geometry.output_scale);
        }
    }
}
kernel void packed_gate_up_i8w8(device const char* input [[buffer(0)]],
                                device const char* weights [[buffer(1)]],
                                device const float* scales [[buffer(2)]],
                                device char* output [[buffer(3)]],
                                constant GateUpGeometry& geometry [[buffer(4)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint thread_index [[thread_index_in_threadgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint storage[8 * 1024];
                                threadgroup uchar* bytes = (threadgroup uchar*)storage;
                                threadgroup half* activations = (threadgroup half*)bytes;
                                threadgroup half* gate_matrix = (threadgroup half*)(bytes + 8 * 1024);
                                threadgroup half* up_matrix = (threadgroup half*)(bytes + 16 * 1024);
    uint row_base = group.y * 64, column_base = group.x * 64;
    uint local_row = (simd_group / 4) * 16, local_column = (simd_group % 4) * 16;
    simdgroup_float8x8 gate00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 gate01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 gate10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 gate11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 up00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 up01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 up10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 up11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint base = 0; base < geometry.width; base += 64) {
        for (uint index = thread_index; index < 4096; index += 512) {
            uint row = row_base + index / 64, channel = base + index % 64;
            activations[index] =
                row < geometry.rows && channel < geometry.width ? half(input[row * geometry.width + channel]) : half(0);
        }
        for (uint index = thread_index; index < 4096; index += 512) {
            uint channel = base + index / 64, column = column_base + index % 64;
            bool valid = column < geometry.columns && channel < geometry.width;
            gate_matrix[index] = valid ? half(weights[column * geometry.width + channel]) : half(0);
            up_matrix[index] =
                valid ? half(weights[(geometry.columns + column) * geometry.width + channel]) : half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint offset = 0; offset < 64; offset += 8) {
            simdgroup_half8x8 left0, left1, gate_right0, gate_right1, up_right0, up_right1;
            simdgroup_load(left0, activations + local_row * 64 + offset, 64);
            simdgroup_load(left1, activations + (local_row + 8) * 64 + offset, 64);
            simdgroup_load(gate_right0, gate_matrix + offset * 64 + local_column, 64);
            simdgroup_load(gate_right1, gate_matrix + offset * 64 + local_column + 8, 64);
            simdgroup_load(up_right0, up_matrix + offset * 64 + local_column, 64);
            simdgroup_load(up_right1, up_matrix + offset * 64 + local_column + 8, 64);
            simdgroup_multiply_accumulate(gate00, left0, gate_right0, gate00);
            simdgroup_multiply_accumulate(gate01, left0, gate_right1, gate01);
            simdgroup_multiply_accumulate(gate10, left1, gate_right0, gate10);
            simdgroup_multiply_accumulate(gate11, left1, gate_right1, gate11);
            simdgroup_multiply_accumulate(up00, left0, up_right0, up00);
            simdgroup_multiply_accumulate(up01, left0, up_right1, up01);
            simdgroup_multiply_accumulate(up10, left1, up_right0, up10);
            simdgroup_multiply_accumulate(up11, left1, up_right1, up11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Input and weight tiles are dead after the K loop, so their 32 KiB becomes the FP32 result tiles.
    threadgroup float* gate_result = (threadgroup float*)bytes;
    threadgroup float* up_result = (threadgroup float*)(bytes + 16 * 1024);
    simdgroup_store(gate00, gate_result + local_row * 64 + local_column, 64);
    simdgroup_store(gate01, gate_result + local_row * 64 + local_column + 8, 64);
    simdgroup_store(gate10, gate_result + (local_row + 8) * 64 + local_column, 64);
    simdgroup_store(gate11, gate_result + (local_row + 8) * 64 + local_column + 8, 64);
    simdgroup_store(up00, up_result + local_row * 64 + local_column, 64);
    simdgroup_store(up01, up_result + local_row * 64 + local_column + 8, 64);
    simdgroup_store(up10, up_result + (local_row + 8) * 64 + local_column, 64);
    simdgroup_store(up11, up_result + (local_row + 8) * 64 + local_column + 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index = thread_index; index < 4096; index += 512) {
        uint row = row_base + index / 64, column = column_base + index % 64;
        if (row < geometry.rows && column < geometry.columns) {
            float gate = (gate_result[index] * scales[column]) * geometry.input_scale;
            float up = (up_result[index] * scales[geometry.columns + column]) * geometry.input_scale;
            gate = calibrate(gate, geometry.output_scale);
            up = calibrate(up, geometry.output_scale);
            float hidden = gelu_approx(gate) * up;
            output[row * geometry.columns + column] =
                char(clamp(rint(hidden / geometry.hidden_scale), -128.0f, 127.0f));
        }
    }
}


// Native BF16 dense GEMV (input [rows, width] @ weights [columns, width]^T -> Out [rows, columns]):
// stays inside the active MTLComputeCommandEncoder (no MPSGraph breaks or trailing F32->BF16 casts).
template <typename Out>
kernel void bf16_gemv_impl(device const bfloat* input [[buffer(0)]], device const bfloat* weights [[buffer(1)]],
                           device Out* output [[buffer(2)]], constant LinearGeometry& geom [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]], uint2 lane [[thread_position_in_threadgroup]]) {
    device const bfloat* act_row = input + ulong(group.y) * geom.width;
    if (geom.width == 16u) {
        // 8 columns per simdgroup (4 lanes x bfloat4 = 16 elements per column).
        const uint sub_col = lane.x >> 2;
        const uint sub_lane = lane.x & 3u;
        const uint col = group.x * 32u + lane.y * 8u + sub_col;
        float sum = 0.0f;
        if (col < geom.columns) {
            const device bfloat4* a4 = reinterpret_cast<const device bfloat4*>(act_row);
            const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(weights + ulong(col) * 16ul);
            sum = dot(float4(a4[sub_lane]), float4(w4[sub_lane]));
        }
        sum += simd_shuffle_xor(sum, 1u);
        sum += simd_shuffle_xor(sum, 2u);
        if (sub_lane == 0u && col < geom.columns) output[ulong(group.y) * geom.columns + col] = Out(sum);
        return;
    }
    if (geom.width == 64u) {
        // 2 columns per simdgroup (16 lanes x bfloat4 = 64 elements per column).
        const uint half_id = lane.x >> 4;
        const uint half_lane = lane.x & 15u;
        const uint col = group.x * 8u + lane.y * 2u + half_id;
        float sum = 0.0f;
        if (col < geom.columns) {
            const device bfloat4* a4 = reinterpret_cast<const device bfloat4*>(act_row);
            const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(weights + ulong(col) * 64ul);
            sum = dot(float4(a4[half_lane]), float4(w4[half_lane]));
        }
        sum += simd_shuffle_xor(sum, 1u);
        sum += simd_shuffle_xor(sum, 2u);
        sum += simd_shuffle_xor(sum, 4u);
        sum += simd_shuffle_xor(sum, 8u);
        if (half_lane == 0u && col < geom.columns) output[ulong(group.y) * geom.columns + col] = Out(sum);
        return;
    }
    const uint col = group.x * 4u + lane.y;
    float sum = 0.0f;
    if (col < geom.columns) {
        device const bfloat* w_row = weights + ulong(col) * geom.width;
        if ((geom.width & 3u) == 0u) {
            const device bfloat4* a4 = reinterpret_cast<const device bfloat4*>(act_row);
            const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(w_row);
            const uint n4 = geom.width >> 2;
            uint c4 = lane.x;
            for (; c4 + 96u < n4; c4 += 128u) {
                sum += dot(float4(a4[c4]), float4(w4[c4])) + dot(float4(a4[c4 + 32u]), float4(w4[c4 + 32u])) +
                       dot(float4(a4[c4 + 64u]), float4(w4[c4 + 64u])) +
                       dot(float4(a4[c4 + 96u]), float4(w4[c4 + 96u]));
            }
            for (; c4 < n4; c4 += 32u) sum += dot(float4(a4[c4]), float4(w4[c4]));
        } else {
            for (uint ch = lane.x; ch < geom.width; ch += 32u) sum = fma(float(act_row[ch]), float(w_row[ch]), sum);
        }
    }
    sum = simd_sum(sum);
    if (lane.x == 0u && col < geom.columns) output[ulong(group.y) * geom.columns + col] = Out(sum);
}
template [[host_name("bf16_gemv")]] kernel void bf16_gemv_impl<bfloat>(
    device const bfloat*, device const bfloat*, device bfloat*, constant LinearGeometry&, uint2, uint2);
template [[host_name("bf16_gemv_f32")]] kernel void bf16_gemv_impl<float>(
    device const bfloat*, device const bfloat*, device float*, constant LinearGeometry&, uint2, uint2);
