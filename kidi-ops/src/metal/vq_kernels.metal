// common.metal is prepended.
// Codebook tables `vq3d_lut[128]` and `vq4d_lut[128]` (float4) are prepended by quantized_linear.mm
// from ynn::vq3d_codebook() / ynn::vq4d_codebook() so CPU and Metal share the exact same constants.

constant uint VQ_DIM [[function_constant(0)]];


// Fast normalized Walsh-Hadamard transform along rows (supports block=64, block=32, or block=0 copy/pad).
// Supports F32/BF16 inputs and F32/BF16 outputs.
template <typename In, typename Out>
kernel void hadamard_rows_impl(device const In* src [[buffer(0)]], device Out* dst [[buffer(1)]],
                               constant HadamardGeometry& geom [[buffer(2)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group.y;
    if (row >= geom.rows) return;
    if (geom.block == 0) {
        const uint col = group.x * 64 + tid;
        if (col < geom.dst_cols)
            dst[ulong(row) * geom.dst_cols + col] =
                col < geom.src_cols ? Out(float(src[ulong(row) * geom.src_cols + col])) : Out(0.0f);
        return;
    }
    const uint b = geom.block; // 64 or 32
    const uint c0 = group.x * b;
    if (c0 >= geom.src_cols) {
        const uint col = c0 + tid;
        if (tid < b && col < geom.dst_cols) dst[ulong(row) * geom.dst_cols + col] = Out(0.0f);
        return;
    }
    threadgroup float buf[64];
    float v = tid < b ? float(src[ulong(row) * geom.src_cols + c0 + tid]) : 0.0f;

    // 5 warp-level butterfly stages (distances 1, 2, 4, 8, 16) via simd_shuffle_xor — zero shared memory!
    for (uint dist = 1; dist < 32; dist <<= 1) {
        const float partner = simd_shuffle_xor(v, dist);
        v = (lane & dist) ? (partner - v) : (v + partner);
    }
    if (b == 64) {
        buf[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float other = buf[tid ^ 32];
        v = (simd == 0) ? (v + other) : (other - v);
        v *= 0.125f; // 1 / sqrt(64)
        dst[ulong(row) * geom.dst_cols + c0 + tid] = Out(v);
    } else if (tid < 32) {
        v *= 0.176776695f; // 1 / sqrt(32)
        dst[ulong(row) * geom.dst_cols + c0 + tid] = Out(v);
    }
    if (c0 + b >= geom.src_cols && geom.dst_cols > geom.src_cols) {
        const uint pad_col = geom.src_cols + tid;
        if (pad_col < geom.dst_cols) dst[ulong(row) * geom.dst_cols + pad_col] = Out(0.0f);
    }
}
template [[host_name("hadamard_rows_f32")]] kernel void hadamard_rows_impl<float, float>(
    device const float*, device float*, constant HadamardGeometry&, uint2, uint, uint, uint);
template [[host_name("hadamard_rows_bf16_f32")]] kernel void hadamard_rows_impl<bfloat, float>(
    device const bfloat*, device float*, constant HadamardGeometry&, uint2, uint, uint, uint);
template [[host_name("hadamard_rows_f32_f16")]] kernel void hadamard_rows_impl<float, half>(
    device const float*, device half*, constant HadamardGeometry&, uint2, uint, uint, uint);
template [[host_name("hadamard_rows_bf16_f16")]] kernel void hadamard_rows_impl<bfloat, half>(
    device const bfloat*, device half*, constant HadamardGeometry&, uint2, uint, uint, uint);

// Same row Walsh-Hadamard transform, reading src row `sorted_pairs[group.y]` so output FP16 rows are contiguous per expert.
template <typename In>
kernel void hadamard_rows_f16_sorted_impl(device const In* src [[buffer(0)]],
                                          device const uint* sorted_pairs [[buffer(1)]],
                                          device half* dst [[buffer(2)]],
                                          constant HadamardGeometry& geom [[buffer(3)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint simd [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    const uint out_row = group.y;
    if (out_row >= geom.rows) return;
    const uint in_row = sorted_pairs[out_row];
    if (geom.block == 0) {
        const uint col = group.x * 64 + tid;
        if (col < geom.dst_cols)
            dst[ulong(out_row) * geom.dst_cols + col] =
                col < geom.src_cols ? half(float(src[ulong(in_row) * geom.src_cols + col])) : half(0.0h);
        return;
    }
    const uint b = geom.block;
    const uint c0 = group.x * b;
    if (c0 >= geom.src_cols) {
        const uint col = c0 + tid;
        if (tid < b && col < geom.dst_cols) dst[ulong(out_row) * geom.dst_cols + col] = half(0.0h);
        return;
    }
    threadgroup float buf[64];
    float v = tid < b ? float(src[ulong(in_row) * geom.src_cols + c0 + tid]) : 0.0f;
    for (uint dist = 1; dist < 32; dist <<= 1) {
        const float partner = simd_shuffle_xor(v, dist);
        v = (lane & dist) ? (partner - v) : (v + partner);
    }
    if (b == 64) {
        buf[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float other = buf[tid ^ 32];
        v = (simd == 0) ? (v + other) : (other - v);
        v *= 0.125f;
        dst[ulong(out_row) * geom.dst_cols + c0 + tid] = half(v);
    } else if (tid < 32) {
        v *= 0.176776695f;
        dst[ulong(out_row) * geom.dst_cols + c0 + tid] = half(v);
    }
    if (c0 + b >= geom.src_cols && geom.dst_cols > geom.src_cols) {
        const uint pad_col = geom.src_cols + tid;
        if (pad_col < geom.dst_cols) dst[ulong(out_row) * geom.dst_cols + pad_col] = half(0.0h);
    }
}
template [[host_name("hadamard_rows_f32_f16_sorted")]] kernel void hadamard_rows_f16_sorted_impl<float>(
    device const float*, device const uint*, device half*, constant HadamardGeometry&, uint2, uint, uint, uint);
template [[host_name("hadamard_rows_bf16_f16_sorted")]] kernel void hadamard_rows_f16_sorted_impl<bfloat>(
    device const bfloat*, device const uint*, device half*, constant HadamardGeometry&, uint2, uint, uint, uint);


// Gathers pre-rotated 16-bit rows `src[sorted_pairs[j] / top]` into contiguous expert-sorted `dst[j]` using 16B vectors.
kernel void gather_rows_u16(device const ushort* src [[buffer(0)]], device const uint* sorted_pairs [[buffer(1)]],
                            device ushort* dst [[buffer(2)]], constant GatherRowsGeometry& geom [[buffer(3)]],
                            uint2 pos [[thread_position_in_grid]]) {
    const uint row = pos.y;
    const uint vec = pos.x;
    const uint vecs = geom.k_pad >> 3; // 8 x 16-bit elements = 16 bytes
    if (row >= geom.pairs || vec >= vecs) return;
    const uint in_row = sorted_pairs[row] / geom.top;
    const device uint4* s4 = reinterpret_cast<const device uint4*>(src + ulong(in_row) * geom.k_pad);
    device uint4* d4 = reinterpret_cast<device uint4*>(dst + ulong(row) * geom.k_pad);
    d4[vec] = s4[vec];
}



inline bool valid_expert_id(float id, uint experts) {
    return id >= 0.f && id < float(experts) && id == trunc(id);
}

// Per-expert bins followed by a compact table of nonempty [begin, end) tiles.
kernel void bucket_expert_routes(device const float* routes [[buffer(0)]], device uint* work [[buffer(1)]],
                                 constant ExpertBucketGeometry& geom [[buffer(2)]],
                                 device atomic_int* error [[buffer(3)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[256];
    for (uint e = tid; e < geom.experts; e += 128)
        atomic_store_explicit(counts + e, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pair = tid; pair < geom.pairs; pair += 128) {
        const float id = routes[pair * 2];
        if (!valid_expert_id(id, geom.experts)) {
            atomic_store_explicit(error, 2, memory_order_relaxed);
            continue;
        }
        const auto expert = uint(id);
        const uint slot = atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
        work[expert * geom.pairs + slot] = pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        device uint* tiles = work + geom.experts * geom.pairs;
        uint n = 0;
        for (uint e = 0; e < geom.experts; ++e) {
            const uint end = e * geom.pairs + atomic_load_explicit(counts + e, memory_order_relaxed);
            for (uint i = e * geom.pairs; i < end; i += geom.tile_size) {
                tiles[1 + 2 * n] = i;
                tiles[2 + 2 * n] = min(end, i + geom.tile_size);
                ++n;
            }
        }
        tiles[0] = n;
    }
}

// Compact expert bucketing: writes sorted_pairs[0..pairs-1], then tiles[0] = n and (expert, begin, end) triples.
kernel void bucket_expert_routes_compact(device const float* routes [[buffer(0)]], device uint* work [[buffer(1)]],
                                         constant ExpertBucketGeometry& geom [[buffer(2)]],
                                         device atomic_int* error [[buffer(3)]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    for (uint e = tid; e < geom.experts; e += 128)
        atomic_store_explicit(counts + e, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pair = tid; pair < geom.pairs; pair += 128) {
        const float id = routes[pair * 2];
        if (!valid_expert_id(id, geom.experts)) {
            atomic_store_explicit(error, 2, memory_order_relaxed);
            continue;
        }
        atomic_fetch_add_explicit(counts + uint(id), 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        device uint* tiles = work + geom.pairs;
        uint offset = 0, n = 0;
        for (uint e = 0; e < geom.experts; ++e) {
            const uint cnt = atomic_load_explicit(counts + e, memory_order_relaxed);
            atomic_store_explicit(cursors + e, offset, memory_order_relaxed);
            const uint end = offset + cnt;
            for (uint i = offset; i < end; i += geom.tile_size) {
                tiles[1u + 3u * n + 0u] = e;
                tiles[1u + 3u * n + 1u] = i;
                tiles[1u + 3u * n + 2u] = min(end, i + geom.tile_size);
                ++n;
            }
            offset = end;
        }
        tiles[0] = n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pair = tid; pair < geom.pairs; pair += 128) {
        const float id = routes[pair * 2];
        if (!valid_expert_id(id, geom.experts)) continue;
        const uint slot = atomic_fetch_add_explicit(cursors + uint(id), 1u, memory_order_relaxed);
        work[slot] = pair;
    }
}

// Dot product of one 16-byte scale group (48 weights for VQ3D, 64 weights for VQ4D) against x_rot.
inline float vq_group_dot(const device uchar* gc, const device float* xb, threadgroup const float4* lut) {
    // Load all 16 codes in one 128-bit vector transaction.
    const uint4 w4 = *(const device uint4*)(gc);
    float acc = 0.0f;
    if (VQ_DIM == 3) {
#pragma unroll
        for (uint v = 0; v < 16; ++v) {
            const uint code = (w4[v >> 2] >> ((v & 3) * 8)) & 255u;
            const float4 w = lut[code & 0x7Fu];
            const float d = fma(xb[3 * v], w.x, fma(xb[3 * v + 1], w.y, xb[3 * v + 2] * w.z));
            acc += (code & 0x80u) ? -d : d;
        }
    } else {
        const device packed_float4* x4 = (const device packed_float4*)xb;
#pragma unroll
        for (uint v = 0; v < 16; ++v) {
            const uint code = (w4[v >> 2] >> ((v & 3) * 8)) & 255u;
            const float4 w = lut[code & 0x7Fu];
            const float d = dot(float4(x4[v]), w);
            acc += (code & 0x80u) ? -d : d;
        }
    }
    return acc;
}

// Routed MoE expert gate_up projection (rotated output): y_rot[pair, row] for pair = t * top + slot.
// Processes up to 2 route slots per threadgroup to halve LUT fills while keeping high GPU occupancy.
kernel void vq_expert_gate_rot(device const float* x_rot [[buffer(0)]], device const uchar* values [[buffer(1)]],
                               device const uchar* scales [[buffer(2)]], device const float* global_scale [[buffer(3)]],
                               device const float* routes [[buffer(4)]], device float* y_rot [[buffer(5)]],
                               constant VqGeometry& geom [[buffer(6)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 lut[128];
    lut[tid] = (VQ_DIM == 3) ? vq3d_lut[tid] : vq4d_lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = group.x * 4 + simd;
    const uint pairs_per_token = (geom.top + 1u) / 2u;
    const uint t = group.y / pairs_per_token;
    const uint slot0 = (group.y % pairs_per_token) * 2u;
    if (row >= geom.rows || t >= geom.tokens) return;

    const device float* xr = x_rot + ulong(t) * geom.k_pad;
    const uint g_elems = (VQ_DIM == 3) ? 48u : 64u;
    for (uint slot_off = 0; slot_off < 2u; ++slot_off) {
        const uint slot = slot0 + slot_off;
        if (slot >= geom.top) break;
        const uint pair = t * geom.top + slot;
        const uint expert = uint(routes[pair * 2]);
        const ulong row_idx = ulong(expert) * geom.rows + row;
        const device uchar* r_codes = values + row_idx * geom.row_codes;
        const device uchar* r_scales = scales + row_idx * geom.n_groups;
        float total = 0.0f;
        for (uint g = lane; g < geom.n_groups; g += 32) {
            const float s = float(r_scales[g]);
            if (s != 0.0f) total = fma(vq_group_dot(r_codes + g * 16, xr + g * g_elems, lut), s, total);
        }
        const float sum = simd_sum(total) * global_scale[row_idx];
        if (lane == 0) y_rot[ulong(pair) * geom.rows + row] = sum;
    }
}

// Fused 64-point Walsh-Hadamard un-rotation + softcapped SiLU(gate) * up * route_weight epilogue.
kernel void vq_expert_silu_had64(device const float* gate_up [[buffer(0)]], device const float* routes [[buffer(1)]],
                                 device float* hidden [[buffer(2)]], constant VqGeometry& geom [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simd [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint h = geom.rows / 2;
    const uint pair = group.y;
    const uint col = group.x * 64 + tid;
    if (pair >= geom.tokens * geom.top || col >= h) return;

    threadgroup float buf_g[64], buf_u[64];
    float g = gate_up[ulong(pair) * geom.rows + col];
    float u = gate_up[ulong(pair) * geom.rows + h + col];
    for (uint dist = 1; dist < 32; dist <<= 1) {
        const float pg = simd_shuffle_xor(g, dist);
        const float pu = simd_shuffle_xor(u, dist);
        g = (lane & dist) ? (pg - g) : (g + pg);
        u = (lane & dist) ? (pu - u) : (u + pu);
    }
    buf_g[tid] = g;
    buf_u[tid] = u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float og = buf_g[tid ^ 32], ou = buf_u[tid ^ 32];
    g = ((simd == 0) ? (g + og) : (og - g)) * 0.125f;
    u = ((simd == 0) ? (u + ou) : (ou - u)) * 0.125f;

    const float gc = precise::tanh(g / geom.gate_cap) * geom.gate_cap;
    const float uc = precise::tanh(u / geom.up_cap) * geom.up_cap;
    const float w = routes[pair * 2 + 1];
    hidden[ulong(pair) * h + col] = (gc / (1.0f + precise::exp(-g))) * uc * w;
}

// Softcapped SiLU(gate) * up * route_weight epilogue after un-rotating gate_up [pairs, 2*H] -> hidden [pairs, H].
kernel void vq_expert_silu_epilogue(device const float* gate_up [[buffer(0)]], device const float* routes [[buffer(1)]],
                                    device float* hidden [[buffer(2)]], constant VqGeometry& geom [[buffer(3)]],
                                    uint tid [[thread_position_in_grid]]) {
    const uint h = geom.rows / 2;
    const uint total = geom.tokens * geom.top * h;
    if (tid >= total) return;
    const uint pair = tid / h;
    const uint i = tid % h;
    const float g = gate_up[ulong(pair) * geom.rows + i];
    const float u = gate_up[ulong(pair) * geom.rows + h + i];
    const float gc = precise::tanh(g / geom.gate_cap) * geom.gate_cap;
    const float uc = precise::tanh(u / geom.up_cap) * geom.up_cap;
    const float w = routes[pair * 2 + 1];
    hidden[tid] = (gc / (1.0f + precise::exp(-g))) * uc * w;
}

// Routed MoE expert down projection: sums across all `top` experts in rotated space -> y_rot[t, row].
// Caller runs ONE hadamard_rows_f32 on y_rot afterward (saving top-1 output rotations!).
kernel void vq_expert_down_rot(device const float* x_rot [[buffer(0)]], device const uchar* values [[buffer(1)]],
                               device const uchar* scales [[buffer(2)]], device const float* global_scale [[buffer(3)]],
                               device const float* routes [[buffer(4)]], device float* y_rot [[buffer(5)]],
                               constant VqGeometry& geom [[buffer(6)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 lut[128];
    lut[tid] = (VQ_DIM == 3) ? vq3d_lut[tid] : vq4d_lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = group.x * 4 + simd;
    const uint t = group.y;
    if (row >= geom.rows || t >= geom.tokens) return;

    const uint g_elems = (VQ_DIM == 3) ? 48u : 64u;
    float out_sum = 0.0f;
    for (uint slot = 0; slot < geom.top; ++slot) {
        const uint pair = t * geom.top + slot;
        const uint expert = uint(routes[pair * 2]);
        const ulong row_idx = ulong(expert) * geom.rows + row;
        const device uchar* r_codes = values + row_idx * geom.row_codes;
        const device uchar* r_scales = scales + row_idx * geom.n_groups;
        const device float* xr = x_rot + ulong(pair) * geom.k_pad;
        float total = 0.0f;
        for (uint g = lane; g < geom.n_groups; g += 32) {
            const float s = float(r_scales[g]);
            if (s != 0.0f) total = fma(vq_group_dot(r_codes + g * 16, xr + g * g_elems, lut), s, total);
        }
        out_sum += simd_sum(total) * global_scale[row_idx];
    }
    if (lane == 0) y_rot[ulong(t) * geom.rows + row] = out_sum;
}

// Pack [row, code-within-group, group] so neighboring SIMD lanes can read adjacent vectors.
kernel void vq_interleave_groups(device const float* src [[buffer(0)]], device float4* target [[buffer(1)]],
                                constant VqGeometry& geom [[buffer(2)]], uint2 p [[thread_position_in_grid]]) {
    const uint v = p.x / geom.n_groups, group = p.x % geom.n_groups;
    const device float* x = src + ulong(p.y) * geom.k_pad + (group * 16 + v) * VQ_DIM;
    target[ulong(p.y) * 16 * geom.n_groups + p.x] = float4(x[0], x[1], x[2], VQ_DIM == 4 ? x[3] : 0.f);
}

inline float vq_interleaved_dot(float4 x, float4 y) {
    return VQ_DIM == 3 ? fma(x.x, y.x, fma(x.y, y.y, x.z * y.z)) : dot(x, y);
}

template <uint COUNT>
inline void vq_interleaved_tile4(const device uchar* c0, const device uchar* c1, const device uchar* s0,
                                const device uchar* s1, const device float4* x0, const device float4* x1,
                                const device float4* x2, const device float4* x3, threadgroup const float4* lut,
                                uint n_groups, uint lane, thread float4& t01, thread float4& t23) {
    for (uint g = lane; g < n_groups; g += 32) {
        if (!(s0[g] || s1[g])) continue;
        const uint4 code0 = *reinterpret_cast<device const uint4*>(c0 + 16 * g);
        const uint4 code1 = *reinterpret_cast<device const uint4*>(c1 + 16 * g);
        float4 a01 = 0.f, a23 = 0.f;
#pragma unroll
        for (uint v = 0; v < 16; ++v) {
            const uint c = (code0[v >> 2] >> ((v & 3) * 8)) & 255u;
            const uint d = (code1[v >> 2] >> ((v & 3) * 8)) & 255u;
            const float4 w0 = (c & 128u) ? -lut[c & 127u] : lut[c & 127u];
            const float4 w1 = (d & 128u) ? -lut[d & 127u] : lut[d & 127u];
            const uint idx = v * n_groups + g;
            const float4 b0 = x0[idx];
            a01.x += vq_interleaved_dot(b0, w0);
            a01.y += vq_interleaved_dot(b0, w1);
            if (COUNT >= 2) {
                const float4 b1 = x1[idx];
                a01.z += vq_interleaved_dot(b1, w0);
                a01.w += vq_interleaved_dot(b1, w1);
            }
            if (COUNT >= 3) {
                const float4 b2 = x2[idx];
                a23.x += vq_interleaved_dot(b2, w0);
                a23.y += vq_interleaved_dot(b2, w1);
            }
            if (COUNT >= 4) {
                const float4 b3 = x3[idx];
                a23.z += vq_interleaved_dot(b3, w0);
                a23.w += vq_interleaved_dot(b3, w1);
            }
        }
        if (s0[g]) {
            const float f0 = float(s0[g]);
            t01.x = fma(a01.x, f0, t01.x);
            if (COUNT >= 2) t01.z = fma(a01.z, f0, t01.z);
            if (COUNT >= 3) t23.x = fma(a23.x, f0, t23.x);
            if (COUNT >= 4) t23.z = fma(a23.z, f0, t23.z);
        }
        if (s1[g]) {
            const float f1 = float(s1[g]);
            t01.y = fma(a01.y, f1, t01.y);
            if (COUNT >= 2) t01.w = fma(a01.w, f1, t01.w);
            if (COUNT >= 3) t23.y = fma(a23.y, f1, t23.y);
            if (COUNT >= 4) t23.w = fma(a23.w, f1, t23.w);
        }
    }
}

kernel void vq_interleaved_expert(device const float4* x [[buffer(0)]], device const uchar* values [[buffer(1)]],
                                  device const uchar* scales [[buffer(2)]], device const float* global [[buffer(3)]],
                                  device const uint* work [[buffer(4)]], device float* output [[buffer(5)]],
                                  constant VqGeometry& geom [[buffer(6)]], constant uint& gated [[buffer(7)]],
                                  uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                  uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pairs = geom.tokens * geom.top;
    const device uint* tiles = work + geom.experts * pairs;
    if (group.y >= tiles[0]) return;
    threadgroup float4 lut[128];
    lut[tid] = VQ_DIM == 3 ? vq3d_lut[tid] : vq4d_lut[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = group.x * 8 + 2 * simd;
    if (row >= geom.rows) return;
    const uint next = min(row + 1, geom.rows - 1);
    const uint start = tiles[1 + 2 * group.y], end = tiles[2 + 2 * group.y];
    const uint count = end - start;
    const uint divisor = gated ? geom.top : 1;
    const ulong x_stride = 16 * ulong(geom.n_groups);
    const uint p0 = work[start];
    const uint p1 = count >= 2 ? work[start + 1] : p0;
    const uint p2 = count >= 3 ? work[start + 2] : p0;
    const uint p3 = count >= 4 ? work[start + 3] : p0;
    const device float4* x0 = x + ulong(p0 / divisor) * x_stride;
    const device float4* x1 = x + ulong(p1 / divisor) * x_stride;
    const device float4* x2 = x + ulong(p2 / divisor) * x_stride;
    const device float4* x3 = x + ulong(p3 / divisor) * x_stride;
    const ulong expert = start / pairs;
    const ulong r0 = expert * geom.rows + row, r1 = expert * geom.rows + next;
    const device uchar* c0 = values + r0 * geom.row_codes;
    const device uchar* c1 = values + r1 * geom.row_codes;
    const device uchar* s0 = scales + r0 * geom.n_groups;
    const device uchar* s1 = scales + r1 * geom.n_groups;
    float4 t01 = 0.f, t23 = 0.f;
    if (count >= 4)
        vq_interleaved_tile4<4>(c0, c1, s0, s1, x0, x1, x2, x3, lut, geom.n_groups, lane, t01, t23);
    else if (count == 3)
        vq_interleaved_tile4<3>(c0, c1, s0, s1, x0, x1, x2, x3, lut, geom.n_groups, lane, t01, t23);
    else if (count == 2)
        vq_interleaved_tile4<2>(c0, c1, s0, s1, x0, x1, x2, x3, lut, geom.n_groups, lane, t01, t23);
    else
        vq_interleaved_tile4<1>(c0, c1, s0, s1, x0, x1, x2, x3, lut, geom.n_groups, lane, t01, t23);

    const float u0 = simd_sum(t01.x), v0 = simd_sum(t01.y);
    const float u1 = count >= 2 ? simd_sum(t01.z) : 0.f, v1 = count >= 2 ? simd_sum(t01.w) : 0.f;
    const float u2 = count >= 3 ? simd_sum(t23.x) : 0.f, v2 = count >= 3 ? simd_sum(t23.y) : 0.f;
    const float u3 = count >= 4 ? simd_sum(t23.z) : 0.f, v3 = count >= 4 ? simd_sum(t23.w) : 0.f;
    if (lane == 0) {
        const float g0 = gated ? global[r0] : 1.f, g1 = gated ? global[r1] : 1.f;
        output[ulong(p0) * geom.rows + row] = u0 * g0;
        if (next != row) output[ulong(p0) * geom.rows + next] = v0 * g1;
        if (count >= 2) {
            output[ulong(p1) * geom.rows + row] = u1 * g0;
            if (next != row) output[ulong(p1) * geom.rows + next] = v1 * g1;
        }
        if (count >= 3) {
            output[ulong(p2) * geom.rows + row] = u2 * g0;
            if (next != row) output[ulong(p2) * geom.rows + next] = v2 * g1;
        }
        if (count >= 4) {
            output[ulong(p3) * geom.rows + row] = u3 * g0;
            if (next != row) output[ulong(p3) * geom.rows + next] = v3 * g1;
        }
    }
}

kernel void vq_reduce_expert_rows(device const float* partial [[buffer(0)]], device const float* global [[buffer(1)]],
                                  device const float* routes [[buffer(2)]], device float* output [[buffer(3)]],
                                  constant VqGeometry& geom [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= geom.tokens * geom.rows) return;
    const uint t = i / geom.rows, row = i % geom.rows;
    // Preserve the single-token kernel's scale multiply-add and route-slot order.
    float out_sum = 0.f;
    for (uint slot = 0; slot < geom.top; ++slot) {
        const uint pair = t * geom.top + slot;
        const float id = routes[pair * 2];
        if (!valid_expert_id(id, geom.experts)) return; // The bucket pass already recorded the error.
        out_sum += partial[ulong(pair) * geom.rows + row] * global[ulong(uint(id)) * geom.rows + row];
    }
    output[i] = out_sum;
}

// Fused vq_reduce_expert_rows + 64-point Walsh-Hadamard output transform.
kernel void vq_reduce_expert_rows_had64(device const float* partial [[buffer(0)]],
                                        device const float* global [[buffer(1)]],
                                        device const float* routes [[buffer(2)]],
                                        device float* output [[buffer(3)]],
                                        constant VqGeometry& geom [[buffer(4)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint simd [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint t = group.y;
    const uint row = group.x * 64 + tid;
    if (t >= geom.tokens || row >= geom.rows) return;
    float out_sum = 0.f;
    for (uint slot = 0; slot < geom.top; ++slot) {
        const uint pair = t * geom.top + slot;
        const float id = routes[pair * 2];
        if (!valid_expert_id(id, geom.experts)) return;
        out_sum += partial[ulong(pair) * geom.rows + row] * global[ulong(uint(id)) * geom.rows + row];
    }
    threadgroup float buf[64];
    for (uint dist = 1; dist < 32; dist <<= 1) {
        const float partner = simd_shuffle_xor(out_sum, dist);
        out_sum = (lane & dist) ? (partner - out_sum) : (out_sum + partner);
    }
    buf[tid] = out_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float other = buf[tid ^ 32];
    output[ulong(t) * geom.rows + row] = ((simd == 0) ? (out_sum + other) : (other - out_sum)) * 0.125f;
}

// Fused pre-scaled partial reduction (already multiplied by global_scale) + 64-point Walsh-Hadamard output transform.
template <typename In, typename Out>
kernel void vq_reduce_expert_rows_had64_impl(device const In* partial [[buffer(0)]], device Out* output [[buffer(1)]],
                                             constant VqGeometry& geom [[buffer(2)]],
                                             uint2 group [[threadgroup_position_in_grid]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint simd [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    const uint t = group.y;
    const uint row = group.x * 64 + tid;
    if (t >= geom.tokens || row >= geom.rows) return;
    float out_sum = 0.0f;
    const ulong base_pair = ulong(t) * geom.top;
    for (uint slot = 0; slot < geom.top; ++slot) out_sum += float(partial[(base_pair + slot) * geom.rows + row]);
    threadgroup float buf[64];
    for (uint dist = 1; dist < 32; dist <<= 1) {
        const float partner = simd_shuffle_xor(out_sum, dist);
        out_sum = (lane & dist) ? (partner - out_sum) : (out_sum + partner);
    }
    buf[tid] = out_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float other = buf[tid ^ 32];
    output[ulong(t) * geom.rows + row] = Out(((simd == 0) ? (out_sum + other) : (other - out_sum)) * 0.125f);
}
template [[host_name("vq_reduce_expert_rows_had64_f16")]] kernel void vq_reduce_expert_rows_had64_impl<half, float>(
    device const half*, device float*, constant VqGeometry&, uint2, uint, uint, uint);
template [[host_name("vq_reduce_expert_rows_had64_f16_bf16")]] kernel void vq_reduce_expert_rows_had64_impl<half, bfloat>(
    device const half*, device bfloat*, constant VqGeometry&, uint2, uint, uint, uint);
template [[host_name("vq_reduce_expert_rows_had64_f32")]] kernel void vq_reduce_expert_rows_had64_impl<float, float>(
    device const float*, device float*, constant VqGeometry&, uint2, uint, uint, uint);
template [[host_name("vq_reduce_expert_rows_had64_f32_bf16")]] kernel void
vq_reduce_expert_rows_had64_impl<float, bfloat>(device const float*, device bfloat*, constant VqGeometry&, uint2, uint,
                                                uint, uint);

// Branchless FP32 dot product of one 16-byte scale group (48 weights for VQ3D, 64 for VQ4D) using
// the pre-signed 256-entry constant codebook and 128-bit vectorized loads for both codes and x_rot.
inline float vq_group_dot_const(const device uchar* gc, const device float* xb, constant float4* lut) {
    const uint4 w4 = *reinterpret_cast<const device uint4*>(gc);
    const device packed_float4* x4 = reinterpret_cast<const device packed_float4*>(xb);
    float acc = 0.0f;
    if (VQ_DIM == 3) {
#pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            const uint word = w4[p];
            const float4 a0 = float4(x4[3u * p + 0u]);
            const float4 a1 = float4(x4[3u * p + 1u]);
            const float4 a2 = float4(x4[3u * p + 2u]);
            const float4 c0 = lut[word & 255u];
            const float4 c1 = lut[(word >> 8) & 255u];
            const float4 c2 = lut[(word >> 16) & 255u];
            const float4 c3 = lut[word >> 24];
            acc += fma(a0.x, c0.x, fma(a0.y, c0.y, a0.z * c0.z));
            acc += fma(a0.w, c1.x, fma(a1.x, c1.y, a1.y * c1.z));
            acc += fma(a1.z, c2.x, fma(a1.w, c2.y, a2.x * c2.z));
            acc += fma(a2.y, c3.x, fma(a2.z, c3.y, a2.w * c3.z));
        }
    } else {
#pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            const uint word = w4[p];
            acc += dot(float4(x4[4u * p + 0u]), lut[word & 255u]);
            acc += dot(float4(x4[4u * p + 1u]), lut[(word >> 8) & 255u]);
            acc += dot(float4(x4[4u * p + 2u]), lut[(word >> 16) & 255u]);
            acc += dot(float4(x4[4u * p + 3u]), lut[word >> 24]);
        }
    }
    return acc;
}

// Coalesced 4D tile-packed VQ MoE decode/small-batch gated projection:
// 512 threads = 4 k-slices x (Gate_64 + Up_64), fusing global_scale + H_64 + softcapped SiLU * up * route_weight.
// Uses pre-signed constant float4 LUT and vectorized float4 x_rot loads (zero inner-loop barriers).
template <typename Out>
kernel void vq_tiled_decode_gated_impl(device const float* x_rot [[buffer(0)]], device const uchar* values [[buffer(1)]],
                                       device const uchar* scales [[buffer(2)]],
                                       device const float* global_scale [[buffer(3)]],
                                       device const float* routes [[buffer(4)]], device Out* output [[buffer(5)]],
                                       constant VqGeometry& geom [[buffer(6)]], device atomic_int* error [[buffer(7)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint half_blocks = geom.rows / 128u;
    const uint pair = group.y;
    if (group.x >= half_blocks || pair >= geom.tokens * geom.top) return;

    threadgroup float red[3][128];
    threadgroup float had_buf[128];
    threadgroup float had_out[128];
    threadgroup uint expert_shared;
    threadgroup uint valid_flag;

    if (tid == 0u) {
        const float raw_id = routes[ulong(pair) * 2ul];
        const bool ok = valid_expert_id(raw_id, geom.experts);
        valid_flag = ok ? 1u : 0u;
        if (ok)
            expert_shared = uint(raw_id);
        else
            atomic_store_explicit(error, 2, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid_flag == 0u) return;

    const uint expert = expert_shared;
    const uint k_id = tid >> 7;
    const uint sub_tid = tid & 127u;
    const uint t = pair / geom.top;
    const uint blocks = geom.rows / 64u;
    const uint blk = 2u * group.x + (sub_tid >> 6);
    const uint r = sub_tid & 63u;
    const ulong blk_idx = ulong(expert) * blocks + blk;
    const device uchar* blk_vals = values + blk_idx * ulong(geom.n_groups) * 1024ul + r * 16ul;
    const device uchar* blk_scales = scales + blk_idx * ulong(geom.n_groups) * 64ul + r;
    const device float* xr = x_rot + ulong(t) * geom.k_pad;
    const uint g_elems = (VQ_DIM == 3) ? 48u : 64u;
    constant float4* lut = (VQ_DIM == 3) ? vq3d_lut_s : vq4d_lut_s;

    float acc = 0.0f;
    for (uint g = k_id; g < geom.n_groups; g += 4u) {
        const float d = vq_group_dot_const(blk_vals + ulong(g) * 1024ul, xr + ulong(g) * g_elems, lut);
        acc = fma(d, float(blk_scales[ulong(g) * 64ul]), acc);
    }
    if (k_id > 0u) red[k_id - 1u][sub_tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_id == 0u) {
        acc += red[0][sub_tid] + red[1][sub_tid] + red[2][sub_tid];
        float v = acc * global_scale[ulong(expert) * geom.rows + blk * 64u + r];
        for (uint dist = 1; dist < 32; dist <<= 1) {
            const float partner = simd_shuffle_xor(v, dist);
            v = (lane & dist) ? (partner - v) : (v + partner);
        }
        had_buf[sub_tid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k_id == 0u) {
        const float v = had_buf[sub_tid];
        const float other = had_buf[sub_tid ^ 32u];
        had_out[sub_tid] = ((sub_tid & 32u) == 0u ? (v + other) : (other - v)) * 0.125f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_id == 0u && sub_tid < 64u) {
        const float route_w = routes[ulong(pair) * 2ul + 1ul];
        const float g = had_out[sub_tid];
        const float u = had_out[sub_tid + 64u];
        const float gc = precise::tanh(g / geom.gate_cap) * geom.gate_cap;
        const float uc = precise::tanh(u / geom.up_cap) * geom.up_cap;
        const uint h = geom.rows / 2u;
        output[ulong(pair) * h + group.x * 64u + sub_tid] = Out((gc / (1.0f + precise::exp(-g))) * uc * route_w);
    }
}
template [[host_name("vq_tiled_decode_gated")]] kernel void vq_tiled_decode_gated_impl<float>(
    device const float*, device const uchar*, device const uchar*, device const float*, device const float*,
    device float*, constant VqGeometry&, device atomic_int*, uint2, uint, uint);
template [[host_name("vq_tiled_decode_gated_bf16")]] kernel void vq_tiled_decode_gated_impl<bfloat>(
    device const float*, device const uchar*, device const uchar*, device const float*, device const float*,
    device bfloat*, constant VqGeometry&, device atomic_int*, uint2, uint, uint);

// Coalesced 4D tile-packed VQ MoE decode/small-batch down projection:
// 512 threads = 8 slot workers x 64 rows, computing all routed experts in parallel + H_64 output Hadamard.
// Uses pre-signed constant float4 LUT and vectorized float4 x_rot loads (zero inner-loop barriers).
template <typename Out>
kernel void vq_tiled_decode_down_impl(device const float* x_rot [[buffer(0)]], device const uchar* values [[buffer(1)]],
                                      device const uchar* scales [[buffer(2)]],
                                      device const float* global_scale [[buffer(3)]],
                                      device const float* routes [[buffer(4)]], device Out* output [[buffer(5)]],
                                      constant VqGeometry& geom [[buffer(6)]], device atomic_int* error [[buffer(7)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint blocks = geom.rows / 64u;
    const uint blk = group.x, t = group.y;
    if (blk >= blocks || t >= geom.tokens) return;

    threadgroup float slot_sums[8][64];
    threadgroup float had_buf[64];
    threadgroup uint bad_flag;

    if (tid == 0u) bad_flag = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot_worker = tid >> 6;
    const uint r = tid & 63u;
    const uint g_elems = (VQ_DIM == 3) ? 48u : 64u;
    constant float4* lut = (VQ_DIM == 3) ? vq3d_lut_s : vq4d_lut_s;
    float out_sum = 0.0f;
    for (uint slot = slot_worker; slot < geom.top; slot += 8u) {
        const uint pair = t * geom.top + slot;
        const float raw_id = routes[ulong(pair) * 2ul];
        if (!valid_expert_id(raw_id, geom.experts)) {
            if (r == 0u) {
                atomic_store_explicit(error, 2, memory_order_relaxed);
                bad_flag = 1u;
            }
            break;
        }
        const uint expert = uint(raw_id);
        const ulong blk_idx = ulong(expert) * blocks + blk;
        const device uchar* blk_vals = values + blk_idx * ulong(geom.n_groups) * 1024ul + r * 16ul;
        const device uchar* blk_scales = scales + blk_idx * ulong(geom.n_groups) * 64ul + r;
        const device float* xr = x_rot + ulong(pair) * geom.k_pad;
        float acc = 0.0f;
        for (uint g = 0u; g < geom.n_groups; ++g) {
            const float d = vq_group_dot_const(blk_vals + ulong(g) * 1024ul, xr + ulong(g) * g_elems, lut);
            acc = fma(d, float(blk_scales[ulong(g) * 64ul]), acc);
        }
        out_sum += acc * global_scale[ulong(expert) * geom.rows + blk * 64u + r];
    }
    slot_sums[slot_worker][r] = out_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bad_flag != 0u) return;

    float total = 0.0f;
    if (slot_worker == 0u) {
        total = slot_sums[0][r] + slot_sums[1][r] + slot_sums[2][r] + slot_sums[3][r] + slot_sums[4][r] +
                slot_sums[5][r] + slot_sums[6][r] + slot_sums[7][r];
        for (uint dist = 1; dist < 32; dist <<= 1) {
            const float partner = simd_shuffle_xor(total, dist);
            total = (lane & dist) ? (partner - total) : (total + partner);
        }
        had_buf[r] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot_worker == 0u) {
        const float other = had_buf[r ^ 32u];
        output[ulong(t) * geom.rows + blk * 64u + r] = Out(((simd == 0u) ? (total + other) : (other - total)) * 0.125f);
    }
}
template [[host_name("vq_tiled_decode_down")]] kernel void vq_tiled_decode_down_impl<float>(
    device const float*, device const uchar*, device const uchar*, device const float*, device const float*,
    device float*, constant VqGeometry&, device atomic_int*, uint2, uint, uint, uint);
template [[host_name("vq_tiled_decode_down_bf16")]] kernel void vq_tiled_decode_down_impl<bfloat>(
    device const float*, device const uchar*, device const uchar*, device const float*, device const float*,
    device bfloat*, constant VqGeometry&, device atomic_int*, uint2, uint, uint, uint);

// Multi-token (1..4) VQ dot product of one 16-byte scale group: loads codes and LUT entries ONCE and shares
// them across COUNT colliding tokens/pairs in registers (no dynamic array spills).
template <uint COUNT>
inline void vq_group_dot_const_multi(uint4 w4, const device float* xb0, const device float* xb1,
                                     const device float* xb2, const device float* xb3, constant float4* lut,
                                     thread float& d0, thread float& d1, thread float& d2, thread float& d3) {
    const device packed_float4* x0 = reinterpret_cast<const device packed_float4*>(xb0);
    const device packed_float4* x1 = reinterpret_cast<const device packed_float4*>(xb1);
    const device packed_float4* x2 = reinterpret_cast<const device packed_float4*>(xb2);
    const device packed_float4* x3 = reinterpret_cast<const device packed_float4*>(xb3);
    d0 = 0.0f;
    d1 = 0.0f;
    d2 = 0.0f;
    d3 = 0.0f;
    if (VQ_DIM == 3) {
#pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            const uint word = w4[p];
            const float4 c0 = lut[word & 255u];
            const float4 c1 = lut[(word >> 8) & 255u];
            const float4 c2 = lut[(word >> 16) & 255u];
            const float4 c3 = lut[word >> 24];
            {
                const float4 a0 = float4(x0[3u * p + 0u]), a1 = float4(x0[3u * p + 1u]), a2 = float4(x0[3u * p + 2u]);
                d0 += fma(a0.x, c0.x, fma(a0.y, c0.y, a0.z * c0.z)) + fma(a0.w, c1.x, fma(a1.x, c1.y, a1.y * c1.z)) +
                      fma(a1.z, c2.x, fma(a1.w, c2.y, a2.x * c2.z)) + fma(a2.y, c3.x, fma(a2.z, c3.y, a2.w * c3.z));
            }
            if (COUNT >= 2u) {
                const float4 a0 = float4(x1[3u * p + 0u]), a1 = float4(x1[3u * p + 1u]), a2 = float4(x1[3u * p + 2u]);
                d1 += fma(a0.x, c0.x, fma(a0.y, c0.y, a0.z * c0.z)) + fma(a0.w, c1.x, fma(a1.x, c1.y, a1.y * c1.z)) +
                      fma(a1.z, c2.x, fma(a1.w, c2.y, a2.x * c2.z)) + fma(a2.y, c3.x, fma(a2.z, c3.y, a2.w * c3.z));
            }
            if (COUNT >= 3u) {
                const float4 a0 = float4(x2[3u * p + 0u]), a1 = float4(x2[3u * p + 1u]), a2 = float4(x2[3u * p + 2u]);
                d2 += fma(a0.x, c0.x, fma(a0.y, c0.y, a0.z * c0.z)) + fma(a0.w, c1.x, fma(a1.x, c1.y, a1.y * c1.z)) +
                      fma(a1.z, c2.x, fma(a1.w, c2.y, a2.x * c2.z)) + fma(a2.y, c3.x, fma(a2.z, c3.y, a2.w * c3.z));
            }
            if (COUNT >= 4u) {
                const float4 a0 = float4(x3[3u * p + 0u]), a1 = float4(x3[3u * p + 1u]), a2 = float4(x3[3u * p + 2u]);
                d3 += fma(a0.x, c0.x, fma(a0.y, c0.y, a0.z * c0.z)) + fma(a0.w, c1.x, fma(a1.x, c1.y, a1.y * c1.z)) +
                      fma(a1.z, c2.x, fma(a1.w, c2.y, a2.x * c2.z)) + fma(a2.y, c3.x, fma(a2.z, c3.y, a2.w * c3.z));
            }
        }
    } else {
#pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
            const uint word = w4[p];
            const float4 c0 = lut[word & 255u];
            const float4 c1 = lut[(word >> 8) & 255u];
            const float4 c2 = lut[(word >> 16) & 255u];
            const float4 c3 = lut[word >> 24];
            d0 += dot(float4(x0[4u * p + 0u]), c0) + dot(float4(x0[4u * p + 1u]), c1) +
                  dot(float4(x0[4u * p + 2u]), c2) + dot(float4(x0[4u * p + 3u]), c3);
            if (COUNT >= 2u)
                d1 += dot(float4(x1[4u * p + 0u]), c0) + dot(float4(x1[4u * p + 1u]), c1) +
                      dot(float4(x1[4u * p + 2u]), c2) + dot(float4(x1[4u * p + 3u]), c3);
            if (COUNT >= 3u)
                d2 += dot(float4(x2[4u * p + 0u]), c0) + dot(float4(x2[4u * p + 1u]), c1) +
                      dot(float4(x2[4u * p + 2u]), c2) + dot(float4(x2[4u * p + 3u]), c3);
            if (COUNT >= 4u)
                d3 += dot(float4(x3[4u * p + 0u]), c0) + dot(float4(x3[4u * p + 1u]), c1) +
                      dot(float4(x3[4u * p + 2u]), c2) + dot(float4(x3[4u * p + 3u]), c3);
        }
    }
}

// Expert-grouped small-batch (verify) VQ MoE gated projection (tile_size <= 4):
// reads each active expert's codes/scales once across colliding tokens in the verify block.
// Supports 128, 256, or 512 threads (1, 2, or 4 k-slices x 128 rows) so devices with lower
// maxTotalThreadsPerThreadgroup still execute the verify path.
template <typename Out>
kernel void vq_tiled_verify_gated_impl(device const float* x_rot [[buffer(0)]], device const uchar* values [[buffer(1)]],
                                       device const uchar* scales [[buffer(2)]],
                                       device const float* global_scale [[buffer(3)]],
                                       device const uint* work [[buffer(4)]], device const float* routes [[buffer(5)]],
                                       device Out* output [[buffer(6)]], constant VqGeometry& geom [[buffer(7)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint2 tg_size [[threads_per_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint half_blocks = geom.rows / 128u;
    const uint pairs = geom.tokens * geom.top;
    const device uint* tiles = work + pairs;
    if (group.x >= half_blocks || group.y >= tiles[0]) return;

    const uint expert = tiles[1u + 3u * group.y + 0u];
    const uint start = tiles[1u + 3u * group.y + 1u];
    const uint count = tiles[1u + 3u * group.y + 2u] - start;
    const uint p0 = work[start];
    const uint p1 = count >= 2u ? work[start + 1u] : p0;
    const uint p2 = count >= 3u ? work[start + 2u] : p0;
    const uint p3 = count >= 4u ? work[start + 3u] : p0;

    threadgroup float red[3][128];
    threadgroup float had_buf[128];
    threadgroup float had_out[128];

    const uint k_slices = tg_size.x >> 7;
    const uint k_id = tid >> 7;
    const uint sub_tid = tid & 127u;
    const uint blocks = geom.rows / 64u;
    const uint blk = 2u * group.x + (sub_tid >> 6);
    const uint r = sub_tid & 63u;
    const ulong blk_idx = ulong(expert) * blocks + blk;
    const device uchar* blk_vals = values + blk_idx * ulong(geom.n_groups) * 1024ul + r * 16ul;
    const device uchar* blk_scales = scales + blk_idx * ulong(geom.n_groups) * 64ul + r;
    const device float* x0 = x_rot + ulong(p0 / geom.top) * geom.k_pad;
    const device float* x1 = x_rot + ulong(p1 / geom.top) * geom.k_pad;
    const device float* x2 = x_rot + ulong(p2 / geom.top) * geom.k_pad;
    const device float* x3 = x_rot + ulong(p3 / geom.top) * geom.k_pad;
    const uint g_elems = (VQ_DIM == 3) ? 48u : 64u;
    constant float4* lut = (VQ_DIM == 3) ? vq3d_lut_s : vq4d_lut_s;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (count == 1u) {
        for (uint g = k_id; g < geom.n_groups; g += k_slices) {
            const float d = vq_group_dot_const(blk_vals + ulong(g) * 1024ul, x0 + ulong(g) * g_elems, lut);
            a0 = fma(d, float(blk_scales[ulong(g) * 64ul]), a0);
        }
    } else if (count == 2u) {
        for (uint g = k_id; g < geom.n_groups; g += k_slices) {
            const uint4 w4 = *reinterpret_cast<const device uint4*>(blk_vals + ulong(g) * 1024ul);
            const float sc = float(blk_scales[ulong(g) * 64ul]);
            const ulong off = ulong(g) * g_elems;
            float d0, d1, d2, d3;
            vq_group_dot_const_multi<2u>(w4, x0 + off, x1 + off, x2 + off, x3 + off, lut, d0, d1, d2, d3);
            a0 = fma(d0, sc, a0);
            a1 = fma(d1, sc, a1);
        }
    } else if (count == 3u) {
        for (uint g = k_id; g < geom.n_groups; g += k_slices) {
            const uint4 w4 = *reinterpret_cast<const device uint4*>(blk_vals + ulong(g) * 1024ul);
            const float sc = float(blk_scales[ulong(g) * 64ul]);
            const ulong off = ulong(g) * g_elems;
            float d0, d1, d2, d3;
            vq_group_dot_const_multi<3u>(w4, x0 + off, x1 + off, x2 + off, x3 + off, lut, d0, d1, d2, d3);
            a0 = fma(d0, sc, a0);
            a1 = fma(d1, sc, a1);
            a2 = fma(d2, sc, a2);
        }
    } else {
        for (uint g = k_id; g < geom.n_groups; g += k_slices) {
            const uint4 w4 = *reinterpret_cast<const device uint4*>(blk_vals + ulong(g) * 1024ul);
            const float sc = float(blk_scales[ulong(g) * 64ul]);
            const ulong off = ulong(g) * g_elems;
            float d0, d1, d2, d3;
            vq_group_dot_const_multi<4u>(w4, x0 + off, x1 + off, x2 + off, x3 + off, lut, d0, d1, d2, d3);
            a0 = fma(d0, sc, a0);
            a1 = fma(d1, sc, a1);
            a2 = fma(d2, sc, a2);
            a3 = fma(d3, sc, a3);
        }
    }

    const float gs = global_scale[ulong(expert) * geom.rows + blk * 64u + r];
    const uint h = geom.rows / 2u;
    for (uint m = 0u; m < count; ++m) {
        const float acc_m = (m == 0u) ? a0 : (m == 1u) ? a1 : (m == 2u) ? a2 : a3;
        const uint pm = (m == 0u) ? p0 : (m == 1u) ? p1 : (m == 2u) ? p2 : p3;
        if (k_id > 0u) red[k_id - 1u][sub_tid] = acc_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_id == 0u) {
            float sum = acc_m;
            for (uint k = 1u; k < k_slices; ++k) sum += red[k - 1u][sub_tid];
            float v = sum * gs;
            for (uint dist = 1; dist < 32; dist <<= 1) {
                const float partner = simd_shuffle_xor(v, dist);
                v = (lane & dist) ? (partner - v) : (v + partner);
            }
            had_buf[sub_tid] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_id == 0u) {
            const float v = had_buf[sub_tid];
            const float other = had_buf[sub_tid ^ 32u];
            had_out[sub_tid] = ((sub_tid & 32u) == 0u ? (v + other) : (other - v)) * 0.125f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_id == 0u && sub_tid < 64u) {
            const float route_w = routes[ulong(pm) * 2ul + 1ul];
            const float g = had_out[sub_tid];
            const float u = had_out[sub_tid + 64u];
            const float gc = precise::tanh(g / geom.gate_cap) * geom.gate_cap;
            const float uc = precise::tanh(u / geom.up_cap) * geom.up_cap;
            output[ulong(pm) * h + group.x * 64u + sub_tid] = Out((gc / (1.0f + precise::exp(-g))) * uc * route_w);
        }
    }
}
template [[host_name("vq_tiled_verify_gated")]] kernel void vq_tiled_verify_gated_impl<float>(
    device const float*, device const uchar*, device const uchar*, device const float*, device const uint*,
    device const float*, device float*, constant VqGeometry&, uint2, uint, uint2, uint);
template [[host_name("vq_tiled_verify_gated_bf16")]] kernel void vq_tiled_verify_gated_impl<bfloat>(
    device const float*, device const uchar*, device const uchar*, device const float*, device const uint*,
    device const float*, device bfloat*, constant VqGeometry&, uint2, uint, uint2, uint);

// Expert-grouped small-batch (verify) VQ MoE down projection (tile_size <= 4):
// 64, 128, or 256 threads (1, 2, or 4 k-slices x 64 rows), writes global-scaled FP32 pair partials for
// vq_reduce_expert_rows_had64_f32.
kernel void vq_tiled_verify_down(device const float* x_rot [[buffer(0)]], device const uchar* values [[buffer(1)]],
                                 device const uchar* scales [[buffer(2)]],
                                 device const float* global_scale [[buffer(3)]], device const uint* work [[buffer(4)]],
                                 device float* pair_out [[buffer(5)]], constant VqGeometry& geom [[buffer(6)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 tg_size [[threads_per_threadgroup]]) {
    const uint blocks = geom.rows / 64u;
    const uint pairs = geom.tokens * geom.top;
    const device uint* tiles = work + pairs;
    if (group.x >= blocks || group.y >= tiles[0]) return;

    const uint expert = tiles[1u + 3u * group.y + 0u];
    const uint start = tiles[1u + 3u * group.y + 1u];
    const uint count = tiles[1u + 3u * group.y + 2u] - start;
    const uint p0 = work[start];
    const uint p1 = count >= 2u ? work[start + 1u] : p0;
    const uint p2 = count >= 3u ? work[start + 2u] : p0;
    const uint p3 = count >= 4u ? work[start + 3u] : p0;

    threadgroup float red[3][64];

    const uint k_slices = tg_size.x >> 6;
    const uint k_id = tid >> 6;
    const uint r = tid & 63u;
    const uint blk = group.x;
    const ulong blk_idx = ulong(expert) * blocks + blk;
    const device uchar* blk_vals = values + blk_idx * ulong(geom.n_groups) * 1024ul + r * 16ul;
    const device uchar* blk_scales = scales + blk_idx * ulong(geom.n_groups) * 64ul + r;
    const device float* x0 = x_rot + ulong(p0) * geom.k_pad;
    const device float* x1 = x_rot + ulong(p1) * geom.k_pad;
    const device float* x2 = x_rot + ulong(p2) * geom.k_pad;
    const device float* x3 = x_rot + ulong(p3) * geom.k_pad;
    const uint g_elems = (VQ_DIM == 3) ? 48u : 64u;
    constant float4* lut = (VQ_DIM == 3) ? vq3d_lut_s : vq4d_lut_s;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (count == 1u) {
        for (uint g = k_id; g < geom.n_groups; g += k_slices) {
            const float d = vq_group_dot_const(blk_vals + ulong(g) * 1024ul, x0 + ulong(g) * g_elems, lut);
            a0 = fma(d, float(blk_scales[ulong(g) * 64ul]), a0);
        }
    } else if (count == 2u) {
        for (uint g = k_id; g < geom.n_groups; g += k_slices) {
            const uint4 w4 = *reinterpret_cast<const device uint4*>(blk_vals + ulong(g) * 1024ul);
            const float sc = float(blk_scales[ulong(g) * 64ul]);
            const ulong off = ulong(g) * g_elems;
            float d0, d1, d2, d3;
            vq_group_dot_const_multi<2u>(w4, x0 + off, x1 + off, x2 + off, x3 + off, lut, d0, d1, d2, d3);
            a0 = fma(d0, sc, a0);
            a1 = fma(d1, sc, a1);
        }
    } else if (count == 3u) {
        for (uint g = k_id; g < geom.n_groups; g += k_slices) {
            const uint4 w4 = *reinterpret_cast<const device uint4*>(blk_vals + ulong(g) * 1024ul);
            const float sc = float(blk_scales[ulong(g) * 64ul]);
            const ulong off = ulong(g) * g_elems;
            float d0, d1, d2, d3;
            vq_group_dot_const_multi<3u>(w4, x0 + off, x1 + off, x2 + off, x3 + off, lut, d0, d1, d2, d3);
            a0 = fma(d0, sc, a0);
            a1 = fma(d1, sc, a1);
            a2 = fma(d2, sc, a2);
        }
    } else {
        for (uint g = k_id; g < geom.n_groups; g += k_slices) {
            const uint4 w4 = *reinterpret_cast<const device uint4*>(blk_vals + ulong(g) * 1024ul);
            const float sc = float(blk_scales[ulong(g) * 64ul]);
            const ulong off = ulong(g) * g_elems;
            float d0, d1, d2, d3;
            vq_group_dot_const_multi<4u>(w4, x0 + off, x1 + off, x2 + off, x3 + off, lut, d0, d1, d2, d3);
            a0 = fma(d0, sc, a0);
            a1 = fma(d1, sc, a1);
            a2 = fma(d2, sc, a2);
            a3 = fma(d3, sc, a3);
        }
    }

    const float gs = global_scale[ulong(expert) * geom.rows + blk * 64u + r];
    const uint row = blk * 64u + r;
    for (uint m = 0u; m < count; ++m) {
        const float acc_m = (m == 0u) ? a0 : (m == 1u) ? a1 : (m == 2u) ? a2 : a3;
        const uint pm = (m == 0u) ? p0 : (m == 1u) ? p1 : (m == 2u) ? p2 : p3;
        if (k_id > 0u) red[k_id - 1u][r] = acc_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_id == 0u) {
            float sum = acc_m;
            for (uint k = 1u; k < k_slices; ++k) sum += red[k - 1u][r];
            pair_out[ulong(pm) * geom.rows + row] = sum * gs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// -----------------------------------------------------------------------------
// Hadamard-rotated VQ3D / VQ4D KV-cache quantization and relative attention
// (head_dim == 128, F16 or F32 per-group scales).
// -----------------------------------------------------------------------------


inline void write_vq_kv_scale(device uchar* scales, uint f16_scales, ulong index, float value) {
    if (f16_scales != 0u)
        reinterpret_cast<device half*>(scales)[index] = half(value);
    else
        reinterpret_cast<device float*>(scales)[index] = value;
}


// Quantizes 1 or 4 key heads per threadgroup (32 or 128 threads) for one token, optionally fusing L2_CLIP (mode 1)
// or RMS_NORM (mode 2) before H_128 and VQ3D/VQ4D codebook search.
template <typename In>
kernel void quantize_cache_vq_impl(device const In* input [[buffer(0)]],
                                   device const int* positions [[buffer(1)]],
                                   device uchar* cache [[buffer(2)]],
                                   device uchar* scales [[buffer(3)]],
                                   constant VqKvQuantGeometry& geom [[buffer(4)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint simd_id [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 lut[128];
    threadgroup float half_norm2[128];
    threadgroup float rot[4][136];
    const uint tg_threads = geom.heads_per_tg * 32u;
    for (uint idx = tid; idx < 128u; idx += tg_threads) {
        const float4 c_init = (VQ_DIM == 3u) ? vq3d_lut[idx] : vq4d_lut[idx];
        lut[idx] = c_init;
        half_norm2[idx] = 0.5f * ((VQ_DIM == 3u) ? (c_init.x * c_init.x + c_init.y * c_init.y + c_init.z * c_init.z)
                                                 : dot(c_init, c_init));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint head = group.x * geom.heads_per_tg + simd_id;
    const uint token = group.y;
    if (head >= geom.key_heads || token >= geom.tokens) return;
    const int pos = positions[token];
    if (pos < 0 || uint(pos) >= geom.capacity) return;
    const ulong row = ulong(pos);

    const ulong base = ulong(token) * (geom.key_heads * 128u) + ulong(head) * 128u + lane * 4u;
    float v[4];
    for (uint i = 0u; i < 4u; ++i) v[i] = float(input[base + i]);
    if (geom.norm_mode != 0u) {
        const float total_sq = simd_sum(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
        float factor = 1.0f;
        if (geom.norm_mode == 1u) {
            const float norm = sqrt(total_sq);
            if (norm > geom.norm_param) factor = geom.norm_param / norm;
        } else {
            factor = precise::rsqrt(total_sq / 128.0f + geom.norm_param);
        }
        for (uint i = 0u; i < 4u; ++i) v[i] *= factor;
    }
    hadamard128_simd(v, lane);

    if (VQ_DIM == 4u) {
        // 2 groups of 64 dims = 16 lanes per group.
        float ww = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        ww += simd_shuffle_xor(ww, 8u);
        ww += simd_shuffle_xor(ww, 4u);
        ww += simd_shuffle_xor(ww, 2u);
        ww += simd_shuffle_xor(ww, 1u);
        const float inv_rms = rsqrt(max(ww / 64.0f, 1e-12f));
        const float4 x = float4(v[0], v[1], v[2], v[3]) * inv_rms;
        float best_score = 1e30f, best_dot = 0.0f;
        uint best_idx = 0u;
        for (uint j = 0u; j < 128u; ++j) {
            const float d = dot(x, lut[j]);
            const float score = half_norm2[j] - fabs(d);
            if (score < best_score) {
                best_score = score;
                best_idx = j;
                best_dot = d;
            }
        }
        cache[row * (geom.key_heads * 32u) + ulong(head) * 32u + lane] =
            uchar(best_idx | (best_dot < 0.0f ? 0x80u : 0x00u));
        const float4 chosen = lut[best_idx];
        float qq = dot(chosen, chosen);
        qq += simd_shuffle_xor(qq, 8u);
        qq += simd_shuffle_xor(qq, 4u);
        qq += simd_shuffle_xor(qq, 2u);
        qq += simd_shuffle_xor(qq, 1u);
        if ((lane & 15u) == 0u) {
            const float sc = (ww > 1e-24f && qq > 1e-12f) ? sqrt(ww / qq) : 0.0f;
            write_vq_kv_scale(scales, geom.f16_scales, row * (geom.key_heads * 2u) + ulong(head) * 2u + (lane >> 4),
                              sc);
        }
        return;
    }

    // VQ3D: 2 groups of 66 dims (22 codes each, 4 trailing zeros).
    for (uint i = 0u; i < 4u; ++i) rot[simd_id][lane * 4u + i] = v[i];
    if (lane < 4u) rot[simd_id][128u + lane] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float ww0 = 0.0f, ww1 = 0.0f;
    for (uint idx = lane; idx < 66u; idx += 32u) {
        const float a = rot[simd_id][idx];
        const float b = rot[simd_id][66u + idx];
        ww0 += a * a;
        ww1 += b * b;
    }
    ww0 = simd_sum(ww0);
    ww1 = simd_sum(ww1);
    const float inv_rms0 = rsqrt(max(ww0 / 66.0f, 1e-12f));
    const float inv_rms1 = rsqrt(max(ww1 / 66.0f, 1e-12f));
    device uchar* dst_codes = cache + row * (geom.key_heads * 44u) + ulong(head) * 44u;

    float qq0 = 0.0f, qq1 = 0.0f;
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint c_idx = pass == 0u ? lane : (32u + lane);
        if (c_idx >= 44u) continue;
        const bool g0 = c_idx < 22u;
        const float inv_rms = g0 ? inv_rms0 : inv_rms1;
        const float3 x = float3(rot[simd_id][c_idx * 3u], rot[simd_id][c_idx * 3u + 1u],
                                rot[simd_id][c_idx * 3u + 2u]) *
                         inv_rms;
        float best_score = 1e30f, best_dot = 0.0f;
        uint best_idx = 0u;
        for (uint j = 0u; j < 128u; ++j) {
            const float4 c = lut[j];
            const float d = x.x * c.x + x.y * c.y + x.z * c.z;
            const float score = half_norm2[j] - fabs(d);
            if (score < best_score) {
                best_score = score;
                best_idx = j;
                best_dot = d;
            }
        }
        dst_codes[c_idx] = uchar(best_idx | (best_dot < 0.0f ? 0x80u : 0x00u));
        const float4 chosen = lut[best_idx];
        const float q2 = chosen.x * chosen.x + chosen.y * chosen.y + chosen.z * chosen.z;
        if (g0)
            qq0 += q2;
        else
            qq1 += q2;
    }
    qq0 = simd_sum(qq0);
    qq1 = simd_sum(qq1);
    if (lane == 0u) {
        const ulong sc_base = row * (geom.key_heads * 2u) + ulong(head) * 2u;
        write_vq_kv_scale(scales, geom.f16_scales, sc_base, (ww0 > 1e-24f && qq0 > 1e-12f) ? sqrt(ww0 / qq0) : 0.0f);
        write_vq_kv_scale(scales, geom.f16_scales, sc_base + 1u,
                          (ww1 > 1e-24f && qq1 > 1e-12f) ? sqrt(ww1 / qq1) : 0.0f);
    }
}
template [[host_name("quantize_cache_vq")]] kernel void quantize_cache_vq_impl<float>(
    device const float*, device const int*, device uchar*, device uchar*, constant VqKvQuantGeometry&, uint2, uint, uint,
    uint);
template [[host_name("quantize_cache_vq_bf16")]] kernel void quantize_cache_vq_impl<bfloat>(
    device const bfloat*, device const int*, device uchar*, device uchar*, constant VqKvQuantGeometry&, uint2, uint, uint,
    uint);


inline void load_vq_kv_row(device const uchar* cache, device const uchar* scales, uint f16_scales, uint key_heads,
                           uint key_head, ulong row, uint lane, threadgroup float* vq3_row, thread float (&values)[4]) {
    const ulong sc_base = row * (key_heads * 2u) + ulong(key_head) * 2u;
    const float s0 = load_scale(scales, f16_scales, sc_base);
    const float s1 = load_scale(scales, f16_scales, sc_base + 1u);
    if (VQ_DIM == 4u) {
        const uchar code = cache[row * (key_heads * 32u) + ulong(key_head) * 32u + lane];
        const float4 c = vq4d_lut_s[code] * (lane < 16u ? s0 : s1);
        values[0] = c.x;
        values[1] = c.y;
        values[2] = c.z;
        values[3] = c.w;
        return;
    }
    device const uchar* row_codes = cache + row * (key_heads * 44u) + ulong(key_head) * 44u;
    {
        const uchar code = row_codes[lane];
        const float4 c = vq3d_lut_s[code] * (lane < 22u ? s0 : s1);
        vq3_row[lane * 3u] = c.x;
        vq3_row[lane * 3u + 1u] = c.y;
        vq3_row[lane * 3u + 2u] = c.z;
    }
    if (lane < 12u) {
        const uint c_idx = 32u + lane;
        const uchar code = row_codes[c_idx];
        const float4 c = vq3d_lut_s[code] * s1;
        vq3_row[c_idx * 3u] = c.x;
        vq3_row[c_idx * 3u + 1u] = c.y;
        vq3_row[c_idx * 3u + 2u] = c.z;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 4u; ++i) values[i] = vq3_row[lane * 4u + i];
}

// One threadgroup (8 simdgroups = 256 threads) per (token, head) for VQ3D/VQ4D KV caches (width == 128).
template <typename T>
kernel void relative_attention_vq_d128_impl(device const T* query [[buffer(0)]],
                                            device const uchar* key [[buffer(1)]],
                                            device const uchar* value [[buffer(2)]],
                                            device const T* relative [[buffer(3)]],
                                            device const T* sink [[buffer(4)]],
                                            device const T* gate [[buffer(5)]],
                                            device const int* positions [[buffer(6)]],
                                            device T* output [[buffer(7)]],
                                            constant VqRelativeAttentionGeometry& geom [[buffer(8)]],
                                            device const uchar* key_scales [[buffer(9)]],
                                            device const uchar* value_scales [[buffer(10)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint simd_id [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint WARPS = 8u;
    threadgroup float peaks[WARPS], totals[WARPS], warp_scales[WARPS], partial[WARPS][128];
    threadgroup float vq3_buf[WARPS][136];
    const uint token = group.x, head = group.y;
    const uint key_head = head / (geom.heads / geom.key_heads);
    const uint raw_pos = geom.has_positions != 0u ? uint(positions[token]) : (geom.start + token);
    const uint position = geom.ring_mode != 0u ? raw_pos : min(raw_pos, geom.capacity - 1u);
    const uint first = (geom.window != 0u && position + 1u > geom.window) ? (position + 1u - geom.window) : 0u;
    const float tau = geom.log_floor > 0.0f
                          ? (1.0f + geom.log_alpha * log(max(1.0f, float(position + 1u) / geom.log_floor)))
                          : 1.0f;
    const float scale = rsqrt(128.0f);

    const ulong q_base = (ulong(token) * geom.heads + head) * 128u + lane * 4u;
    float q[4], acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = 0u; i < 4u; ++i) q[i] = float(query[q_base + i]) * scale;
    hadamard128_simd(q, lane);

    const ulong rel_base = (ulong(token) * geom.heads + head) * geom.extent;
    float peak = -1e30f, total = 0.0f;
    for (uint k = first + simd_id; k <= position; k += WARPS) {
        const ulong row = ulong(geom.ring_mode != 0u ? (k % geom.capacity) : k);
        float kv[4];
        load_vq_kv_row(key, key_scales, geom.f16_scales, geom.key_heads, key_head, row, lane, vq3_buf[simd_id], kv);
        float logit = simd_sum(q[0] * kv[0] + q[1] * kv[1] + q[2] * kv[2] + q[3] * kv[3]);
        const uint dist = position - k;
        if (dist < geom.extent) logit += float(relative[rel_base + dist]);
        logit *= tau;
        const float next = max(peak, logit);
        const float decay = exp(peak - next), weight = exp(logit - next);
        total = total * decay + weight;
        load_vq_kv_row(value, value_scales, geom.f16_scales, geom.key_heads, key_head, row, lane, vq3_buf[simd_id], kv);
        for (uint i = 0u; i < 4u; ++i) acc[i] = acc[i] * decay + weight * kv[i];
        peak = next;
    }
    if (lane == 0u) {
        peaks[simd_id] = peak;
        totals[simd_id] = total;
    }
    for (uint i = 0u; i < 4u; ++i) partial[simd_id][lane * 4u + i] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && lane == 0u) {
        const float sk = float(sink[ulong(token) * geom.heads + head]);
        float combined = sk;
        for (uint w = 0u; w < WARPS; ++w)
            if (totals[w] > 0.0f) combined = max(combined, peaks[w]);
        float denom = exp(sk - combined);
        for (uint w = 0u; w < WARPS; ++w) {
            const float s = totals[w] > 0.0f ? exp(peaks[w] - combined) : 0.0f;
            warp_scales[w] = s;
            denom += totals[w] * s;
        }
        const float inv_denom = 1.0f / denom;
        for (uint w = 0u; w < WARPS; ++w) warp_scales[w] *= inv_denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint w = 0u; w < WARPS; ++w) {
            const float ws = warp_scales[w];
            for (uint i = 0u; i < 4u; ++i) sum[i] = fma(partial[w][lane * 4u + i], ws, sum[i]);
        }
        hadamard128_simd(sum, lane);
        const ulong out_base = (ulong(token) * geom.heads + head) * 128u + lane * 4u;
        for (uint i = 0u; i < 4u; ++i) {
            const float g = float(gate[out_base + i]);
            output[out_base + i] = T(sum[i] / (1.0f + exp(-g)));
        }
    }
}
template [[host_name("relative_attention_vq_d128")]] kernel void relative_attention_vq_d128_impl<float>(
    device const float*, device const uchar*, device const uchar*, device const float*, device const float*,
    device const float*, device const int*, device float*, constant VqRelativeAttentionGeometry&, device const uchar*,
    device const uchar*, uint2, uint, uint);
template [[host_name("relative_attention_vq_d128_bf16")]] kernel void relative_attention_vq_d128_impl<bfloat>(
    device const bfloat*, device const uchar*, device const uchar*, device const bfloat*, device const bfloat*,
    device const bfloat*, device const int*, device bfloat*, constant VqRelativeAttentionGeometry&, device const uchar*,
    device const uchar*, uint2, uint, uint);

inline void reduce_vq_split_warps(threadgroup float (&peaks)[4], threadgroup float (&totals)[4],
                                  threadgroup float (&warp_scales)[4], threadgroup float (&partial)[4][128],
                                  device float* dst, uint tid, uint simd_id, uint lane) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u && lane == 0u) {
        float combined = -1e30f;
        for (uint w = 0u; w < 4u; ++w)
            if (totals[w] > 0.0f) combined = max(combined, peaks[w]);
        float denom = 0.0f;
        for (uint w = 0u; w < 4u; ++w) {
            const float s = totals[w] > 0.0f ? exp2(peaks[w] - combined) : 0.0f;
            warp_scales[w] = s;
            denom += totals[w] * s;
        }
        dst[0] = combined * LN2;
        dst[1] = denom;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint w = 0u; w < 4u; ++w) sum = fma(partial[w][tid], warp_scales[w], sum);
    dst[2u + tid] = sum;
}

// 16-way split-KV GQA decode for VQ3D/VQ4D KV caches (4 simdgroups = 128 threads per (part, key_head, token)).
template <typename Q>
kernel void relative_attention_vq_d128_split_impl(device const Q* query [[buffer(0)]],
                                                  device const uchar* key [[buffer(1)]],
                                                  device const uchar* value [[buffer(2)]],
                                                  device const Q* relative [[buffer(3)]],
                                                  device const int* positions [[buffer(4)]],
                                                  device float* partials [[buffer(5)]],
                                                  constant VqRelativeAttentionGeometry& geom [[buffer(6)]],
                                                  device const uchar* key_scales [[buffer(7)]],
                                                  device const uchar* value_scales [[buffer(8)]],
                                                  uint3 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]],
                                                  uint simd_id [[simdgroup_index_in_threadgroup]],
                                                  uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint WARPS = 4u, PARTS = REL_SPLIT_PARTS, STRIDE = REL_SPLIT_STRIDE;
    threadgroup float peaks[WARPS], totals[WARPS], warp_scales[WARPS], partial[WARPS][128];
    const uint part = group.x, key_head = group.y, token = group.z;
    const uint gqa = geom.heads / geom.key_heads;
    const uint head_base = key_head * gqa;
    const uint raw_pos = geom.has_positions != 0u ? uint(positions[token]) : (geom.start + token);
    const uint position = geom.ring_mode != 0u ? raw_pos : min(raw_pos, geom.capacity - 1u);
    const uint first = (geom.window != 0u && position + 1u > geom.window) ? (position + 1u - geom.window) : 0u;
    const uint total_keys = position - first + 1u;
    const uint chunk = (total_keys + PARTS - 1u) / PARTS;
    const uint k_begin = first + part * chunk;
    const uint k_end = min(position + 1u, k_begin + chunk);
    if (k_begin >= k_end) {
        if (tid < gqa) {
            device float* dst = partials + ((ulong(token) * geom.heads + head_base + tid) * PARTS + part) * STRIDE;
            dst[0] = -1e30f;
            dst[1] = 0.0f;
        }
        return;
    }

    const float tau = geom.log_floor > 0.0f
                          ? (1.0f + geom.log_alpha * log(max(1.0f, float(position + 1u) / geom.log_floor)))
                          : 1.0f;
    const float tau_log2e = tau * LOG2E;
    const float scale = rsqrt(128.0f) * tau_log2e;
    float peak[4], total[4];

    if (VQ_DIM == 3u) {
        // Compute H_128(Q) once in parallel across warps into shared q_rot[4][132] (2 KB) so all 4 warps share Q
        // with zero per-warp Q registers, zero inner-loop barriers, and hardware exp2().
        threadgroup float q_rot[4][132];
        if (simd_id < gqa) {
            const ulong q_base = (ulong(token) * geom.heads + head_base + simd_id) * 128u + lane * 4u;
            float q_tmp[4];
            for (uint i = 0u; i < 4u; ++i) q_tmp[i] = float(query[q_base + i]) * scale;
            hadamard128_simd(q_tmp, lane);
            for (uint i = 0u; i < 4u; ++i) q_rot[simd_id][lane * 4u + i] = q_tmp[i];
            if (lane < 4u) q_rot[simd_id][128u + lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float3 acc_a[4], acc_b[4];
        for (uint g = 0u; g < gqa; ++g) {
            acc_a[g] = float3(0.0f);
            acc_b[g] = float3(0.0f);
            peak[g] = -1e30f;
            total[g] = 0.0f;
        }

        const uint b_off = (32u + lane) * 3u;
        for (uint k = k_begin + simd_id; k < k_end; k += WARPS) {
            const ulong row = ulong(geom.ring_mode != 0u ? (k % geom.capacity) : k);
            const ulong sc_base = row * (geom.key_heads * 2u) + ulong(key_head) * 2u;
            const float ks0 = load_scale(key_scales, geom.f16_scales, sc_base);
            const float ks1 = load_scale(key_scales, geom.f16_scales, sc_base + 1u);
            const float vs0 = load_scale(value_scales, geom.f16_scales, sc_base);
            const float vs1 = load_scale(value_scales, geom.f16_scales, sc_base + 1u);
            const ulong code_base = row * (geom.key_heads * 44u) + ulong(key_head) * 44u;
            device const uchar* k_codes = key + code_base;
            device const uchar* v_codes = value + code_base;
            const float3 ka = float3(vq3d_lut_h[k_codes[lane]].xyz) * (lane < 22u ? ks0 : ks1);
            const float3 kb = lane < 11u ? (float3(vq3d_lut_h[k_codes[32u + lane]].xyz) * ks1) : float3(0.0f);
            const float3 va = float3(vq3d_lut_h[v_codes[lane]].xyz) * (lane < 22u ? vs0 : vs1);
            const float3 vb = lane < 11u ? (float3(vq3d_lut_h[v_codes[32u + lane]].xyz) * vs1) : float3(0.0f);
            const uint dist = position - k;
            for (uint g = 0u; g < gqa; ++g) {
                const float3 qa =
                    float3(q_rot[g][lane * 3u], q_rot[g][lane * 3u + 1u], q_rot[g][lane * 3u + 2u]);
                float d = dot(qa, ka);
                if (lane < 11u) {
                    const float3 qb = float3(q_rot[g][b_off], q_rot[g][b_off + 1u], q_rot[g][b_off + 2u]);
                    d += dot(qb, kb);
                }
                float logit = simd_sum(d);
                if (dist < geom.extent)
                    logit += float(relative[(ulong(token) * geom.heads + head_base + g) * geom.extent + dist]) *
                             tau_log2e;
                const float next = max(peak[g], logit);
                const float decay = exp2(peak[g] - next);
                const float weight = exp2(logit - next);
                total[g] = total[g] * decay + weight;
                acc_a[g] = acc_a[g] * decay + weight * va;
                if (lane < 11u) acc_b[g] = acc_b[g] * decay + weight * vb;
                peak[g] = next;
            }
        }

        for (uint g = 0u; g < gqa; ++g) {
            if (lane == 0u) {
                peaks[simd_id] = peak[g];
                totals[simd_id] = total[g];
            }
            partial[simd_id][lane * 3u] = acc_a[g].x;
            partial[simd_id][lane * 3u + 1u] = acc_a[g].y;
            partial[simd_id][lane * 3u + 2u] = acc_a[g].z;
            if (lane < 10u) {
                partial[simd_id][b_off] = acc_b[g].x;
                partial[simd_id][b_off + 1u] = acc_b[g].y;
                partial[simd_id][b_off + 2u] = acc_b[g].z;
            } else if (lane == 10u) {
                partial[simd_id][126u] = acc_b[g].x;
                partial[simd_id][127u] = acc_b[g].y;
            }
            device float* dst = partials + ((ulong(token) * geom.heads + head_base + g) * PARTS + part) * STRIDE;
            reduce_vq_split_warps(peaks, totals, warp_scales, partial, dst, tid, simd_id, lane);
            if (g + 1u < gqa) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    float q[4][4], acc[4][4];
    for (uint g = 0u; g < gqa; ++g) {
        const ulong q_base = (ulong(token) * geom.heads + head_base + g) * 128u + lane * 4u;
        for (uint i = 0u; i < 4u; ++i) {
            q[g][i] = float(query[q_base + i]) * scale;
            acc[g][i] = 0.0f;
        }
        hadamard128_simd(q[g], lane);
        peak[g] = -1e30f;
        total[g] = 0.0f;
    }

    for (uint k = k_begin + simd_id; k < k_end; k += WARPS) {
        const ulong row = ulong(geom.ring_mode != 0u ? (k % geom.capacity) : k);
        const ulong sc_base = row * (geom.key_heads * 2u) + ulong(key_head) * 2u;
        const ulong code_idx = row * (geom.key_heads * 32u) + ulong(key_head) * 32u + lane;
        const float ks = load_scale(key_scales, geom.f16_scales, sc_base + (lane >> 4));
        const float vs = load_scale(value_scales, geom.f16_scales, sc_base + (lane >> 4));
        const float4 kv_k = float4(vq4d_lut_h[key[code_idx]]) * ks;
        const float4 kv_v = float4(vq4d_lut_h[value[code_idx]]) * vs;
        const uint dist = position - k;
        for (uint g = 0u; g < gqa; ++g) {
            float logit = simd_sum(q[g][0] * kv_k.x + q[g][1] * kv_k.y + q[g][2] * kv_k.z + q[g][3] * kv_k.w);
            if (dist < geom.extent)
                logit += float(relative[(ulong(token) * geom.heads + head_base + g) * geom.extent + dist]) * tau_log2e;
            const float next = max(peak[g], logit);
            const float decay = exp2(peak[g] - next);
            const float weight = exp2(logit - next);
            total[g] = total[g] * decay + weight;
            acc[g][0] = acc[g][0] * decay + weight * kv_v.x;
            acc[g][1] = acc[g][1] * decay + weight * kv_v.y;
            acc[g][2] = acc[g][2] * decay + weight * kv_v.z;
            acc[g][3] = acc[g][3] * decay + weight * kv_v.w;
            peak[g] = next;
        }
    }

    for (uint g = 0u; g < gqa; ++g) {
        if (lane == 0u) {
            peaks[simd_id] = peak[g];
            totals[simd_id] = total[g];
        }
        for (uint i = 0u; i < 4u; ++i) partial[simd_id][lane * 4u + i] = acc[g][i];
        device float* dst = partials + ((ulong(token) * geom.heads + head_base + g) * PARTS + part) * STRIDE;
        reduce_vq_split_warps(peaks, totals, warp_scales, partial, dst, tid, simd_id, lane);
        if (g + 1u < gqa) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template [[host_name("relative_attention_vq_d128_split")]] kernel void relative_attention_vq_d128_split_impl<float>(
    device const float*, device const uchar*, device const uchar*, device const float*, device const int*,
    device float*, constant VqRelativeAttentionGeometry&, device const uchar*, device const uchar*, uint3, uint, uint, uint);
template [[host_name("relative_attention_vq_d128_split_bf16")]] kernel void relative_attention_vq_d128_split_impl<bfloat>(
    device const bfloat*, device const uchar*, device const uchar*, device const bfloat*, device const int*,
    device float*, constant VqRelativeAttentionGeometry&, device const uchar*, device const uchar*, uint3, uint, uint, uint);

// Merges 16 split-KV partitions in rotated V space, applies inverse hadamard128_simd, and multiplies by sigmoid(gate).
template <typename T>
kernel void relative_attention_vq_d128_merge_impl(device const float* partials [[buffer(0)]],
                                                  device const T* sink [[buffer(1)]],
                                                  device const T* gate [[buffer(2)]],
                                                  device T* output [[buffer(3)]],
                                                  uint th [[threadgroup_position_in_grid]],
                                                  uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint PARTS = REL_SPLIT_PARTS, STRIDE = REL_SPLIT_STRIDE;
    threadgroup float p_scales[PARTS];
    device const float* head_partials = partials + ulong(th) * PARTS * STRIDE;
    if (lane == 0u) {
        const float sk = float(sink[th]);
        float combined = sk;
        for (uint p = 0u; p < PARTS; ++p)
            if (head_partials[p * STRIDE + 1u] > 0.0f) combined = max(combined, head_partials[p * STRIDE]);
        float denom = exp(sk - combined);
        for (uint p = 0u; p < PARTS; ++p) {
            const float tot = head_partials[p * STRIDE + 1u];
            const float s = tot > 0.0f ? exp(head_partials[p * STRIDE] - combined) : 0.0f;
            p_scales[p] = s;
            denom += tot * s;
        }
        const float inv_denom = 1.0f / denom;
        for (uint p = 0u; p < PARTS; ++p) p_scales[p] *= inv_denom;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint p = 0u; p < PARTS; ++p) {
        const float ps = p_scales[p];
        if (ps > 0.0f) {
            for (uint i = 0u; i < 4u; ++i) sum[i] = fma(head_partials[p * STRIDE + 2u + lane * 4u + i], ps, sum[i]);
        }
    }
    hadamard128_simd(sum, lane);
    const ulong base = ulong(th) * 128u + lane * 4u;
    for (uint i = 0u; i < 4u; ++i) {
        const float g = float(gate[base + i]);
        output[base + i] = T(sum[i] / (1.0f + exp(-g)));
    }
}
template [[host_name("relative_attention_vq_d128_merge")]] kernel void relative_attention_vq_d128_merge_impl<float>(
    device const float*, device const float*, device const float*, device float*, uint, uint);
template [[host_name("relative_attention_vq_d128_merge_bf16")]] kernel void relative_attention_vq_d128_merge_impl<bfloat>(
    device const float*, device const bfloat*, device const bfloat*, device bfloat*, uint, uint);
