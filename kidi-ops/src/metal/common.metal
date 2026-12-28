// Shared helpers and constants, prepended by kernels.mm to the eager, quantized, VQ and MPP kernel libraries.
#include <metal_stdlib>
using namespace metal;

constant constexpr float LOG2E = 1.4426950408889634f;
constant constexpr float LN2 = 0.6931471805599453f;
constant constexpr float INV_SQRT_128 = 0.08838834764831844f;

template <typename T>
struct Vec4 {
    using type = float4;
};
template <>
struct Vec4<bfloat> {
    using type = bfloat4;
};
template <typename T>
inline float4 load4(device const T* p) {
    return float4(*reinterpret_cast<const device typename Vec4<T>::type*>(p));
}
template <typename T>
inline void store4(device T* p, float4 v) {
    *reinterpret_cast<device typename Vec4<T>::type*>(p) = typename Vec4<T>::type(v);
}

// Per-group dequantization scale stored as F16 or F32.
inline float load_scale(device const uchar* scales, bool f16, ulong index) {
    return f16 ? float(reinterpret_cast<device const half*>(scales)[index])
               : reinterpret_cast<device const float*>(scales)[index];
}

// Rounds `value` onto the INT8 grid of `scale` (no-op when scale <= 0).
inline float calibrate(float value, float scale) {
    return scale > 0 ? clamp(rint(value / scale), -128.0f, 127.0f) * scale : value;
}

// Orthonormal 128-point Walsh-Hadamard transform of one SIMD group holding 4 consecutive values per lane.
inline void hadamard128_simd(thread float (&v)[4], uint lane) {
    {
        const float a = v[0], b = v[1], c = v[2], d = v[3];
        v[0] = a + b;
        v[1] = a - b;
        v[2] = c + d;
        v[3] = c - d;
    }
    {
        const float a = v[0], b = v[2], c = v[1], d = v[3];
        v[0] = a + b;
        v[2] = a - b;
        v[1] = c + d;
        v[3] = c - d;
    }
    for (ushort delta = 1u; delta <= 16u; delta <<= 1) {
        const float sign = ((lane & uint(delta)) != 0u) ? -1.0f : 1.0f;
        for (uint i = 0u; i < 4u; ++i) {
            const float other = simd_shuffle_xor(v[i], delta);
            v[i] = other + sign * v[i];
        }
    }
    for (uint i = 0u; i < 4u; ++i) v[i] *= INV_SQRT_128;
}
