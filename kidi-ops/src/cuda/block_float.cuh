#pragma once

#include <cuda_fp8.h>

namespace kidi::cuda {

__device__ inline float decode_e4m3(unsigned char code) {
    const auto bits = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(code), __NV_E4M3);
    return __half2float(reinterpret_cast<const __half2*>(&bits)->x);
}

__device__ inline float decode_e2m1(unsigned code) {
    const auto magnitude = code & 7;
    const auto bits =
        magnitude < 2 ? magnitude * 0x3F000000U : ((magnitude / 2 + 126) << 23) | ((magnitude & 1) << 22);
    return __uint_as_float(bits | ((code & 8) << 28));
}

} // namespace kidi::cuda
