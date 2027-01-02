#include "cuda/block_float.cuh"
#include "cuda/launch.h"

#include <cfloat>
#include <cstdint>

namespace kidi::cuda {
namespace {
__device__ constexpr float MSE_FRACS[9] = {1.F, .96F, .92F, .88F, .84F, .80F, .76F, .72F, .68F};

__device__ float read_weight(const void* weight, Type type, std::int64_t offset) {
    if (type == Type::F32) return static_cast<const float*>(weight)[offset];
    if (type == Type::BF16) return __bfloat162float(static_cast<const __nv_bfloat16*>(weight)[offset]);
    if (type == Type::E4M3) return decode_e4m3(static_cast<const std::uint8_t*>(weight)[offset]);
    return __half2float(static_cast<const __half*>(weight)[offset]);
}

// Mirrors ops::pack_weight: division and rounding are IEEE, and products and sums are not contracted into FMAs, so the
// codes and scales match the CPU packer bit for bit.
__device__ int quantize(float value, float scale, int limit) {
    const float quotient = __fdiv_rn(value, scale);
    float rounded = truncf(quotient);
    if (fabsf(__fsub_rn(quotient, rounded)) >= 0.5F) rounded = __fadd_rn(rounded, copysignf(1.F, quotient));
    return static_cast<int>(fminf(fmaxf(rounded, -static_cast<float>(limit)), static_cast<float>(limit)));
}

__global__ void pack_groups(const void* weight, Type type, std::int64_t rows, std::int64_t width, int bits, int group,
                            std::uint8_t* values, float* scales, int* failed) {
    const std::int64_t groups = width / group;
    const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= rows * groups) return;
    const std::int64_t begin = (index / groups) * width + (index % groups) * group;
    const int limit = (1 << (bits - 1)) - 1;
    float maximum = 0.F;
    bool finite = true;
    for (int channel = 0; channel < group; ++channel) {
        const float value = read_weight(weight, type, begin + channel);
        finite &= isfinite(value);
        maximum = fmaxf(maximum, fabsf(value));
    }
    float scale = maximum == 0.F ? 1.F : __fdiv_rn(maximum, static_cast<float>(limit));
    if (!finite || scale == 0.F) {
        atomicExch(failed, 1);
        return;
    }
    if (bits == 4 && maximum > 0.F) {
        float best = INFINITY;
        for (const float fraction : MSE_FRACS) {
            const float candidate = __fdiv_rn(__fmul_rn(maximum, fraction), static_cast<float>(limit));
            if (candidate <= 0.F) continue;
            float error = 0.F;
            for (int channel = 0; channel < group; ++channel) {
                const float value = read_weight(weight, type, begin + channel);
                const float difference =
                    __fsub_rn(value, __fmul_rn(static_cast<float>(quantize(value, candidate, limit)), candidate));
                error = __fadd_rn(error, __fmul_rn(difference, difference));
            }
            if (error < best) {
                best = error;
                scale = candidate;
                if (error == 0.F) break;
            }
        }
    }
    scales[index] = scale;
    const int per_byte = 8 / bits, mask = (1 << bits) - 1;
    for (int channel = 0; channel < group; channel += per_byte) {
        unsigned byte = 0;
        for (int slot = 0; slot < per_byte; ++slot)
            byte |= static_cast<unsigned>(quantize(read_weight(weight, type, begin + channel + slot), scale, limit) & mask)
                    << (slot * bits);
        values[(begin + channel) / per_byte] = static_cast<std::uint8_t>(byte);
    }
}

__global__ void offset_int8(std::uint32_t* destination, std::size_t words) {
    const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < words) destination[index] ^= 0x80808080U;
}

struct AffineRange {
    float scale;
    int zero;
};

__device__ int affine_code(float value, AffineRange range) {
    return static_cast<int>(fminf(15.F, fmaxf(0.F, roundf(__fadd_rn(__fdiv_rn(value, range.scale), range.zero)))));
}

// Mirrors affine_range in ops/quantization.cpp.
__device__ AffineRange affine_range(const void* weight, Type type, std::int64_t begin, int group, float unit) {
    float minimum = 0.F, maximum = 0.F;
    for (int column = 0; column < group; ++column) {
        const auto value = read_weight(weight, type, begin + column);
        minimum = fminf(minimum, value);
        maximum = fmaxf(maximum, value);
    }
    AffineRange best{0.F, 0};
    float best_error = INFINITY;
    for (const auto fraction : MSE_FRACS) {
        const float low = __fmul_rn(minimum, fraction), high = __fmul_rn(maximum, fraction);
        AffineRange range{__fdiv_rn(__fsub_rn(high, low), 15.F), 0};
        if (range.scale <= 0.F) continue;
        if (unit > 0.F) range.scale = __fmul_rn(fminf(255.F, fmaxf(1.F, ceilf(__fdiv_rn(range.scale, unit)))), unit);
        range.zero = static_cast<int>(fminf(15.F, fmaxf(0.F, roundf(__fdiv_rn(-low, range.scale)))));
        float error = 0.F;
        for (int column = 0; column < group; ++column) {
            const auto value = read_weight(weight, type, begin + column);
            const auto decoded = __fmul_rn(static_cast<float>(affine_code(value, range) - range.zero), range.scale);
            const auto difference = __fsub_rn(value, decoded);
            error = __fadd_rn(error, __fmul_rn(difference, difference));
        }
        if (error < best_error) { best_error = error; best = range; }
    }
    return best;
}

// First pass: each group's unrounded range. `zeros` keeps its zero point for the group that sets the row factor.
__global__ void affine_ranges(const void* weight, Type type, std::int64_t rows, std::int64_t width, int group,
                              float* ranges, std::uint8_t* zeros, int* failed) {
    const auto index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto groups = width / group;
    if (index >= rows * groups) return;
    const auto begin = (index / groups) * width + (index % groups) * group;
    for (int column = 0; column < group; ++column)
        if (!isfinite(read_weight(weight, type, begin + column))) { atomicExch(failed, 1); return; }
    const auto range = affine_range(weight, type, begin, group, 0.F);
    ranges[index] = range.scale;
    zeros[index] = static_cast<std::uint8_t>(range.zero);
}

// Second pass, one thread per row: the largest range becomes scale 255.
__global__ void affine_factors(std::int64_t rows, std::int64_t groups, float* ranges, std::uint8_t* zeros,
                               float* global) {
    const auto row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float peak = 0.F;
    for (std::int64_t g = 0; g < groups; ++g) peak = fmaxf(peak, ranges[row * groups + g]);
    if (__fdiv_rn(peak, 255.F) < FLT_MIN) {
        peak = 1.F;
        for (std::int64_t g = 0; g < groups; ++g) { ranges[row * groups + g] = peak; zeros[row * groups + g] = 0; }
    }
    for (std::int64_t g = 0; g < groups; ++g)
        if (ranges[row * groups + g] == peak) ranges[row * groups + g] = -1.F;
    global[row] = __fdiv_rn(peak, 255.F);
}

__global__ void pack_asymmetric(const void* weight, Type type, std::int64_t rows, std::int64_t width, int group,
                                const float* ranges, const float* global, std::uint8_t* values, std::uint8_t* scales,
                                std::uint8_t* zeros) {
    const auto index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto groups = width / group;
    if (index >= rows * groups) return;
    const auto begin = (index / groups) * width + (index % groups) * group;
    const float unit = global[index / groups];
    AffineRange range{255.F, zeros[index]};
    if (ranges[index] >= 0.F) {
        range = affine_range(weight, type, begin, group, unit);
        range.scale = fmaxf(1.F, roundf(__fdiv_rn(range.scale, unit)));
    }
    scales[index] = static_cast<std::uint8_t>(range.scale);
    zeros[index] = static_cast<std::uint8_t>(range.zero);
    range.scale = __fmul_rn(range.scale, unit);
    for (int column = 0; column < group; column += 2) {
        const int a = affine_code(read_weight(weight, type, begin + column), range) ^ 8;
        const int b = affine_code(read_weight(weight, type, begin + column + 1), range) ^ 8;
        values[(begin + column) / 2] = static_cast<std::uint8_t>(a | (b << 4));
    }
}

__device__ unsigned e4m3_code(float value) {
    if (value <= 0.F) return 0;
    if (value >= 448.F) return 126;
    int exponent = 0;
    frexpf(value, &exponent);
    const int biased = max(0, min(15, exponent + 6));
    unsigned best = 0;
    float error = INFINITY;
    for (int exp = max(0, biased - 1); exp <= min(15, biased + 1); ++exp) {
        const float mantissa = exp ? (ldexpf(value, 7 - exp) - 1.F) * 8.F : value * 512.F;
        const int center = static_cast<int>(fminf(7.F, fmaxf(0.F, roundf(mantissa))));
        for (int m = max(0, center - 1); m <= min(7, center + 1); ++m) {
            const float candidate = exp ? ldexpf(1.F + m / 8.F, exp - 7) : m / 512.F;
            const float difference = fabsf(candidate - value);
            if (difference < error || (difference == error && (exp * 8 + m) % 2 == 0)) {
                error = difference;
                best = static_cast<unsigned>(exp * 8 + m);
            }
        }
    }
    return best == 127 ? 126 : best;
}

__device__ unsigned e2m1_code(float value) {
    constexpr float levels[8] = {0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F};
    const float magnitude = fabsf(value);
    unsigned best = 0;
    float error = INFINITY;
    for (unsigned index = 0; index < 8; ++index) {
        const float difference = fabsf(levels[index] - magnitude);
        if (difference < error || (difference == error && index % 2 == 0)) { error = difference; best = index; }
    }
    return best | (signbit(value) ? 8U : 0U);
}

__global__ void pack_nvfp4_groups(const void* weight, Type type, std::int64_t rows, std::int64_t width, float global,
                                  std::uint8_t* values, std::uint8_t* scales, int* failed) {
    const auto index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= rows * (width / 16)) return;
    const auto begin = index * 16;
    float maximum = 0.F;
    for (int column = 0; column < 16; ++column) {
        const auto value = read_weight(weight, type, begin + column);
        if (!isfinite(value)) {
            atomicExch(failed, 1);
            return;
        }
        maximum = fmaxf(maximum, fabsf(value));
    }
    const auto code = type == Type::E4M3 ? __nv_cvt_float_to_fp8(maximum / (6.F * global), __NV_SATFINITE, __NV_E4M3)
                                         : e4m3_code(maximum / (6.F * global));
    scales[index] = static_cast<std::uint8_t>(code);
    const int exponent = (code >> 3) & 15, mantissa = code & 7;
    const float scale = exponent ? ldexpf(1.F + mantissa / 8.F, exponent - 7) : mantissa / 512.F;
    for (int column = 0; column < 16; column += 2) {
        const auto a = scale ? read_weight(weight, type, begin + column) / (scale * global) : 0.F;
        const auto b = scale ? read_weight(weight, type, begin + column + 1) / (scale * global) : 0.F;
        values[(begin + column) / 2] = static_cast<std::uint8_t>(e2m1_code(a) | (e2m1_code(b) << 4));
    }
}

} // namespace

bool pack_weight(const void* weight, Type type, std::int64_t rows, std::int64_t width, int bits, int group,
                 std::uint8_t* values, float* scales, int device) {
    if ((type != Type::F32 && type != Type::BF16 && type != Type::F16) || (bits != 2 && bits != 4 && bits != 8) ||
        rows <= 0 || width <= 0 || group <= 0 || width % group || group % (8 / bits))
        throw std::runtime_error("CUDA: invalid weight packing geometry");
    DeviceScope scope(device);
    std::unique_ptr<void, decltype(&release)> failed_buf(allocate(sizeof(int), device), release);
    int* failed = static_cast<int*>(failed_buf.get());
    check(cudaMemset(failed, 0, sizeof(int)));
    constexpr int THREADS = 128;
    const auto groups = rows * (width / group);
    pack_groups<<<static_cast<unsigned>((groups + THREADS - 1) / THREADS), THREADS>>>(weight, type, rows, width, bits,
                                                                                      group, values, scales, failed);
    check(cudaGetLastError());
    int result = 0;
    check(cudaMemcpy(&result, failed, sizeof(int), cudaMemcpyDeviceToHost));
    return !result;
}

bool pack_asymmetric_int4(const void* weight, Type type, std::int64_t rows, std::int64_t width, int group,
                          std::uint8_t* values, std::uint8_t* scales, std::uint8_t* zeros, float* global, int device) {
    if (rows <= 0 || width <= 0 || group <= 0 || group % 2 || width % group)
        throw std::runtime_error("CUDA: invalid asymmetric INT4 geometry");
    DeviceScope scope(device);
    std::unique_ptr<void, decltype(&release)> failed_buf(allocate(sizeof(int), device), release);
    auto* failed = static_cast<int*>(failed_buf.get());
    check(cudaMemset(failed, 0, sizeof(int)));
    const auto groups = rows * (width / group);
    std::unique_ptr<void, decltype(&release)> range_buf(allocate(groups * sizeof(float), device), release);
    auto* ranges = static_cast<float*>(range_buf.get());
    const auto blocks = [](std::int64_t threads) { return static_cast<unsigned>((threads + 127) / 128); };
    affine_ranges<<<blocks(groups), 128>>>(weight, type, rows, width, group, ranges, zeros, failed);
    affine_factors<<<blocks(rows), 128>>>(rows, width / group, ranges, zeros, global);
    pack_asymmetric<<<blocks(groups), 128>>>(weight, type, rows, width, group, ranges, global, values, scales, zeros);
    check(cudaGetLastError());
    int result = 0;
    check(cudaMemcpy(&result, failed, sizeof(int), cudaMemcpyDeviceToHost));
    return !result;
}

bool pack_nvfp4(const void* weight, Type type, std::int64_t rows, std::int64_t width, float global,
                std::uint8_t* values, std::uint8_t* scales, int device) {
    if (rows <= 0 || width <= 0 || width % 16 || !isfinite(global) || global <= 0.F)
        throw std::runtime_error("CUDA: invalid NVFP4 geometry or global scale");
    DeviceScope scope(device);
    std::unique_ptr<void, decltype(&release)> failed_buf(allocate(sizeof(int), device), release);
    auto* failed = static_cast<int*>(failed_buf.get());
    check(cudaMemset(failed, 0, sizeof(int)));
    const auto groups = rows * (width / 16);
    pack_nvfp4_groups<<<static_cast<unsigned>((groups + 127) / 128), 128>>>(
        weight, type, rows, width, global, values, scales, failed);
    check(cudaGetLastError());
    int result = 0;
    check(cudaMemcpy(&result, failed, sizeof(int), cudaMemcpyDeviceToHost));
    return !result;
}

void copy_offset_int8(void* destination, const void* source, std::size_t bytes, int device) {
    if (bytes % 4 || reinterpret_cast<std::uintptr_t>(destination) % 4)
        throw std::runtime_error("CUDA: packed INT8 conversion requires aligned words");
    DeviceScope scope(device);
    if (!bytes) return;
    check(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, nullptr));
    const auto words = bytes / 4;
    offset_int8<<<static_cast<unsigned>((words + 255) / 256), 256>>>(
        static_cast<std::uint32_t*>(destination), words);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(nullptr));
}

} // namespace kidi::cuda
