#include "cuda/launch.h"

namespace kidi::cuda {
namespace {

__device__ float read_weight(const void* weight, Type type, std::int64_t offset) {
    if (type == Type::F32) return static_cast<const float*>(weight)[offset];
    if (type == Type::BF16) return __bfloat162float(static_cast<const __nv_bfloat16*>(weight)[offset]);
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
        constexpr float FRACS[9] = {1.00F, 0.96F, 0.92F, 0.88F, 0.84F, 0.80F, 0.76F, 0.72F, 0.68F};
        float best = INFINITY;
        for (const float fraction : FRACS) {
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

} // namespace kidi::cuda
