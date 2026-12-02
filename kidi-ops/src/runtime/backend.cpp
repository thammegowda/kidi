#include "runtime/backend.h"

namespace kidi::runtime {

auto accelerator_operators(tensor::Device device) -> Result<std::unique_ptr<OperatorBackend>> {
    if (device.index < 0)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "accelerator device index cannot be negative"});
    switch (device.kind) {
        case tensor::DeviceKind::CUDA:
#if defined(KIDI_HAS_CUDA)
            return cuda_operators(device);
#else
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "CUDA backend is not built"});
#endif
        case tensor::DeviceKind::A_GPU:
            if (device.index != 0)
                return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Metal supports only device index 0"});
#if defined(KIDI_HAS_METAL)
            return metal_operators();
#else
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "Metal backend is not built"});
#endif
        case tensor::DeviceKind::Q_NPU:
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "QNN eager kernels are not implemented"});
        case tensor::DeviceKind::WEB_GPU:
            if (device.index != 0)
                return std::unexpected(Error{ErrorCode::UNSUPPORTED, "WebGPU supports only device index 0"});
#if defined(KIDI_HAS_WEBGPU)
            return web_gpu_operators();
#else
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "WebGPU backend is not built"});
#endif
        default:
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "device is not a KidiOps accelerator"});
    }
}

} // namespace kidi::runtime
