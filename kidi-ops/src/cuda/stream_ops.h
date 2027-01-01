#pragma once

#include <cuda_runtime_api.h>

#include "cuda/launch.h"

namespace kidi::cuda {

/// Hyper-connected residual streams and hashed n-gram embeddings (see the matching ops::Context functions).
auto is_stream_operation(Op operation) -> bool;
auto infer_stream_operation(Descriptor& descriptor, Type requested) -> void;
auto stream_operation(const Launch& plan, Op operation, cudaStream_t stream, float* updated_streams) -> void;

} // namespace kidi::cuda
