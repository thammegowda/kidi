#pragma once

#include <cstddef>

#include "kidi/core/error.h"

namespace kidi::tensor {
class Tensor;
}

namespace kidi::metal {
struct BufferView {
    void* handle;
    std::size_t offset_bytes;
};

struct MemoryStats {
    std::size_t allocated_bytes = 0;
    std::size_t recommended_working_set_bytes = 0;
};

auto buffer_view(const tensor::Tensor& tensor) -> Result<BufferView>;
auto memory_stats() -> MemoryStats;

} // namespace kidi::metal