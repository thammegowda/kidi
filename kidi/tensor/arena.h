#pragma once

#include "kidi/tensor/tensor.h"

namespace kidi::tensor {

/// Grow-only aligned storage for reusable tensor slots on CPU or unified-memory GPU. Returned tensors keep their slab
/// alive.
class Arena {
public:
    explicit Arena(std::size_t slab_bytes = 8 * 1024 * 1024, Device device = Device::cpu())
        : slab_bytes_(slab_bytes), device_(device) {}
    auto reserve(std::size_t bytes) -> Result<void>;
    auto allocate(std::span<const std::int64_t> shape, DType dtype) -> Result<Tensor>;
    auto allocate(std::initializer_list<std::int64_t> shape, DType dtype) -> Result<Tensor> {
        return allocate(std::span<const std::int64_t>(shape.begin(), shape.size()), dtype);
    }
    auto reserved_bytes() const noexcept -> std::size_t { return reserved_bytes_; }
    auto contains_storage(const void* storage_identity) const noexcept -> bool {
        return std::ranges::any_of(slabs_,
                                   [&](const Slab& s) { return s.storage.storage_identity() == storage_identity; });
    }

private:
    struct Slab {
        Tensor storage;
        std::size_t used = 0;
    };
    std::size_t slab_bytes_, reserved_bytes_ = 0;
    Device device_ = Device::cpu();
    std::vector<Slab> slabs_;
};

} // namespace kidi::tensor