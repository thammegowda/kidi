#include "kidi/tensor/backend.h"
#include "metal/storage.h"
#include "kidi/tensor/tensor.h"

#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <cstring>
#include <utility>
#include <unistd.h>

namespace kidi::metal {
namespace {
using tensor::Backend;
using tensor::Device;
using tensor::DeviceKind;
using tensor::element_size;
using tensor::Storage;
using tensor::Tensor;

class MetalStorage final : public Storage {
public:
    MetalStorage(Device device, id<MTLBuffer> buffer, std::size_t size_bytes, bool writable = true)
        : device_(device), buffer_(buffer), size_bytes_(size_bytes), writable_(writable) {}

    auto device() const noexcept -> Device override { return device_; }
    auto size_bytes() const noexcept -> std::size_t override { return size_bytes_; }
    // Return raw pointers rather than `id<MTLBuffer>` by value: under ARC, returning an Objective-C object by value
    // calls objc_autoreleaseReturnValue and pins the buffer in a C++ thread's autorelease pool until thread exit.
    auto handle() const noexcept -> void* { return (__bridge void*)buffer_; }
    auto contents() const noexcept -> void* { return buffer_.contents; }
    auto writable() const noexcept -> bool { return writable_; }

private:
    Device device_;
    id<MTLBuffer> buffer_;
    std::size_t size_bytes_;
    bool writable_;
};

auto metal_storage(Storage& storage) -> Result<MetalStorage*> {
    auto* result = dynamic_cast<MetalStorage*>(&storage);
    if (result == nullptr) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "storage does not belong to Metal backend"});
    }
    return result;
}

auto metal_storage(const Storage& storage) -> Result<const MetalStorage*> {
    const auto* result = dynamic_cast<const MetalStorage*>(&storage);
    if (result == nullptr) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "storage does not belong to Metal backend"});
    }
    return result;
}

auto check_copy_bounds(std::size_t storage_size, std::size_t offset, std::size_t copy_size) -> Result<void> {
    if (offset > storage_size || copy_size > storage_size - offset) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "Metal tensor storage copy is out of bounds"});
    }
    return {};
}

class MetalBackend final : public Backend {
public:
    MetalBackend() : device_(MTLCreateSystemDefaultDevice()) {}

    auto name() const noexcept -> std::string_view override { return "metal-mps"; }
    auto device_kind() const noexcept -> DeviceKind override { return DeviceKind::A_GPU; }
    auto is_available(Device device) const noexcept -> bool override {
        return device.kind == DeviceKind::A_GPU && device.index == 0 && device_ != nil;
    }
    auto is_host_accessible(Device device) const noexcept -> bool override { return is_available(device); }
    auto supports_execution() const noexcept -> bool override { return true; }
    auto unavailable_reason(Device device) const -> std::string override {
        if (device.kind != DeviceKind::A_GPU || device.index != 0) return "Metal backend supports a_gpu:0 only";
        return device_ == nil ? "no Metal device is available" : std::string{};
    }
    auto free_memory(Device device) const noexcept -> std::size_t override {
        if (!is_available(device)) return 0;
        const auto limit = static_cast<std::size_t>(device_.recommendedMaxWorkingSetSize);
        const auto used = static_cast<std::size_t>(device_.currentAllocatedSize);
        return limit > used ? limit - used : 0;
    }

    auto allocate(Device device, std::size_t size_bytes, std::size_t) const
        -> Result<std::shared_ptr<Storage>> override {
        if (!is_available(device)) {
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, unavailable_reason(device)});
        }
        @autoreleasepool {
            const auto allocation_size = std::max<std::size_t>(size_bytes, 1);
            id<MTLBuffer> buffer = [device_ newBufferWithLength:allocation_size options:MTLResourceStorageModeShared];
            if (buffer == nil) {
                return std::unexpected(Error{ErrorCode::RUNTIME, "failed to allocate Metal tensor storage"});
            }
            return std::shared_ptr<Storage>(new MetalStorage(device, buffer, size_bytes));
        }
    }

    auto wrap_host(Device device, std::span<const std::byte> bytes, std::shared_ptr<const void> owner) const
        -> Result<std::shared_ptr<Storage>> override {
        if (!is_available(device)) return std::unexpected(Error{ErrorCode::UNSUPPORTED, unavailable_reason(device)});
        const auto page = static_cast<std::size_t>(::getpagesize());
        if (!owner || bytes.empty() || reinterpret_cast<std::uintptr_t>(bytes.data()) % page || bytes.size() % page)
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT,
                                         "Metal host blobs require an owner and a page-aligned mapped range"});
        if (bytes.size() > device_.maxBufferLength)
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "mapped Metal tensor exceeds the maximum buffer size"});
        @autoreleasepool {
            id<MTLBuffer> buffer = [device_ newBufferWithBytesNoCopy:const_cast<std::byte*>(bytes.data())
                                                              length:bytes.size()
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:^(void*, NSUInteger) {
                                                           (void)owner;
                                                         }];
            if (!buffer)
                return std::unexpected(Error{ErrorCode::RUNTIME, "failed to wrap mapped Metal tensor storage"});
            return std::shared_ptr<Storage>(new MetalStorage(device, buffer, bytes.size(), false));
        }
    }

    auto copy_from_host(Storage& destination, std::size_t destination_offset, std::span<const std::byte> source) const
        -> Result<void> override {
        auto storage = metal_storage(destination);
        if (!storage) return std::unexpected(std::move(storage.error()));
        if (!(*storage)->writable())
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "cannot write to read-only tensor storage"});
        auto bounds = check_copy_bounds((*storage)->size_bytes(), destination_offset, source.size());
        if (!bounds) return bounds;
        std::memcpy(static_cast<std::byte*>((*storage)->contents()) + destination_offset, source.data(), source.size());
        return {};
    }

    auto copy_to_host(const Storage& source, std::size_t source_offset, std::span<std::byte> destination) const
        -> Result<void> override {
        auto storage = metal_storage(source);
        if (!storage) return std::unexpected(std::move(storage.error()));
        auto bounds = check_copy_bounds((*storage)->size_bytes(), source_offset, destination.size());
        if (!bounds) return bounds;
        std::memcpy(destination.data(), static_cast<const std::byte*>((*storage)->contents()) + source_offset,
                    destination.size());
        return {};
    }

    auto host_view(Storage& storage) const -> Result<std::span<std::byte>> override {
        auto typed = metal_storage(storage);
        if (!typed) return std::unexpected(std::move(typed.error()));
        if (!(*typed)->writable())
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "tensor storage is read-only"});
        return std::span<std::byte>(static_cast<std::byte*>((*typed)->contents()), (*typed)->size_bytes());
    }

    auto host_view(const Storage& storage) const -> Result<std::span<const std::byte>> override {
        auto typed = metal_storage(storage);
        if (!typed) return std::unexpected(std::move(typed.error()));
        return std::span<const std::byte>(static_cast<const std::byte*>((*typed)->contents()), (*typed)->size_bytes());
    }

    auto synchronize(Device device) const -> Result<void> override {
        if (!is_available(device)) {
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, unavailable_reason(device)});
        }
        return {};
    }

private:
    id<MTLDevice> device_;
};

} // namespace

auto memory_stats() -> MemoryStats {
    static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return {device.currentAllocatedSize, device.recommendedMaxWorkingSetSize};
}

auto buffer_view(const tensor::Tensor& tensor) -> Result<BufferView> {
    if (!tensor.defined() || tensor.device().kind != DeviceKind::A_GPU || !tensor.is_contiguous()) {
        return std::unexpected(
            Error{ErrorCode::INVALID_ARGUMENT, "Metal execution requires a contiguous Apple GPU tensor"});
    }
    auto storage = metal_storage(std::as_const(*tensor.storage_));
    if (!storage) return std::unexpected(std::move(storage.error()));
    return BufferView{
        .handle = (*storage)->handle(),
        .offset_bytes = static_cast<std::size_t>(tensor.storage_offset_) * element_size(tensor.dtype_),
    };
}

} // namespace kidi::metal

auto kidi::tensor::make_metal_backend() -> std::shared_ptr<Backend> { return std::make_shared<metal::MetalBackend>(); }