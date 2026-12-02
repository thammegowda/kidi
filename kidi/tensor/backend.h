#pragma once

#include <cstddef>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "kidi/core/error.h"
#include "kidi/tensor/device.h"

namespace kidi::tensor {

class Storage {
public:
    virtual ~Storage() = default;

    virtual auto device() const noexcept -> Device = 0;
    virtual auto size_bytes() const noexcept -> std::size_t = 0;
    virtual auto release_pages(std::size_t offset, std::size_t size_bytes, bool allow_anonymous = false) const noexcept
        -> void {
        (void)offset;
        (void)size_bytes;
        (void)allow_anonymous;
    }
};

class Readback {
public:
    virtual ~Readback() = default;
    virtual auto ready() const -> Result<bool> = 0;
    virtual auto bytes() const -> Result<std::span<const std::byte>> = 0;
};

class Backend {
public:
    virtual ~Backend() = default;

    virtual auto name() const noexcept -> std::string_view = 0;
    virtual auto device_name(Device) const -> std::string { return std::string(name()); }
    /// Bytes currently available for new allocations on the device; 0 when unknown.
    virtual auto free_memory(Device) const noexcept -> std::size_t { return 0; }
    virtual auto device_kind() const noexcept -> DeviceKind = 0;
    virtual auto is_available(Device device) const noexcept -> bool = 0;
    virtual auto is_host_accessible(Device device) const noexcept -> bool = 0;
    virtual auto supports_execution() const noexcept -> bool = 0;
    virtual auto unavailable_reason(Device device) const -> std::string = 0;
    virtual auto configure_profile(DeviceProfile&) const -> void {}

    virtual auto allocate(Device device, std::size_t size_bytes, std::size_t alignment) const
        -> Result<std::shared_ptr<Storage>> = 0;
    /// Storage whose bytes are all zero. Backends may return lazily committed zero pages instead of writing them.
    virtual auto allocate_zeroed(Device device, std::size_t size_bytes, std::size_t alignment) const
        -> Result<std::shared_ptr<Storage>>;
    virtual auto wrap_host(Device device, std::span<const std::byte> bytes, std::shared_ptr<const void> owner) const
        -> Result<std::shared_ptr<Storage>> = 0;
    virtual auto wrap_host_mutable(Device device, std::span<std::byte> bytes, std::shared_ptr<void> owner) const
        -> Result<std::shared_ptr<Storage>>;
    virtual auto clear(Storage& storage) const -> Result<void>;
    virtual auto copy_from_host(Storage& destination, std::size_t destination_offset,
                                std::span<const std::byte> source) const -> Result<void> = 0;
    struct HostTransfer {
        Storage* destination;
        std::size_t destination_offset = 0;
        std::span<const std::byte> source;
    };
    virtual auto copy_batch_from_host(Device device, std::span<const HostTransfer> transfers) const -> Result<void>;
    virtual auto copy_to_host(const Storage& source, std::size_t source_offset, std::span<std::byte> destination) const
        -> Result<void> = 0;
    virtual auto copy_to_host_later(const Storage& source, std::size_t source_offset,
                                    std::span<std::byte> destination) const -> Result<void>;
    virtual auto readback(std::shared_ptr<const Storage> source, std::size_t offset, std::size_t bytes) const
        -> Result<std::shared_ptr<Readback>>;
    virtual auto host_view(Storage& storage) const -> Result<std::span<std::byte>> = 0;
    virtual auto host_view(const Storage& storage) const -> Result<std::span<const std::byte>> = 0;
    virtual auto synchronize(Device device) const -> Result<void> = 0;
};

struct BackendInfo {
    DeviceKind device_kind;
    std::string name;
    std::string device_name;
    bool storage_available;
    bool execution_available;
    std::string unavailable_reason;
};

class BackendRegistry {
public:
    static auto instance() -> BackendRegistry&;

    auto register_backend(std::shared_ptr<Backend> backend) -> Result<void>;
    auto backend(Device device) const -> Result<std::shared_ptr<Backend>>;
    auto backends(std::int32_t device_index = 0) const -> std::vector<BackendInfo>;

private:
    BackendRegistry();

    struct DeviceKindHash {
        auto operator()(DeviceKind kind) const noexcept -> std::size_t { return static_cast<std::size_t>(kind); }
    };

    mutable std::mutex mutex_;
    std::unordered_map<DeviceKind, std::shared_ptr<Backend>, DeviceKindHash> backends_;
};

auto make_ynnpack_backend() -> std::shared_ptr<Backend>;
auto make_cuda_backend() -> std::shared_ptr<Backend>;
auto make_metal_backend() -> std::shared_ptr<Backend>;
auto make_web_gpu_backend() -> std::shared_ptr<Backend>;
auto make_vulkan_backend() -> std::shared_ptr<Backend>;
auto make_unavailable_backend(DeviceKind kind, std::string name, std::string reason) -> std::shared_ptr<Backend>;

} // namespace kidi::tensor