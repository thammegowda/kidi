#include "kidi/tensor/backend.h"

#include <array>
#include <atomic>
#include <deque>
#include <utility>

namespace kidi::tensor {
namespace {
std::atomic<std::uint64_t> registry_version{1};
std::array<std::atomic<const DeviceProfile*>, static_cast<std::size_t>(DeviceKind::COUNT)> active_profiles{};
std::mutex profile_mutex;
std::deque<DeviceProfile> stored_profiles;
} // namespace

auto device_profile(DeviceKind kind) -> const DeviceProfile& {
    const auto index = static_cast<std::size_t>(kind);
    if (index >= static_cast<std::size_t>(DeviceKind::COUNT)) return DEFAULT_DEVICE_PROFILES[0];
    if (const auto* active = active_profiles[index].load(std::memory_order_acquire)) return *active;
    auto backend = BackendRegistry::instance().backend(Device{kind, 0});
    if (!backend || !(*backend)->is_available(Device{kind, 0})) return DEFAULT_DEVICE_PROFILES[index];
    std::scoped_lock lock(profile_mutex);
    if (const auto* active = active_profiles[index].load(std::memory_order_relaxed)) return *active;
    DeviceProfile adapted = DEFAULT_DEVICE_PROFILES[index];
    (*backend)->configure_profile(adapted);
    const auto& stored = stored_profiles.emplace_back(adapted);
    active_profiles[index].store(&stored, std::memory_order_release);
    return stored;
}
auto Backend::wrap_host_mutable(Device, std::span<std::byte>, std::shared_ptr<void>) const
    -> Result<std::shared_ptr<Storage>> {
    return std::unexpected(Error{ErrorCode::UNSUPPORTED, "backend cannot wrap mutable host storage"});
}

namespace {

class ImmediateReadback final : public Readback {
public:
    explicit ImmediateReadback(std::vector<std::byte> bytes) : bytes_(std::move(bytes)) {}
    auto ready() const -> Result<bool> override { return true; }
    auto bytes() const -> Result<std::span<const std::byte>> override { return bytes_; }

private:
    std::vector<std::byte> bytes_;
};

class UnavailableBackend final : public Backend {
public:
    UnavailableBackend(DeviceKind kind, std::string name, std::string reason)
        : kind_(kind), name_(std::move(name)), reason_(std::move(reason)) {}

    auto name() const noexcept -> std::string_view override { return name_; }
    auto device_kind() const noexcept -> DeviceKind override { return kind_; }
    auto is_available(Device) const noexcept -> bool override { return false; }
    auto is_host_accessible(Device) const noexcept -> bool override { return false; }
    auto supports_execution() const noexcept -> bool override { return false; }
    auto unavailable_reason(Device) const -> std::string override { return reason_; }

    auto allocate(Device, std::size_t, std::size_t) const -> Result<std::shared_ptr<Storage>> override {
        return std::unexpected(unavailable());
    }

    auto wrap_host(Device, std::span<const std::byte>, std::shared_ptr<const void>) const
        -> Result<std::shared_ptr<Storage>> override {
        return std::unexpected(unavailable());
    }

    auto copy_from_host(Storage&, std::size_t, std::span<const std::byte>) const -> Result<void> override {
        return std::unexpected(unavailable());
    }

    auto copy_to_host(const Storage&, std::size_t, std::span<std::byte>) const -> Result<void> override {
        return std::unexpected(unavailable());
    }

    auto host_view(Storage&) const -> Result<std::span<std::byte>> override { return std::unexpected(unavailable()); }

    auto host_view(const Storage&) const -> Result<std::span<const std::byte>> override {
        return std::unexpected(unavailable());
    }

    auto synchronize(Device) const -> Result<void> override { return std::unexpected(unavailable()); }

private:
    auto unavailable() const -> Error {
        return Error{ErrorCode::UNSUPPORTED, name_ + " backend is unavailable: " + reason_};
    }

    DeviceKind kind_;
    std::string name_;
    std::string reason_;
};

} // namespace

auto make_unavailable_backend(DeviceKind kind, std::string name, std::string reason) -> std::shared_ptr<Backend> {
    return std::make_shared<UnavailableBackend>(kind, std::move(name), std::move(reason));
}

auto Backend::allocate_zeroed(Device device, std::size_t size_bytes, std::size_t alignment) const
    -> Result<std::shared_ptr<Storage>> {
    auto storage = allocate(device, size_bytes, alignment);
    if (!storage) return storage;
    if (auto status = clear(**storage); !status) return std::unexpected(std::move(status.error()));
    return storage;
}

auto Backend::clear(Storage& storage) const -> Result<void> {
    const std::vector<std::byte> zeros(storage.size_bytes());
    return copy_from_host(storage, 0, zeros);
}

auto Backend::copy_batch_from_host(Device, std::span<const HostTransfer> transfers) const -> Result<void> {
    for (const auto& transfer : transfers) {
        if (auto status = copy_from_host(*transfer.destination, transfer.destination_offset, transfer.source); !status)
            return std::unexpected(std::move(status.error()));
    }
    return {};
}

auto Backend::copy_to_host_later(const Storage& source, std::size_t source_offset,
                                 std::span<std::byte> destination) const -> Result<void> {
    return copy_to_host(source, source_offset, destination);
}

auto Backend::readback(std::shared_ptr<const Storage> source, std::size_t offset, std::size_t bytes) const
    -> Result<std::shared_ptr<Readback>> {
    if (!source || offset > source->size_bytes() || bytes > source->size_bytes() - offset)
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "readback is out of bounds"});
    std::vector<std::byte> result(bytes);
    if (auto status = copy_to_host(*source, offset, result); !status) return std::unexpected(std::move(status.error()));
    return std::shared_ptr<Readback>(std::make_shared<ImmediateReadback>(std::move(result)));
}

auto BackendRegistry::instance() -> BackendRegistry& {
    static BackendRegistry registry;
    return registry;
}

BackendRegistry::BackendRegistry() {
    backends_.emplace(DeviceKind::CPU, make_ynnpack_backend());
#if defined(KIDI_HAS_METAL)
    backends_.emplace(DeviceKind::A_GPU, make_metal_backend());
#else
    backends_.emplace(DeviceKind::A_GPU,
                      make_unavailable_backend(DeviceKind::A_GPU, "metal-mps", "Metal backend is not built"));
#endif
    backends_.emplace(DeviceKind::Q_NPU, make_unavailable_backend(DeviceKind::Q_NPU, "hexagon-qnn", "not implemented"));
#if defined(KIDI_HAS_CUDA)
    backends_.emplace(DeviceKind::CUDA, make_cuda_backend());
#else
    backends_.emplace(DeviceKind::CUDA,
                      make_unavailable_backend(DeviceKind::CUDA, "cuda", "CUDA backend is not built"));
#endif
#if defined(KIDI_HAS_WEBGPU)
    backends_.emplace(DeviceKind::WEB_GPU, make_web_gpu_backend());
#else
    backends_.emplace(DeviceKind::WEB_GPU,
                      make_unavailable_backend(DeviceKind::WEB_GPU, "webgpu", "WebGPU backend is not built"));
#endif
#if defined(KIDI_HAS_VULKAN)
    backends_.emplace(DeviceKind::VULKAN, make_vulkan_backend());
#else
    backends_.emplace(DeviceKind::VULKAN,
                      make_unavailable_backend(DeviceKind::VULKAN, "vulkan", "Vulkan backend is not built"));
#endif
}

auto BackendRegistry::register_backend(std::shared_ptr<Backend> backend) -> Result<void> {
    if (!backend || backend->name().empty()) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "cannot register an empty tensor backend"});
    }
    const auto kind = backend->device_kind();
    {
        std::scoped_lock lock(mutex_);
        backends_.insert_or_assign(kind, std::move(backend));
        registry_version.fetch_add(1, std::memory_order_release);
    }
    const auto index = static_cast<std::size_t>(kind);
    if (index < active_profiles.size()) {
        std::scoped_lock lock(profile_mutex);
        active_profiles[index].store(nullptr, std::memory_order_release);
    }
    return {};
}

auto BackendRegistry::backend(Device device) const -> Result<std::shared_ptr<Backend>> {
    if (device.index < 0) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "tensor device index cannot be negative"});
    }
    const auto kind_index = static_cast<std::size_t>(device.kind);
    if (kind_index >= static_cast<std::size_t>(DeviceKind::COUNT)) {
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "no tensor backend registered for " + to_string(device)});
    }
    struct LocalCache {
        std::uint64_t version = 0;
        std::array<std::shared_ptr<Backend>, static_cast<std::size_t>(DeviceKind::COUNT)> backends{};
    };
    thread_local LocalCache local;
    const auto current_version = registry_version.load(std::memory_order_acquire);
    if (local.version != current_version) {
        std::scoped_lock lock(mutex_);
        local.backends.fill(nullptr);
        for (const auto& [kind, ptr] : backends_) {
            const auto idx = static_cast<std::size_t>(kind);
            if (idx < local.backends.size()) local.backends[idx] = ptr;
        }
        local.version = current_version;
    }
    const auto& cached = local.backends[kind_index];
    if (!cached) {
        return std::unexpected(Error{ErrorCode::UNSUPPORTED, "no tensor backend registered for " + to_string(device)});
    }
    return cached;
}

auto BackendRegistry::backends(std::int32_t device_index) const -> std::vector<BackendInfo> {
    constexpr std::array KINDS = {DeviceKind::CPU,  DeviceKind::A_GPU,   DeviceKind::Q_NPU,
                                  DeviceKind::CUDA, DeviceKind::WEB_GPU, DeviceKind::VULKAN};
    std::vector<BackendInfo> result;
    result.reserve(KINDS.size());
    std::scoped_lock lock(mutex_);
    for (const auto kind : KINDS) {
        const auto found = backends_.find(kind);
        if (found == backends_.end()) continue;
        const Device device{kind, device_index};
        const bool storage_available = found->second->is_available(device);
        result.push_back({kind, std::string(found->second->name()), found->second->device_name(device),
                          storage_available, storage_available && found->second->supports_execution(),
                          storage_available ? std::string{} : found->second->unavailable_reason(device)});
    }
    return result;
}

} // namespace kidi::tensor