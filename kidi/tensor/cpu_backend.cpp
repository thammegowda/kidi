#include "kidi/tensor/backend.h"
#include "kidi/checkpoint/safetensors/mapped.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <utility>

#include "ynnpack/composites/composites.h"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace kidi::tensor {
namespace {

constexpr std::size_t YNNPACK_ALIGNMENT = 256;
constexpr std::size_t MAPPED_THRESHOLD = std::size_t{1} << 20;

class CpuStorage final : public Storage {
public:
    CpuStorage(Device device, std::size_t size_bytes, std::size_t alignment)
        : device_(device), size_bytes_(size_bytes), writable_(true) {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__)
        if (size_bytes >= MAPPED_THRESHOLD && alignment <= 4096) {
            void* mapping = ::mmap(nullptr, size_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mapping != MAP_FAILED) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                if (size_bytes >= (std::size_t{2} << 20)) (void)::madvise(mapping, size_bytes, MADV_HUGEPAGE);
#endif
                owner_ = std::shared_ptr<const void>(
                    mapping, [size_bytes](const void* pointer) { ::munmap(const_cast<void*>(pointer), size_bytes); });
                data_ = static_cast<const std::byte*>(mapping);
                anonymous_mapped_ = true;
                return;
            }
        }
#endif
        auto* allocation = ::operator new(std::max<std::size_t>(size_bytes, 1), std::align_val_t(alignment));
        owner_ = std::shared_ptr<const void>(allocation, [alignment](const void* pointer) {
            ::operator delete(const_cast<void*>(pointer), std::align_val_t(alignment));
        });
        data_ = static_cast<const std::byte*>(allocation);
    }

    /// Zero-filled storage. Large buffers come straight from the kernel as zero pages that are committed on first
    /// write, so a mostly unused KV cache costs neither time nor resident memory.
    struct Zeroed {};
    CpuStorage(Device device, std::size_t size_bytes, std::size_t alignment, Zeroed)
        : device_(device), size_bytes_(size_bytes), writable_(true) {
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__)
        if (size_bytes >= MAPPED_THRESHOLD && alignment <= 4096) {
            void* mapping = ::mmap(nullptr, size_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mapping != MAP_FAILED) {
                owner_ = std::shared_ptr<const void>(
                    mapping, [size_bytes](const void* pointer) { ::munmap(const_cast<void*>(pointer), size_bytes); });
                data_ = static_cast<const std::byte*>(mapping);
                anonymous_mapped_ = true;
                return;
            }
        }
#endif
        auto* allocation = ::operator new(std::max<std::size_t>(size_bytes, 1), std::align_val_t(alignment));
        std::memset(allocation, 0, size_bytes);
        owner_ = std::shared_ptr<const void>(allocation, [alignment](const void* pointer) {
            ::operator delete(const_cast<void*>(pointer), std::align_val_t(alignment));
        });
        data_ = static_cast<const std::byte*>(allocation);
    }

    CpuStorage(Device device, std::span<const std::byte> bytes, std::shared_ptr<const void> owner)
        : device_(device), size_bytes_(bytes.size()), owner_(std::move(owner)), data_(bytes.data()), writable_(false) {}
    CpuStorage(Device device, std::span<std::byte> bytes, std::shared_ptr<void> owner)
        : device_(device), size_bytes_(bytes.size()), owner_(std::move(owner)), data_(bytes.data()), writable_(true) {}

    CpuStorage(const CpuStorage&) = delete;
    auto operator=(const CpuStorage&) -> CpuStorage& = delete;

    auto device() const noexcept -> Device override { return device_; }
    auto size_bytes() const noexcept -> std::size_t override { return size_bytes_; }
    auto mutable_data() noexcept -> std::byte* { return writable_ ? const_cast<std::byte*>(data_) : nullptr; }
    auto data() const noexcept -> const std::byte* { return data_; }
    auto writable() const noexcept -> bool { return writable_; }

    auto release_pages(std::size_t offset, std::size_t size_bytes, bool allow_anonymous) const noexcept
        -> void override {
        if (data_ == nullptr || offset >= size_bytes_ || size_bytes == 0) return;
        const auto length = std::min(size_bytes, size_bytes_ - offset);
        if (checkpoint::safetensors::MappedFile::release_any_pages(data_ + offset, length)) return;
#if (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__)
        if (!allow_anonymous || !anonymous_mapped_) return;
        const long raw_page = ::sysconf(_SC_PAGESIZE);
        if (raw_page <= 0) return;
        const auto page_size = static_cast<std::uintptr_t>(raw_page);
        const auto begin = reinterpret_cast<std::uintptr_t>(data_ + offset);
        const auto aligned_begin = (begin + page_size - 1) & ~(page_size - 1);
        const auto aligned_end = (begin + length) & ~(page_size - 1);
        if (aligned_end <= aligned_begin) return;
        const auto aligned_length = static_cast<std::size_t>(aligned_end - aligned_begin);
#if defined(__APPLE__)
        (void)::mmap(reinterpret_cast<void*>(aligned_begin), aligned_length, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
#else
        (void)::madvise(reinterpret_cast<void*>(aligned_begin), aligned_length, MADV_DONTNEED);
#endif
#else
        (void)allow_anonymous;
#endif
    }

private:
    Device device_;
    std::size_t size_bytes_;
    std::shared_ptr<const void> owner_;
    const std::byte* data_;
    bool writable_;
    bool anonymous_mapped_ = false;
};

auto cpu_storage(Storage& storage) -> Result<CpuStorage*> {
    auto* result = dynamic_cast<CpuStorage*>(&storage);
    if (result == nullptr) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "storage does not belong to YNNPACK backend"});
    }
    return result;
}

auto cpu_storage(const Storage& storage) -> Result<const CpuStorage*> {
    const auto* result = dynamic_cast<const CpuStorage*>(&storage);
    if (result == nullptr) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "storage does not belong to YNNPACK backend"});
    }
    return result;
}

auto check_copy_bounds(std::size_t storage_size, std::size_t offset, std::size_t copy_size) -> Result<void> {
    if (offset > storage_size || copy_size > storage_size - offset) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "tensor storage copy is out of bounds"});
    }
    return {};
}

class YnnpackBackend final : public Backend {
public:
    auto name() const noexcept -> std::string_view override { return "ynnpack"; }
    auto device_kind() const noexcept -> DeviceKind override { return DeviceKind::CPU; }
    auto is_available(Device device) const noexcept -> bool override {
        return device.kind == DeviceKind::CPU && device.index == 0;
    }
    auto is_host_accessible(Device device) const noexcept -> bool override { return is_available(device); }
    auto supports_execution() const noexcept -> bool override { return true; }
    auto unavailable_reason(Device) const -> std::string override { return "YNNPACK supports cpu:0 only"; }
    auto configure_profile(DeviceProfile& profile) const -> void override {
        std::uint16_t bits = 0;
        for (const int width : {2, 4, 8})
            if (::ynn::is_symmetric_linear_supported(width))
                bits |= static_cast<std::uint16_t>(std::uint16_t{1} << width);
        profile.native_packed_bits = bits;
    }
    auto free_memory(Device device) const noexcept -> std::size_t override {
        if (!is_available(device)) return 0;
        // MemAvailable counts reclaimable page cache, which mapped checkpoints fill quickly.
        if (auto* meminfo = std::fopen("/proc/meminfo", "r")) {
            char line[128];
            unsigned long long kib = 0;
            while (std::fgets(line, sizeof line, meminfo))
                if (std::sscanf(line, "MemAvailable: %llu kB", &kib) == 1) break;
            std::fclose(meminfo);
            if (kib) return static_cast<std::size_t>(kib) * 1024;
        }
#ifdef _SC_AVPHYS_PAGES
        const auto pages = sysconf(_SC_AVPHYS_PAGES), size = sysconf(_SC_PAGESIZE);
        if (pages > 0 && size > 0) return static_cast<std::size_t>(pages) * static_cast<std::size_t>(size);
#endif
        return 0;
    }

    auto allocate(Device device, std::size_t size_bytes, std::size_t alignment) const
        -> Result<std::shared_ptr<Storage>> override {
        if (!is_available(device)) {
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, unavailable_reason(device)});
        }
        alignment = std::max(alignment, YNNPACK_ALIGNMENT);
        if ((alignment & (alignment - 1)) != 0) {
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "tensor alignment must be a power of two"});
        }
        try {
            return std::shared_ptr<Storage>(new CpuStorage(device, size_bytes, alignment));
        } catch (const std::bad_alloc&) {
            return std::unexpected(Error{ErrorCode::RUNTIME, "failed to allocate CPU tensor storage"});
        }
    }

    auto allocate_zeroed(Device device, std::size_t size_bytes, std::size_t alignment) const
        -> Result<std::shared_ptr<Storage>> override {
        if (!is_available(device)) {
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, unavailable_reason(device)});
        }
        alignment = std::max(alignment, YNNPACK_ALIGNMENT);
        if ((alignment & (alignment - 1)) != 0) {
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "tensor alignment must be a power of two"});
        }
        try {
            return std::shared_ptr<Storage>(new CpuStorage(device, size_bytes, alignment, CpuStorage::Zeroed{}));
        } catch (const std::bad_alloc&) {
            return std::unexpected(Error{ErrorCode::RUNTIME, "failed to allocate CPU tensor storage"});
        }
    }

    auto wrap_host(Device device, std::span<const std::byte> bytes, std::shared_ptr<const void> owner) const
        -> Result<std::shared_ptr<Storage>> override {
        if (!is_available(device)) {
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, unavailable_reason(device)});
        }
        if (!owner && !bytes.empty()) {
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "external tensor storage requires an owner"});
        }
        return std::shared_ptr<Storage>(new CpuStorage(device, bytes, std::move(owner)));
    }

    auto wrap_host_mutable(Device device, std::span<std::byte> bytes, std::shared_ptr<void> owner) const
        -> Result<std::shared_ptr<Storage>> override {
        if (!is_available(device)) {
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, unavailable_reason(device)});
        }
        if (!owner && !bytes.empty()) {
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "external tensor storage requires an owner"});
        }
        return std::shared_ptr<Storage>(new CpuStorage(device, bytes, std::move(owner)));
    }

    auto copy_from_host(Storage& destination, std::size_t destination_offset, std::span<const std::byte> source) const
        -> Result<void> override {
        auto storage = cpu_storage(destination);
        if (!storage) return std::unexpected(std::move(storage.error()));
        if (!(*storage)->writable()) {
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "cannot write to read-only tensor storage"});
        }
        auto bounds = check_copy_bounds((*storage)->size_bytes(), destination_offset, source.size());
        if (!bounds) return bounds;
        std::memcpy((*storage)->mutable_data() + destination_offset, source.data(), source.size());
        return {};
    }

    auto copy_to_host(const Storage& source, std::size_t source_offset, std::span<std::byte> destination) const
        -> Result<void> override {
        auto storage = cpu_storage(source);
        if (!storage) return std::unexpected(std::move(storage.error()));
        auto bounds = check_copy_bounds((*storage)->size_bytes(), source_offset, destination.size());
        if (!bounds) return bounds;
        std::memcpy(destination.data(), (*storage)->data() + source_offset, destination.size());
        return {};
    }

    auto host_view(Storage& storage) const -> Result<std::span<std::byte>> override {
        auto typed = cpu_storage(storage);
        if (!typed) return std::unexpected(std::move(typed.error()));
        if (!(*typed)->writable()) {
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "tensor storage is read-only"});
        }
        return std::span<std::byte>((*typed)->mutable_data(), (*typed)->size_bytes());
    }

    auto host_view(const Storage& storage) const -> Result<std::span<const std::byte>> override {
        auto typed = cpu_storage(storage);
        if (!typed) return std::unexpected(std::move(typed.error()));
        return std::span<const std::byte>((*typed)->data(), (*typed)->size_bytes());
    }

    auto synchronize(Device device) const -> Result<void> override {
        if (!is_available(device)) {
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, unavailable_reason(device)});
        }
        return {};
    }
};

} // namespace

auto make_ynnpack_backend() -> std::shared_ptr<Backend> { return std::make_shared<YnnpackBackend>(); }

} // namespace kidi::tensor