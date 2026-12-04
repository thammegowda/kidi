#pragma once

#include <array>
#include <charconv>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "kidi/tensor/dtype.h"

namespace kidi::tensor {

enum class DeviceKind {
    CPU,
    Q_NPU,
    CUDA,
    A_GPU,
    WEB_GPU,
    VULKAN,
    COUNT,
};

/// Fixed array indexed directly by a dense scoped enum whose last enumerator is `COUNT`.
template <class Enum, class T>
struct EnumArray {
    static constexpr std::size_t SIZE = static_cast<std::size_t>(Enum::COUNT);
    std::array<T, SIZE> values{};

    static constexpr auto valid(Enum key) noexcept -> bool { return static_cast<std::size_t>(key) < SIZE; }
    constexpr auto operator[](Enum key) noexcept -> T& { return values[static_cast<std::size_t>(key)]; }
    constexpr auto operator[](Enum key) const noexcept -> const T& { return values[static_cast<std::size_t>(key)]; }
    constexpr auto fill(const T& value) -> void { values.fill(value); }
    static constexpr auto size() noexcept -> std::size_t { return SIZE; }
};

enum class TokenSelection { HOST, DEVICE, BATCHED_DEVICE, CHAINED_DEVICE };
enum class TransformerSupport { NONE, QUANTIZED, GENERAL };
enum class AudioExecution { NONE, LOWERED, NATIVE };
enum class HostAccess { DIRECT, EXPLICIT_TRANSFER, DEFERRED_TRANSFER };
enum class ParameterResidency { DEVICE, HOST, HOST_QUANTIZED };
enum class ParameterRole { PROJECTION, EMBEDDING, NORMALIZATION, AUDIO };
enum class ParameterKind { FLOAT, QUANTIZED, PREPARED_VECTOR };
enum class FeedForwardKernel { COMPOSED, PACKED_GATE, PACKED_SMALL, PACKED_LARGE, PACKED_INT8 };
enum class PrefillStrategy { FULL, LAST_TOKEN, SHARED_KV_TAIL };
enum class ParameterBinding { PREPARED, DYNAMIC_LINEAR, DYNAMIC };

inline constexpr std::uint16_t PACKED_INT8 = std::uint16_t{1} << 8;
inline constexpr std::uint16_t PACKED_LOW_BIT =
    (std::uint16_t{1} << 2) | (std::uint16_t{1} << 4) | (std::uint16_t{1} << 8);

struct DeviceProfile {
    // Compute & sampling capabilities
    bool host = false;
    TransformerSupport transformer = TransformerSupport::NONE;
    AudioExecution audio = AudioExecution::NONE;
    bool embedding = false;
    bool embedding_sum = false;
    std::uint16_t native_packed_bits = 0;
    TokenSelection token_selection = TokenSelection::HOST;
    bool diffusion = false;

    // Attention & memory capabilities
    std::size_t int8_cache_tokens = 0;
    bool fused_attention = false;
    /// Floating KV-cache dtypes that scatter writes and attention reads directly from FP32 activations.
    DTypeSet mixed_cache_dtypes{};
    HostAccess host_access = HostAccess::EXPLICIT_TRANSFER;
    bool offset_views = false;

    // Parameter residency
    ParameterResidency projection_residency = ParameterResidency::DEVICE;
    ParameterResidency embedding_residency = ParameterResidency::DEVICE;
    ParameterResidency normalization_residency = ParameterResidency::DEVICE;
    ParameterResidency audio_residency = ParameterResidency::DEVICE;
    ParameterResidency vector_residency = ParameterResidency::DEVICE;

    // Execution policy
    FeedForwardKernel gelu_kernel = FeedForwardKernel::COMPOSED;
    FeedForwardKernel silu_kernel = FeedForwardKernel::COMPOSED;
    std::int32_t gelu_low_bit_prefill_max_width = 0;
    PrefillStrategy prefill = PrefillStrategy::FULL;
    bool crop_history = false;
    std::size_t attention_query_rows = 512;
    std::size_t decode_ahead_tokens = 1;
    bool host_staged_codec_tokens = false;
    std::size_t region_layers = 0;
    std::size_t replay_cache_capacity = 8;
    bool eager_generator = false; ///< Android OmniVoice generator steps run eagerly.
    ParameterBinding parameter_binding = ParameterBinding::PREPARED;
    bool vector_decode_projection = false;
    std::size_t operator_cache_capacity = 4096;

    constexpr auto supports(TransformerSupport required) const noexcept -> bool { return transformer >= required; }
    constexpr auto supports(TokenSelection selection) const noexcept -> bool {
        if (selection == TokenSelection::HOST) return true;
        if (selection == TokenSelection::DEVICE) return token_selection != TokenSelection::HOST;
        return token_selection == selection;
    }
    constexpr auto native_audio() const noexcept -> bool { return audio == AudioExecution::NATIVE; }
    constexpr auto supports_native_calibrated_packed(std::int32_t bits) const noexcept -> bool {
        return bits > 0 && bits < 16 && (native_packed_bits & (std::uint16_t{1} << bits)) != 0;
    }
    /// Whether a floating KV cache stored as `cache` can serve `activation` keys, values, and queries.
    constexpr auto accepts_cache(DType activation, DType cache) const noexcept -> bool {
        return activation == cache || (activation == DType::F32 && mixed_cache_dtypes.contains(cache));
    }
    constexpr auto deferred_transfers() const noexcept -> bool { return host_access == HostAccess::DEFERRED_TRANSFER; }
    constexpr auto requires_staging() const noexcept -> bool { return host_access == HostAccess::EXPLICIT_TRANSFER; }
    constexpr auto supports_audio_transformer() const noexcept -> bool {
        return supports(TransformerSupport::QUANTIZED) && embedding && audio != AudioExecution::NONE;
    }
    constexpr auto supports_diffusion_feedback() const noexcept -> bool { return embedding_sum && diffusion; }
    constexpr auto on_host(ParameterRole role, ParameterKind kind) const noexcept -> bool {
        auto residency = [&] {
            switch (role) {
                case ParameterRole::PROJECTION:
                    return projection_residency;
                case ParameterRole::EMBEDDING:
                    return embedding_residency;
                case ParameterRole::NORMALIZATION:
                    return normalization_residency;
                case ParameterRole::AUDIO:
                    return audio_residency;
            }
            std::unreachable();
        }();
        if (kind == ParameterKind::PREPARED_VECTOR && vector_residency != ParameterResidency::DEVICE)
            residency = vector_residency;
        return residency == ParameterResidency::HOST ||
               (residency == ParameterResidency::HOST_QUANTIZED && kind != ParameterKind::FLOAT);
    }
};

#if defined(__EMSCRIPTEN__)
inline constexpr auto CPU_GELU_KERNEL = FeedForwardKernel::COMPOSED;
#else
inline constexpr auto CPU_GELU_KERNEL = FeedForwardKernel::PACKED_LARGE;
#endif

consteval auto make_default_device_profiles() -> EnumArray<DeviceKind, DeviceProfile> {
    EnumArray<DeviceKind, DeviceProfile> profiles{};
    profiles[DeviceKind::CPU] = {
        .host = true,
        .transformer = TransformerSupport::GENERAL,
        .audio = AudioExecution::LOWERED,
        .embedding = true,
        .int8_cache_tokens = 512,
        .mixed_cache_dtypes = {DType::BF16},
        .host_access = HostAccess::DIRECT,
        .offset_views = true,
        .gelu_kernel = CPU_GELU_KERNEL,
        .silu_kernel = FeedForwardKernel::PACKED_GATE,
        .prefill = PrefillStrategy::LAST_TOKEN,
        .crop_history = true,
        .eager_generator = true,
    };
    profiles[DeviceKind::CUDA] = {
        .transformer = TransformerSupport::QUANTIZED,
        .audio = AudioExecution::NATIVE,
        .embedding = true,
        .embedding_sum = true,
        .token_selection = TokenSelection::CHAINED_DEVICE,
        .diffusion = true,
        .mixed_cache_dtypes = {DType::BF16},
        .audio_residency = ParameterResidency::HOST,
        .gelu_kernel = FeedForwardKernel::PACKED_GATE,
        .silu_kernel = FeedForwardKernel::PACKED_GATE,
        .crop_history = true,
        .decode_ahead_tokens = 16,
    };
    profiles[DeviceKind::A_GPU] = {
        .transformer = TransformerSupport::GENERAL,
        .audio = AudioExecution::NATIVE,
        .native_packed_bits = PACKED_INT8,
        .token_selection = TokenSelection::BATCHED_DEVICE,
        .fused_attention = true,
        .mixed_cache_dtypes = {DType::BF16},
        .host_access = HostAccess::DIRECT,
        .projection_residency = ParameterResidency::HOST_QUANTIZED,
        .embedding_residency = ParameterResidency::HOST,
        .audio_residency = ParameterResidency::HOST,
        .gelu_kernel = FeedForwardKernel::PACKED_INT8,
        .silu_kernel = FeedForwardKernel::PACKED_GATE,
        .prefill = PrefillStrategy::SHARED_KV_TAIL,
        .host_staged_codec_tokens = true,
        .parameter_binding = ParameterBinding::DYNAMIC_LINEAR,
        .vector_decode_projection = true,
    };
    profiles[DeviceKind::WEB_GPU] = {
        .transformer = TransformerSupport::QUANTIZED,
        .audio = AudioExecution::NATIVE,
        .embedding = true,
        .embedding_sum = true,
        .native_packed_bits = PACKED_LOW_BIT,
        .token_selection = TokenSelection::DEVICE,
        .diffusion = true,
        .int8_cache_tokens = std::numeric_limits<std::size_t>::max(),
        .host_access = HostAccess::DEFERRED_TRANSFER,
        .offset_views = true,
        .vector_residency = ParameterResidency::HOST,
        .gelu_kernel = FeedForwardKernel::PACKED_SMALL,
        .crop_history = true,
        .attention_query_rows = std::numeric_limits<std::int64_t>::max(),
        .region_layers = 4,
        .replay_cache_capacity = 4,
        .parameter_binding = ParameterBinding::DYNAMIC,
        .operator_cache_capacity = 2048,
    };
    profiles[DeviceKind::VULKAN] = {
        .transformer = TransformerSupport::QUANTIZED,
        .embedding = true,
        .native_packed_bits = PACKED_LOW_BIT,
        .token_selection = TokenSelection::DEVICE,
        .int8_cache_tokens = 512,
        .host_access = HostAccess::DIRECT,
        .offset_views = true,
        .projection_residency = ParameterResidency::HOST,
        .embedding_residency = ParameterResidency::HOST,
        .normalization_residency = ParameterResidency::HOST,
        .gelu_kernel = FeedForwardKernel::PACKED_LARGE,
        .silu_kernel = FeedForwardKernel::PACKED_LARGE,
        .prefill = PrefillStrategy::LAST_TOKEN,
        .crop_history = true,
        .eager_generator = true,
    };
    return profiles;
}

inline constexpr auto DEFAULT_DEVICE_PROFILES = make_default_device_profiles();

/// Returns the runtime-adapted profile for `kind`, configured by its registered backend once available.
auto device_profile(DeviceKind kind) -> const DeviceProfile&;

struct Device {
    DeviceKind kind = DeviceKind::CPU;
    std::int32_t index = 0;

    auto profile() const -> const DeviceProfile& { return device_profile(kind); }
    constexpr auto default_profile() const noexcept -> const DeviceProfile& { return DEFAULT_DEVICE_PROFILES[kind]; }
    auto parameter_device(ParameterRole role, ParameterKind parameter_kind = ParameterKind::FLOAT) const -> Device {
        return profile().on_host(role, parameter_kind) ? Device::cpu() : *this;
    }

    static constexpr auto cpu(std::int32_t index = 0) noexcept -> Device { return {DeviceKind::CPU, index}; }

    static constexpr auto qualcomm_npu(std::int32_t index = 0) noexcept -> Device { return {DeviceKind::Q_NPU, index}; }

    static constexpr auto cuda(std::int32_t index = 0) noexcept -> Device { return {DeviceKind::CUDA, index}; }

    static constexpr auto apple_gpu(std::int32_t index = 0) noexcept -> Device { return {DeviceKind::A_GPU, index}; }

    static constexpr auto web_gpu(std::int32_t index = 0) noexcept -> Device { return {DeviceKind::WEB_GPU, index}; }

    static constexpr auto vulkan(std::int32_t index = 0) noexcept -> Device { return {DeviceKind::VULKAN, index}; }

    friend auto operator==(const Device&, const Device&) -> bool = default;
};

inline auto parse_cuda_device(std::string_view value) -> std::optional<Device> {
    if (value == "cuda") return Device::cuda();
    if (!value.starts_with("cuda:")) return std::nullopt;
    value.remove_prefix(5);
    if (value.empty() || value.front() < '0' || value.front() > '9') return std::nullopt;
    std::int32_t index = 0;
    const auto [end, status] = std::from_chars(value.data(), value.data() + value.size(), index);
    if (status != std::errc{} || end != value.data() + value.size() || index < 0) return std::nullopt;
    return Device::cuda(index);
}

constexpr auto to_string(DeviceKind kind) noexcept -> std::string_view {
    switch (kind) {
        case DeviceKind::CPU:
            return "cpu";
        case DeviceKind::Q_NPU:
            return "q_npu";
        case DeviceKind::CUDA:
            return "cuda";
        case DeviceKind::A_GPU:
            return "a_gpu";
        case DeviceKind::WEB_GPU:
            return "web_gpu";
        case DeviceKind::VULKAN:
            return "vulkan";
        case DeviceKind::COUNT:
            return "unknown";
    }
    std::unreachable();
}

inline auto to_string(Device device) -> std::string {
    return std::string(to_string(device.kind)) + ':' + std::to_string(device.index);
}

} // namespace kidi::tensor