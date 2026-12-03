#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <utility>

namespace kidi::core {
namespace detail {

constexpr auto is_enum_space(char ch) noexcept -> bool {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

constexpr auto count_enum_entries(std::string_view raw) noexcept -> std::size_t {
    std::size_t count = 0;
    bool in_token = false;
    for (const char ch : raw) {
        if (ch == ',') {
            if (in_token) ++count;
            in_token = false;
        } else if (!is_enum_space(ch)) {
            in_token = true;
        }
    }
    if (in_token) ++count;
    return count;
}

template <std::size_t N>
constexpr auto normalize_enum_names(std::string_view raw) noexcept -> std::array<char, N> {
    std::array<char, N> out{};
    for (std::size_t i = 0; i < N; ++i) {
        char ch = raw[i];
        if (ch >= 'A' && ch <= 'Z')
            ch = static_cast<char>(ch - 'A' + 'a');
        else if (ch == '_')
            ch = '-';
        out[i] = ch;
    }
    return out;
}

template <std::size_t Count, std::size_t N>
constexpr auto slice_enum_names(const std::array<char, N>& normalized) noexcept -> std::array<std::string_view, Count> {
    std::array<std::string_view, Count> names{};
    std::size_t idx = 0;
    std::size_t pos = 0;
    while (pos < N && idx < Count) {
        while (pos < N && (is_enum_space(normalized[pos]) || normalized[pos] == ',')) ++pos;
        const std::size_t start = pos;
        while (pos < N && normalized[pos] != ',' && normalized[pos] != '=') ++pos;
        std::size_t end = pos;
        while (end > start && is_enum_space(normalized[end - 1])) --end;
        if (end > start) names[idx++] = std::string_view(normalized.data() + start, end - start);
        while (pos < N && normalized[pos] != ',') ++pos;
    }
    return names;
}

template <typename E, std::size_t Count>
constexpr auto make_enum_values() noexcept -> std::array<E, Count> {
    std::array<E, Count> values{};
    for (std::size_t i = 0; i < Count; ++i) values[i] = static_cast<E>(i);
    return values;
}

} // namespace detail

template <typename E>
using EnumTraits = decltype(kidi_enum_traits(static_cast<E*>(nullptr)));

template <typename E>
constexpr auto enum_names() noexcept -> const auto& {
    return EnumTraits<E>::NAMES;
}

template <typename E>
constexpr auto enum_values() noexcept -> const auto& {
    return EnumTraits<E>::VALUES;
}

template <typename E>
constexpr auto enum_to_string(E value) noexcept -> std::string_view {
    const auto index = static_cast<std::size_t>(std::to_underlying(value));
    if (index < EnumTraits<E>::NAMES.size()) return EnumTraits<E>::NAMES[index];
    std::unreachable();
}

template <typename E>
constexpr auto parse_enum(std::string_view name) noexcept -> std::optional<E> {
    const auto& names = EnumTraits<E>::NAMES;
    for (std::size_t index = 0; index < names.size(); ++index) {
        if (names[index] == name) return EnumTraits<E>::VALUES[index];
    }
    return std::nullopt;
}

} // namespace kidi::core

/// Defines a contiguous 0-based `enum class EnumName { ... }` together with ADL traits, `to_string(v)`,
/// `kidi::core::parse_enum<EnumName>(s)`, `kidi::core::enum_names<EnumName>()`, and
/// `kidi::core::enum_values<EnumName>()`. Names are derived at compile time by lowercasing and mapping `_` to `-`.
#define KIDI_DEFINE_ENUM(EnumName, ...)                                                                        \
    enum class EnumName { __VA_ARGS__ };                                                                       \
    struct EnumName##Traits {                                                                                  \
        static constexpr std::string_view RAW = #__VA_ARGS__;                                                  \
        static constexpr std::size_t COUNT = ::kidi::core::detail::count_enum_entries(RAW);                    \
        static constexpr auto STORAGE = ::kidi::core::detail::normalize_enum_names<RAW.size()>(RAW);           \
        static constexpr auto VALUES = ::kidi::core::detail::make_enum_values<EnumName, COUNT>();              \
        static constexpr auto NAMES = ::kidi::core::detail::slice_enum_names<COUNT>(STORAGE);                  \
    };                                                                                                         \
    constexpr auto kidi_enum_traits(EnumName*) noexcept -> EnumName##Traits { return {}; }                     \
    constexpr auto to_string(EnumName value) noexcept -> std::string_view {                                    \
        return ::kidi::core::enum_to_string(value);                                                            \
    }                                                                                                          \
    static_assert(EnumName##Traits::COUNT > 0)
