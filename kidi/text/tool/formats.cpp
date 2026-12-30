#include "kidi/text/tool/format.h"

#include <algorithm>
#include <array>

namespace kidi::text::tool {

auto formats() -> std::span<const Format> {
    static const std::array formats{inkling_format(), chatml_format(), gemma_format(), muse_format()};
    return formats;
}

auto partial_marker(std::string_view value) -> bool {
    return std::ranges::any_of(formats(), [&](const auto& format) {
        return std::ranges::any_of(
            format.markers, [&](auto marker) { return value.size() < marker.size() && marker.starts_with(value); });
    });
}

} // namespace kidi::text::tool
