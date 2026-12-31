#include "kidi/model/registry.h"
#include "kidi/text/tool/format.h"

#include <algorithm>
#include <vector>

namespace kidi::text::tool {

auto formats() -> std::span<const Format> {
    static const auto formats = [] {
        std::vector result{chatml_format()};
        for (const auto& model : model::registered_models())
            if (model.tool_format) result.push_back(model.tool_format());
        return result;
    }();
    return formats;
}

auto partial_marker(std::string_view value) -> bool {
    return std::ranges::any_of(formats(), [&](const auto& format) {
        return std::ranges::any_of(
            format.markers, [&](auto marker) { return value.size() < marker.size() && marker.starts_with(value); });
    });
}

} // namespace kidi::text::tool
