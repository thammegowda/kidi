#include "kidi/text/tool/format.h"

#include <array>

namespace kidi::text::tool {
namespace {

constexpr std::array<std::string_view, 5> markers{"<|channel>thought\n", "<|channel>analysis\n", "<channel|>",
                                                  "<|tool_call>", "<tool_call|>"};

auto parse(std::string_view text, std::size_t position, std::string_view marker,
           bool complete) -> std::optional<Fragment> {
    if (marker == "<|channel>thought\n" || marker == "<|channel>analysis\n")
        return Fragment{.consumed = marker.size(), .reasoning = true};
    if (marker == "<channel|>") return Fragment{.consumed = marker.size(), .reasoning = false};
    if (marker == "<tool_call|>") return std::nullopt;
    if (marker == "<|tool_call>") return tagged_call(text, position, marker, "<tool_call|>", complete);
    return std::nullopt;
}

} // namespace

auto gemma_format() -> const Format& {
    static const Format format{"gemma", markers, {}, nullptr, parse};
    return format;
}

} // namespace kidi::text::tool
