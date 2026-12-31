#include "kidi/model/gemma4/tool_format.h"

#include <array>

namespace kidi::text::tool {
namespace {

constexpr std::array<std::string_view, 5> markers{"<|channel>thought\n", "<|channel>analysis\n", "<channel|>",
                                                  "<|tool_call>", "<tool_call|>"};

auto parse(std::string_view text, std::size_t position, std::string_view marker, bool complete)
    -> std::optional<Fragment> {
    if (marker == "<|channel>thought\n" || marker == "<|channel>analysis\n")
        return Fragment{.consumed = marker.size(), .reasoning = true};
    if (marker == "<channel|>") return Fragment{.consumed = marker.size(), .reasoning = false};
    if (marker == "<tool_call|>") return std::nullopt;
    if (marker == "<|tool_call>") return tagged_call(text, position, marker, "<tool_call|>", complete);
    return std::nullopt;
}

} // namespace
} // namespace kidi::text::tool

namespace kidi::model {

auto gemma4_tool_format() -> const text::tool::Format& {
    static const text::tool::Format format{"gemma", text::tool::markers, {}, text::tool::parse};
    return format;
}

} // namespace kidi::model
