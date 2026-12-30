#include "kidi/text/tool/format.h"

#include <array>
#include <string>

namespace kidi::text::tool {
namespace {
using json = nlohmann::ordered_json;

auto parse_function(std::string_view opening, std::string_view body) -> std::optional<ToolCall> {
    constexpr std::string_view prefix = "<function=";
    if (!opening.starts_with(prefix) || opening.back() != '>') return std::nullopt;
    auto name = trim(opening.substr(prefix.size(), opening.size() - prefix.size() - 1));
    if (name.empty()) return std::nullopt;
    json arguments = json::object();
    while (!body.empty()) {
        const auto start = body.find("<parameter=");
        if (start == std::string_view::npos) break;
        const auto name_end = body.find('>', start);
        const auto value_end = body.find("</parameter>", name_end);
        if (name_end == std::string_view::npos || value_end == std::string_view::npos) return std::nullopt;
        auto key = trim(body.substr(start + 11, name_end - start - 11));
        auto value = trim(body.substr(name_end + 1, value_end - name_end - 1));
        if (key.empty()) return std::nullopt;
        auto parsed = json::parse(value, nullptr, false);
        arguments[std::string(key)] = parsed.is_discarded() ? json(std::string(value)) : std::move(parsed);
        body.remove_prefix(value_end + 12);
    }
    return ToolCall{std::string(name), std::move(arguments)};
}

constexpr std::array<std::string_view, 8> markers{"<think>",     "</think>",     "<analysis>", "</analysis>",
                                                  "<tool_call>", "</tool_call>", "<function=", "</function>"};

auto function_segment(std::string_view text, std::size_t position, bool complete) -> Fragment {
    constexpr std::string_view opening = "<function=", closing = "</function>";
    const auto open = text.find('>', position + opening.size());
    const auto end = open == std::string_view::npos ? std::string_view::npos : text.find(closing, open + 1);
    Fragment result;
    if (open == std::string_view::npos || end == std::string_view::npos) {
        if (!complete) {
            result.response.pending_tool_call = true;
            if (open != std::string_view::npos) {
                result.response.pending_tool_name =
                    std::string(trim(text.substr(position + opening.size(), open - position - opening.size())));
                auto tail = text.substr(open + 1);
                if (const auto marker = tail.rfind('<');
                    marker != std::string_view::npos && partial_marker(tail.substr(marker)))
                    tail = tail.substr(0, marker);
                result.response.pending_tool_text = std::string(tail);
            }
        } else
            result.response.content = std::string(text.substr(position));
        result.consumed = text.size() - position;
        return result;
    }
    const auto header = text.substr(position, open - position + 1);
    const auto body = text.substr(open + 1, end - open - 1);
    if (auto call = parse_function(header, body))
        result.response.tool_calls.push_back(std::move(*call));
    else
        result.response.content = std::string(text.substr(position, end + closing.size() - position));
    result.consumed = end + closing.size() - position;
    return result;
}

auto parse(std::string_view text, std::size_t position, std::string_view marker,
           bool complete) -> std::optional<Fragment> {
    if (marker == "<think>" || marker == "<analysis>") return Fragment{.consumed = marker.size(), .reasoning = true};
    if (marker == "</think>" || marker == "</analysis>") return Fragment{.consumed = marker.size(), .reasoning = false};
    if (marker == "</tool_call>" || marker == "</function>") return std::nullopt;
    if (marker == "<function=") return function_segment(text, position, complete);
    if (marker != "<tool_call>") return std::nullopt;
    constexpr std::string_view closing = "</tool_call>", function = "<function=";
    const auto begin = position + marker.size();
    const auto end = text.find(closing, begin);
    const auto nested = text.find(function, begin);
    if (nested != std::string_view::npos && (end == std::string_view::npos || nested < end)) {
        auto result = function_segment(end == std::string_view::npos ? text : text.substr(0, end), nested,
                                       complete || end != std::string_view::npos);
        if (end != std::string_view::npos)
            result.consumed = end + closing.size() - position;
        else if (!result.response.pending_tool_call && !result.response.tool_calls.empty())
            result.consumed = nested + result.consumed - position;
        else
            result.consumed = text.size() - position;
        return result;
    }
    return tagged_call(text, position, marker, closing, complete);
}

} // namespace

auto chatml_format() -> const Format& {
    static const Format format{"chatml", markers, {}, nullptr, parse};
    return format;
}

} // namespace kidi::text::tool
