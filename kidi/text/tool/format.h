#pragma once

#include "kidi/text/response.h"

#include <optional>
#include <span>
#include <string_view>

namespace kidi::text::tool {

struct Fragment {
    /// Bytes consumed from the supplied position, including an opening marker.
    std::size_t consumed = 0;
    AssistantResponse response;
    /// Changes the core's plain-text/reasoning state for subsequent input.
    std::optional<bool> reasoning;
};

struct Format {
    std::string_view name;
    std::span<const std::string_view> markers;
    /// A marker that requires parsing the entire response (e.g. Inkling message blocks).
    std::string_view whole_marker;
    /// Optional dialect header normalization before the core scans markers.
    auto (*normalize)(std::string_view text, bool complete) -> std::optional<std::string> = nullptr;
    /// Null means the marker is literal in this context; incomplete calls may consume the remainder.
    auto (*parse)(std::string_view text, std::size_t position, std::string_view marker,
                  bool complete) -> std::optional<Fragment>;
};

auto formats() -> std::span<const Format>;
auto partial_marker(std::string_view value) -> bool;
auto trim(std::string_view value) -> std::string_view;
auto tool_call(std::string_view body, std::string_view header = {}) -> std::optional<ToolCall>;
auto infer_tool_name(std::string_view body) -> std::string;
auto tagged_call(std::string_view text, std::size_t position, std::string_view opening, std::string_view closing,
                 bool complete) -> Fragment;

auto inkling_format() -> const Format&;
auto chatml_format() -> const Format&;
auto gemma_format() -> const Format&;
auto muse_format() -> const Format&;

} // namespace kidi::text::tool
