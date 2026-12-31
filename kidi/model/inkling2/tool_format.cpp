#include "kidi/model/inkling2/tool_format.h"

#include <algorithm>
#include <array>
#include <string>

namespace kidi::text::tool {
namespace {
enum class Block { TEXT, REASONING, TOOL, HEADER };

auto parse_message_blocks(std::string_view text, bool complete) -> AssistantResponse {
    AssistantResponse response;
    auto block = Block::TEXT;
    std::string header, body;
    const auto finish = [&] {
        if (block == Block::REASONING) response.reasoning += body;
        if (block == Block::TEXT) response.content += body;
        if (block == Block::TOOL) {
            if (auto call = tool_call(body, header))
                response.tool_calls.push_back(std::move(*call));
            else
                response.content += body;
        }
        block = Block::TEXT;
        header.clear();
        body.clear();
    };
    if (!complete && text.ends_with('<')) text.remove_suffix(1);
    std::size_t position = 0;
    while (position < text.size()) {
        const auto open = text.find("<|", position);
        const auto plain = text.substr(position, open == std::string_view::npos ? open : open - position);
        (block == Block::HEADER ? header : body) += plain;
        if (open == std::string_view::npos) break;
        const auto close = text.find("|>", open + 2);
        if (close == std::string_view::npos && !complete) {
            if (partial_marker(text.substr(open))) break;
            body += text.substr(open, 2);
            position = open + 2;
            continue;
        }
        const auto length = close == std::string_view::npos ? 0 : close + 2 - open;
        position = open + std::max<std::size_t>(length, 2);
        const auto marker = text.substr(open, std::max<std::size_t>(length, 2));
        if (!length) {
            (block == Block::HEADER ? header : body) += marker;
        } else if (marker == "<|message_model|>") {
            finish();
            block = Block::HEADER;
        } else if (marker == "<|end_message|>" || marker == "<|content_model_end_sampling|>") {
            finish();
        } else if (marker == "<|content_thinking|>") {
            if (block != Block::HEADER) finish();
            block = Block::REASONING;
        } else if (marker == "<|content_invoke_tool_json|>") {
            if (block != Block::HEADER) finish();
            block = Block::TOOL;
        } else if (marker == "<|content_text|>" || marker == "<|content_invoke_tool_text|>" ||
                   marker == "<|content_tool_error|>") {
            if (block != Block::HEADER) finish();
            block = Block::TEXT;
        } else {
            (block == Block::HEADER ? header : body) += marker;
        }
    }
    response.pending_tool_call = block == Block::TOOL && !complete;
    if (response.pending_tool_call) {
        response.pending_tool_name = std::string(trim(header));
        response.pending_tool_text = body;
    }
    if (block != Block::TOOL || complete) finish();
    return response;
}

constexpr std::array<std::string_view, 8> markers{"<|message_model|>",
                                                  "<|end_message|>",
                                                  "<|content_model_end_sampling|>",
                                                  "<|content_thinking|>",
                                                  "<|content_invoke_tool_json|>",
                                                  "<|content_text|>",
                                                  "<|content_invoke_tool_text|>",
                                                  "<|content_tool_error|>"};

auto parse(std::string_view text, std::size_t position, std::string_view marker, bool complete)
    -> std::optional<Fragment> {
    if (marker == "<|end_message|>" || marker == "<|content_model_end_sampling|>") return std::nullopt;
    const auto start = marker == "<|message_model|>" ? 0 : position;
    return Fragment{.consumed = text.size() - start, .response = parse_message_blocks(text.substr(start), complete)};
}

} // namespace
} // namespace kidi::text::tool

namespace kidi::model {

auto inkling2_tool_format() -> const text::tool::Format& {
    static const text::tool::Format format{"inkling", text::tool::markers, "<|message_model|>", text::tool::parse};
    return format;
}

} // namespace kidi::model
