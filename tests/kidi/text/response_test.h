#pragma once
// Checks shared by the ChatML tests and each model's own response format.

#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "kidi/text/response.h"

namespace kidi::test {

using text::parse_assistant_response;

/// Parsing a growing prefix never takes back reasoning, content or tool calls.
inline auto grows_monotonically(std::string_view text) -> bool {
    kidi::text::AssistantResponse previous;
    for (std::size_t size = 0; size <= text.size(); ++size) {
        const auto current = parse_assistant_response(text.substr(0, size), false);
        if (!current.reasoning.starts_with(previous.reasoning) || !current.content.starts_with(previous.content) ||
            current.tool_calls.size() < previous.tool_calls.size())
            return false;
        previous = current;
    }
    return true;
}

/// Text streamed in small pieces adds up to the response parsed at once.
inline auto expect_stream_matches_parse(const std::string& full) -> void {
    kidi::text::AssistantResponseStream stream;
    std::string reasoning, content;
    std::vector<kidi::text::ToolCall> calls;
    for (std::size_t pos = 0; pos < full.size(); pos += 3) {
        const auto diff = stream.append(std::string_view(full).substr(pos, 3));
        reasoning += diff.reasoning;
        content += diff.content;
        EXPECT_EQ(diff.first_tool_call, calls.size());
        calls.insert(calls.end(), diff.tool_calls.begin(), diff.tool_calls.end());
    }
    const auto tail = stream.finish(full);
    reasoning += tail.reasoning;
    content += tail.content;
    EXPECT_EQ(tail.first_tool_call, calls.size());
    calls.insert(calls.end(), tail.tool_calls.begin(), tail.tool_calls.end());

    const auto expected = parse_assistant_response(full);
    EXPECT_EQ(reasoning, expected.reasoning);
    EXPECT_EQ(content, expected.content);
    ASSERT_EQ(calls.size(), expected.tool_calls.size());
    for (std::size_t i = 0; i < calls.size(); ++i) {
        EXPECT_EQ(calls[i].name, expected.tool_calls[i].name);
        EXPECT_EQ(calls[i].arguments, expected.tool_calls[i].arguments);
    }
}

/// `opening` starts a `write_file` call whose arguments are still being generated.
inline auto expect_pending_tool_call(const std::string& opening) -> void {
    kidi::text::AssistantResponseStream stream;
    stream.append(opening);
    EXPECT_TRUE(stream.response().pending_tool_call) << opening;
    EXPECT_EQ(stream.response().pending_tool_name, "write_file") << opening;
    EXPECT_TRUE(stream.response().tool_calls.empty());
    const auto diff = stream.append("still generating a large file");
    EXPECT_TRUE(diff.reasoning.empty() && diff.content.empty() && diff.tool_calls.empty())
        << "Incomplete arguments must not become executable calls or answer text";
    EXPECT_EQ(diff.tool_name, "write_file") << opening;
    EXPECT_EQ(diff.tool_delta, "still generating a large file") << opening;
    EXPECT_TRUE(stream.response().pending_tool_call);
    EXPECT_TRUE(stream.append({}).empty()) << "A token-limit cut flushes without leaking partial arguments";
    stream.finish(opening + "still generating a large file");
    EXPECT_FALSE(stream.response().pending_tool_call);
}

} // namespace kidi::test
