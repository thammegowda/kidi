#include "tests/kidi/text/response_test.h"

namespace {

using namespace kidi::test;

const std::string THINKING = "<|message_model|><|content_thinking|>add them<|end_message|>";
const std::string CALLS =
    "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"a.py\"}}"
    "<|end_message|><|message_model|>bash<|content_invoke_tool_json|>{\"args\":{\"command\":\"ls\"}}"
    "<|end_message|><|content_model_end_sampling|>";

TEST(ToolFormatTest, ThinkingAndText) {
    const std::string inkling_answer =
        "<|message_model|><|content_text|>391<|end_message|><|content_model_end_sampling|>";
    auto plain = parse_assistant_response(THINKING + inkling_answer);
    EXPECT_TRUE(plain.reasoning == "add them" && plain.content == "391" && plain.tool_calls.empty())
        << "Inkling thinking and text";
    EXPECT_EQ(parse_assistant_response("prefix " + inkling_answer).content, "prefix 391");
}

TEST(ToolFormatTest, ToolCalls) {
    auto tools = parse_assistant_response(THINKING + CALLS);
    EXPECT_TRUE(tools.tool_calls.size() == 2 && tools.content.empty()) << "Inkling multiple tool calls";
    EXPECT_TRUE(tools.tool_calls.size() == 2 && tools.tool_calls[0].name == "read" &&
                tools.tool_calls[0].arguments["path"] == "a.py" && tools.tool_calls[1].name == "bash" &&
                tools.tool_calls[1].arguments["command"] == "ls")
        << "tool names come from the payload or header";
}

TEST(ToolFormatTest, Streaming) {
    EXPECT_TRUE(grows_monotonically(THINKING + CALLS));
    expect_stream_matches_parse(THINKING + CALLS);
    expect_pending_tool_call("<|message_model|>write_file<|content_invoke_tool_json|>{\"args\":{\"content\":\"");
}

TEST(ToolFormatTest, InvalidToolJsonStaysVisible) {
    const auto broken = parse_assistant_response("<|message_model|>x<|content_invoke_tool_json|>{oops<|end_message|>");
    EXPECT_TRUE(broken.tool_calls.empty());
    EXPECT_EQ(broken.content, "{oops");
}

} // namespace
