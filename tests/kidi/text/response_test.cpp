#include "tests/kidi/text/response_test.h"

namespace {

using kidi::test::expect_pending_tool_call;
using kidi::test::expect_stream_matches_parse;
using kidi::test::grows_monotonically;
using kidi::text::parse_assistant_response;

TEST(ResponseTest, ChatMLReasoningAndToolCalls) {
    auto thinking = parse_assistant_response("<think>reason</think>answer");
    EXPECT_TRUE(thinking.reasoning == "reason" && thinking.content == "answer") << "ChatML reasoning";
    auto json_call =
        parse_assistant_response("<tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"a.py\"}}</tool_call>");
    EXPECT_TRUE(json_call.tool_calls.size() == 1 && json_call.tool_calls[0].name == "read" &&
                json_call.tool_calls[0].arguments["path"] == "a.py")
        << "JSON tool call";

    auto xml_call = parse_assistant_response(
        "<tool_call><function=read><parameter=path>a.py</parameter><parameter=line>4</parameter></function></tool_call>");
    EXPECT_TRUE(xml_call.tool_calls.size() == 1 && xml_call.tool_calls[0].name == "read" &&
                xml_call.tool_calls[0].arguments["path"] == "a.py" && xml_call.tool_calls[0].arguments["line"] == 4)
        << "XML function call with typed parameter values";
    const auto nested =
        parse_assistant_response("<tool_call><function=read><parameter=path>a.py</parameter></function>", false);
    ASSERT_EQ(nested.tool_calls.size(), 1U);
    EXPECT_EQ(nested.tool_calls[0].arguments["path"], "a.py");
}

TEST(ResponseTest, NonMarkerTextStaysVisible) {
    auto literal = parse_assistant_response("a <|not a marker", false);
    EXPECT_EQ(literal.content, "a <|not a marker") << "non-marker text is emitted";
}

TEST(ResponseTest, ChatMLPaddingIsTrimmed) {
    const std::string text = "<think>\nread it\n</think>\n\nLet me read.\n\n<tool_call>\n"
                             "<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n"
                             "</tool_call>\n";
    const auto response = parse_assistant_response(text);
    EXPECT_EQ(response.reasoning, "read it");
    EXPECT_EQ(response.content, "Let me read.");
    EXPECT_EQ(response.tool_calls.size(), 1U);
    EXPECT_TRUE(grows_monotonically(text));
}

TEST(ResponseTest, StreamingMonotonic) {
    EXPECT_TRUE(grows_monotonically("<think>reason</think>answer<tool_call>{\"name\":\"read\",\"args\":{}}</tool_call>"))
        << "tagged streaming parses grow monotonically";
    EXPECT_TRUE(parse_assistant_response("<tool_call>{\"name\":\"read\"", false).tool_calls.empty())
        << "unterminated tool calls are withheld while streaming";
}

TEST(ResponseTest, ResponseStreamDeltas) {
    expect_stream_matches_parse(
        "<think>reason</think>answer<tool_call>{\"name\":\"read\",\"args\":{}}</tool_call>"
        "<tool_call>{\"name\":\"list\",\"args\":{\"path\":\".\"}}</tool_call>");

    // Trailing partial marker withheld during streaming is flushed on finish.
    kidi::text::AssistantResponseStream trailing;
    EXPECT_EQ(trailing.append("hello <").content, "hello");
    EXPECT_EQ(trailing.finish("hello <").content, " <");
    EXPECT_EQ(trailing.response().content, "hello <");
}

TEST(ResponseTest, ReportsToolGenerationBeforeArgumentsAreComplete) {
    expect_pending_tool_call("<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"");
    expect_pending_tool_call("<tool_call><function=write_file><parameter=content>");

    kidi::text::AssistantResponseStream stream;
    stream.append("<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"done\"}}");
    EXPECT_TRUE(stream.response().pending_tool_call);
    stream.append("</tool_call>");
    EXPECT_FALSE(stream.response().pending_tool_call);
    ASSERT_EQ(stream.response().tool_calls.size(), 1);
    EXPECT_EQ(stream.response().tool_calls.front().arguments["content"], "done");
}

} // namespace
