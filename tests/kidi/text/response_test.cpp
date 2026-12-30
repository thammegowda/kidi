#include "kidi/text/response.h"

#include <gtest/gtest.h>

namespace {

using kidi::text::parse_assistant_response;

const std::string INKLING_THINKING = "<|message_model|><|content_thinking|>add them<|end_message|>";
const std::string INKLING_CALLS =
    "<|message_model|>read<|content_invoke_tool_json|>{\"name\":\"read\",\"args\":{\"path\":\"a.py\"}}"
    "<|end_message|><|message_model|>bash<|content_invoke_tool_json|>{\"args\":{\"command\":\"ls\"}}"
    "<|end_message|><|content_model_end_sampling|>";

auto grows_monotonically(std::string_view text) -> bool {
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

TEST(ResponseTest, InklingThinkingAndText) {
    const std::string inkling_answer =
        "<|message_model|><|content_text|>391<|end_message|><|content_model_end_sampling|>";
    auto plain = parse_assistant_response(INKLING_THINKING + inkling_answer);
    EXPECT_TRUE(plain.reasoning == "add them" && plain.content == "391" && plain.tool_calls.empty())
        << "Inkling thinking and text";
    EXPECT_EQ(parse_assistant_response("prefix " + inkling_answer).content, "prefix 391");
}

TEST(ResponseTest, InklingToolCalls) {
    auto tools = parse_assistant_response(INKLING_THINKING + INKLING_CALLS);
    EXPECT_TRUE(tools.tool_calls.size() == 2 && tools.content.empty()) << "Inkling multiple tool calls";
    EXPECT_TRUE(tools.tool_calls.size() == 2 && tools.tool_calls[0].name == "read" &&
                tools.tool_calls[0].arguments["path"] == "a.py" && tools.tool_calls[1].name == "bash" &&
                tools.tool_calls[1].arguments["command"] == "ls")
        << "tool names come from the payload or header";
}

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

TEST(ResponseTest, MuseAtemToolCallsAndStreaming) {
    const std::string full =
        "<atem:function_calls>\n<atem:invoke name=\"read&amp;file\">\n"
        "<atem:parameter name=\"pa&#116;h\"> README.md </atem:parameter>\n"
        "<atem:parameter name=\"limit\">4</atem:parameter>\n"
        "<atem:parameter name=\"active\">true</atem:parameter>\n"
        "<atem:parameter name=\"meta\">{\"tags\":[\"a\",\"b\"]}</atem:parameter>\n"
        "<atem:parameter name=\"empty\">null</atem:parameter>\n"
        "</atem:invoke>\n<atem:invoke name='write_file'>"
        "<atem:parameter name='content'>\"hello\"</atem:parameter></atem:invoke>\n</atem:function_calls>";
    const auto parsed = parse_assistant_response(full);
    EXPECT_TRUE(parsed.content.empty());
    ASSERT_EQ(parsed.tool_calls.size(), 2U);
    EXPECT_EQ(parsed.tool_calls[0].name, "read&file");
    EXPECT_EQ(parsed.tool_calls[0].arguments["path"], " README.md ");
    EXPECT_EQ(parsed.tool_calls[0].arguments["limit"], 4);
    EXPECT_EQ(parsed.tool_calls[0].arguments["active"], true);
    EXPECT_EQ(parsed.tool_calls[0].arguments["meta"]["tags"].size(), 2U);
    EXPECT_TRUE(parsed.tool_calls[0].arguments["empty"].is_null());
    EXPECT_EQ(parsed.tool_calls[1].name, "write_file");
    EXPECT_EQ(parsed.tool_calls[1].arguments["content"], "hello");
    EXPECT_TRUE(grows_monotonically(full));

    kidi::text::AssistantResponseStream stream;
    stream.append("<atem:function_calls>\n<atem:invoke name=\"read_file\">\n");
    EXPECT_TRUE(stream.response().pending_tool_call);
    EXPECT_EQ(stream.response().pending_tool_name, "read_file");
    stream.append("<atem:parameter name=\"path\">README.md</atem:parameter></atem:invoke>");
    ASSERT_EQ(stream.response().tool_calls.size(), 1U);
    EXPECT_EQ(stream.response().tool_calls[0].arguments["path"], "README.md");
    EXPECT_FALSE(stream.response().pending_tool_call);
}

TEST(ResponseTest, MuseProtocolHeadersAreNotAnswerText) {
    const std::string full =
        "<|start|>assistant to=self<|message|>check the file<|eom|>"
        "<|start|>assistant to=commentary<|message|>I will read it.<|eom|>"
        "<|start|>assistant to=read_file<|message|>"
        "<atem:function_calls><atem:invoke name=\"read_file\">"
        "<atem:parameter name=\"path\">README.md</atem:parameter></atem:invoke></atem:function_calls><|eot|>";
    const auto parsed = parse_assistant_response(full);
    EXPECT_EQ(parsed.reasoning, "check the file");
    EXPECT_EQ(parsed.content, "I will read it.");
    ASSERT_EQ(parsed.tool_calls.size(), 1U);
    EXPECT_EQ(parsed.tool_calls[0].name, "read_file");
    EXPECT_EQ(parsed.tool_calls[0].arguments["path"], "README.md");
    kidi::text::AssistantResponse previous;
    for (std::size_t size = 0; size <= full.size(); ++size) {
        const auto current = parse_assistant_response(std::string_view(full).substr(0, size), false);
        ASSERT_TRUE(current.reasoning.starts_with(previous.reasoning)) << size << ": " << current.reasoning;
        ASSERT_TRUE(current.content.starts_with(previous.content)) << size << ": " << current.content;
        ASSERT_GE(current.tool_calls.size(), previous.tool_calls.size()) << size;
        previous = current;
    }
    EXPECT_TRUE(parse_assistant_response(" to=read_file", false).content.empty());
}

TEST(ResponseTest, GemmaChannelAndToolCall) {
    auto gemma = parse_assistant_response(
        "<|channel>thought\nreason<channel|>answer<|tool_call>call:read{\"path\":\"a.py\"}<tool_call|>");
    EXPECT_TRUE(gemma.reasoning == "reason" && gemma.content == "answer" && gemma.tool_calls.size() == 1 &&
                gemma.tool_calls[0].name == "read" && gemma.tool_calls[0].arguments["path"] == "a.py")
        << "Gemma channel and tool call";
}

TEST(ResponseTest, GemmaQuotedArguments) {
    auto gemma = parse_assistant_response(
        "<|tool_call>call:write{path:<|\"|>a, b.txt<|\"|>,limit:3,tags:[<|\"|>x<|\"|>,true],"
        "meta:{note:<|\"|>}{<|\"|>}}<tool_call|>");
    ASSERT_EQ(gemma.tool_calls.size(), 1u);
    EXPECT_EQ(gemma.tool_calls[0].arguments.dump(),
              R"({"path":"a, b.txt","limit":3,"tags":["x",true],"meta":{"note":"}{"}})");
}

TEST(ResponseTest, MalformedInputStaysVisible) {
    auto broken = parse_assistant_response("<|message_model|>x<|content_invoke_tool_json|>{oops<|end_message|>");
    EXPECT_TRUE(broken.tool_calls.empty() && broken.content == "{oops") << "invalid Inkling tool JSON stays visible";
    auto literal = parse_assistant_response("a <|not a marker", false);
    EXPECT_EQ(literal.content, "a <|not a marker") << "non-marker text is emitted";
}

TEST(ResponseTest, QwenPaddingIsTrimmed) {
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
    EXPECT_TRUE(grows_monotonically(INKLING_THINKING + INKLING_CALLS))
        << "Inkling streaming parses grow monotonically";
    EXPECT_TRUE(grows_monotonically("<think>reason</think>answer<tool_call>{\"name\":\"read\",\"args\":{}}</tool_call>"))
        << "tagged streaming parses grow monotonically";
    EXPECT_TRUE(parse_assistant_response("<tool_call>{\"name\":\"read\"", false).tool_calls.empty())
        << "unterminated tool calls are withheld while streaming";
}

TEST(ResponseTest, ResponseStreamDeltas) {
    const std::string full = INKLING_THINKING + INKLING_CALLS;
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

    // Trailing partial marker withheld during streaming is flushed on finish.
    kidi::text::AssistantResponseStream trailing;
    EXPECT_EQ(trailing.append("hello <").content, "hello");
    EXPECT_EQ(trailing.finish("hello <").content, " <");
    EXPECT_EQ(trailing.response().content, "hello <");
}

TEST(ResponseTest, ReportsToolGenerationBeforeArgumentsAreComplete) {
    for (const auto& opening :
         {std::string("<|message_model|>write_file<|content_invoke_tool_json|>{\"args\":{\"content\":\""),
          std::string("<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\""),
          std::string("<tool_call><function=write_file><parameter=content>"),
          std::string("<|tool_call>call:write_file{content:<|\"|>")}) {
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

    kidi::text::AssistantResponseStream stream;
    stream.append("<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"done\"}}");
    EXPECT_TRUE(stream.response().pending_tool_call);
    stream.append("</tool_call>");
    EXPECT_FALSE(stream.response().pending_tool_call);
    ASSERT_EQ(stream.response().tool_calls.size(), 1);
    EXPECT_EQ(stream.response().tool_calls.front().arguments["content"], "done");
}

} // namespace
