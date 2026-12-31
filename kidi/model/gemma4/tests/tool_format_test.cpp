#include "tests/kidi/text/response_test.h"

namespace {

using namespace kidi::test;

TEST(ToolFormatTest, ChannelAndToolCall) {
    auto gemma = parse_assistant_response(
        "<|channel>thought\nreason<channel|>answer<|tool_call>call:read{\"path\":\"a.py\"}<tool_call|>");
    EXPECT_TRUE(gemma.reasoning == "reason" && gemma.content == "answer" && gemma.tool_calls.size() == 1 &&
                gemma.tool_calls[0].name == "read" && gemma.tool_calls[0].arguments["path"] == "a.py")
        << "Gemma channel and tool call";
}

TEST(ToolFormatTest, QuotedArguments) {
    auto gemma = parse_assistant_response(
        "<|tool_call>call:write{path:<|\"|>a, b.txt<|\"|>,limit:3,tags:[<|\"|>x<|\"|>,true],"
        "meta:{note:<|\"|>}{<|\"|>}}<tool_call|>");
    ASSERT_EQ(gemma.tool_calls.size(), 1u);
    EXPECT_EQ(gemma.tool_calls[0].arguments.dump(),
              R"({"path":"a, b.txt","limit":3,"tags":["x",true],"meta":{"note":"}{"}})");
}

TEST(ToolFormatTest, ReportsPendingToolCall) { expect_pending_tool_call("<|tool_call>call:write_file{content:<|\"|>"); }

} // namespace
