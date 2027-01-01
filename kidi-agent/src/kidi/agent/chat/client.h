#pragma once

#include "kidi/agent/agent.h"

#include <chrono>

namespace kidi::agent::chat {

struct ChatClientOptions {
    std::string base_url = "http://127.0.0.1:18097/v1";
    std::string model = "kidi-local";
    std::size_t max_tokens = 4096;
    // Ignored for summaries, which are always greedy. top_p 1 and top_k 0 are omitted from requests.
    float temperature = 0, top_p = 1;
    std::size_t top_k = 0;
    // Sent with reply and context requests when nonempty; summaries use the model's native off spelling.
    std::string reasoning_effort;
    std::size_t max_response_bytes = 1024 * 1024;
    std::chrono::milliseconds timeout{120000};
    // Called with decoded text deltas on the request thread; true denotes reasoning, not answer text.
    std::function<void(std::string_view, bool)> on_delta;
    // Live fragment of an in-flight tool call: (call_index, tool_name, raw_text_delta).
    std::function<void(std::size_t, std::string_view, std::string_view)> on_tool_delta;
    // Kidi's live generation phase and cumulative raw output bytes, including incomplete tool calls.
    std::function<void(std::string_view, std::size_t)> on_progress;
};

// Kidi server's Chat Completions protocol over plain HTTP. No redirects or retries.
auto http_provider(ChatClientOptions options = {}) -> Result<Provider>;

} // namespace kidi::agent::chat
