#include "kidi/text/response.h"
#include "kidi/text/tool/format.h"

#include <algorithm>
#include <string>

namespace kidi::text {
namespace {

auto merge(AssistantResponse& response, AssistantResponse fragment) -> void {
    response.reasoning += fragment.reasoning;
    response.content += fragment.content;
    response.tool_calls.insert(response.tool_calls.end(), fragment.tool_calls.begin(), fragment.tool_calls.end());
    if (fragment.pending_tool_call) {
        response.pending_tool_call = true;
        response.pending_tool_name = std::move(fragment.pending_tool_name);
        response.pending_tool_text = std::move(fragment.pending_tool_text);
    }
}

auto parse_response(std::string_view text, bool complete) -> AssistantResponse {
    std::string normalized;
    for (const auto& format : tool::formats())
        if (format.normalize)
            if (auto value = format.normalize(text, complete)) {
                normalized = std::move(*value);
                text = normalized;
            }

    AssistantResponse response;
    bool reasoning = false;
    const auto append = [&](std::string_view value) {
        (reasoning ? response.reasoning : response.content).append(value);
    };
    std::size_t position = 0;
    while (position < text.size()) {
        const tool::Format* found = nullptr;
        std::string_view marker;
        std::size_t found_at = std::string_view::npos;
        for (const auto& format : tool::formats())
            for (const auto candidate : format.markers) {
                const auto index = text.find(candidate, position);
                if (index < found_at) {
                    found = &format;
                    marker = candidate;
                    found_at = index;
                }
            }
        if (!found) {
            auto end = text.size();
            if (!complete) {
                const auto open = text.rfind('<');
                if (open != std::string_view::npos && tool::partial_marker(text.substr(open))) end = open;
            }
            append(text.substr(position, end - position));
            break;
        }
        if (!found->whole_marker.empty() && marker == found->whole_marker) {
            auto fragment = found->parse(text, 0, marker, complete);
            if (fragment) {
                merge(response, std::move(fragment->response));
                if (fragment->reasoning) reasoning = *fragment->reasoning;
                break;
            }
            append(text.substr(position, found_at - position));
            append(marker);
            position = found_at + marker.size();
            continue;
        }
        append(text.substr(position, found_at - position));
        auto fragment = found->parse(text, found_at, marker, complete);
        if (!fragment || !fragment->consumed) {
            append(marker);
            position = found_at + marker.size();
            continue;
        }
        merge(response, std::move(fragment->response));
        if (fragment->reasoning) reasoning = *fragment->reasoning;
        position = found_at + fragment->consumed;
    }
    return response;
}

} // namespace

auto parse_assistant_response(std::string_view text, bool complete) -> AssistantResponse {
    // Models pad text around think and tool blocks with newlines. Trimming keeps streamed text a growing prefix:
    // trailing whitespace is withheld until more text follows it.
    auto response = parse_response(text, complete);
    response.content = tool::trim(response.content);
    response.reasoning = tool::trim(response.reasoning);
    return response;
}

auto AssistantResponseStream::append(std::string_view delta) -> ResponseDelta {
    raw_.append(delta);
    return advance(raw_, false);
}

auto AssistantResponseStream::finish(std::string_view complete_text) -> ResponseDelta {
    return advance(complete_text, true);
}

auto AssistantResponseStream::advance(std::string_view text, bool complete) -> ResponseDelta {
    auto parsed = parse_assistant_response(text, complete);
    ResponseDelta diff;
    diff.first_tool_call = emitted_.tool_calls.size();
    if (parsed.reasoning.size() > emitted_.reasoning.size())
        diff.reasoning = parsed.reasoning.substr(emitted_.reasoning.size());
    if (parsed.content.size() > emitted_.content.size()) diff.content = parsed.content.substr(emitted_.content.size());
    if (parsed.tool_calls.size() > emitted_.tool_calls.size())
        diff.tool_calls.assign(parsed.tool_calls.begin() + static_cast<std::ptrdiff_t>(emitted_.tool_calls.size()),
                               parsed.tool_calls.end());
    if (parsed.pending_tool_call && !complete) {
        const bool continued = emitted_.pending_tool_call && parsed.tool_calls.size() == emitted_.tool_calls.size() &&
                               parsed.pending_tool_text.starts_with(emitted_.pending_tool_text);
        const std::size_t previous = continued ? emitted_.pending_tool_text.size() : 0;
        if (parsed.pending_tool_text.size() > previous) diff.tool_delta = parsed.pending_tool_text.substr(previous);
        if (!parsed.pending_tool_name.empty() &&
            (!continued || parsed.pending_tool_name != emitted_.pending_tool_name || !diff.tool_delta.empty()))
            diff.tool_name = parsed.pending_tool_name;
    }
    if (complete) {
        emitted_ = std::move(parsed);
    } else {
        emitted_.pending_tool_call = parsed.pending_tool_call;
        emitted_.pending_tool_name = parsed.pending_tool_call ? std::move(parsed.pending_tool_name) : std::string{};
        emitted_.pending_tool_text = parsed.pending_tool_call ? std::move(parsed.pending_tool_text) : std::string{};
        if (parsed.reasoning.size() > emitted_.reasoning.size()) emitted_.reasoning = std::move(parsed.reasoning);
        if (parsed.content.size() > emitted_.content.size()) emitted_.content = std::move(parsed.content);
        if (parsed.tool_calls.size() > emitted_.tool_calls.size()) emitted_.tool_calls = std::move(parsed.tool_calls);
    }
    return diff;
}

} // namespace kidi::text
