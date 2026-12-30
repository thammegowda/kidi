#include "kidi/text/tool/format.h"

#include <array>
#include <charconv>
#include <functional>
#include <optional>
#include <string>

namespace kidi::text::tool {
namespace {
using json = nlohmann::ordered_json;

constexpr std::string_view ATEM_OPEN = "<atem:function_calls>";
constexpr std::string_view ATEM_CLOSE = "</atem:function_calls>";
constexpr std::string_view ATEM_INVOKE = "<atem:invoke";
constexpr std::string_view ATEM_INVOKE_CLOSE = "</atem:invoke>";
constexpr std::string_view ATEM_PARAMETER = "<atem:parameter";
constexpr std::string_view ATEM_PARAMETER_CLOSE = "</atem:parameter>";

auto tag_end(std::string_view text, std::size_t start) -> std::size_t {
    char quote = 0;
    for (auto index = start; index < text.size(); ++index) {
        if (quote) {
            if (text[index] == quote) quote = 0;
        } else if (text[index] == '"' || text[index] == '\'')
            quote = text[index];
        else if (text[index] == '>')
            return index;
    }
    return std::string_view::npos;
}

auto xml_attribute_value(std::string_view value) -> std::string {
    std::string result;
    for (std::size_t index = 0; index < value.size(); ++index) {
        if (value[index] != '&') {
            result.push_back(value[index]);
            continue;
        }
        const auto end = value.find(';', index + 1);
        if (end == std::string_view::npos) {
            result.push_back('&');
            continue;
        }
        const auto entity = value.substr(index + 1, end - index - 1);
        if (entity == "amp")
            result += '&';
        else if (entity == "lt")
            result += '<';
        else if (entity == "gt")
            result += '>';
        else if (entity == "quot")
            result += '"';
        else if (entity == "apos")
            result += '\'';
        else if (entity.starts_with('#')) {
            const bool hex = entity.size() > 2 && (entity[1] == 'x' || entity[1] == 'X');
            const auto digits = entity.substr(hex ? 2 : 1);
            unsigned int code = 0;
            const auto parsed = std::from_chars(digits.data(), digits.data() + digits.size(), code, hex ? 16 : 10);
            if (parsed.ec != std::errc{} || parsed.ptr != digits.data() + digits.size() || !code || code > 0x10ffff ||
                (code >= 0xd800 && code <= 0xdfff)) {
                result.append(value.substr(index, end - index + 1));
            } else if (code <= 0x7f)
                result.push_back(static_cast<char>(code));
            else if (code <= 0x7ff) {
                result.push_back(static_cast<char>(0xc0 | (code >> 6)));
                result.push_back(static_cast<char>(0x80 | (code & 0x3f)));
            } else if (code <= 0xffff) {
                result.push_back(static_cast<char>(0xe0 | (code >> 12)));
                result.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
                result.push_back(static_cast<char>(0x80 | (code & 0x3f)));
            } else {
                result.push_back(static_cast<char>(0xf0 | (code >> 18)));
                result.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3f)));
                result.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3f)));
                result.push_back(static_cast<char>(0x80 | (code & 0x3f)));
            }
        } else
            result.append(value.substr(index, end - index + 1));
        index = end;
    }
    return result;
}

auto xml_attribute(std::string_view opening, std::string_view name) -> std::optional<std::string> {
    std::size_t position = 0;
    while (position < opening.size()) {
        while (position < opening.size() && (opening[position] == ' ' || opening[position] == '\n' ||
                                             opening[position] == '\r' || opening[position] == '\t'))
            ++position;
        const auto start = position;
        while (position < opening.size() && opening[position] != '=' && opening[position] != ' ' &&
               opening[position] != '\n' && opening[position] != '\r' && opening[position] != '\t')
            ++position;
        const auto key = opening.substr(start, position - start);
        while (position < opening.size() && opening[position] == ' ') ++position;
        if (position == opening.size() || opening[position] != '=') continue;
        ++position;
        while (position < opening.size() && (opening[position] == ' ' || opening[position] == '\n' ||
                                             opening[position] == '\r' || opening[position] == '\t'))
            ++position;
        if (position == opening.size()) return std::nullopt;
        const char quote = opening[position] == '"' || opening[position] == '\'' ? opening[position++] : 0;
        const auto value_start = position;
        while (position < opening.size() && (quote ? opening[position] != quote
                                                   : opening[position] != ' ' && opening[position] != '\n' &&
                                                         opening[position] != '\r' && opening[position] != '\t'))
            ++position;
        if (quote && position == opening.size()) return std::nullopt;
        if (key == name) return xml_attribute_value(opening.substr(value_start, position - value_start));
        if (quote) ++position;
    }
    return std::nullopt;
}

auto parse_atem_parameters(std::string_view body) -> std::optional<json> {
    json arguments = json::object();
    std::size_t position = 0;
    while (position < body.size()) {
        const auto start = body.find(ATEM_PARAMETER, position);
        if (start == std::string_view::npos) {
            if (!trim(body.substr(position)).empty()) return std::nullopt;
            break;
        }
        if (!trim(body.substr(position, start - position)).empty()) return std::nullopt;
        const auto open = tag_end(body, start + ATEM_PARAMETER.size());
        if (open == std::string_view::npos) return std::nullopt;
        const auto close = body.find(ATEM_PARAMETER_CLOSE, open + 1);
        if (close == std::string_view::npos) return std::nullopt;
        const auto name =
            xml_attribute(body.substr(start + ATEM_PARAMETER.size(), open - start - ATEM_PARAMETER.size()), "name");
        if (!name || name->empty()) return std::nullopt;
        const auto value = body.substr(open + 1, close - open - 1);
        auto parsed = json::parse(trim(value), nullptr, false);
        arguments[*name] = parsed.is_discarded() ? json(std::string(value)) : std::move(parsed);
        position = close + ATEM_PARAMETER_CLOSE.size();
    }
    return arguments;
}

auto parse_atem_invoke(std::string_view text, std::size_t start, bool complete, AssistantResponse& response,
                       const std::function<void(std::string_view)>& append) -> std::size_t {
    const auto open = tag_end(text, start + ATEM_INVOKE.size());
    if (open == std::string_view::npos) {
        if (!complete) {
            response.pending_tool_call = true;
            response.pending_tool_text = std::string(text.substr(start + ATEM_INVOKE.size()));
        } else
            append(text.substr(start));
        return text.size();
    }
    const auto name = xml_attribute(text.substr(start + ATEM_INVOKE.size(), open - start - ATEM_INVOKE.size()), "name");
    const auto close = text.find(ATEM_INVOKE_CLOSE, open + 1);
    if (close == std::string_view::npos) {
        if (!complete) {
            response.pending_tool_call = true;
            if (name) response.pending_tool_name = *name;
            response.pending_tool_text = std::string(text.substr(open + 1));
        } else
            append(text.substr(start));
        return text.size();
    }
    const auto arguments = parse_atem_parameters(text.substr(open + 1, close - open - 1));
    if (name && !name->empty() && arguments)
        response.tool_calls.push_back({*name, std::move(*arguments)});
    else
        append(text.substr(start, close + ATEM_INVOKE_CLOSE.size() - start));
    return close + ATEM_INVOKE_CLOSE.size();
}

auto parse_atem_wrapper(std::string_view text, std::size_t start, bool complete, AssistantResponse& response,
                        const std::function<void(std::string_view)>& append) -> std::size_t {
    const auto begin = start + ATEM_OPEN.size();
    const auto close = text.find(ATEM_CLOSE, begin);
    const auto end = close == std::string_view::npos ? text.size() : close;
    auto position = begin;
    bool saw_invoke = false;
    while (position < end) {
        const auto invoke = text.find(ATEM_INVOKE, position);
        if (invoke == std::string_view::npos || invoke >= end) {
            const auto tail = text.substr(position, end - position);
            if (complete || close != std::string_view::npos) {
                if (!trim(tail).empty()) append(tail);
            } else if (!trim(tail).empty() && !partial_marker(trim(tail)))
                append(tail);
            break;
        }
        const auto between = text.substr(position, invoke - position);
        if (!trim(between).empty()) append(between);
        saw_invoke = true;
        position = parse_atem_invoke(text.substr(0, end), invoke, complete || close != std::string_view::npos, response,
                                     append);
    }
    if (close != std::string_view::npos) return close + ATEM_CLOSE.size();
    if (!complete && !saw_invoke) response.pending_tool_call = true;
    if (complete && !saw_invoke) append(text.substr(start));
    return text.size();
}

auto muse_headers(std::string_view text, bool complete) -> std::optional<std::string> {
    constexpr std::string_view start = "<|start|>assistant", message = "<|message|>", end = "<|eom|>", turn = "<|eot|>";
    const auto stripped = trim(text);
    if (text.find(message) == std::string_view::npos && text.find(end) == std::string_view::npos &&
        text.find(turn) == std::string_view::npos) {
        if (!complete && !stripped.empty()) {
            auto header = stripped;
            if (header.starts_with(start)) header = trim(header.substr(start.size()));
            if (start.starts_with(stripped) || (!header.empty() && std::string_view("to=").starts_with(header)) ||
                (header.starts_with("to=") && header.find_first_of(" \n\r\t") == std::string_view::npos))
                return std::string{};
        }
        return std::nullopt;
    }
    std::string result;
    bool reasoning = false;
    std::size_t position = 0;
    const auto close_reasoning = [&] {
        if (reasoning) result += "</think>";
        reasoning = false;
    };
    const auto incomplete = [&](std::string_view remainder) {
        if (complete) return remainder;
        const auto marker = remainder.rfind('<');
        if (marker != std::string_view::npos) {
            const auto tail = remainder.substr(marker);
            if (end.starts_with(tail) || turn.starts_with(tail) || message.starts_with(tail) || start.starts_with(tail))
                remainder = remainder.substr(0, marker);
        }
        const auto header = remainder.rfind(start);
        const auto beginning = header == std::string_view::npos ? 0 : header + start.size();
        auto prefix = trim(remainder.substr(beginning));
        if ((header != std::string_view::npos && prefix.empty()) ||
            (!prefix.empty() && std::string_view("to=").starts_with(prefix)) ||
            (prefix.starts_with("to=") && prefix.find_first_of(" \n\r\t") == std::string_view::npos))
            remainder = remainder.substr(0, header == std::string_view::npos ? 0 : header);
        return remainder;
    };
    while (position < text.size()) {
        const auto header = text.find(message, position);
        const auto boundary = std::min(text.find(end, position), text.find(turn, position));
        if (header != std::string_view::npos && header < boundary) {
            const auto prefix = text.substr(position, header - position);
            const auto to = prefix.rfind("to=");
            if (to != std::string_view::npos) {
                const auto recipient = trim(prefix.substr(to + 3));
                const auto before = prefix.substr(0, to);
                const auto start_at = before.rfind(start);
                const auto leading = trim(start_at == std::string_view::npos ? before : before.substr(start_at));
                if (!recipient.empty() && recipient.find_first_of(" \n\r\t") == std::string_view::npos &&
                    (leading.empty() || leading == "assistant" || leading == start)) {
                    if (start_at != std::string_view::npos) result.append(before.substr(0, start_at));
                    close_reasoning();
                    if (recipient == "self") {
                        result += "<think>";
                        reasoning = true;
                    }
                    position = header + message.size();
                    continue;
                }
            }
            result.append(prefix);
            result.append(message);
            position = header + message.size();
        } else if (boundary != std::string_view::npos) {
            result.append(text.substr(position, boundary - position));
            close_reasoning();
            position = boundary + (text.substr(boundary, end.size()) == end ? end.size() : turn.size());
        } else {
            result.append(incomplete(text.substr(position)));
            break;
        }
    }
    if (complete) close_reasoning();
    return result;
}

constexpr std::array<std::string_view, 4> markers{ATEM_OPEN, ATEM_CLOSE, ATEM_INVOKE, ATEM_INVOKE_CLOSE};

auto parse(std::string_view text, std::size_t position, std::string_view marker,
           bool complete) -> std::optional<Fragment> {
    if (marker == ATEM_CLOSE || marker == ATEM_INVOKE_CLOSE) return std::nullopt;
    Fragment result;
    const auto append = [&](std::string_view value) { result.response.content.append(value); };
    if (marker == ATEM_OPEN)
        result.consumed = parse_atem_wrapper(text, position, complete, result.response, append) - position;
    else if (marker == ATEM_INVOKE)
        result.consumed = parse_atem_invoke(text, position, complete, result.response, append) - position;
    else
        return std::nullopt;
    return result;
}

} // namespace

auto muse_format() -> const Format& {
    static const Format format{"muse", markers, {}, muse_headers, parse};
    return format;
}

} // namespace kidi::text::tool
