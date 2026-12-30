#include "kidi/text/tool/format.h"

#include <algorithm>
#include <optional>
#include <string>

namespace kidi::text::tool {
using json = nlohmann::ordered_json;

auto trim(std::string_view value) -> std::string_view {
    while (!value.empty() &&
           (value.front() == ' ' || value.front() == '\n' || value.front() == '\r' || value.front() == '\t'))
        value.remove_prefix(1);
    while (!value.empty() &&
           (value.back() == ' ' || value.back() == '\n' || value.back() == '\r' || value.back() == '\t'))
        value.remove_suffix(1);
    return value;
}

namespace {
// Parses relaxed argument objects such as Gemma's {path:<|"|>a, b<|"|>,limit:3}.
class LooseParser {
public:
    explicit LooseParser(std::string_view text) : text_(text) {}

    auto parse() -> std::optional<json> {
        auto result = value();
        skip_space();
        if (!result || !text_.empty()) return std::nullopt;
        return result;
    }

private:
    static constexpr std::string_view GEMMA_QUOTE = "<|\"|>";

    auto skip_space() -> void {
        while (!text_.empty() &&
               (text_.front() == ' ' || text_.front() == '\n' || text_.front() == '\r' || text_.front() == '\t'))
            text_.remove_prefix(1);
    }

    auto consume(char expected) -> bool {
        skip_space();
        if (!text_.starts_with(expected)) return false;
        text_.remove_prefix(1);
        return true;
    }

    auto quoted() -> std::optional<std::string> {
        if (text_.starts_with(GEMMA_QUOTE)) {
            text_.remove_prefix(GEMMA_QUOTE.size());
            const auto end = text_.find(GEMMA_QUOTE);
            if (end == std::string_view::npos) return std::nullopt;
            std::string result(text_.substr(0, end));
            text_.remove_prefix(end + GEMMA_QUOTE.size());
            return result;
        }
        if (text_.starts_with('"')) {
            for (std::size_t i = 1; i < text_.size(); ++i) {
                if (text_[i] == '\\') {
                    ++i;
                } else if (text_[i] == '"') {
                    auto parsed = json::parse(text_.substr(0, i + 1), nullptr, false);
                    if (!parsed.is_string()) return std::nullopt;
                    text_.remove_prefix(i + 1);
                    return parsed.get<std::string>();
                }
            }
            return std::nullopt;
        }
        if (text_.starts_with('\'')) {
            const auto end = text_.find('\'', 1);
            if (end == std::string_view::npos) return std::nullopt;
            std::string result(text_.substr(1, end - 1));
            text_.remove_prefix(end + 1);
            return result;
        }
        return std::nullopt;
    }

    auto bare(std::string_view stops) -> std::string_view {
        const auto end = std::min(text_.find_first_of(stops), text_.size());
        const auto result = trim(text_.substr(0, end));
        text_.remove_prefix(end);
        return result;
    }

    auto value() -> std::optional<json> {
        if (++depth_ > 64) return std::nullopt;
        skip_space();
        std::optional<json> result;
        if (text_.starts_with('{'))
            result = object();
        else if (text_.starts_with('['))
            result = array();
        else if (auto text = quoted())
            result = json(std::move(*text));
        else if (text_.starts_with(GEMMA_QUOTE) || text_.starts_with('"') || text_.starts_with('\''))
            result = std::nullopt;
        else if (const auto scalar = bare(",}]"); !scalar.empty()) {
            auto parsed = json::parse(scalar, nullptr, false);
            result = parsed.is_discarded() || parsed.is_structured() ? json(std::string(scalar)) : std::move(parsed);
        }
        --depth_;
        return result;
    }

    auto object() -> std::optional<json> {
        text_.remove_prefix(1);
        auto result = json::object();
        if (consume('}')) return result;
        do {
            skip_space();
            auto key = quoted();
            if (!key) key = std::string(bare(":,}]"));
            if (key->empty() || !consume(':')) return std::nullopt;
            auto item = value();
            if (!item) return std::nullopt;
            result[*key] = std::move(*item);
        } while (consume(','));
        if (!consume('}')) return std::nullopt;
        return result;
    }

    auto array() -> std::optional<json> {
        text_.remove_prefix(1);
        auto result = json::array();
        if (consume(']')) return result;
        do {
            auto item = value();
            if (!item) return std::nullopt;
            result.push_back(std::move(*item));
        } while (consume(','));
        if (!consume(']')) return std::nullopt;
        return result;
    }

    std::string_view text_;
    int depth_ = 0;
};

auto loose_value(std::string_view text) -> std::optional<json> { return LooseParser(text).parse(); }

} // namespace

auto tool_call(std::string_view body, std::string_view header) -> std::optional<ToolCall> {
    body = trim(body);
    std::string name(trim(header));
    json arguments = json::object();
    bool implicit_arguments = false;
    if (body.starts_with("call:")) {
        implicit_arguments = true;
        body.remove_prefix(5);
        const auto brace = body.find('{');
        if (brace == std::string_view::npos) return std::nullopt;
        if (name.empty()) name = std::string(trim(body.substr(0, brace)));
        body = body.substr(brace);
    }

    const auto payload = json::parse(body, nullptr, false);
    if (!payload.is_discarded()) {
        if (!payload.is_object()) return std::nullopt;
        if (payload.contains("function") && payload["function"].is_object()) {
            const auto& function = payload["function"];
            if (name.empty() && function.contains("name") && function["name"].is_string())
                name = function["name"].get<std::string>();
            if (function.contains("arguments")) {
                const auto& value = function["arguments"];
                if (value.is_object())
                    arguments = value;
                else if (value.is_string()) {
                    arguments = json::parse(value.get<std::string>(), nullptr, false);
                    if (arguments.is_discarded() || !arguments.is_object()) return std::nullopt;
                } else {
                    return std::nullopt;
                }
            }
        } else if (implicit_arguments) {
            arguments = payload;
        } else {
            if (name.empty() && payload.contains("name") && payload["name"].is_string())
                name = payload["name"].get<std::string>();
            const char* key = payload.contains("arguments") ? "arguments" : "args";
            if (payload.contains(key)) {
                const auto& value = payload[key];
                if (value.is_object())
                    arguments = value;
                else if (value.is_string()) {
                    arguments = json::parse(value.get<std::string>(), nullptr, false);
                    if (arguments.is_discarded() || !arguments.is_object()) return std::nullopt;
                } else {
                    return std::nullopt;
                }
            }
        }
        if (name.empty()) return std::nullopt;
        return ToolCall{std::move(name), std::move(arguments)};
    }

    if (name.empty()) return std::nullopt;
    const auto open = body.find('{');
    const auto close = body.rfind('}');
    if (open == std::string_view::npos || close <= open) return std::nullopt;
    auto content = trim(body.substr(open + 1, close - open - 1));
    if (content.empty()) return ToolCall{std::move(name), json::object()};
    auto values = loose_value("{" + std::string(content) + "}");
    if (!values || !values->is_object()) return std::nullopt;
    return ToolCall{std::move(name), std::move(*values)};
}

auto infer_tool_name(std::string_view body) -> std::string {
    body = trim(body);
    if (body.starts_with("call:")) {
        body.remove_prefix(5);
        const auto brace = body.find('{');
        if (brace != std::string_view::npos) return std::string(trim(body.substr(0, brace)));
        return {};
    }
    const auto key = body.find("\"name\"");
    if (key == std::string_view::npos) return {};
    const auto colon = body.find(':', key + 6);
    if (colon == std::string_view::npos) return {};
    const auto open = body.find('"', colon + 1);
    if (open == std::string_view::npos) return {};
    const auto close = body.find('"', open + 1);
    if (close == std::string_view::npos) return {};
    return std::string(body.substr(open + 1, close - open - 1));
}

auto tagged_call(std::string_view text, std::size_t position, std::string_view opening, std::string_view closing,
                 bool complete) -> Fragment {
    const auto begin = position + opening.size();
    const auto end = text.find(closing, begin);
    const auto body = text.substr(begin, end == std::string_view::npos ? end : end - begin);
    Fragment result;
    if (end == std::string_view::npos && !complete) {
        result.consumed = text.size() - position;
        result.response.pending_tool_call = true;
        result.response.pending_tool_name = infer_tool_name(body);
        result.response.pending_tool_text = std::string(body);
        return result;
    }
    if (auto call = tool_call(body))
        result.response.tool_calls.push_back(std::move(*call));
    else
        result.response.content = std::string(body);
    result.consumed = end == std::string_view::npos ? text.size() - position : end + closing.size() - position;
    return result;
}

} // namespace kidi::text::tool
