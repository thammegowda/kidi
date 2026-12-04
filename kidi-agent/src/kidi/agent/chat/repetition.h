#pragma once

#include "kidi/core/error.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace kidi::agent::chat {

inline constexpr std::string_view REPETITION_LOOP_MARKER = "repetition loop detected";

/// Detects runaway consecutive repetition loops in streamed model output (reasoning, content, or tool arguments).
/// Uses a bounded tail window and reverse suffix-period matching so normal output costs O(1) amortized per chunk
/// while catching degenerate loops mid-sentence (e.g. a 32-512 byte thought repeating 4+ times).
class RepetitionDetector {
public:
    enum class Stream { REASONING, CONTENT, TOOL_ARGUMENTS };

    struct Match {
        std::size_t period = 0;  // length in bytes of the repeating span
        std::size_t repeats = 0; // number of consecutive full copies at the tail
    };

    explicit RepetitionDetector(Stream stream) : stream_(stream) {}

    auto append(std::string_view chunk) -> std::optional<Match> {
        if (chunk.empty()) return std::nullopt;
        buffer_.append(chunk);
        if (buffer_.size() > MAX_WINDOW) {
            buffer_.erase(0, buffer_.size() - MAX_WINDOW);
        }
        since_check_ += chunk.size();
        if (since_check_ < CHECK_STEP && chunk.find('\n') == std::string_view::npos) return std::nullopt;
        since_check_ = 0;
        return detect(buffer_, stream_);
    }

    static auto detect(std::string_view text, Stream stream) -> std::optional<Match> {
        const std::size_t n = text.size();
        constexpr std::size_t SIG_LEN = 8;
        if (n < 96) return std::nullopt;
        const std::string_view tail = text.substr(n - SIG_LEN);

        // Reasoning loops rarely have legitimate exact sentence repeats; content and tool args allow more boilerplate.
        const std::size_t min_copies_long = stream == Stream::REASONING ? 4 : (stream == Stream::CONTENT ? 5 : 8);
        const std::size_t min_span_long = stream == Stream::REASONING ? 140 : (stream == Stream::CONTENT ? 200 : 320);
        const std::size_t min_copies_med = stream == Stream::REASONING ? 8 : (stream == Stream::CONTENT ? 10 : 14);
        const std::size_t min_span_med = stream == Stream::REASONING ? 128 : (stream == Stream::CONTENT ? 160 : 256);
        const std::size_t min_copies_short = stream == Stream::REASONING ? 20 : (stream == Stream::CONTENT ? 28 : 40);
        const std::size_t min_span_short = stream == Stream::REASONING ? 96 : (stream == Stream::CONTENT ? 128 : 200);

        const std::size_t max_period = std::min<std::size_t>(MAX_PERIOD, n / min_copies_long);
        std::size_t pos = n - SIG_LEN;
        while (pos > 0) {
            const auto found = text.rfind(tail, pos - 1);
            if (found == std::string_view::npos) break;
            const std::size_t period = (n - SIG_LEN) - found;
            if (period > max_period) break;
            pos = found;

            const std::size_t need_copies = period >= 24 ? min_copies_long
                                            : period >= 8 ? min_copies_med
                                                          : min_copies_short;
            const std::size_t need_span = period >= 24 ? min_span_long
                                          : period >= 8 ? min_span_med
                                                        : min_span_short;
            if (n < period * need_copies || n < need_span) continue;

            std::size_t matched = 0;
            while (matched + period < n && text[n - 1 - matched] == text[n - 1 - matched - period]) ++matched;
            const std::size_t total_span = period + matched;
            const std::size_t copies = 1 + matched / period;
            if (copies < need_copies || total_span < need_span) continue;

            // Ignore pure whitespace or decorative borders (e.g. "----", "====", "|---|---|").
            const std::string_view unit = text.substr(n - period);
            std::size_t alnum = 0;
            for (unsigned char ch : unit) {
                if (std::isalnum(ch) || ch >= 0x80) ++alnum;
            }
            const std::size_t min_alnum = period >= 24 ? 8 : (period >= 8 ? 3 : 1);
            if (alnum < min_alnum) continue;

            return Match{.period = period, .repeats = copies};
        }
        return std::nullopt;
    }

private:
    static constexpr std::size_t MAX_WINDOW = 4096;
    static constexpr std::size_t MAX_PERIOD = 640;
    static constexpr std::size_t CHECK_STEP = 32;

    Stream stream_;
    std::string buffer_;
    std::size_t since_check_ = 0;
};

inline auto is_repetition_loop_error(const Error& error) -> bool {
    return error.code == ErrorCode::RUNTIME && error.message.find(REPETITION_LOOP_MARKER) != std::string::npos;
}

} // namespace kidi::agent::chat
