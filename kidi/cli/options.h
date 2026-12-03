#pragma once

#include "kidi/cli/argparse.h"

#include <cstdint>
#include <string>

namespace kidi::cli {

struct RuntimeOptions {
    std::string backend = "auto";
    std::int32_t threads = 4;
    bool include_profile = true;
};

struct QuantizationOptions {
    bool allow_auto_precision = false;
    bool allow_qat_oracle = false;
    std::string context_help = "context token limit (0 uses the model/device default)";
};

/// Attaches `-m/--model` and `-c/--cache` in a shared "model options" group.
auto add_model_options(ArgumentParser& parser) -> ArgumentGroup&;

/// Attaches `--backend`, `-j/--threads`, and optional `--profile` in a shared "runtime options" group.
auto add_runtime_options(ArgumentParser& parser, RuntimeOptions defaults = {}) -> ArgumentGroup&;

/// Attaches `--precision`, `--kv-cache-precision`, and `--context-size` in a shared "quantization & context" group.
auto add_quantization_options(ArgumentParser& parser, QuantizationOptions defaults = {}) -> ArgumentGroup&;

/// Attaches speculative-decoding flags (`--mtp`, `--prompt-lookup`, `--draft-tokens`, optional `--assistant-model`).
auto add_speculative_options(ArgumentParser& parser, bool include_assistant = true) -> ArgumentGroup&;

/// Attaches chat generation, cache, and profiling flags shared by `generate` and `serve`.
auto add_chat_options(ArgumentParser& parser) -> ArgumentGroup&;

/// Attaches `-i/--in` and `-o/--out` stream options shared by batch commands.
auto add_io_options(ArgumentParser& parser) -> ArgumentGroup&;

} // namespace kidi::cli
