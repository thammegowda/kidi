#include "kidi/cli/options.h"

#include "kidi/checkpoint/hub.h"
#include "kidi/core/precision.h"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace kidi::cli {

auto add_model_options(ArgumentParser& parser) -> ArgumentGroup& {
    auto& group = parser.add_argument_group("model options");
    group.add_argument("-m", "--model")
        .type<std::filesystem::path>()
        .required()
        .metavar("MODEL")
        .help("local directory or @owner/model");
    group.add_argument("-c", "--cache")
        .type<std::filesystem::path>()
        .default_value(checkpoint::Hub::default_cache())
        .help("Hugging Face model cache directory");
    return group;
}

auto add_runtime_options(ArgumentParser& parser, RuntimeOptions defaults) -> ArgumentGroup& {
    auto& group = parser.add_argument_group("runtime options");
    group.add_argument("-d", "--backend")
        .default_value(std::move(defaults.backend))
        .help("auto (CUDA, Metal, then CPU), ynnpack, mps, vulkan, npu, or cuda[:INDEX]");
    group.add_argument("-j", "--threads").default_value(defaults.threads).help("CPU worker threads");
    if (defaults.include_profile) group.add_argument("--profile").action(Action::STORE_TRUE);
    return group;
}

auto add_quantization_options(ArgumentParser& parser, QuantizationOptions defaults) -> ArgumentGroup& {
    auto& group = parser.add_argument_group("quantization & context");
    std::vector<std::string_view> precision_choices;
    if (defaults.allow_auto_precision) precision_choices.push_back("auto");
    for (const auto value : core::enum_values<core::InferencePrecision>()) {
        if (value == core::InferencePrecision::QAT_FP32 && !defaults.allow_qat_oracle) continue;
        precision_choices.push_back(core::to_string(value));
    }

    std::string precision_help =
        "weight and compute policy: checkpoint (stored format), bf16 (reference), q8 (INT8 per channel), "
        "q4 (symmetric INT4 groups of 128), q4-asym (affine INT4 with MSE clipping), nvfp4 (E2M1 groups of 16), "
        "vq3d-compact (compact VQ/Q4 where supported)";
    if (defaults.allow_auto_precision)
        precision_help = "auto selects the model's preferred Metal precision; " + precision_help;
    if (defaults.allow_qat_oracle) precision_help += ", qat-fp32 (QAT oracle)";

    group.add_argument("-q", "--precision")
        .default_value(std::string(defaults.allow_auto_precision
                                       ? "auto"
                                       : core::to_string(core::InferencePrecision::CHECKPOINT)))
        .choices(precision_choices)
        .help(std::move(precision_help));

    group.add_argument("-k", "--kv-cache-precision")
        .dest("kv_cache_precision")
        .default_value(std::string(core::to_string(core::KVCachePrecision::AUTO)))
        .choices(core::enum_names<core::KVCachePrecision>())
        .help("KV-cache storage policy; auto picks the model and device default");

    group.add_argument("-C", "--context-size")
        .dest("context_size")
        .default_value<std::size_t>(0)
        .help(std::move(defaults.context_help));
    return group;
}

auto add_speculative_options(ArgumentParser& parser, bool include_assistant) -> ArgumentGroup& {
    auto& group = parser.add_argument_group("speculative decoding");
    if (include_assistant) {
        group.add_argument("--assistant-model")
            .dest("assistant_model")
            .default_value(std::filesystem::path{})
            .metavar("MODEL")
            .help("local directory or @owner/model assistant for speculative decoding");
    }
    group.add_argument("--mtp")
        .dest("mtp")
        .action(Action::STORE_TRUE)
        .help("enable built-in MTP speculative decoding where the model supports it; greedy decoding only");
    group.add_argument("--prompt-lookup")
        .dest("prompt_lookup")
        .action(Action::STORE_TRUE)
        .help("draft repeated prompt/history tokens on CPU where supported; greedy decoding only");
    group.add_argument("--draft-tokens")
        .dest("draft_tokens")
        .type<std::size_t>()
        .metavar("N")
        .help(include_assistant
                  ? "adaptive draft cap, 1 to 16 (default: 7 for --mtp, 3 for assistant/prompt lookup)"
                  : "adaptive draft cap, 1 to 16 (default: 7 for --mtp, 3 for --prompt-lookup)");
    return group;
}

auto add_chat_options(ArgumentParser& parser) -> ArgumentGroup& {
    auto& group = parser.add_argument_group("generation & cache");
    group.add_argument("--cache-tokens")
        .dest("cache_tokens")
        .default_value<std::size_t>(16384)
        .help("budget for reserved dense context tokens");
    group.add_argument("-n", "--max-new-tokens").dest("max_new_tokens").default_value<std::size_t>(0);
    group.add_argument("--prefill-chunk-size").dest("prefill_chunk_size").default_value<std::size_t>(128);
    group.add_argument("--ignore-eos").dest("ignore_eos").action(Action::STORE_TRUE);
    group.add_argument("--full-attention-cache")
        .dest("full_attention_cache")
        .action(Action::STORE_TRUE)
        .help("disable CPU local-history cropping for the previous numerical path");
    group.add_argument("--packed-prefill")
        .dest("packed_prefill")
        .action(Action::STORE_TRUE)
        .help("use packed GEMM for prefill; default may cache FP16 matrices for native QAT");
    group.add_argument("--dense-lm-head")
        .dest("dense_lm_head")
        .action(Action::STORE_TRUE)
        .help("disable checkpoint lm_head.hnsw discovery and use the exact dense head");
    group.add_argument("--metal-prefill-cache-mib")
        .dest("metal_prefill_cache_mib")
        .type<std::size_t>()
        .metavar("MIB")
        .help(
            "opt-in budget for expanded FP16 weights Metal caches for faster prefill (default: 0, keeps weights "
            "packed)");
    group.add_argument("--profile-ops")
        .dest("profile_ops")
        .metavar("MODE")
        .help("print per-operator times on exit: host (dispatch only) or sync (waits for each operator)");
    group.add_argument("--log-graph-captures")
        .dest("log_graph_captures")
        .action(Action::STORE_TRUE)
        .help("log CUDA graph capture keys and node counts");
    return group;
}

auto add_io_options(ArgumentParser& parser) -> ArgumentGroup& {
    auto& group = parser.add_argument_group("input / output");
    group.add_argument("-i", "--in")
        .dest("input")
        .default_value(std::string("-"))
        .metavar("FILE")
        .help("input file, or '-' for stdin");
    group.add_argument("-o", "--out")
        .dest("output")
        .default_value(std::string("-"))
        .metavar("FILE")
        .help("output file, or '-' for stdout");
    return group;
}

} // namespace kidi::cli
