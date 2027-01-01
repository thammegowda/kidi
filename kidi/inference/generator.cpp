#include "kidi/graph/compiler.h"
// Runs serial and scheduled generation using checkpoint metadata and the causal-model interface.
#include "kidi/inference/generator.h"
#include <cstring>
#include "kidi/core/memory.h"
#include "kidi/image/resize.h"
#include "kidi/model/registry.h"
#include "kidi/ops/context.h"
#include "kidi/runtime/operator.h"
#include "kidi/tensor/backend.h"
#include "kidi/checkpoint/config.h"
#include "kidi/checkpoint/packages.h"

#include <bit>
#include <cmath>
#include <random>
#include <span>
#include <vector>
#include <chrono>
#include <optional>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <limits>
#include <utility>

namespace kidi::inference {
using ops::require;
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t QNN_PREFILL_CAPTURE_TOKENS = 2048;
constexpr std::size_t CPU_PREFILL_BUCKET = 128;
/// Compute policy after load-time packing: Q4 and Q8 run the native packed kernels, except that CUDA Q8 keeps BF16
/// activations (W8A16).
auto runtime_precision(core::InferencePrecision precision, tensor::Device device) -> core::InferencePrecision {
    if (precision == core::InferencePrecision::Q4 || precision == core::InferencePrecision::Q4_ASYM ||
        precision == core::InferencePrecision::NVFP4 ||
        (precision == core::InferencePrecision::Q8 && device.kind != tensor::DeviceKind::CUDA))
        return core::InferencePrecision::CHECKPOINT;
    return precision;
}
auto uses_padded_prefill(const std::shared_ptr<model::CausalLanguageModel>& model) -> bool {
#if defined(__EMSCRIPTEN__)
    (void)model;
    return false;
#else
    return model->device() == tensor::Device::cpu() && model->accelerator().empty();
#endif
}
auto prefill_bucket(const std::shared_ptr<model::CausalLanguageModel>& model, std::size_t requested) -> std::size_t {
    return uses_padded_prefill(model) ? std::min(requested, CPU_PREFILL_BUCKET) : requested;
}

auto elapsed(Clock::time_point start) -> std::uint64_t {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}
auto should_capture_prefill(std::string_view accelerator, std::size_t prompt_tokens) -> bool {
    return accelerator != "qnn-htp" || prompt_tokens >= QNN_PREFILL_CAPTURE_TOKENS;
}

auto parameter_dtype(const YAML::Node& config, const checkpoint::Weights& weights) -> tensor::DType {
    for (const auto* key : {"dtype", "torch_dtype"}) {
        const auto declared = config[key];
        if (!declared || declared.IsNull()) continue;
        const auto name = declared.as<std::string>();
        if (name == "bfloat16" || name == "bf16" || name == "BF16") return tensor::DType::BF16;
        if (name == "float16" || name == "fp16" || name == "F16") return tensor::DType::F16;
        if (name == "float32" || name == "fp32" || name == "F32") return tensor::DType::F32;
        throw ops::Failure({ErrorCode::INVALID_MANIFEST, "unsupported checkpoint parameter dtype: " + name});
    }
    // Older exports omit dtype. The largest uncompressed floating tensor avoids picking small FP32 scales/norms
    // in an otherwise BF16 checkpoint, without depending on an architecture's tensor names.
    std::optional<tensor::DType> dtype;
    std::size_t largest = 0;
    for (const auto& name : weights.names()) {
        const auto value = require(weights.tensor(name));
        if (value.dtype() != tensor::DType::F32 && value.dtype() != tensor::DType::F16 &&
            value.dtype() != tensor::DType::BF16)
            continue;
        if (value.nbytes() > largest) {
            largest = value.nbytes();
            dtype = value.dtype();
        }
    }
    if (!dtype)
        throw ops::Failure({ErrorCode::INVALID_MANIFEST,
                            "checkpoint requires dtype or torch_dtype when it has no floating parameters"});
    return *dtype;
}

auto validate_text_chat(const nlohmann::ordered_json& messages) -> Result<void> {
    if (!messages.is_array() || messages.empty())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "messages must be a nonempty array"});
    for (const auto& message : messages) {
        if (!message.is_object() || !message.contains("role") || !message["role"].is_string())
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "each message must have a string role"});
        if (message.contains("images"))
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "structured chat generation is text-only"});
        if (!message.contains("content") || message["content"].is_null() || message["content"].is_string()) continue;
        const auto& content = message["content"];
        if (!content.is_array())
            return std::unexpected(
                Error{ErrorCode::INVALID_ARGUMENT, "message content must be text, null or an array"});
        for (const auto& part : content) {
            if (part.is_string()) continue;
            if (!part.is_object() || !part.contains("type") || !part["type"].is_string() ||
                ((part["type"] != "text" && part["type"] != "input_text") || !part.contains("text") ||
                 !part["text"].is_string()) &&
                    part["type"] != "image")
                return std::unexpected(Error{ErrorCode::UNSUPPORTED, "structured chat generation is text-only"});
        }
    }
    return {};
}

auto decode_base64(std::string_view text) -> std::string {
    std::string bytes;
    bytes.reserve(text.size() / 4 * 3);
    std::uint32_t buffer = 0;
    int bits = 0;
    for (const char character : text) {
        std::uint32_t value;
        if (character >= 'A' && character <= 'Z')
            value = character - 'A';
        else if (character >= 'a' && character <= 'z')
            value = character - 'a' + 26;
        else if (character >= '0' && character <= '9')
            value = character - '0' + 52;
        else if (character == '+' || character == '-')
            value = 62;
        else if (character == '/' || character == '_')
            value = 63;
        else if (character == '=')
            break;
        else
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "image data is not valid base64"});
        buffer = (buffer << 6) | value;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back(static_cast<char>((buffer >> bits) & 0xff));
        }
    }
    return bytes;
}

// The bytes of an OpenAI image part ({"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}).
auto image_part_bytes(const nlohmann::ordered_json& part) -> std::optional<std::string> {
    if (!part.is_object() || part.value("type", "") != "image_url") return std::nullopt;
    const auto& image = part.contains("image_url") ? part["image_url"] : nlohmann::ordered_json();
    const auto url = image.is_string() ? image.get<std::string>()
                     : image.is_object() && image.contains("url") && image["url"].is_string()
                         ? image["url"].get<std::string>()
                         : std::string{};
    const auto comma = url.find(',');
    if (!url.starts_with("data:image/") || comma == std::string::npos ||
        std::string_view(url).substr(0, comma).find(";base64") == std::string_view::npos)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "image_url must be a base64 data:image/... URL"});
    return decode_base64(std::string_view(url).substr(comma + 1));
}

// The request limits every image path enforces: at most eight PNG, JPEG or PPM images totalling 32 MiB.
auto check_image_limits(const std::string& encoded, std::size_t count, std::size_t total_bytes) -> void {
    if (count >= 8)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "images require user messages, at most eight per context"});
    if (encoded.empty() || total_bytes + encoded.size() > 32 * 1024 * 1024)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "images exceed the 32 MiB request limit"});
    if (!encoded.starts_with("\x89PNG") && !encoded.starts_with("\xff\xd8\xff") && !encoded.starts_with("P6") &&
        !encoded.starts_with("P5"))
        throw ops::Failure({ErrorCode::UNSUPPORTED, "images must be PNG, JPEG or PPM"});
}

// Replaces each image_url part of a user message by {"type": "image"} for the chat template, passing its bytes to
// `add` in prompt order.
template <class Add>
auto expand_image_parts(nlohmann::ordered_json messages, Add&& add) -> nlohmann::ordered_json {
    if (!messages.is_array()) return messages;
    for (auto& message : messages) {
        if (!message.is_object() || !message.contains("content") || !message["content"].is_array()) continue;
        auto& content = message["content"];
        if (std::ranges::any_of(content,
                                [](const auto& part) { return part.is_object() && part.value("type", "") == "image"; }))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "image parts require image_url data"});
        const auto image = [](const auto& part) { return part.is_object() && part.value("type", "") == "image_url"; };
        if (std::ranges::none_of(content, image)) continue;
        if (message.value("role", "") != "user")
            throw ops::Failure(
                {ErrorCode::INVALID_ARGUMENT, "images require user messages, at most eight per context"});
        for (auto& part : content) {
            if (auto bytes = image_part_bytes(part)) {
                add(std::move(*bytes));
                part = {{"type", "image"}};
            } else if (!part.is_string() && !(part.is_object() && part.contains("text") && part["text"].is_string())) {
                throw ops::Failure({ErrorCode::UNSUPPORTED, "message content parts must be text or image_url"});
            }
        }
    }
    return messages;
}

auto format_text_chat(const text::Tokenizer& tokenizer, const nlohmann::ordered_json& messages,
                      const nlohmann::ordered_json& template_args) -> Result<std::string> {
    if (auto valid = validate_text_chat(messages); !valid) return std::unexpected(std::move(valid.error()));
    // assistant_prefix is text forced after the generation prompt (assistant prefill), not a template variable.
    if (!template_args.contains("assistant_prefix")) return tokenizer.format_chat(messages, template_args);
    if (!template_args["assistant_prefix"].is_string())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "assistant_prefix must be a string"});
    auto args = template_args;
    args.erase("assistant_prefix");
    auto prompt = tokenizer.format_chat(messages, args);
    if (prompt) *prompt += template_args["assistant_prefix"].get<std::string>();
    return prompt;
}

auto sampled(const GenerationOptions& options) -> bool { return options.temperature > 0; }

// Host temperature, top-k and top-p sampling over the last logits row, without per-token ops::Context allocations or
// copies of unified memory.
auto sample_token_host(const tensor::Tensor& logits, std::size_t vocabulary, const GenerationOptions& options,
                       std::mt19937_64& random, std::unique_ptr<ops::Context>& context) -> std::int32_t {
    tensor::Tensor values = logits;
    if (values.dtype() != tensor::DType::F32) {
        if (!context || context->device() != values.device()) context = std::make_unique<ops::Context>(values.device());
        values = context->cast(values, tensor::DType::F32);
        context->synchronize();
    }
    const auto host = values.is_host_accessible() ? values : require(values.to(tensor::Device::cpu()));
    const auto data = require(std::as_const(host).data<float>());
    const auto row = std::span(data).last(vocabulary);
    float best = -std::numeric_limits<float>::infinity();
    for (const auto value : row)
        if (std::isfinite(value)) best = std::max(best, value);
    if (!std::isfinite(best)) throw ops::Failure({ErrorCode::RUNTIME, "no finite logits to sample from"});
    struct Candidate {
        std::int32_t token;
        double weight;
    };
    std::vector<Candidate> candidates;
    for (std::size_t token = 0; token < vocabulary; ++token)
        if (const auto scaled = (static_cast<double>(row[token]) - best) / options.temperature;
            std::isfinite(row[token]) && scaled > -30)
            candidates.push_back({static_cast<std::int32_t>(token), std::exp(scaled)});
    const auto keep = options.top_k ? std::min<std::size_t>(options.top_k, candidates.size()) : candidates.size();
    std::ranges::partial_sort(candidates, candidates.begin() + static_cast<std::ptrdiff_t>(keep),
                              std::ranges::greater{}, &Candidate::weight);
    candidates.resize(keep);
    double total = 0;
    for (const auto& candidate : candidates) total += candidate.weight;
    if (options.top_p < 1) {
        double kept = 0;
        std::size_t count = 0;
        while (count < candidates.size() && (count == 0 || kept < options.top_p * total))
            kept += candidates[count++].weight;
        candidates.resize(count);
        total = kept;
    }
    auto draw = std::uniform_real_distribution<double>(0, total)(random);
    for (const auto& candidate : candidates)
        if ((draw -= candidate.weight) < 0) return candidate.token;
    return candidates.back().token;
}

} // namespace

struct Generator::DraftBackend {
    std::shared_ptr<model::DraftLanguageModel> drafter;
    bool self_draft = false;

    static auto load(const std::filesystem::path& directory, const YAML::Node& target_config, tensor::Device device)
        -> Result<std::unique_ptr<DraftBackend>> {
        try {
            const auto assistant_config = require(checkpoint::load_config(directory));
            const auto type = assistant_config["model"]["type"].as<std::string>();
            const auto* descriptor = model::find_model(type);
            if (!descriptor || !descriptor->create_draft)
                throw ops::Failure({ErrorCode::UNSUPPORTED, type + " is not a draft model"});
            const ModuleScope scope(tensor::DType::F32, false, device);
            auto assistant = require(descriptor->create_draft(assistant_config["model"], target_config));
            const auto weights = require(checkpoint::Weights::load(assistant_config["weights_file"].as<std::string>()));
            require(assistant->set_checkpoint(weights));
            auto backend = std::make_unique<DraftBackend>();
            backend->drafter = std::move(assistant);
            return backend;
        } catch (const ops::Failure& error) {
            return std::unexpected(error.error());
        }
    }

    auto step(model::LanguageModel& target, model::LanguageModelState& state, tensor::Tensor& hidden,
              GreedyState& search, std::span<const std::int32_t> prompt, std::size_t max_drafts,
              SpeculativeStats* stats) -> Result<SpeculativeStep> {
        tensor::Tensor verified_hidden, verified_tokens;
        std::size_t verify_position = 0;
        return search.step_speculative(
            max_drafts,
            [&](std::int32_t last_token, std::size_t limit, const GreedyState::StopPredicate& is_stop,
                std::vector<std::int32_t>& drafts) {
                if (drafter) return drafter->draft(target, hidden, last_token, state, limit, is_stop, drafts);
                if (self_draft) {
                    if (auto proposed = target.self_draft(state, last_token, limit, drafts); !proposed) return proposed;
                    if (const auto stop = std::ranges::find_if(drafts, is_stop); stop != drafts.end())
                        drafts.erase(stop + 1, drafts.end());
                    return Result<void>{};
                }
                std::vector<std::int32_t> history(prompt.begin(), prompt.end());
                const auto& generated = search.result().token_ids;
                history.insert(history.end(), generated.begin(), generated.end());
                drafts = prompt_lookup(history, limit);
                if (const auto stop = std::ranges::find_if(drafts, is_stop); stop != drafts.end())
                    drafts.erase(stop + 1, drafts.end());
                return Result<void>{};
            },
            [&](std::span<const std::int32_t> inputs) -> Result<TokenScores> {
                verify_position = state.sequence_position();
                auto tokens = target.select_token(inputs, state, true, drafter ? &verified_hidden : nullptr);
                if (!tokens) return std::unexpected(tokens.error());
                verified_tokens = std::move(*tokens);
                const auto selected = std::as_const(verified_tokens).data<std::int32_t>();
                if (!selected) return std::unexpected(selected.error());
                return TokenScores{{}, ScoreKind::LOGITS, {}, *selected};
            },
            [&](std::size_t committed_inputs) -> Result<void> {
                if (const auto rewound = target.rewind(state, verify_position + committed_inputs); !rewound)
                    return rewound;
                if (!drafter) return {};
                const auto rows = verified_hidden.select(0, 0);
                if (!rows) return std::unexpected(rows.error());
                const auto row = rows->select(0, committed_inputs - 1);
                if (!row) return std::unexpected(row.error());
                auto reshaped = row->reshape({1, 1, static_cast<std::int64_t>(row->size(0))});
                if (!reshaped) return std::unexpected(reshaped.error());
                hidden = std::move(*reshaped);
                return {};
            },
            stats);
    }

    auto preparation_ns() const -> std::uint64_t { return drafter ? drafter->preparation_ns() : 0; }
    auto release_workspaces() -> void {
        if (drafter) drafter->release_workspaces();
    }
};

Generator::Generator(YAML::Node config, text::Tokenizer tokenizer, std::shared_ptr<model::CausalLanguageModel> model,
                     GeneratorOptions options)
    : config_(std::move(config)),
      tokenizer_(std::move(tokenizer)),
      model_(std::move(model)),
      options_(std::move(options)) {}
Generator::Generator(Generator&&) noexcept = default;
auto Generator::operator=(Generator&&) noexcept -> Generator& = default;
Generator::~Generator() = default;
auto Generator::load(const std::filesystem::path& directory, tensor::Device device, std::int32_t weight_bits,
                     std::int32_t group_size, bool packed_prefill, const ExternalTensorSource& external)
    -> Result<Generator> {
    return load_with_packing(directory, {.device = device, .packed_prefill = packed_prefill}, weight_bits, group_size,
                             external);
}
auto Generator::load(const std::filesystem::path& directory, ModelLoadOptions options,
                     const ExternalTensorSource& external) -> Result<Generator> {
    return load_with_packing(directory, std::move(options), 0, 128, external);
}
auto Generator::load_with_packing(const std::filesystem::path& directory, ModelLoadOptions options,
                                  std::int32_t weight_bits, std::int32_t group_size,
                                  const ExternalTensorSource& external) -> Result<Generator> {
    try {
        auto config = require(checkpoint::load_config(directory));
        require(model::validate_model_config(config["model"]));
        if (!config["decode"] || !config["decode"].IsMap()) {
            config["decode"]["context_size"] =
                std::min<std::size_t>(config["model"]["max_position_embeddings"].as<std::size_t>(16384), 16384);
            config["decode"]["maximum_new_tokens"] = 8192;
        }
        const bool qat = checkpoint::native_qat(config["model"]);
        const int draft_modes =
            (!options.assistant_model.empty() ? 1 : 0) + (options.prompt_lookup ? 1 : 0) + (options.mtp ? 1 : 0);
        const bool speculative = draft_modes > 0;
        if (draft_modes > 1)
            return std::unexpected(
                Error{ErrorCode::INVALID_ARGUMENT, "choose at most one of MTP, prompt lookup, or an assistant model"});
        if (speculative && !options.mtp && !options.device.profile().host)
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "assistant and prompt-lookup speculation require CPU target execution"});
        if (speculative && (!options.draft_tokens || options.draft_tokens > MAX_DRAFT_TOKENS))
            return std::unexpected(
                Error{ErrorCode::INVALID_ARGUMENT, "speculative decoding requires 1 to 16 draft tokens"});
        if (!speculative && options.draft_tokens != 3)
            return std::unexpected(
                Error{ErrorCode::INVALID_ARGUMENT, "draft tokens require MTP, an assistant model, or prompt lookup"});
        std::filesystem::path lm_head_index;
        if (!options.dense_lm_head && options.device.profile().host) {
            const auto checkpoint_directory =
                std::filesystem::is_directory(directory) ? directory : directory.parent_path();
            const auto index = checkpoint_directory / "lm_head.hnsw";
            std::error_code error;
            const auto status = std::filesystem::symlink_status(index, error);
            if (error && error != std::errc::no_such_file_or_directory)
                throw ops::Failure({ErrorCode::IO, "cannot inspect checkpoint HNSW index: " + error.message()});
            if (status.type() != std::filesystem::file_type::not_found) {
                if (!std::filesystem::is_regular_file(index, error) || error)
                    throw ops::Failure({ErrorCode::IO, "checkpoint lm_head.hnsw is not a readable regular file"});
                lm_head_index = index;
            }
        }
        const auto checkpoint_bf16 = !qat && options.precision == core::InferencePrecision::BF16;
        const auto vq_mode = options.precision == core::InferencePrecision::VQ3D_COMPACT;
        const auto model_type = config["model"]["type"].as<std::string>();
        const auto cuda_w8a16 =
            options.device.kind == tensor::DeviceKind::CUDA && options.precision == core::InferencePrecision::Q8;
        if (options.precision == core::InferencePrecision::Q4 ||
            options.precision == core::InferencePrecision::Q4_ASYM ||
            options.precision == core::InferencePrecision::NVFP4 || options.precision == core::InferencePrecision::Q8) {
            // QAT weights keep their trained widths; only CUDA can run trained INT8 layers with BF16 activations.
            if (qat && !cuda_w8a16)
                return std::unexpected(
                    Error{ErrorCode::UNSUPPORTED, "QAT checkpoints keep their trained precision; use checkpoint"});
            weight_bits = options.precision == core::InferencePrecision::Q8 ? (qat ? 0 : 8) : 4;
            group_size = options.precision == core::InferencePrecision::NVFP4 ? 16 : 128;
        }
        const auto format = options.precision == core::InferencePrecision::Q4_ASYM
                                ? std::optional{ops::WeightFormat::Q4_ASYM}
                                : options.precision == core::InferencePrecision::NVFP4
                                      ? std::optional{ops::WeightFormat::NVFP4}
                                      : std::nullopt;
        const auto precision = runtime_precision(options.precision, options.device);
        if (options.precision == core::InferencePrecision::QAT_FP32 && !qat)
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "qat-fp32 requires a native QAT checkpoint"});
        if (precision != core::InferencePrecision::CHECKPOINT && !checkpoint_bf16 && !cuda_w8a16 &&
            !(vq_mode &&
              (options.device.kind == tensor::DeviceKind::CPU || options.device.kind == tensor::DeviceKind::CUDA ||
               options.device.kind == tensor::DeviceKind::A_GPU)) &&
            !options.device.profile().host)
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "selected precision is currently implemented only by the CPU backend"});
        auto tokenizer = [&] {
            const core::MemoryScope memory("load:tokenizer");
            return require(text::Tokenizer::load(config["tokenizer_file"].as<std::string>()));
        }();
        const auto model_vocabulary = config["model"]["vocab_size"].as<std::size_t>();
        if (!tokenizer.vocabulary_size() || tokenizer.vocabulary_size() > INT32_MAX ||
            tokenizer.vocabulary_size() > model_vocabulary)
            throw ops::Failure({ErrorCode::INVALID_MANIFEST, "tokenizer vocabulary mismatch"});
        const auto tokenizer_tokens = require(tokenizer.special_tokens());
        const auto generation = config["generation"];
        const auto checked_id = [&](const YAML::Node& value) {
            const auto id = value.as<std::int64_t>();
            if (id < 0 || static_cast<std::size_t>(id) >= tokenizer.vocabulary_size())
                throw ops::Failure(
                    {ErrorCode::INVALID_MANIFEST, "generation token ID is outside the tokenizer vocabulary"});
            return static_cast<std::int32_t>(id);
        };
        std::vector<std::int32_t> stops;
        if (const auto eos = generation["eos_token_id"]; eos && !eos.IsNull()) {
            if (eos.IsSequence()) {
                for (const auto& value : eos) {
                    const auto id = checked_id(value);
                    if (!std::ranges::contains(stops, id)) stops.push_back(id);
                }
            } else {
                stops.push_back(checked_id(eos));
            }
        } else if (tokenizer_tokens.eos) {
            stops.push_back(*tokenizer_tokens.eos);
        }
        if (stops.empty())
            throw ops::Failure({ErrorCode::INVALID_MANIFEST, "checkpoint requires at least one EOS token"});
        // The tokenizer's EOS often ends a chat turn (e.g. Qwen's <|im_end|>) when the config lists another.
        if (tokenizer_tokens.eos && !std::ranges::contains(stops, *tokenizer_tokens.eos))
            stops.push_back(*tokenizer_tokens.eos);
        // Package-declared chat-format stops (e.g. Gemma's <|tool_response>); absent vocabulary entries are skipped.
        for (const auto& name : generation["stop_tokens"])
            if (const auto id = tokenizer.token_id(name.as<std::string>()); id && !std::ranges::contains(stops, *id))
                stops.push_back(*id);
        const auto token_or = [&](const char* key, std::optional<std::int32_t> fallback) {
            const auto value = generation[key];
            return value && !value.IsNull() ? checked_id(value) : fallback.value_or(stops.front());
        };
        const auto pad = token_or("pad_token_id", tokenizer_tokens.pad);
        const auto warmup = token_or("bos_token_id", tokenizer_tokens.bos);
        auto weights_path = std::filesystem::path(config["weights_file"].as<std::string>());
#if !defined(__EMSCRIPTEN__)
        if (const auto* descriptor = model::find_model(model_type); descriptor && descriptor->preparation) {
            const auto hook = require(descriptor->preparation(
                config, {options.device, vq_mode ? options.precision : precision, weight_bits}));
            if (hook) weights_path = require(checkpoint::prepare(directory, hook)) / "model.safetensors";
        }
#endif
        auto weights = require(checkpoint::Weights::load(weights_path));
        for (const auto& declared : config["external_tensors"]) {
            if (!external)
                throw ops::Failure({ErrorCode::UNSUPPORTED, "model declares external tensors but none were provided"});
            const auto name = declared["name"].as<std::string>();
            const auto dtype_name = declared["dtype"].as<std::string>();
            std::optional<tensor::DType> dtype;
            for (auto candidate = 0; candidate <= static_cast<int>(tensor::DType::E5M2); ++candidate)
                if (tensor::to_string(static_cast<tensor::DType>(candidate)) == dtype_name)
                    dtype = static_cast<tensor::DType>(candidate);
            if (!dtype)
                throw ops::Failure({ErrorCode::INVALID_MANIFEST, "unknown external tensor dtype: " + dtype_name});
            const auto shape = declared["shape"].as<std::vector<std::int64_t>>();
            require(weights.add(name, require(external(name, *dtype, shape))));
        }
        const auto dtype = parameter_dtype(config["model"], weights);
        if (checkpoint_bf16 && dtype != tensor::DType::BF16)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "BF16 execution requires BF16 checkpoint weights"});
        if (cuda_w8a16 && !qat && dtype != tensor::DType::BF16 && dtype != tensor::DType::F16 &&
            dtype != tensor::DType::F32)
            throw ops::Failure(
                {ErrorCode::INVALID_ARGUMENT, "W8A16 execution on unquantized checkpoints requires floating weights"});
        std::optional<ops::StepCompilerScope> accelerator;
        auto device = options.device;
        if (device.kind == tensor::DeviceKind::Q_NPU) {
            accelerator.emplace(require(runtime::npu_step_compiler()));
            device = tensor::Device::cpu();
        }
        // Checkpoints whose embeddings are padded past the tokenizer (e.g. Qwen3.5) produce unpadded logits.
        if (!config["model"]["unpadded_vocab_size"] && tokenizer.vocabulary_size() < model_vocabulary)
            config["model"]["unpadded_vocab_size"] = tokenizer.vocabulary_size();
        auto model = require(model::create_model_as<model::CausalLanguageModel>(
            config["model"], {.device = device, .parameter_dtype = dtype, .vision_config = config["vision"]}));
        if (format && !model->supports_weight_format(*format))
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model does not support the selected weight format"});
        if (auto valid_precision = model->validate_precision(options.precision); !valid_precision)
            return std::unexpected(std::move(valid_precision.error()));
        if (options.prompt_lookup && !model->supports_prompt_lookup())
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "prompt lookup is not implemented for this model"});
        if (!options.assistant_model.empty() && !model->supports_assistant_model())
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "assistant-model speculation is not implemented for this model"});
        if (options.mtp && !model->supports_self_draft())
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "MTP drafting is not supported for this model/device"});
        if (static_cast<std::size_t>(model->vocabulary_size()) != tokenizer.vocabulary_size())
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST,
                                         "model output vocabulary must match the tokenizer; "
                                         "padded embeddings require unpadded logits"});
        {
            const core::MemoryScope memory("load:bind_weights");
            if (auto bound = model->set_checkpoint(weights, {.weight_bits = weight_bits,
                                                             .group_size = group_size,
                                                             .packed_prefill = options.packed_prefill,
                                                             .precision = precision,
                                                             .format = format,
                                                             .context_size = options.context_size});
                !bound)
                return std::unexpected(std::move(bound.error()));
        }
#if !defined(__EMSCRIPTEN__)
        if (uses_padded_prefill(model)) {
            const auto cache_root = std::filesystem::is_directory(directory) ? directory : directory.parent_path();
            model->configure_cache(cache_root / ".kidi-cache" / "ynn-gff-v1", config["weights_file"].as<std::string>());
        }
#endif
        model->set_precision(precision);
        model->set_kv_cache_precision(options.kv_cache_precision);
        if (auto cache_dtype = model->kv_cache_dtype(1); !cache_dtype)
            return std::unexpected(std::move(cache_dtype.error()));
        if (speculative && !options.mtp && !model->accelerator().empty())
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "speculative decoding requires a native CPU target"});
        if (!lm_head_index.empty() && weight_bits)
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "HNSW head does not support load-time weight packing"});
        if (!lm_head_index.empty()) {
            if (auto lm = model->configure_lm_head(lm_head_index); !lm) return std::unexpected(std::move(lm.error()));
        }
        std::unique_ptr<DraftBackend> drafter;
        if (!options.assistant_model.empty()) {
            drafter = require(DraftBackend::load(options.assistant_model, config["model"], device));
        } else if (options.mtp) {
            if (auto loaded = model->load_draft_head(directory); !loaded)
                return std::unexpected(std::move(loaded.error()));
            drafter = std::make_unique<DraftBackend>();
            drafter->self_draft = true;
        } else if (options.prompt_lookup) {
            drafter = std::make_unique<DraftBackend>();
        }
        Generator result(std::move(config), std::move(tokenizer), std::move(model),
                         {.stop_ids = std::move(stops),
                          .pad_id = pad,
                          .warmup_token_id = warmup,
                          .precision = options.precision,
                          .kv_cache_precision = options.kv_cache_precision});
        result.drafter_ = std::move(drafter);
        result.draft_tokens_ = result.drafter_ ? options.draft_tokens : 0;
        return result;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}
auto select_device(std::string_view accelerator, bool speech) -> Result<tensor::Device> {
    const auto gpu = [] {
#if defined(__APPLE__)
        return tensor::Device::apple_gpu();
#else
        return tensor::Device::vulkan();
#endif
    }();
    const auto available = [](tensor::Device device) {
        for (const auto& backend : tensor::BackendRegistry::instance().backends(device.index))
            if (backend.device_kind == device.kind) return backend.execution_available;
        return false;
    };
    if (accelerator == "cpu") return tensor::Device::cpu();
    if (const auto device = tensor::parse_cuda_device(accelerator)) {
        if (!available(*device))
            return std::unexpected(
                Error{ErrorCode::UNSUPPORTED, "CUDA execution is not available on " + tensor::to_string(*device)});
        return *device;
    }
    if (accelerator == "gpu") {
        if (!available(gpu))
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "no GPU backend is available on this device"});
        return gpu;
    }
    if (accelerator == "npu") {
        auto compiler = runtime::npu_step_compiler();
        if (!compiler) return std::unexpected(std::move(compiler.error()));
        return tensor::Device::qualcomm_npu();
    }
    if (accelerator != "auto")
        return std::unexpected(
            Error{ErrorCode::INVALID_ARGUMENT, "accelerator must be auto, cpu, gpu, npu, or cuda[:INDEX]"});
    if (speech) return tensor::Device::cpu();
    if (runtime::npu_step_compiler()) return tensor::Device::qualcomm_npu();
    // Vulkan is an explicit, experimental choice until it measures faster than the CPU; Metal is Apple's default.
    if (gpu.kind != tensor::DeviceKind::VULKAN && available(gpu)) return gpu;
    return tensor::Device::cpu();
}
auto Generator::execution() const -> std::string {
    const auto accelerator = model_->accelerator();
    auto result = std::string(tensor::to_string(model_->device().kind));
    if (!accelerator.empty()) result += "+" + std::string(accelerator);
    return result;
}
auto Generator::prefill_logits(std::span<const std::int32_t> tokens) -> Result<tensor::Tensor> {
    try {
        if (tokens.empty())
            return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "prefill_logits requires at least one token"});
        auto state = require(model_->create_state(tokens.size() + 1));
        auto logits = require(model_->forward(tokens, *state, /*all_logits=*/true));
        auto host = logits.is_host_accessible() ? std::move(logits) : require(logits.to(tensor::Device::cpu()));
        if (host.dtype() != tensor::DType::F32) {
            ops::Context cpu(tensor::Device::cpu(), false, false, tensor::DType::F32);
            host = cpu.cast(host, tensor::DType::F32);
        }
        return host;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    }
}

auto Generator::warm_up(std::size_t prefill_chunk_size, std::size_t context_size) -> Result<void> {
    try {
        const auto maximum_context = config_["model"]["max_position_embeddings"].as<std::size_t>();
        const auto requested = std::min(
            context_size ? context_size : config_["decode"]["context_size"].as<std::size_t>(), maximum_context);
        if (requested < 2) throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "warm-up context is too small"});
        const auto capacity = std::min(requested, CPU_PREFILL_BUCKET);
        const auto maximum =
            std::min(prefill_bucket(model_, model_->prefill_chunk_size(prefill_chunk_size)), requested - 1);
        const auto token = options_.warmup_token_id;
        if (uses_padded_prefill(model_)) {
            {
                auto state = require(model_->create_state(std::max(capacity, maximum)));
                const std::vector prefill_tokens(maximum, token);
                require(model_->prefill(prefill_tokens, *state));
            }
            {
                auto state = require(model_->create_state(capacity));
                const std::array decode_token{token};
                require(model_->select_token(decode_token, *state));
            }
            model_->trim_workspaces();
            prefill_warmed_ = true;
        } else {
            const bool reusable =
                model_->device().kind == tensor::DeviceKind::CUDA && !drafter_ && model_->supports_state_recycling();
            auto state = require(model_->create_state(reusable ? requested : capacity));
            const std::array tokens{token};
            // The selected token is never read, so devices that finish asynchronously need no wait here.
            require(model_->select_token(tokens, *state));
            if (model_->accelerator().empty() && !model_->device().profile().deferred_transfers())
                model_->trim_workspaces();
            if (reusable) {
                require(model_->rewind(*state, 0));
                reusable_states_.clear();
                reusable_states_.push_back(std::move(state));
            }
        }
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}
auto Generator::release_workspaces() -> Result<void> {
    try {
        if (pending_requests())
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "drain generation requests before releasing workspaces"});
        model_->release_workspaces();
        if (drafter_) drafter_->release_workspaces();
        retired_.clear();
        reusable_states_.clear();
        reserved_cache_tokens_ = 0;
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}
auto Generator::trim_workspaces() -> Result<void> {
    try {
        if (pending_requests())
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "drain generation requests before trimming workspaces"});
        model_->trim_workspaces();
        if (drafter_) drafter_->release_workspaces();
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}
auto Generator::memory() const -> GeneratorMemory {
    GeneratorMemory result;
    for (const auto& request : running_)
        if (request.state) result.cache_bytes += request.state->cache_bytes();
    for (const auto& request : retired_)
        if (request.state) result.cache_bytes += request.state->cache_bytes();
    for (const auto& state : reusable_states_) result.cache_bytes += state->cache_bytes();
    if (prefix_ && prefix_->state) result.cache_bytes += prefix_->state->cache_bytes();
    for (const auto& entry : serving_prefixes_)
        if (entry.state) result.cache_bytes += entry.state->cache_bytes();
    for (const auto& image : images_) result.image_bytes += image.embeddings.nbytes();
    return result;
}
auto Generator::user_prompt(std::string_view prompt) const -> std::string {
    const auto messages = nlohmann::ordered_json::array({{{"role", "user"}, {"content", std::string(prompt)}}});
    return require(format_text_chat(tokenizer_, messages, chat_template_args(nlohmann::ordered_json::object())));
}
auto Generator::require_immediate_tokens() const -> void {
    if (model_->device().profile().deferred_transfers())
        throw ops::Failure({ErrorCode::UNSUPPORTED,
                            "this device reports tokens on a later call; use serving with "
                            "deferred_tokens"});
}
auto Generator::generate(std::string_view prompt, GenerationOptions options) -> Result<TextGeneration> {
    try {
        require_immediate_tokens();
        options.prefill_chunk_size = model_->prefill_chunk_size(options.prefill_chunk_size);
        if (pending_requests() || serving_failed_)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT,
                                "drain serving requests before serial generation; reload after a serving failure"});
        serving_prefixes_.clear();
        if (drafter_ && options.prefix_cache_bytes)
            throw ops::Failure(
                {ErrorCode::UNSUPPORTED, "serial speculative prefix caching is not implemented; use the serving API"});
        const auto decode_ahead =
            serving_ ? serving_->decode_ahead_tokens : model_->device().profile().decode_ahead_tokens;
        if (drafter_ || (decode_ahead > 1 && !options.prefix_cache_bytes && model_->supports_device_tokens())) {
            struct Restore {
                std::optional<ServingOptions>& target;
                std::optional<ServingOptions> previous;
                ~Restore() { target = std::move(previous); }
            } restore{serving_, serving_};
            const auto capacity =
                options.context_size ? options.context_size : config_["decode"]["context_size"].as<std::size_t>();
            require(configure_serving({.maximum_active = 1,
                                       .maximum_requests = 1,
                                       .cache_token_budget = capacity,
                                       .prefill_tokens_per_step = options.prefill_chunk_size,
                                       .decode_ahead_tokens = decode_ahead}));
            require(enqueue(prompt, options));
            std::optional<TextGeneration> completed;
            while (pending_requests())
                for (auto& event : require(step()).events)
                    if (event.completed) completed = std::move(event.completed);
            if (!completed) throw ops::Failure({ErrorCode::RUNTIME, "asynchronous generation did not complete"});
            return std::move(*completed);
        }
        const auto started = Clock::now();
        const auto preparation = model_->preparation_ns();
        TextGeneration result;
        result.stats.last_token_prefill = model_->last_token_prefill();
        result.stats.shared_prefill_tail = model_->shared_prefill_tail();
        const auto serialized = options.raw_prompt ? std::string(prompt) : user_prompt(prompt);
        const auto tokens = require(tokenizer_.encode(serialized));
        result.stats.tokenize_ns = elapsed(started);
        result.stats.prompt_tokens = tokens.size();
        const auto maximum = options.maximum_new_tokens ? options.maximum_new_tokens
                                                        : config_["decode"]["maximum_new_tokens"].as<std::size_t>();
        const auto capacity =
            options.context_size ? options.context_size : config_["decode"]["context_size"].as<std::size_t>();
        if (!maximum || !options.prefill_chunk_size || tokens.empty() || tokens.size() >= capacity ||
            maximum > capacity - tokens.size())
            throw ops::Failure(
                {ErrorCode::INVALID_ARGUMENT, "prompt and generation must fit the context; counts must be positive"});
        if (prefix_ && (!options.prefix_cache_bytes || prefix_->bytes > options.prefix_cache_bytes ||
                        prefix_->chunk_size != options.prefill_chunk_size ||
                        prefix_->crop_local_attention != !options.full_attention_cache))
            prefix_.reset();
        if (prefix_) {
            const auto limit = std::min(prefix_->tokens.size(), tokens.size() - 1);
            std::size_t common = 0;
            while (common < limit && prefix_->tokens[common] == tokens[common]) ++common;
            result.stats.reused_prompt_tokens = (common / options.prefill_chunk_size) * options.prefill_chunk_size;
        }
        auto state = result.stats.reused_prompt_tokens
                         ? require(model_->fork_state(*prefix_->state, result.stats.reused_prompt_tokens, capacity))
                         : acquire_state(capacity);
        model_->configure_state(*state, options.full_attention_cache,
                                should_capture_prefill(model_->accelerator(), tokens.size()));
        const auto bytes_per_token = state->cache_bytes() / capacity;
        const auto cached_length =
            bytes_per_token ? std::min((tokens.size() - 1) / options.prefill_chunk_size,
                                       options.prefix_cache_bytes / bytes_per_token / options.prefill_chunk_size) *
                                  options.prefill_chunk_size
                            : 0;
        const SearchOptions search{.vocabulary_size = tokenizer_.vocabulary_size(),
                                   .end_id = options_.stop_ids.front(),
                                   .pad_id = options_.pad_id,
                                   .maximum_steps = maximum,
                                   .compute_score = false,
                                   .stop_ids = options_.stop_ids,
                                   .stop_on_eos = !options.ignore_eos};
        tensor::Tensor storage;
        std::optional<std::int32_t> selected;
        result.stats.device_selection = model_->device().profile().supports(tensor::TokenSelection::DEVICE);
        const auto project = [&](std::span<const std::int32_t> input) -> Result<void> {
            if (result.stats.device_selection) {
                auto token = model_->forward_token(input, *state);
                if (!token) return std::unexpected(std::move(token.error()));
                selected = *token;
            } else {
                auto logits = model_->forward(input, *state);
                if (!logits) return std::unexpected(std::move(logits.error()));
                storage = std::move(*logits);
            }
            return {};
        };
        result.generation =
            require(Decoder::generate(tokens, search, [&](const DecodeRequest& request) -> Result<TokenScores> {
                if (request.generated_steps == 1) result.stats.time_to_first_token_ns = elapsed(started);
                const auto step_start = Clock::now();
                if (!request.generated_steps) {
                    std::size_t offset = result.stats.reused_prompt_tokens;
                    while (tokens.size() - offset > options.prefill_chunk_size) {
                        auto status =
                            model_->prefill(std::span(tokens).subspan(offset, options.prefill_chunk_size), *state);
                        if (!status) return std::unexpected(std::move(status.error()));
                        offset += options.prefill_chunk_size;
                        if (offset == cached_length && offset > result.stats.reused_prompt_tokens) {
                            prefix_.reset();
                            auto snapshot = require(model_->fork_state(*state, cached_length, cached_length));
                            prefix_ = PrefixEntry{{tokens.begin(), tokens.begin() + cached_length},
                                                  std::move(snapshot),
                                                  cached_length * bytes_per_token,
                                                  options.prefill_chunk_size,
                                                  !options.full_attention_cache};
                        }
                    }
                    auto status = project(std::span(tokens).subspan(offset));
                    if (!status) return std::unexpected(std::move(status.error()));
                    result.stats.prefill_ns += elapsed(step_start);
                } else {
                    auto status = project(request.prefixes.last(1));
                    if (!status) return std::unexpected(std::move(status.error()));
                    result.stats.decode_ns += elapsed(step_start);
                    ++result.stats.decode_tokens;
                }
                if (selected) return TokenScores{{}, ScoreKind::LOGITS, selected};
                auto values = storage.data<float>();
                if (!values) return std::unexpected(std::move(values.error()));
                return TokenScores{*values};
            }));
        if (!result.stats.time_to_first_token_ns) result.stats.time_to_first_token_ns = elapsed(started);
        result.stats.preparation_ns = model_->preparation_ns() - preparation;
        result.stats.prefix_cache_bytes = prefix_ ? prefix_->bytes : 0;
        result.stats.prefix_reserved_bytes = result.stats.prefix_cache_bytes;
        result.text = require(tokenizer_.decode(result.generation.token_ids));
        result.stats.generation_ns = elapsed(started);
        recycle_state(state);
        return result;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}
auto Generator::generate_batch(std::span<const std::string> prompts, GenerationOptions options)
    -> Result<GenerationBatch> {
    if (drafter_)
        return std::unexpected(
            Error{ErrorCode::UNSUPPORTED, "speculative decoding currently supports one active request"});
    try {
        require_immediate_tokens();
        options.prefill_chunk_size = model_->prefill_chunk_size(options.prefill_chunk_size);
        if (pending_requests() || serving_failed_)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT,
                                "drain serving requests before batch generation; reload after a serving failure"});
        serving_prefixes_.clear();
        if (prompts.empty() || prompts.size() > 16 || options.prefix_cache_bytes || !options.prefill_chunk_size)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT,
                                "batch generation supports 1-16 prompts, positive chunks and no prefix-cache policy"});
        const auto started = Clock::now();
        const auto preparation_before = model_->preparation_ns();
        const auto maximum = options.maximum_new_tokens ? options.maximum_new_tokens
                                                        : config_["decode"]["maximum_new_tokens"].as<std::size_t>();
        const auto capacity =
            options.context_size ? options.context_size : config_["decode"]["context_size"].as<std::size_t>();
        const SearchOptions search{.vocabulary_size = tokenizer_.vocabulary_size(),
                                   .end_id = options_.stop_ids.front(),
                                   .pad_id = options_.pad_id,
                                   .maximum_steps = maximum,
                                   .compute_score = false,
                                   .stop_ids = options_.stop_ids,
                                   .stop_on_eos = !options.ignore_eos};
        GenerationBatch result;
        result.rows.resize(prompts.size());
        std::vector<std::unique_ptr<model::LanguageModelState>> states;
        states.reserve(prompts.size());
        std::vector<std::int32_t> chosen(prompts.size()), seeds(prompts.size());
        for (std::size_t row = 0; row < prompts.size(); ++row) {
            const auto tokenizing = Clock::now();
            const auto text = options.raw_prompt ? prompts[row] : user_prompt(prompts[row]);
            const auto tokens = require(tokenizer_.encode(text));
            auto& stats = result.rows[row].stats;
            stats.tokenize_ns = elapsed(tokenizing);
            stats.prompt_tokens = tokens.size();
            stats.device_selection = model_->device().profile().supports(tensor::TokenSelection::BATCHED_DEVICE);
            stats.last_token_prefill = model_->last_token_prefill();
            stats.shared_prefill_tail = model_->shared_prefill_tail();
            if (!maximum || tokens.empty() || tokens.size() >= capacity || maximum > capacity - tokens.size())
                throw ops::Failure(
                    {ErrorCode::INVALID_ARGUMENT, "every batch prompt and generation must fit the context"});
            seeds[row] = tokens.back();
            states.push_back(require(model_->create_state(capacity)));
            model_->configure_state(*states.back(), options.full_attention_cache,
                                    should_capture_prefill(model_->accelerator(), tokens.size()));
            const auto preparation = model_->preparation_ns();
            const auto prefill_start = Clock::now();
            std::size_t offset = 0;
            while (tokens.size() - offset > options.prefill_chunk_size) {
                require(model_->prefill(std::span(tokens).subspan(offset, options.prefill_chunk_size), *states.back()));
                offset += options.prefill_chunk_size;
            }
            chosen[row] = require(model_->forward_token(std::span(tokens).subspan(offset), *states.back()));
            stats.prefill_ns = elapsed(prefill_start);
            stats.preparation_ns = model_->preparation_ns() - preparation;
            stats.time_to_first_token_ns = elapsed(started);
            result.prefill_ns += stats.prefill_ns;
        }
        std::vector<SearchOptions> policies(prompts.size(), search);
        std::vector<std::int32_t> inputs;
        std::vector<model::LanguageModelState*> active_states;
        inputs.reserve(prompts.size());
        active_states.reserve(prompts.size());
        auto generated =
            require(Decoder::generate_batch(seeds, policies, [&](const GreedyRequest& request) -> Result<TokenScores> {
                if (request.generated_steps) {
                    inputs.clear();
                    active_states.clear();
                    for (auto row : request.active_rows) {
                        inputs.push_back(request.tokens[row]);
                        active_states.push_back(states[row].get());
                    }
                    const auto decode_start = Clock::now();
                    auto output = model_->forward_batch_tokens(inputs, active_states);
                    if (!output) return std::unexpected(std::move(output.error()));
                    result.decode_ns += elapsed(decode_start);
                    for (std::size_t index = 0; index < request.active_rows.size(); ++index)
                        chosen[request.active_rows[index]] = (*output)[index];
                }
                return TokenScores{{}, ScoreKind::LOGITS, {}, chosen};
            }));
        for (std::size_t row = 0; row < prompts.size(); ++row) {
            result.rows[row].generation = std::move(generated[row]);
            result.rows[row].text = require(tokenizer_.decode(result.rows[row].generation.token_ids));
            result.rows[row].stats.decode_tokens = result.rows[row].generation.decoder_steps - 1;
        }
        result.generation_ns = elapsed(started);
        result.preparation_ns = model_->preparation_ns() - preparation_before;
        return result;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}
auto Generator::configure_serving(ServingOptions options) -> Result<void> {
    try {
        reap_retired();
        if (!options.decode_ahead_tokens) options.decode_ahead_tokens = model_->device().profile().decode_ahead_tokens;
        if (drafter_ && (options.maximum_active != 1 || options.deferred_tokens || options.decode_ahead_tokens > 1))
            throw ops::Failure(
                {ErrorCode::UNSUPPORTED,
                 "speculative decoding requires one active request without deferred or decode-ahead tokens"});
        options.prefill_tokens_per_step = model_->prefill_chunk_size(options.prefill_tokens_per_step);
        if (!options.deferred_tokens) require_immediate_tokens();
        if (pending_requests() || !retired_.empty() || serving_failed_ || !options.maximum_active ||
            options.maximum_active > 16 || options.maximum_requests < options.maximum_active ||
            !options.cache_token_budget || !options.prefill_tokens_per_step || options.decode_ahead_tokens > 64)
            throw ops::Failure(
                {ErrorCode::INVALID_ARGUMENT, "invalid serving limits, outstanding requests or failed engine"});
        prefix_.reset();
        serving_prefixes_.clear();
        std::size_t reusable_capacity = 0;
        for (const auto& state : reusable_states_) reusable_capacity += state->sequence_capacity();
        if (reusable_states_.size() > options.maximum_active || reusable_capacity > options.cache_token_budget)
            reusable_states_.clear();
        running_.reserve(options.maximum_active);
        serving_ = options;
        return {};
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}
auto Generator::vision_supported() const -> bool { return model_->vision_enabled(); }

auto image_token_spec(const YAML::Node& config) -> text::MultimodalTokenSpec {
    const auto tokens = config["vision"]["tokenizer"];
    if (!tokens || !tokens["placeholder"] || !tokens["placeholder"].IsScalar() ||
        tokens["placeholder"].as<std::string>().empty())
        throw ops::Failure({ErrorCode::INVALID_MANIFEST, "vision checkpoint lacks tokenizer placeholder metadata"});
    return {tokens["placeholder"].as<std::string>(), tokens["prefix"].as<std::string>(""),
            tokens["suffix"].as<std::string>("")};
}

auto Generator::check_image_request(const GenerationOptions& options) const -> void {
    if (!vision_supported())
        throw ops::Failure({ErrorCode::UNSUPPORTED, "this checkpoint has no supported vision tower"});
    if (drafter_)
        throw ops::Failure({ErrorCode::UNSUPPORTED, "speculative decoding currently supports text-only requests"});
    if (!options.image_max_pixels || options.image_max_pixels > image::MAX_RESIZED_PIXELS)
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "image resize limit must be between 1 and " +
                                                             std::to_string(image::MAX_RESIZED_PIXELS) + " pixels"});
}

auto common_prefix_tokens(std::span<const std::int32_t> cached, std::span<const std::int32_t> request,
                          std::span<const ImageSpanKey> cached_images, std::span<const ImageSpanKey> request_images)
    -> std::size_t {
    const auto limit = std::min(cached.size(), request.size());
    std::size_t common = 0;
    while (common < limit && cached[common] == request[common]) ++common;
    const auto same_image = [](const ImageSpanKey& a, const ImageSpanKey& b) {
        return a.position == b.position && a.length == b.length && a.tokens == b.tokens &&
               a.max_pixels == b.max_pixels && a.encoded && b.encoded &&
               (a.encoded == b.encoded || *a.encoded == *b.encoded);
    };
    std::size_t i = 0;
    while (i < cached_images.size() && i < request_images.size()) {
        const auto& a = cached_images[i];
        const auto& b = request_images[i];
        if (a.position >= common && b.position >= common) break;
        if (!same_image(a, b)) {
            common = std::min({common, a.position, b.position});
            break;
        }
        // Never reuse a prefix that cuts through the middle of an image span.
        if (a.position + a.length > common) {
            common = a.position;
            break;
        }
        ++i;
    }
    if (i < cached_images.size() && cached_images[i].position < common) common = cached_images[i].position;
    if (i < request_images.size() && request_images[i].position < common) common = request_images[i].position;
    return common;
}

auto Generator::add_image(std::string encoded, const GenerationOptions& options, ImageBatch& batch) -> std::size_t {
    std::size_t total_bytes = 0;
    for (const auto& image : batch.images) total_bytes += image.encoded->size();
    check_image_limits(encoded, batch.images.size(), total_bytes);
    auto cached = std::ranges::find_if(images_, [&](const CachedImage& image) {
        return *image.encoded == encoded && image.tokens == options.image_tokens &&
               image.max_pixels == options.image_max_pixels;
    });
    std::shared_ptr<const std::string> stored;
    tensor::Tensor embeddings;
    std::array<std::int32_t, 3> grid{};
    if (cached != images_.end()) {
        stored = cached->encoded;
        embeddings = cached->embeddings;
        grid = cached->grid;
    } else {
        if (options.on_image_progress) options.on_image_progress("Encoding images");
        const auto bytes = std::span(reinterpret_cast<const std::uint8_t*>(encoded.data()), encoded.size());
        auto encoded_span = require(model_->encode_image(bytes, {options.image_tokens, options.image_max_pixels}));
        embeddings = require(encoded_span.embeddings.to(model_->device()));
        grid = encoded_span.grid;
        stored = std::make_shared<const std::string>(std::move(encoded));
        if (options.on_image_progress) options.on_image_progress("Image encoded");
    }
    const auto count = embeddings.size(1);
    batch.images.push_back(
        {std::move(stored), std::move(embeddings), grid, options.image_tokens, options.image_max_pixels});
    return count;
}

auto Generator::enqueue_with_images(const std::string& prompt, GenerationOptions options, ImageBatch batch)
    -> std::uint64_t {
    std::vector<model::EmbeddingSpan> positions;
    std::vector<ImageSpanKey> tags;
    options.raw_prompt = true;
    if (batch.images.empty()) return require(enqueue(prompt, std::move(options)));
    const auto started = Clock::now();
    std::vector<std::size_t> counts;
    counts.reserve(batch.images.size());
    for (const auto& image : batch.images) counts.push_back(image.embeddings.size(1));
    auto encoded = require(tokenizer_.encode_multimodal(prompt, image_token_spec(config_), counts));
    for (std::size_t index = 0; index < batch.images.size(); ++index) {
        const auto& image = batch.images[index];
        const auto& span = encoded.spans[index];
        positions.push_back({span.position, image.embeddings, image.grid});
        tags.push_back({span.position, span.length, image.encoded, image.tokens, image.max_pixels});
    }
    const auto id = require(enqueue_tokens(std::move(encoded.ids), options, started));
    waiting_.back().images = std::move(positions);
    waiting_.back().image_tags = std::move(tags);
    images_ = std::move(batch.images);
    return id;
}

auto Generator::enqueue_chat(std::span<const text::ChatMessage> messages, GenerationOptions options)
    -> Result<std::uint64_t> {
    try {
        return enqueue_with_images(require(tokenizer_.format_chat(messages, default_chat_template_args())),
                                   std::move(options), {});
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}
auto Generator::chat_prompt_tokens(std::span<const text::ChatMessage> messages) const -> Result<std::size_t> {
    try {
        return require(tokenizer_.encode(require(tokenizer_.format_chat(messages, default_chat_template_args()))))
            .size();
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}

auto Generator::default_chat_template_args() const -> nlohmann::ordered_json {
    const auto efforts = checkpoint::package_reasoning_efforts(config_["model"]["type"].as<std::string>());
    return chat_template_args(efforts.empty() || std::ranges::contains(efforts, "on")
                                  ? nlohmann::ordered_json{{"enable_thinking", false}}
                                  : nlohmann::ordered_json::object());
}

auto Generator::chat_template_args(const nlohmann::ordered_json& supplied) const -> nlohmann::ordered_json {
    const auto efforts = checkpoint::package_reasoning_efforts(config_["model"]["type"].as<std::string>());
    if (efforts.empty() || (!supplied.is_object() && !supplied.is_null())) return supplied;
    auto args = supplied.is_null() ? nlohmann::ordered_json::object() : supplied;
    const auto effort = args.find("reasoning_effort");
    const auto thinking = args.find("enable_thinking");
    const bool boolean = std::ranges::contains(efforts, "on");
    const bool explicit_effort = effort != args.end() && !effort->is_null();
    const bool explicit_thinking = thinking != args.end() && !thinking->is_null();
    if (explicit_thinking && !thinking->is_boolean())
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "enable_thinking must be a boolean"});
    if (explicit_effort && effort->is_number() && !boolean && std::ranges::contains(efforts, "none")) return args;
    if (explicit_effort && !effort->is_string())
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "reasoning_effort must be a string"});
    auto value = checkpoint::normalize_reasoning_effort(efforts, explicit_effort ? effort->get<std::string>() : "");
    if (explicit_effort && !std::ranges::contains(efforts, value))
        throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "unsupported reasoning_effort: " + value});
    if (boolean) {
        if (!explicit_effort && !explicit_thinking) return args;
        if (explicit_effort && explicit_thinking && thinking->get<bool>() != (value == "on"))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "conflicting enable_thinking and reasoning_effort"});
        args.erase("reasoning_effort");
        if (!explicit_thinking) args["enable_thinking"] = value == "on";
    } else if (explicit_thinking && !thinking->get<bool>() && !explicit_effort) {
        if (std::ranges::contains(efforts, "off")) args["reasoning_effort"] = "off";
        if (std::ranges::contains(efforts, "none")) args["reasoning_effort"] = "none";
    } else {
        if (explicit_thinking && std::ranges::contains(efforts, "off") && !std::ranges::contains(efforts, "none") &&
            thinking->get<bool>() == (value == "off"))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "conflicting enable_thinking and reasoning_effort"});
        args["reasoning_effort"] = value;
    }
    return args;
}

auto Generator::enqueue_chat(const nlohmann::ordered_json& messages, GenerationOptions options,
                             const nlohmann::ordered_json& template_args) -> Result<std::uint64_t> {
    try {
        ImageBatch batch;
        const auto expanded = expand_image_parts(messages, [&](std::string encoded) {
            check_image_request(options);
            add_image(std::move(encoded), options, batch);
        });
        auto prompt = require(format_text_chat(tokenizer_, expanded, chat_template_args(template_args)));
        return enqueue_with_images(prompt, std::move(options), std::move(batch));
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}

auto Generator::chat_prompt_tokens(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& template_args,
                                   GenerationOptions options) const -> Result<std::size_t> {
    try {
        // Counts each image without encoding it, under the same limits as generation.
        std::size_t count = 0, total_bytes = 0;
        std::vector<std::size_t> counts;
        const auto expanded = expand_image_parts(messages, [&](const std::string& encoded) {
            check_image_request(options);
            check_image_limits(encoded, count++, total_bytes);
            total_bytes += encoded.size();
            const auto bytes = std::span(reinterpret_cast<const std::uint8_t*>(encoded.data()), encoded.size());
            counts.push_back(require(model_->image_tokens(bytes, {options.image_tokens, options.image_max_pixels})));
        });
        const auto prompt = require(format_text_chat(tokenizer_, expanded, chat_template_args(template_args)));
        if (counts.empty()) return require(tokenizer_.encode(prompt)).size();
        return require(tokenizer_.encode_multimodal(prompt, image_token_spec(config_), counts)).ids.size();
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}

auto Generator::context_capacity(GenerationOptions options) const -> Result<std::size_t> {
    const auto capacity =
        options.context_size ? options.context_size : config_["decode"]["context_size"].as<std::size_t>();
    if (!serving_ || !capacity || capacity > serving_->cache_token_budget ||
        capacity > config_["model"]["max_position_embeddings"].as<std::size_t>())
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "request exceeds serving context budget"});
    return capacity;
}

auto Generator::fit_context_size(std::size_t memory_bytes) -> Result<std::size_t> {
    try {
        const auto maximum = config_["model"]["max_position_embeddings"].as<std::size_t>();
        // Two sizes give the marginal per-token cost. Both exceed sliding-window ring caches (Inkling-2 keeps
        // window + 4096 rows), which stop growing once full.
        constexpr std::size_t MINIMUM = 4096, SMALL = 8192, LARGE = 16384;
        if (maximum <= SMALL) return maximum;
        const auto large_size = std::min(maximum, LARGE);
        const auto small = require(model_->create_state(SMALL))->cache_bytes();
        const auto large = require(model_->create_state(large_size))->cache_bytes();
        if (large <= small) return maximum;
        const auto per_token = (large - small + large_size - SMALL - 1) / (large_size - SMALL);
        const auto fixed = small > per_token * SMALL ? small - per_token * SMALL : 0;
        if (memory_bytes <= fixed + per_token * MINIMUM)
            throw ops::Failure({ErrorCode::RUNTIME, "not enough free memory for a 4096-token context"});
        return std::min(maximum, (memory_bytes - fixed) / per_token) / 1024 * 1024;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}

auto Generator::enqueue(std::string_view prompt, GenerationOptions options) -> Result<std::uint64_t> {
    try {
        const auto started = Clock::now();
        const auto serialized = options.raw_prompt ? std::string(prompt) : user_prompt(prompt);
        auto tokens = require(tokenizer_.encode(serialized));
        return enqueue_tokens(std::move(tokens), std::move(options), started);
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}

auto Generator::enqueue_tokens(std::vector<std::int32_t> tokens, GenerationOptions options,
                               std::chrono::steady_clock::time_point started) -> Result<std::uint64_t> {
    try {
        options.prefill_chunk_size = model_->prefill_chunk_size(options.prefill_chunk_size);
        if (!serving_ || serving_failed_ || pending_requests() >= serving_->maximum_requests ||
            next_request_id_ == std::numeric_limits<std::uint64_t>::max())
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "serving queue is unavailable or full"});
        auto maximum = options.maximum_new_tokens ? options.maximum_new_tokens
                                                  : config_["decode"]["maximum_new_tokens"].as<std::size_t>();
        auto capacity = require(context_capacity(options));
        if (!maximum || !options.prefill_chunk_size)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "request exceeds serving context budget"});
        if (options.maximum_prompt_tokens && tokens.size() > options.maximum_prompt_tokens)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "prompt exceeds the configured input-token limit"});
        if (tokens.empty() || tokens.size() >= capacity)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "prompt exceeds the reserved context"});
        maximum = std::min(maximum, capacity - tokens.size());
        options.maximum_new_tokens = maximum;
        if (serving_->compact_cache) {
            auto required = tokens.size() + maximum;
            const auto byte_cache_limit = model_->device().profile().int8_cache_tokens;
            if (capacity > byte_cache_limit) required = std::max(required, byte_cache_limit + 1);
            // Power-of-two buckets let CUDA reuse captured decode graphs; on Metal/CPU above 8k, round in 8k steps
            // so a 66k request does not double straight to 131k (+450 MiB per state).
            const auto bucket = model_->device().kind == tensor::DeviceKind::CUDA || required <= 8192
                                    ? std::bit_ceil(std::max<std::size_t>(required, 128))
                                    : ((required + 8191) / 8192) * 8192;
            capacity = std::min(capacity, bucket);
        }
        if (options.prefix_cache_bytes) tokens.reserve(capacity);
        auto search = require(GreedyState::create({.vocabulary_size = tokenizer_.vocabulary_size(),
                                                   .end_id = options_.stop_ids.front(),
                                                   .pad_id = options_.pad_id,
                                                   .maximum_steps = maximum,
                                                   .compute_score = false,
                                                   .stop_ids = options_.stop_ids,
                                                   .stop_on_eos = !options.ignore_eos}));
        GenerationStats stats;
        stats.tokenize_ns = elapsed(started);
        stats.prompt_tokens = tokens.size();
        stats.device_selection = model_->device().profile().supports(tensor::TokenSelection::DEVICE);
        stats.last_token_prefill = model_->last_token_prefill();
        stats.shared_prefill_tail = model_->shared_prefill_tail();
        stats.speculative = static_cast<bool>(drafter_) && !sampled(options);
        if (drafter_ && !drafter_->drafter && sampled(options))
            throw ops::Failure({ErrorCode::UNSUPPORTED, "speculative decoding currently requires temperature 0"});
        waiting_.push_back(
            {next_request_id_, std::move(tokens), capacity, options, std::move(search), {}, stats, started, {}});
        waiting_.back().random.seed(options.seed ? *options.seed : std::random_device{}());
        return next_request_id_++;
    } catch (const ops::Failure& error) {
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, error.what()});
    }
}
auto Generator::sample_token_from_logits(const tensor::Tensor& logits, const GenerationOptions& options,
                                         std::mt19937_64& random) -> std::int32_t {
    const auto vocabulary = static_cast<std::size_t>(model_->vocabulary_size());
    if (!vocabulary || logits.numel() < vocabulary || logits.numel() % vocabulary)
        throw ops::Failure({ErrorCode::RUNTIME, "unexpected logits shape for sampling"});
    if (logits.device().kind == tensor::DeviceKind::A_GPU && options.top_k > 0 && options.top_k <= 64 &&
        (logits.dtype() == tensor::DType::F32 || logits.dtype() == tensor::DType::BF16)) {
        if (!sampler_context_ || sampler_context_->device() != logits.device()) {
            sampler_context_ = std::make_unique<ops::Context>(logits.device());
            sampler_uniform_ = require(tensor::Tensor::empty({1}, tensor::DType::F32, logits.device()));
        }
        const auto rows = static_cast<std::int64_t>(logits.numel() / vocabulary);
        const auto flat = require(logits.reshape({rows, static_cast<std::int64_t>(vocabulary)}));
        const auto last = rows == 1 ? flat : require(flat.narrow(0, rows - 1, 1));
        require(sampler_uniform_.data<float>())[0] = std::uniform_real_distribution<float>(0.F, 1.F)(random);
        const auto sampled_id = sampler_context_->sample_token(last, sampler_uniform_,
                                                               {.temperature = options.temperature,
                                                                .top_k = static_cast<std::int32_t>(options.top_k),
                                                                .top_p = options.top_p});
        sampler_context_->synchronize();
        const auto token = require(std::as_const(sampled_id).data<std::int32_t>())[0];
        if (token < 0) throw ops::Failure({ErrorCode::RUNTIME, "no finite logits to sample from"});
        return token;
    }
    return sample_token_host(logits, vocabulary, options, random, sampler_context_);
}

auto Generator::retain_serving_prefix(QueuedGeneration& request) -> void {
    const auto max_entries = std::max<std::size_t>(1, serving_ ? serving_->maximum_active : 1);
    if (max_entries == 1) serving_prefixes_.clear();
    if (!request.options.prefix_cache_bytes || !request.state || !request.state->sequence_position()) return;
    if (!request.decode && model_->supports_sparse_rewind() &&
        request.state->sequence_position() > request.last_rewind_mark) {
        if (model_->mark_rewind_point(*request.state)) request.last_rewind_mark = request.state->sequence_position();
    }
    const auto bytes = request.state->cache_bytes();
    if (bytes > request.options.prefix_cache_bytes) return;
    const auto position = request.state->sequence_position();
    const auto& generated = request.search.result().token_ids;
    if (position > request.prompt.size() + generated.size()) return;
    auto tokens = std::move(request.prompt);
    if (position > tokens.size()) {
        const auto count = position - tokens.size();
        tokens.insert(tokens.end(), generated.begin(), generated.begin() + count);
    } else {
        tokens.resize(position);
    }
    std::size_t retained_bytes = 0;
    for (const auto& entry : serving_prefixes_) retained_bytes += entry.bytes;
    while (!serving_prefixes_.empty() &&
           (serving_prefixes_.size() >= max_entries || retained_bytes + bytes > request.options.prefix_cache_bytes)) {
        retained_bytes -= serving_prefixes_.front().bytes;
        serving_prefixes_.erase(serving_prefixes_.begin());
    }
    auto image_tags = std::move(request.image_tags);
    for (const auto& tag : image_tags) {
        if (tag.position < tokens.size() && tag.position + tag.length > tokens.size()) {
            tokens.resize(tag.position);
            break;
        }
    }
    std::erase_if(image_tags, [&](const ImageSpanKey& tag) { return tag.position >= tokens.size(); });
    request.stats.prefix_cache_bytes = bytes / request.capacity * position;
    request.stats.prefix_reserved_bytes = bytes;
    const auto chunk = std::min(request.options.prefill_chunk_size, serving_->prefill_tokens_per_step);
    serving_prefixes_.push_back(PrefixEntry{std::move(tokens), std::move(request.state), bytes, chunk,
                                            !request.options.full_attention_cache, std::move(image_tags)});
    request.state.reset();
}

auto Generator::reap_retired() -> void {
    std::erase_if(retired_, [&](auto& request) {
        if (request.decode && !request.decode->pending.empty() &&
            !require(request.decode->pending.back().transfer->ready()))
            return false;
        recycle_state(request.state, !request.images.empty());
        reserved_cache_tokens_ -= request.capacity;
        return true;
    });
}

auto Generator::acquire_state(std::size_t capacity) -> std::unique_ptr<model::LanguageModelState> {
    const auto reusable = std::ranges::find_if(
        reusable_states_, [&](const auto& state) { return state->sequence_capacity() == capacity; });
    if (reusable != reusable_states_.end()) {
        auto state = std::move(*reusable);
        reusable_states_.erase(reusable);
        return state;
    }
    reusable_states_.clear();
    // Captured graphs and workspaces are sized per capacity; drop stale ones so variable capacities do not pile up.
    if (serving_ && serving_->compact_cache && model_->device().kind == tensor::DeviceKind::CUDA && running_.empty() &&
        retired_.empty() && serving_prefixes_.empty())
        model_->trim_workspaces();
    return require(model_->create_state(capacity));
}

auto Generator::recycle_state(std::unique_ptr<model::LanguageModelState>& state, bool has_images) -> void {
    // Image-bearing and speculative states are not reused: they carry additional request-specific state.
    const auto maximum = serving_ ? serving_->maximum_active : 1;
    if (!state || model_->device().kind != tensor::DeviceKind::CUDA || drafter_ ||
        !model_->supports_state_recycling() || has_images || reusable_states_.size() >= maximum)
        return;
    std::size_t capacity = state->sequence_capacity();
    const auto budget = serving_ ? serving_->cache_token_budget : capacity;
    for (const auto& cached : reusable_states_) capacity += cached->sequence_capacity();
    if (capacity > budget) return;
    require(model_->rewind(*state, 0));
    reusable_states_.push_back(std::move(state));
}

auto Generator::cancel(std::uint64_t request_id) -> Result<void> {
    const auto waiting = std::ranges::find(waiting_, request_id, &QueuedGeneration::id);
    if (waiting != waiting_.end()) {
        waiting_.erase(waiting);
        return {};
    }
    const auto running = std::ranges::find(running_, request_id, &QueuedGeneration::id);
    if (running != running_.end()) {
        if (running->decode && !running->decode->pending.empty())
            retired_.push_back(std::move(*running));
        else {
            retain_serving_prefix(*running);
            try {
                recycle_state(running->state, !running->images.empty());
            } catch (const ops::Failure& error) {
                return std::unexpected(error.error());
            }
            reserved_cache_tokens_ -= running->capacity;
        }
        running_.erase(running);
        return {};
    }
    return std::unexpected(Error{ErrorCode::INVALID_ARGUMENT, "unknown serving request"});
}
auto Generator::admit_waiting() -> void {
    while (!waiting_.empty() && running_.size() < serving_->maximum_active &&
           waiting_.front().capacity <= serving_->cache_token_budget - reserved_cache_tokens_) {
        auto& request = waiting_.front();
        const auto chunk = std::min(request.options.prefill_chunk_size, serving_->prefill_tokens_per_step);
        // A retained state fits as is, or (compact caches) can grow to the request's capacity.
        const auto capacity_match = [&](const PrefixEntry& entry) {
            const auto retained = entry.state->sequence_capacity();
            const bool fits =
                retained == request.capacity || (serving_->compact_cache && retained > request.capacity &&
                                                 retained <= serving_->cache_token_budget - reserved_cache_tokens_);
            return std::pair{fits, serving_->compact_cache && retained < request.capacity};
        };
        std::size_t best_index = SIZE_MAX, best_common = 0;
        const auto request_prefix = std::span(request.prompt).first(request.prompt.size() - 1);
        for (std::size_t idx = 0; idx < serving_prefixes_.size(); ++idx) {
            const auto& entry = serving_prefixes_[idx];
            const auto [fits, can_grow] = capacity_match(entry);
            if (request.options.prefix_cache_bytes < entry.bytes || !(fits || can_grow) || chunk != entry.chunk_size ||
                entry.crop_local_attention != !request.options.full_attention_cache)
                continue;
            auto common = common_prefix_tokens(entry.tokens, request_prefix, entry.image_tags, request.image_tags);
            common = model_->rewind_floor(*entry.state, common);
            if (common > 0 && (best_index == SIZE_MAX || common >= best_common)) {
                best_index = idx;
                best_common = common;
            } else if (serving_->maximum_active == 1 && best_index == SIZE_MAX && fits) {
                best_index = idx;
                best_common = 0;
            }
        }
        if (best_index != SIZE_MAX) {
            auto& entry = serving_prefixes_[best_index];
            const auto [fits, can_grow] = capacity_match(entry);
            auto& cached = *entry.state;
            auto common = best_common;
            bool reuse = fits;
            if (can_grow && common) {
                auto grown = model_->grow_state(cached, request.capacity);
                if (!grown && grown.error().code != ErrorCode::UNSUPPORTED) throw ops::Failure(grown.error());
                reuse = grown.has_value();
            }
            if (reuse) {
                auto rewound = model_->rewind(cached, common);
                // Some recurrent states can reuse only the allocation, not the prefix.
                if (!rewound && rewound.error().code == ErrorCode::UNSUPPORTED && common) {
                    common = 0;
                    rewound = model_->rewind(cached, 0);
                }
                if (rewound) {
                    request.stats.reused_prompt_tokens = common;
                    request.last_rewind_mark = common;
                    request.capacity = cached.sequence_capacity();
                    request.state = std::move(entry.state);
                    serving_prefixes_.erase(serving_prefixes_.begin() + static_cast<std::ptrdiff_t>(best_index));
                } else if (rewound.error().code != ErrorCode::UNSUPPORTED) {
                    throw ops::Failure(rewound.error());
                }
            }
        }
        if (serving_->maximum_active == 1 && !request.state) serving_prefixes_.clear();
        if (!request.state) request.state = acquire_state(request.capacity);
        if (!request.images.empty()) require(request.state->attach_embeddings(request.images));
        model_->configure_state(
            *request.state, request.options.full_attention_cache,
            !request.images.empty() || should_capture_prefill(model_->accelerator(), request.prompt.size()));
        running_.push_back(std::move(request));
        reserved_cache_tokens_ += running_.back().capacity;
        waiting_.pop_front();
    }
}

auto Generator::retire_completed() -> void {
    std::erase_if(running_, [&](auto& request) {
        if (!request.completion_emitted) return false;
        recycle_state(request.state, !request.images.empty());
        reserved_cache_tokens_ -= request.capacity;
        return true;
    });
}

auto Generator::complete(QueuedGeneration& request) -> TextGeneration {
    bool retain_prefix = true;
    if (request.decode && request.state) {
        const auto rewound =
            model_->rewind(*request.state, model_->rewind_floor(*request.state, request.decode->logical_position));
        if (!rewound) {
            if (rewound.error().code != ErrorCode::UNSUPPORTED) throw ops::Failure(rewound.error());
            retain_prefix = false;
        }
    }
    if (retain_prefix) retain_serving_prefix(request);
    TextGeneration completed;
    completed.generation = std::move(request.search).result();
    completed.text = require(tokenizer_.decode(completed.generation.token_ids));
    completed.stats = request.stats;
    completed.stats.decode_tokens = completed.generation.decoder_steps - 1;
    completed.stats.generation_ns = elapsed(request.enqueued);
    request.completion_emitted = true;
    return completed;
}

auto Generator::emit_token(GenerationStep& result, QueuedGeneration& request, std::optional<std::int32_t> token,
                           std::span<const std::int32_t> history, bool finished) -> void {
    if (request.search.result().decoder_steps == 1) request.stats.time_to_first_token_ns = elapsed(request.enqueued);
    GenerationEvent event{request.id, {}, {}};
    event.token = token;
    if (request.options.stream_text)
        event.text = require(tokenizer_.decode_delta(history, request.streamed_text, finished));
    if (finished && (!request.decode || request.decode->pending.empty())) event.completed = complete(request);
    result.events.push_back(std::move(event));
}

auto Generator::accept_token(GenerationStep& result, QueuedGeneration& request, std::int32_t token) -> void {
    constexpr std::size_t DECODE_REWIND_INTERVAL = 512;
    if (!request.decode && request.state && request.options.prefix_cache_bytes && model_->supports_sparse_rewind() &&
        request.state->sequence_position() >= request.last_rewind_mark + DECODE_REWIND_INTERVAL) {
        require(model_->mark_rewind_point(*request.state));
        request.last_rewind_mark = request.state->sequence_position();
    }
    const auto previous = request.search.result().token_ids.size();
    require(request.search.accept(TokenScores{{}, ScoreKind::LOGITS, token}));
    emit_token(result, request,
               request.search.result().token_ids.size() > previous ? std::optional<std::int32_t>(request.search.token())
                                                                   : std::nullopt,
               request.search.result().token_ids, request.search.finished());
}

auto Generator::accept_pending_tokens(GenerationStep& result) -> void {
    // Deferred tokens selected by the previous call are complete once the caller has awaited the device.
    for (auto& pending : std::exchange(pending_tokens_, {})) {
        const auto request = std::ranges::find(running_, pending.id, &QueuedGeneration::id);
        if (request == running_.end()) continue;
        const auto token = require(std::as_const(pending.selected).data<std::int32_t>())[pending.index];
        if (token < 0) throw ops::Failure({ErrorCode::RUNTIME, "model returned invalid token scores"});
        (pending.prefill ? request->stats.prefill_ns : request->stats.decode_ns) += elapsed(pending.started);
        accept_token(result, *request, token);
    }
}

auto Generator::next_prefill() -> std::vector<QueuedGeneration>::iterator {
    auto prefill = running_.end();
    for (auto candidate = running_.begin(); candidate != running_.end(); ++candidate) {
        if (candidate->search.result().decoder_steps) continue;
        if (prefill == running_.end()) prefill = candidate;
        if (candidate->id > prefill_after_) {
            prefill = candidate;
            break;
        }
    }
    return prefill;
}

auto Generator::prefill_chunk_length(const QueuedGeneration& request) const -> std::size_t {
    const auto remaining = request.prompt.size() - request.state->sequence_position();
    const auto maximum =
        prefill_bucket(model_, std::min(request.options.prefill_chunk_size, serving_->prefill_tokens_per_step));
    if (!prefill_warmed_ || !uses_padded_prefill(model_)) return std::min(remaining, maximum);
    if (remaining == 1) return remaining;
    return std::min(remaining - 1, maximum);
}

auto Generator::final_prefill_chunk(const QueuedGeneration& request) const -> bool {
    return request.state->sequence_position() + prefill_chunk_length(request) == request.prompt.size();
}

// Sampled requests take the plain host path: the batched and device-chained paths select greedily on the device.
auto Generator::decode_sampled(GenerationStep& result, QueuedGeneration& request) -> void {
    const auto started = Clock::now();
    const auto prepared = model_->preparation_ns();
    const std::array input{request.search.token()};
    const auto logits = require(model_->forward(input, *request.state));
    const auto token = sample_token_from_logits(logits, request.options, request.random);
    const auto decode_ns = elapsed(started);
    request.stats.decode_ns += decode_ns;
    request.stats.preparation_ns += model_->preparation_ns() - prepared;
    result.decode_ns += decode_ns;
    accept_token(result, request, token);
}

auto Generator::decode_speculative(GenerationStep& result, QueuedGeneration& request) -> void {
    const auto started = Clock::now();
    const auto prepared = model_->preparation_ns() + drafter_->preparation_ns();
    const auto previous = request.search.result().token_ids.size();
    SpeculativeStats step_stats;
    const auto step_result = require(drafter_->step(*model_, *request.state, request.draft_hidden, request.search,
                                                    request.prompt, draft_tokens_, &step_stats));
    request.stats.draft_ns += step_stats.draft_ns;
    request.stats.verify_ns += step_stats.verify_ns;
    request.stats.draft_tokens += step_stats.draft_tokens;
    request.stats.accepted_draft_tokens += step_stats.accepted_draft_tokens;
    request.stats.verification_steps += step_stats.verification_steps;
    const auto decode_ns = elapsed(started);
    request.stats.decode_ns += decode_ns;
    request.stats.preparation_ns += model_->preparation_ns() + drafter_->preparation_ns() - prepared;
    result.decode_ns += decode_ns;
    const auto history = std::span(request.search.result().token_ids);
    auto visible = previous;
    for (std::size_t index = 0; index < step_result.tokens.size(); ++index) {
        const auto chosen = step_result.tokens[index];
        std::optional<std::int32_t> emitted;
        if (visible < history.size() && history[visible] == chosen) {
            emitted = chosen;
            ++visible;
        }
        emit_token(result, request, emitted, history.first(visible),
                   request.search.finished() && index + 1 == step_result.tokens.size());
    }
}

auto Generator::uses_device_chained_decode() const -> bool {
    return serving_->maximum_active == 1 && !serving_->deferred_tokens && serving_->decode_ahead_tokens > 1 &&
           model_->supports_device_tokens();
}

// Keeps up to decode_ahead_tokens device-chained forwards in flight and accepts tokens as their readbacks land.
auto Generator::decode_device_chained(GenerationStep& result, QueuedGeneration& request) -> void {
    const auto started = Clock::now();
    const auto prepared = model_->preparation_ns();
    if (!request.decode) {
        const std::array initial{request.search.token()};
        request.decode.emplace();
        request.decode->token =
            require(tensor::Tensor::from_host({1}, std::span<const std::int32_t>(initial), model_->device()));
        request.decode->submitted = request.search.result().decoder_steps;
        request.decode->logical_position = request.state->sequence_position();
        request.decode->started = started;
    }
    auto& decode = *request.decode;
    const bool poll = started >= decode.next_poll;
    if (poll) decode.next_poll = started + std::chrono::microseconds(50);
    while (poll && !decode.pending.empty() && require(decode.pending.front().transfer->ready())) {
        auto pending = std::move(decode.pending.front());
        decode.pending.pop_front();
        if (request.search.finished()) continue;
        const auto bytes = require(pending.transfer->bytes());
        if (bytes.size() != sizeof(std::int32_t))
            throw ops::Failure({ErrorCode::RUNTIME, "invalid asynchronous token readback size"});
        std::int32_t token = -1;
        std::memcpy(&token, bytes.data(), sizeof(token));
        if (token < 0) throw ops::Failure({ErrorCode::RUNTIME, "model returned invalid token scores"});
        decode.logical_position = pending.position;
        request.stats.decode_ns = elapsed(decode.started);
        accept_token(result, request, token);
    }
    if (request.search.finished() && decode.pending.empty() && !request.completion_emitted) {
        GenerationEvent event{request.id, {}, {}};
        event.completed = complete(request);
        result.events.push_back(std::move(event));
    }
    const auto maximum = request.options.maximum_new_tokens ? request.options.maximum_new_tokens
                                                            : config_["decode"]["maximum_new_tokens"].as<std::size_t>();
    while (!request.search.finished() && decode.pending.size() < serving_->decode_ahead_tokens &&
           decode.submitted < maximum) {
        decode.token = require(model_->forward_device_token(decode.token, *request.state));
        decode.pending.push_back({require(decode.token.readback()), request.state->sequence_position()});
        ++decode.submitted;
        ++request.stats.decode_submitted_tokens;
        request.stats.decode_queue_peak = std::max(request.stats.decode_queue_peak, decode.pending.size());
    }
    request.stats.preparation_ns += model_->preparation_ns() - prepared;
    result.decode_ns += elapsed(started);
}

// One batched greedy decode for `rows`; with deferred tokens the selections are accepted on the next step().
auto Generator::decode_batch(GenerationStep& result, std::span<const std::size_t> rows) -> void {
    const auto count = rows.size();
    std::array<std::int32_t, 16> tokens{};
    std::array<model::LanguageModelState*, 16> states{};
    for (std::size_t index = 0; index < count; ++index) {
        tokens[index] = running_[rows[index]].search.token();
        states[index] = running_[rows[index]].state.get();
    }
    const auto started = Clock::now();
    const auto prepared = model_->preparation_ns();
    if (serving_->deferred_tokens) {
        const auto selected =
            count == 1
                ? require(model_->select_token(std::span(tokens).first(1), *states[0]))
                : require(model_->select_batch_tokens(std::span(tokens).first(count), std::span(states).first(count)));
        for (std::size_t index = 0; index < count; ++index)
            pending_tokens_.push_back({running_[rows[index]].id, selected, index, started, false});
        result.decode_ns = elapsed(started);
        if (serving_->maximum_active == 1)
            running_[rows[0]].stats.preparation_ns += model_->preparation_ns() - prepared;
        return;
    }
    std::vector<std::int32_t> selected;
    if (count == 1)
        selected.push_back(require(model_->forward_token(std::span(tokens).first(1), *states[0])));
    else
        selected =
            require(model_->forward_batch_tokens(std::span(tokens).first(count), std::span(states).first(count)));
    result.decode_ns = elapsed(started);
    for (std::size_t index = 0; index < count; ++index) running_[rows[index]].stats.decode_ns += result.decode_ns;
    if (serving_->maximum_active == 1) running_[rows[0]].stats.preparation_ns += model_->preparation_ns() - prepared;
    for (std::size_t index = 0; index < count; ++index) accept_token(result, running_[rows[index]], selected[index]);
}

auto Generator::prefill_chunk(GenerationStep& result, QueuedGeneration& request) -> void {
    prefill_after_ = request.id;
    const auto length = prefill_chunk_length(request);
    const auto start_position = request.state->sequence_position();
    auto input = std::span(request.prompt).subspan(start_position, length);
    const bool final_chunk = start_position + length == request.prompt.size();
    const auto started = Clock::now();
    const auto prepared = model_->preparation_ns();
    if (final_chunk && request.options.prefix_cache_bytes && model_->supports_sparse_rewind() &&
        !uses_padded_prefill(model_) && !drafter_) {
        // Keep a fallback checkpoint just before chat-template generation tags, which often shift on the next
        // turn.
        constexpr std::size_t REWIND_TAIL = 12;
        if (length > REWIND_TAIL) {
            require(model_->prefill(input.first(length - REWIND_TAIL), *request.state));
            require(model_->mark_rewind_point(*request.state));
            input = input.last(REWIND_TAIL);
        } else if (start_position > 0) {
            require(model_->mark_rewind_point(*request.state));
        }
    }
    std::optional<std::int32_t> selected;
    const bool deferred = final_chunk && serving_->deferred_tokens && !sampled(request.options);
    if (final_chunk && sampled(request.options))
        selected =
            sample_token_from_logits(require(model_->forward(input, *request.state)), request.options, request.random);
    else if (deferred)
        pending_tokens_.push_back({request.id, require(model_->select_token(input, *request.state)), 0, started, true});
    else if (final_chunk)
        selected = require(model_->forward_token(input, *request.state,
                                                 drafter_ && drafter_->drafter ? &request.draft_hidden : nullptr));
    else if (uses_padded_prefill(model_)) {
        const auto maximum =
            prefill_bucket(model_, std::min(request.options.prefill_chunk_size, serving_->prefill_tokens_per_step));
        const auto available = request.state->sequence_capacity() - start_position;
        const auto execution_length = maximum <= available ? maximum : length;
        std::vector<std::int32_t> padded(execution_length, options_.pad_id);
        std::ranges::copy(input, padded.begin());
        require(model_->prefill(padded, *request.state));
        if (execution_length > length) require(model_->rewind(*request.state, start_position + length));
    } else
        require(model_->prefill(input, *request.state));
    if (final_chunk && request.options.prefix_cache_bytes) {
        require(model_->mark_rewind_point(*request.state));
        request.last_rewind_mark = request.state->sequence_position();
    }
    result.prefill_ns = elapsed(started);
    if (!deferred) request.stats.prefill_ns += result.prefill_ns;
    request.stats.preparation_ns += model_->preparation_ns() - prepared;
    if (selected) accept_token(result, request, *selected);
}

auto Generator::fail_serving(Error error) -> Error {
    serving_failed_ = true;
    serving_prefixes_.clear();
    waiting_.clear();
    running_.clear();
    pending_tokens_.clear();
    reserved_cache_tokens_ = 0;
    return error;
}

auto Generator::step() -> Result<GenerationStep> {
    if (!serving_ || serving_failed_)
        return std::unexpected(
            Error{ErrorCode::INVALID_ARGUMENT, "serving is unconfigured or failed; reload after failure"});
    try {
        reap_retired();
        GenerationStep result;
        result.events.reserve(serving_->maximum_active + 1);
        const auto preparation = model_->preparation_ns() + (drafter_ ? drafter_->preparation_ns() : 0);
        admit_waiting();
        accept_pending_tokens(result);
        retire_completed();
        admit_waiting();
        // Captured steps reuse their output buffers, and deferred selections are read only on the next call, so a
        // deferred step submits one selection: a final prefill chunk takes the step and decoding resumes next call.
        const auto upcoming = next_prefill();
        const bool prefill_selects =
            serving_->deferred_tokens && upcoming != running_.end() && final_prefill_chunk(*upcoming);
        std::array<std::size_t, 16> batch{};
        std::size_t count = 0;
        for (std::size_t row = 0; row < running_.size() && !prefill_selects; ++row) {
            auto& request = running_[row];
            if (!request.search.result().decoder_steps || request.completion_emitted) continue;
            if (sampled(request.options))
                decode_sampled(result, request);
            else if (drafter_)
                decode_speculative(result, request);
            else if (uses_device_chained_decode())
                decode_device_chained(result, request);
            else
                batch[count++] = row;
        }
        if (count) decode_batch(result, std::span(batch).first(count));
        retire_completed();
        admit_waiting();
        const auto prefill = next_prefill();
        const bool second_selection =
            serving_->deferred_tokens && count && prefill != running_.end() && final_prefill_chunk(*prefill);
        if (prefill != running_.end() && !second_selection) prefill_chunk(result, *prefill);
        retire_completed();
        result.active_requests = running_.size();
        result.waiting_requests = waiting_.size();
        result.reserved_cache_tokens = reserved_cache_tokens_;
        result.preparation_ns = model_->preparation_ns() + (drafter_ ? drafter_->preparation_ns() : 0) - preparation;
        return result;
    } catch (const ops::Failure& error) {
        return std::unexpected(fail_serving(error.error()));
    } catch (const std::exception& error) {
        return std::unexpected(fail_serving(Error{ErrorCode::RUNTIME, error.what()}));
    }
}
} // namespace kidi::inference