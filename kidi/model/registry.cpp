#include "kidi/model/registry.h"

#include <algorithm>

#include "kidi/log/log.h"

namespace kidi::model {

auto task_name(Task task) -> std::string_view {
    switch (task) {
        case Task::TRANSLATION:
            return "translation";
        case Task::TEXT_GENERATION:
            return "text generation";
        case Task::SPEECH_RECOGNITION:
            return "speech recognition";
        case Task::TTS:
            return "TTS";
    }
    return "unknown";
}

auto registered_models() -> std::span<const Descriptor> {
    static const auto models = collect_descriptors();
    return models;
}

auto find_model(std::string_view type) -> const Descriptor* {
    const auto models = registered_models();
    const auto found = std::ranges::find(models, type, &Descriptor::type);
    return found == models.end() ? nullptr : &*found;
}

auto supports_task(std::string_view type, Task task) -> bool {
    const auto* descriptor = find_model(type);
    return descriptor && std::ranges::find(descriptor->tasks, task) != descriptor->tasks.end();
}

auto validate_model_config(const YAML::Node& config) -> Result<void> {
    try {
        if (!config.IsMap() || !config["type"] || !config["type"].IsScalar())
            return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "model config requires scalar type"});
        const auto type = config["type"].as<std::string>();
        const auto* descriptor = find_model(type);
        if (!descriptor) return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, "unsupported model.type: " + type});
        return descriptor->validate_config(config);
    } catch (const YAML::Exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, error.what()});
    }
}

auto create_model(const YAML::Node& config, CreateOptions options) -> Result<std::shared_ptr<Model>> {
    try {
        if (auto valid = validate_model_config(config); !valid) return std::unexpected(std::move(valid.error()));
        const auto type = config["type"].as<std::string>();
        const auto* descriptor = find_model(type);
        if (!descriptor || !descriptor->create)
            return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model type cannot be constructed directly: " + type});
        const ModuleScope scope(options.parameter_dtype.value_or(module_dtype), false, options.device);
        auto model = descriptor->create(config);
        if (!model) return model;
        if (options.vision_config && !options.vision_config.IsNull()) {
            if (!descriptor->vision)
                return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model does not support vision: " + type});
            auto causal = std::dynamic_pointer_cast<CausalLanguageModel>(*model);
            if (!causal)
                return std::unexpected(Error{ErrorCode::UNSUPPORTED, "model does not support vision: " + type});
            if (const auto valid = descriptor->vision->validate_config(options.vision_config);
                !valid && valid.error().code == ErrorCode::UNSUPPORTED) {
                log::warn("{}; image input is disabled", valid.error().message);
                return model;
            }
            if (auto bound = causal->configure_vision(options.vision_config, config, *descriptor->vision,
                                                      options.parameter_dtype.value_or(module_dtype));
                !bound)
                return std::unexpected(bound.error());
        }
        return model;
    } catch (const YAML::Exception& error) {
        return std::unexpected(Error{ErrorCode::INVALID_MANIFEST, error.what()});
    }
}

} // namespace kidi::model
