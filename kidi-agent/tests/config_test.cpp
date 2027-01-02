#include "kidi/agent/config.h"
#include "kidi/agent/settings.h"

#include <algorithm>
#include <filesystem>
#include <gtest/gtest.h>

namespace kidi::agent {
namespace {

constexpr std::string_view CUSTOM_CONFIG = R"(
version: 1
prompts:
  system: |
    You are a review assistant.
    Never modify files.
tools:
  - name: inspect
    handler: native_read
    description: Read a source file.
    parameters:
      type: object
      properties:
        path: {type: string}
        limit: {type: integer, minimum: 1}
        label: {type: string, enum: ["true", "42"]}
      required: [path]
      additionalProperties: false
)";

TEST(AgentConfig, ParsesYamlRegistry) {
    const auto config = parse_agent_config(CUSTOM_CONFIG);
    ASSERT_TRUE(config) << config.error().message;
    EXPECT_EQ(config->system_prompt, "You are a review assistant.\nNever modify files.\n");
    EXPECT_TRUE(config->continue_prompt.empty());
    EXPECT_TRUE(config->compact_prompt.empty());
    EXPECT_EQ(parse_agent_config("version: 1\nprompts: {system: Hi, continue: Go}\ntools: []")->continue_prompt, "Go");
    EXPECT_EQ(parse_agent_config("version: 1\nprompts: {system: Hi, tools: Use tools}\ntools: []")->tools_prompt,
              "Use tools");
    EXPECT_EQ(parse_agent_config("version: 1\nprompts: {system: Hi, compact: Summarize}\ntools: []")->compact_prompt,
              "Summarize");
    EXPECT_EQ(config->sampling.temperature, 0);
    const auto sampled =
        parse_agent_config("version: 1\nprompts: {system: Hi}\nsampling: {temperature: 0.6, top_p: 0.9, top_k: 20}\n"
                           "tools: []");
    ASSERT_TRUE(sampled) << sampled.error().message;
    EXPECT_FLOAT_EQ(sampled->sampling.temperature, 0.6F);
    EXPECT_FLOAT_EQ(sampled->sampling.top_p, 0.9F);
    EXPECT_EQ(sampled->sampling.top_k, 20);
    for (const auto* bad : {"{temperature: 3}", "{top_p: 0}", "{top_k: -1}", "{seed: 1}"})
        EXPECT_FALSE(parse_agent_config(std::string("version: 1\nprompts: {system: Hi}\nsampling: ") + bad +
                                        "\ntools: []"))
            << bad;
    EXPECT_TRUE(config->reasoning_effort.empty());
    const auto effort = parse_agent_config("version: 1\nprompts: {system: Hi}\nreasoning_effort: low\ntools: []");
    ASSERT_TRUE(effort) << effort.error().message;
    EXPECT_EQ(effort->reasoning_effort, "low");
    EXPECT_FALSE(parse_agent_config("version: 1\nprompts: {system: Hi}\nreasoning_effort: 1\ntools: []"));
    EXPECT_TRUE(config->speech.transcribe_model.empty() && config->speech.speak_model.empty());
    const auto speech = parse_agent_config(
        "version: 1\nprompts: {system: Hi}\ntools: []\nspeech:\n  transcribe: {model: a/asr}\n"
        "  speak: {model: b/tts, reference_text: Hello there., steps: 12, pace: 0.8, voice: {age: young adult}}");
    ASSERT_TRUE(speech) << speech.error().message;
    EXPECT_EQ(speech->speech.transcribe_model, "a/asr");
    EXPECT_EQ(speech->speech.speak_model, "b/tts");
    EXPECT_EQ(speech->speech.reference_text, "Hello there.");
    EXPECT_EQ(speech->speech.steps, 12);
    EXPECT_FLOAT_EQ(speech->speech.pace, 0.8F);
    EXPECT_EQ(speech->speech.voice.at("age"), "young adult");
    for (const auto* bad : {"{speak: {model: b/tts}}", "{speak: {model: b/tts, reference_text: Hi, steps: 0}}",
                            "{transcribe: {model: a/asr, language: en}}", "{listen: {model: a/asr}}"})
        EXPECT_FALSE(parse_agent_config(std::string("version: 1\nprompts: {system: Hi}\ntools: []\nspeech: ") + bad))
            << bad;
    const auto shipped = default_agent_config();
    ASSERT_TRUE(shipped) << shipped.error().message;
    EXPECT_FALSE(shipped->speech.transcribe_model.empty());
    EXPECT_FALSE(shipped->speech.speak_model.empty());
    const auto search = std::ranges::find(shipped->tools, "web_search", &ToolRegistration::handler);
    ASSERT_NE(search, shipped->tools.end());
    EXPECT_EQ(search->config, (Json{{"server", "tinyfish"}})) << "signing in needs no key";
    ASSERT_TRUE(shipped->mcp_servers.contains("tinyfish"));
    EXPECT_EQ(shipped->mcp_servers.at("tinyfish").url, "https://agent.tinyfish.ai/mcp");
    EXPECT_EQ(shipped->mcp_servers.at("tinyfish").name, "TinyFish");
    EXPECT_TRUE(shipped->mcp_servers.at("tinyfish").enabled);
    ASSERT_TRUE(shipped->mcp_servers.contains("playwright"));
    const auto& playwright = shipped->mcp_servers.at("playwright");
    EXPECT_TRUE(playwright.enabled);
    EXPECT_EQ(std::ranges::find(playwright.command, "--headless"), playwright.command.end());
    EXPECT_NE(std::ranges::find(playwright.command, "--isolated"), playwright.command.end());
    const auto servers = parse_agent_config("version: 1\nprompts: {system: Hi}\ntools: []\nmcp_servers:\n"
                                            "  docs: {url: 'https://docs.test/mcp'}");
    ASSERT_TRUE(servers) << servers.error().message;
    EXPECT_EQ(servers->mcp_servers.at("docs").name, "docs") << "the key names an unnamed server";
    EXPECT_TRUE(servers->mcp_servers.at("docs").include.empty() && !servers->mcp_servers.at("docs").include_all);
    const auto included = parse_agent_config("version: 1\nprompts: {system: Hi}\ntools: []\nmcp_servers:\n"
                                             "  a: {url: 'https://a.test/mcp', include: [search, get_file]}\n"
                                             "  b: {url: 'https://b.test/mcp', include: all}");
    ASSERT_TRUE(included) << included.error().message;
    EXPECT_EQ(included->mcp_servers.at("a").include, (std::vector<std::string>{"search", "get_file"}));
    EXPECT_TRUE(included->mcp_servers.at("b").include_all);
    for (const auto* bad : {"{docs: {url: 'http://docs.test/mcp'}}", "{docs: {name: Docs}}",
                            "{docs: {url: 'https://docs.test/mcp', api_key_env: KEY}}",
                            "{'bad name': {url: 'https://x.test'}}",
                            "[https://docs.test/mcp]", "{docs: {url: 'https://docs.test/mcp', include: some}}",
                            "{docs: {url: 'https://docs.test/mcp', include: ['bad name']}}"})
        EXPECT_FALSE(parse_agent_config(std::string("version: 1\nprompts: {system: Hi}\ntools: []\nmcp_servers: ") +
                                        bad))
            << bad;
    EXPECT_EQ(search->spec.parameters["additionalProperties"], false) << "arguments are strict by default";
    EXPECT_FALSE(parse_agent_config("version: 1\nprompts: {system: Hi}\ntools:\n  - {name: t, handler: h, "
                                    "description: d, parameters: {type: object}, config: [1]}"));
    ASSERT_EQ(config->tools.size(), 1);
    const auto& tool = config->tools.front();
    EXPECT_EQ(tool.handler, "native_read");
    EXPECT_EQ(tool.spec.name, "inspect");
    EXPECT_EQ(tool.spec.parameters["properties"]["limit"]["minimum"], 1);
    EXPECT_EQ(tool.spec.parameters["additionalProperties"], false);
    EXPECT_EQ(tool.spec.parameters["properties"]["label"]["enum"], Json::array({"true", "42"}));
}

TEST(AgentConfig, BindsOnlyListedHandlers) {
    auto config = parse_agent_config(CUSTOM_CONFIG);
    ASSERT_TRUE(config);
    int calls = 0;
    std::vector<Tool> handlers{
        {{.name = "native_read"},
         Capability::READ,
         [&](const Json& args, std::stop_token) -> Result<ToolOutput> {
             ++calls;
             EXPECT_EQ(args["path"], "file");
             return ToolOutput{"contents"};
         }},
        {{.name = "unlisted"},
         Capability::WRITE,
         [](const Json&, std::stop_token) -> Result<ToolOutput> {
             ADD_FAILURE() << "unlisted handler executed";
             return ToolOutput{};
         }},
    };
    auto tools = configure_tools(*config, handlers);
    ASSERT_TRUE(tools) << tools.error().message;
    ASSERT_EQ(tools->size(), 1);
    EXPECT_EQ(tools->front().spec.name, "inspect");
    EXPECT_EQ(tools->front().capability, Capability::READ);
    auto output = tools->front().invoke({{"path", "file"}}, {});
    ASSERT_TRUE(output);
    EXPECT_EQ(output->text, "contents");
    EXPECT_EQ(calls, 1);
    config->tools.front().config = {{"mode", "fast"}};
    auto configured = configure_tools(*config, handlers);
    ASSERT_FALSE(configured) << "a handler without config rejects one";
    EXPECT_NE(configured.error().message.find("takes no config"), std::string::npos);
    const std::vector<ToolHandler> factories{
        {"native_read", [](const Json& settings) -> Result<Tool> {
             return Tool{{.name = "native_read"},
                         Capability::READ,
                         [mode = settings.value("mode", "")](const Json&, std::stop_token) -> Result<ToolOutput> {
                             return ToolOutput{mode};
                         }};
         }}};
    configured = configure_tools(*config, factories);
    ASSERT_TRUE(configured) << configured.error().message;
    EXPECT_EQ(configured->front().spec.name, "inspect");
    EXPECT_EQ(configured->front().invoke({}, {})->text, "fast");
    config->tools.clear();
    tools = configure_tools(*config, handlers);
    ASSERT_TRUE(tools);
    EXPECT_TRUE(tools->empty());
}

TEST(AgentConfig, RejectsInvalidRegistry) {
    const std::vector<std::string> bad{
        "",
        "version: [",
        "[]",
        "version: 2\nprompts: {system: Hi}\ntools: []",
        "version: 1\nprompts: {system: ''}\ntools: []",
        "version: 1\nprompts: {system: Hi}\ntools: {}",
        "version: 1\nprompts: {system: Hi, typo: bad}\ntools: []",
        "version: 1\nprompts: {continue: Go}\ntools: []",
        "version: 1\nprompts: {system: Hi, continue: ''}\ntools: []",
        "version: 1\nprompts: {system: Hi, compact: ''}\ntools: []",
        "version: 1\nprompts: {system: Hi, compact: 42}\ntools: []",
        "version: 1\nversion: 1\nprompts: {system: Hi}\ntools: []",
        "version: 1\nprompts: {system: Hi}\ntools: []\n---\nversion: 1",
        "version: 1\nprompts: {system: Hi}\ntools:\n"
        "  - {name: x, handler: x, description: Test, parameters: {type: array}}",
        "version: 1\nprompts: {system: Hi}\ntools:\n"
        "  - {name: x, handler: x, capability: read, description: Test, parameters: {type: object}}",
        "version: 1\nprompts: {system: Hi}\ntools:\n"
        "  - {name: x, handler: x, description: Test, parameters: {type: object}}\n"
        "  - {name: x, handler: x, description: Test, parameters: {type: object}}",
        "version: 1\nprompts: {system: Hi}\ntools:\n"
        "  - {name: 'bad name', handler: x, description: Test, parameters: {type: object}}",
        "version: 1\nprompts: {system: Hi}\ntools:\n"
        "  - {name: x, handler: x, description: Test, parameters: &cycle {type: object, cycle: *cycle}}",
    };
    for (const auto& text : bad) {
        SCOPED_TRACE(text);
        const auto result = parse_agent_config(text);
        ASSERT_FALSE(result);
        EXPECT_EQ(result.error().code, ErrorCode::INVALID_MANIFEST);
    }
    EXPECT_FALSE(parse_agent_config(std::string(256 * 1024 + 1, ' ')));

    // Stdio MCP servers require command (nonempty string list) and are mutually exclusive with url.
    auto stdio_ok = parse_agent_config(R"(
version: 1
prompts: {system: Hi}
mcp_servers:
  browser:
    name: Browser
    command: [npx, -y, "@playwright/mcp@0.0.1", --headless, --isolated]
    include: [browser_navigate, browser_take_screenshot]
tools: []
)");
    ASSERT_TRUE(stdio_ok) << stdio_ok.error().message;
    ASSERT_TRUE(stdio_ok->mcp_servers.contains("browser"));
    EXPECT_EQ(stdio_ok->mcp_servers["browser"].command.size(), 5u);
    EXPECT_TRUE(stdio_ok->mcp_servers["browser"].url.empty());

    EXPECT_FALSE(parse_agent_config(R"(
version: 1
prompts: {system: Hi}
mcp_servers:
  both: {url: https://x.test/mcp, command: [echo, hi]}
tools: []
)"));
    EXPECT_FALSE(parse_agent_config(R"(
version: 1
prompts: {system: Hi}
mcp_servers:
  neither: {name: Empty}
tools: []
)"));
    EXPECT_FALSE(parse_agent_config(R"(
version: 1
prompts: {system: Hi}
mcp_servers:
  empty_cmd: {command: []}
tools: []
)"));
}

TEST(AgentConfig, RejectsUnboundHandlers) {
    auto config = parse_agent_config(CUSTOM_CONFIG);
    ASSERT_TRUE(config);
    EXPECT_FALSE(configure_tools(*config, std::span<const Tool>{}));
    Tool handler{{.name = "native_read"}, Capability::WRITE, [](const Json&, std::stop_token) -> Result<ToolOutput> {
                     return ToolOutput{"write"};
                 }};
    const std::vector<Tool> duplicates{handler, handler};
    EXPECT_FALSE(configure_tools(*config, duplicates));
    // A YAML alias named "inspect" cannot downgrade a write handler's capability.
    auto tools = configure_tools(*config, std::span(&handler, 1));
    ASSERT_TRUE(tools);
    EXPECT_EQ(tools->front().capability, Capability::WRITE);
}

TEST(AgentSettings, SparsePersistenceAndValidation) {
    const auto shipped = default_agent_config();
    ASSERT_TRUE(shipped);
    const auto defaults = default_agent_settings(*shipped, 8);
    AgentSettings current = defaults;

    bool runtime_changed = false;
    ASSERT_TRUE(set_setting(current, defaults, "temperature", "0.25", &runtime_changed));
    EXPECT_FALSE(runtime_changed);
    ASSERT_TRUE(set_setting(current, defaults, "kv-cache", "vq3d", &runtime_changed));
    EXPECT_TRUE(runtime_changed);
    ASSERT_TRUE(set_setting(current, defaults, "mcp.playwright", "off", &runtime_changed));
    EXPECT_FALSE(runtime_changed);
    EXPECT_FALSE(set_setting(current, defaults, "precision", "bogus"));
    EXPECT_FALSE(set_setting(current, defaults, "temperature", "5.0"));

    const auto path = std::filesystem::temp_directory_path() / "kidi-agent-settings-unit-test.json";
    std::filesystem::remove(path);
    ASSERT_TRUE(save_user_settings(current, defaults, path));
    const auto loaded_patch = load_user_settings(path);
    ASSERT_TRUE(loaded_patch);
    EXPECT_EQ((*loaded_patch)["kv_cache_precision"], "vq3d");
    EXPECT_EQ((*loaded_patch)["mcp_enabled"]["playwright"], false);
    EXPECT_FALSE(loaded_patch->contains("permissions")) << "unchanged defaults must stay omitted";

    AgentSettings restored = defaults;
    ASSERT_TRUE(apply_settings_patch(restored, *loaded_patch, defaults));
    EXPECT_EQ(restored, current);

    ASSERT_TRUE(reset_setting(current, defaults, "", &runtime_changed));
    EXPECT_TRUE(runtime_changed);
    EXPECT_EQ(current, defaults);
    ASSERT_TRUE(save_user_settings(current, defaults, path));
    EXPECT_FALSE(std::filesystem::exists(path)) << "resetting all overrides cleans up settings file";

    const auto full_json = settings_to_json(defaults);
    AgentSettings round_tripped = defaults;
    ASSERT_TRUE(apply_settings_patch(round_tripped, full_json, defaults));
    EXPECT_EQ(round_tripped, defaults);

    const auto choices = settings_choices_json();
    EXPECT_TRUE(choices.contains("precision") && choices["precision"].is_array());
    EXPECT_TRUE(choices.contains("kv_cache_precision") && choices["kv_cache_precision"].is_array());
    EXPECT_TRUE(choices.contains("permissions") && choices["permissions"].is_array());
    EXPECT_TRUE(choices.contains("reasoning_effort") && choices["reasoning_effort"].is_array());

    ASSERT_FALSE(shipped->models.empty());
    const auto inkling =
        std::ranges::find(shipped->models, "@thinkingmachines/Inkling-2-Mini", &ModelProfile::id);
    ASSERT_NE(inkling, shipped->models.end());
    EXPECT_TRUE(std::ranges::contains(inkling->precisions, "vq3d-compact"));
    EXPECT_TRUE(std::ranges::contains(inkling->kv_cache_precisions, "vq3d"));
    EXPECT_TRUE(inkling->supports_mtp);
}

TEST(AgentSettings, Qwen4UsesItsSupportedDefaultWithoutOverridingAnExplicitEffort) {
    const auto config = default_agent_config();
    ASSERT_TRUE(config);
    const auto defaults = default_agent_settings(*config);
    EXPECT_TRUE(defaults.reasoning_effort.empty());
    const auto qwen = std::ranges::find(config->models, "@nvidia/Qwen4-35B-A3B-NVFP4", &ModelProfile::id);
    ASSERT_NE(qwen, config->models.end());
    EXPECT_EQ(model_reasoning_efforts(qwen->id, config->models),
              (std::vector<std::string>{"low", "high", "xhigh", "off"}));
    EXPECT_EQ(qwen->default_precision, "checkpoint");
    EXPECT_EQ(qwen->default_kv_cache_precision, "int8");
    EXPECT_TRUE(std::ranges::contains(qwen->precisions, "q8"));
    EXPECT_TRUE(std::ranges::contains(qwen->precisions, "bf16"));
    EXPECT_FALSE(std::ranges::contains(qwen->precisions, "nvfp4"));
    EXPECT_TRUE(std::ranges::contains(qwen->kv_cache_precisions, "int8"));
    EXPECT_TRUE(std::ranges::contains(qwen->kv_cache_precisions, "bf16"));
    EXPECT_TRUE(qwen->supports_vision);
    EXPECT_TRUE(std::ranges::contains(settings_choices_json()["reasoning_effort"], "off"));

    AgentSettings active = defaults;
    active.runtime.model = qwen->id;
    EXPECT_EQ(effective_reasoning_effort(active, defaults, config->models), "low");
    EXPECT_NE(format_settings(active, defaults, {}, "low").find("low"), std::string::npos);
    EXPECT_TRUE(diff_settings(active, defaults).contains("model"));
    EXPECT_FALSE(diff_settings(active, defaults).contains("reasoning_effort"));

    active.runtime.model = "/tmp/cache/Qwen4-35B-A3B-NVFP4/";
    EXPECT_EQ(effective_reasoning_effort(active, defaults, config->models), "low");
    active.reasoning_effort_overridden = true;
    active.reasoning_effort = "high";
    EXPECT_EQ(effective_reasoning_effort(active, defaults, config->models), "high");
    ASSERT_TRUE(validate_settings(active, defaults, config->models));
    active.reasoning_effort = "none";
    EXPECT_EQ(effective_reasoning_effort(active, defaults, config->models), "off");
    ASSERT_TRUE(validate_settings(active, defaults, config->models));
    active.reasoning_effort = "off";
    EXPECT_EQ(effective_reasoning_effort(active, defaults, config->models), "off");
    active.reasoning_effort = "medium";
    EXPECT_FALSE(validate_settings(active, defaults, config->models));
    active.reasoning_effort = defaults.reasoning_effort;
    active.reasoning_effort_overridden = false;
    active.runtime.model = "@Qwen/Qwen3.5-4B";
    EXPECT_EQ(effective_reasoning_effort(active, defaults, config->models), "off");
    EXPECT_EQ(model_reasoning_efforts(active.runtime.model, config->models), (std::vector<std::string>{"off", "on"}));
    active.runtime.model = "@thinkingmachines/Inkling-2-Mini";
    EXPECT_EQ(effective_reasoning_effort(active, defaults, config->models), "high");
    active.reasoning_effort = "off";
    active.reasoning_effort_overridden = true;
    EXPECT_EQ(effective_reasoning_effort(active, defaults, config->models), "none");
    active.reasoning_effort = defaults.reasoning_effort;
    active.reasoning_effort_overridden = false;
    active.runtime.model = "@another/Qwen4-35B-A3B-NVFP4";
    EXPECT_TRUE(effective_reasoning_effort(active, defaults, config->models).empty());
    EXPECT_TRUE(model_reasoning_efforts(active.runtime.model, config->models).empty());
    active.runtime.model.clear();
    EXPECT_TRUE(effective_reasoning_effort(active, defaults, config->models).empty());
}

TEST(AgentSettings, FallbackProvenanceSurvivesUpdatesAndPersistence) {
    auto config = default_agent_config();
    ASSERT_TRUE(config);
    config->reasoning_effort = "medium";
    config->models.push_back(ModelProfile{.id = "@custom/model", .family = "qwen4"});
    const auto defaults = default_agent_settings(*config);
    const auto models = std::span(config->models);
    auto active = defaults;
    active.runtime.model = "@custom/model";
    ASSERT_TRUE(validate_settings(active, defaults, models));
    EXPECT_EQ(effective_reasoning_effort(active, defaults, models), "low");
    EXPECT_FALSE(diff_settings(active, defaults).contains("reasoning_effort"));

    const auto before = active;
    EXPECT_FALSE(set_setting(active, defaults, "effort", "medium", nullptr, models));
    EXPECT_EQ(active, before);
    EXPECT_FALSE(apply_settings_patch(active, {{"reasoning_effort", "medium"}}, defaults, models));
    EXPECT_EQ(active, before);
    auto cli = active;
    cli.reasoning_effort = "medium";
    cli.reasoning_effort_overridden = true;
    EXPECT_FALSE(validate_settings(cli, defaults, models));
    EXPECT_FALSE(save_user_settings(cli, defaults,
                                    std::filesystem::current_path() / "kidi-invalid-settings-test.json", models));

    active.runtime.model = "@unknown/model";
    ASSERT_TRUE(set_setting(active, defaults, "effort", "medium", nullptr, models));
    EXPECT_TRUE(active.reasoning_effort_overridden);
    EXPECT_EQ(diff_settings(active, defaults)["reasoning_effort"], "medium");
    EXPECT_FALSE(set_setting(active, defaults, "model", "@custom/model", nullptr, models));
    EXPECT_EQ(active.runtime.model, "@unknown/model");

    const auto path = std::filesystem::current_path() / "kidi-settings-provenance-test.json";
    std::filesystem::remove(path);
    ASSERT_TRUE(save_user_settings(active, defaults, path, models));
    auto patch = load_user_settings(path);
    ASSERT_TRUE(patch);
    EXPECT_EQ((*patch)["reasoning_effort"], "medium");
    auto restored = defaults;
    ASSERT_TRUE(apply_settings_patch(restored, *patch, defaults, models));
    EXPECT_EQ(restored, active);
    std::filesystem::remove(path);

    auto round_trip = defaults;
    ASSERT_TRUE(apply_settings_patch(round_trip, settings_to_json(active), defaults, models));
    EXPECT_EQ(round_trip, active);
    EXPECT_FALSE(apply_settings_patch(round_trip, {{"reasoning_effort_overridden", "bad"}}, defaults, models));
    EXPECT_FALSE(apply_settings_patch(round_trip, {{"reasoning_effort_overridden", false}}, defaults, models));
    ASSERT_TRUE(reset_setting(active, defaults, "effort", nullptr, models));
    EXPECT_FALSE(active.reasoning_effort_overridden);
    EXPECT_FALSE(diff_settings(active, defaults).contains("reasoning_effort"));
    ASSERT_TRUE(set_setting(active, defaults, "model", "@custom/model", nullptr, models));
    ASSERT_TRUE(apply_settings_patch(round_trip, settings_to_json(active), defaults, models));
    EXPECT_EQ(round_trip, active);
    ASSERT_TRUE(apply_settings_patch(active, {{"model", "@unknown/model"}, {"reasoning_effort", "medium"}},
                                     defaults, models));
    ASSERT_TRUE(apply_settings_patch(active, {{"model", "@custom/model"}, {"reasoning_effort", nullptr}},
                                     defaults, models));
    EXPECT_EQ(effective_reasoning_effort(active, defaults, models), "low");
    EXPECT_FALSE(active.reasoning_effort_overridden);
}

TEST(AgentConfig, MissingFileIsAnError) {
    const auto result = load_agent_config("/nonexistent/kidi-agent-agent-config.yaml");
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::IO);
}

} // namespace
} // namespace kidi::agent
