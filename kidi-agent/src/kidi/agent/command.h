#pragma once

#include "kidi/cli/argparse.h"
#include "kidi/agent/chat/client.h"
#include "kidi/agent/session.h"
#include "kidi/agent/settings.h"
#include "kidi/agent/speech.h"

#include <functional>
#include <vector>

namespace kidi::agent {

struct ManagedRuntime {
    std::function<Result<Provider>(chat::ChatClientOptions, const RuntimeSettings&, bool restart)> create_provider;
    std::function<std::vector<ModelChoice>()> list_models;
    std::function<Result<Json>()> server_status;
    std::function<Result<void>()> stop_server;
};

auto configure_parser(cli::ArgumentParser& parser, bool managed = false) -> void;
// create_speech: optional dictation and read-aloud for --web, built from the agent.yaml `speech` section.
auto agent_command(const cli::Namespace& arguments, ProviderFactory create_provider,
                   SpeechFactory create_speech = {}, ManagedRuntime runtime = {}) -> int;

} // namespace kidi::agent
