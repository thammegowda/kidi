#include "kidi/checkpoint/prepare.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <nlohmann/json.hpp>

#include "kidi/core/files.h"
#include "kidi/log/log.h"
#include "kidi/ops/context.h"

namespace kidi::checkpoint {
namespace {

auto format_seconds(double seconds) -> std::string {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.1fs", seconds);
    return buffer;
}

} // namespace

using ops::require;

auto prepare(const std::filesystem::path& path, PreparationHook customize) -> Result<std::filesystem::path> {
    static std::mutex conversion_mutex;
    std::scoped_lock lock(conversion_mutex);
    std::filesystem::path temporary;
    try {
        if (!customize) throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "missing checkpoint preparation hook"});
        const auto config = require(load_config(path));
        const auto policy = require(customize(config));
        const auto cache_name = std::filesystem::path(policy.cache_directory);
        if (cache_name.empty() || cache_name.has_parent_path() || cache_name == "." || cache_name == ".." ||
            policy.format.empty() || !policy.convert)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid checkpoint preparation policy"});
        const auto source_path = std::filesystem::absolute(policy.source).lexically_normal();
        const auto source_size = std::filesystem::file_size(source_path);
        const auto source_time = std::filesystem::last_write_time(source_path).time_since_epoch().count();
        const auto root = source_path.parent_path();
        const auto destination = root / cache_name;
        for (const auto& name : policy.files) {
            const auto sidecar = std::filesystem::path(name);
            if (sidecar.empty() || sidecar.has_parent_path() || sidecar == "." || sidecar == "..")
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "checkpoint sidecars must be filenames"});
            if (!std::filesystem::is_regular_file(root / sidecar))
                throw ops::Failure(
                    {ErrorCode::INVALID_MANIFEST, "package file does not exist: " + (root / sidecar).string()});
        }
        const auto valid = [&] {
            try {
                std::ifstream stream(destination / "quantization.json");
                const auto metadata = nlohmann::json::parse(stream);
                return metadata.value("format", "") == policy.format && metadata.at("source_bytes") == source_size &&
                       metadata.at("source_mtime") == source_time &&
                       metadata.at("model_bytes") == std::filesystem::file_size(destination / "model.safetensors") &&
                       std::ranges::all_of(policy.metadata,
                                           [&](const auto& item) {
                                               return metadata.contains(item.first) &&
                                                      metadata.at(item.first) == item.second;
                                           }) &&
                       std::ranges::all_of(policy.files, [&](const auto& name) {
                           return std::filesystem::is_regular_file(destination / name);
                       });
            } catch (const std::exception&) {
                return false;
            }
        };
        if (valid()) return destination;
        // Another process may be converting the same checkpoint; wait for it rather than converting twice.
        auto process_lock = require(core::LockFile::open(root / ("." + cache_name.string() + ".lock")));
        if (!require(process_lock.try_lock())) {
            log::info("waiting for another process preparing {} checkpoint cache: {}", policy.format,
                      destination.string());
            require(process_lock.lock());
        }
        if (valid()) return destination;
        if (std::filesystem::exists(destination)) {
            std::cerr << "kidi_checkpoint_cache|path=" << destination << "|action=rebuild|reason=stale_or_incomplete\n";
            std::error_code removal_error;
            std::filesystem::remove_all(destination, removal_error);
            if (removal_error)
                throw ops::Failure(
                    {ErrorCode::IO, "cannot replace stale checkpoint cache: " + removal_error.message()});
        }
        const auto started = std::chrono::steady_clock::now();
        log::info("preparing {} checkpoint cache (one-time conversion): {}", policy.format, destination.string());
        const auto weights = require(Weights::load(source_path));
        const auto checkpoint = require(policy.convert(config["model"], weights));
        const auto bytes =
            std::accumulate(checkpoint.begin(), checkpoint.end(), std::uint64_t{0},
                            [](std::uint64_t total, const auto& item) { return total + item.second.nbytes(); });
        if (std::filesystem::space(root).available < bytes + 16 * 1024 * 1024)
            throw ops::Failure({ErrorCode::RUNTIME, "not enough storage for the checkpoint cache"});
        const auto converted_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        log::info("writing {} checkpoint cache ({} MiB, converted in {}): {}", policy.format,
                  (bytes + (1ULL << 20) - 1) >> 20, format_seconds(converted_s), destination.string());
        std::random_device random;
        for (int attempt = 0; attempt < 8 && temporary.empty(); ++attempt) {
            auto candidate = root / (".kidi-checkpoint-" + std::to_string(random()));
            if (std::filesystem::create_directory(candidate)) temporary = std::move(candidate);
        }
        if (temporary.empty()) throw ops::Failure({ErrorCode::RUNTIME, "cannot create checkpoint staging directory"});
        require(Weights::save(temporary / "model.safetensors", checkpoint));
        for (const auto& name : policy.files) std::filesystem::copy_file(root / name, temporary / name);
        auto metadata = nlohmann::json{{"format", policy.format},
                                       {"source_file", source_path.filename().string()},
                                       {"source_bytes", source_size},
                                       {"source_mtime", source_time},
                                       {"model_bytes", std::filesystem::file_size(temporary / "model.safetensors")}};
        for (const auto& [key, value] : policy.metadata) {
            if (metadata.contains(key))
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "reserved checkpoint metadata key: " + key});
            metadata[key] = value;
        }
        std::ofstream stream(temporary / "quantization.json");
        stream << metadata.dump(2) << '\n';
        stream.close();
        if (!stream) throw ops::Failure({ErrorCode::RUNTIME, "failed to write checkpoint metadata"});
        std::filesystem::rename(temporary, destination);
        temporary.clear();
        const auto total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        log::info("checkpoint cache ready: {} ({})", destination.string(), format_seconds(total_s));
        return destination;
    } catch (const ops::Failure& error) {
        if (!temporary.empty()) {
            std::error_code ignored;
            std::filesystem::remove_all(temporary, ignored);
        }
        return std::unexpected(error.error());
    } catch (const std::exception& error) {
        if (!temporary.empty()) {
            std::error_code ignored;
            std::filesystem::remove_all(temporary, ignored);
        }
        return std::unexpected(Error{ErrorCode::RUNTIME, error.what()});
    }
}

} // namespace kidi::checkpoint