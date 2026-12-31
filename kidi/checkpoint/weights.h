#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kidi/core/error.h"
#include "kidi/core/module.h"
#include "kidi/tensor/tensor.h"

namespace kidi::checkpoint {

using DataType = tensor::DType;

enum class StateMappingOp {
    CONCAT,
    IDENTICAL,
    IGNORE,
};

struct StateMappingSpec {
    std::vector<std::string> sources;
    std::string destination;
    std::int64_t concat_axis = 0;
    StateMappingOp op = StateMappingOp::CONCAT;
};

auto prefix_state_mappings(std::string_view source_prefix, std::string_view destination_prefix,
                           std::span<const StateMappingSpec> mappings) -> std::vector<StateMappingSpec>;

/// Applies `mappings` to names only and returns each final name with the source tensors stacked along axis 0 to form
/// it, in order. Names formed any other way (another axis, zero fill, paired equal tensors) have no sources.
auto trace_state_mappings(std::span<const std::string> names, std::span<const StateMappingSpec> mappings)
    -> std::map<std::string, std::vector<std::string>>;

/// True for a Hugging Face `*.safetensors.index.json` shard index.
auto is_shard_index(const std::filesystem::path& path) -> bool;
/// Shard file names listed by a shard index's `weight_map`, relative to its directory, in sorted order.
auto shard_files(const std::filesystem::path& index) -> Result<std::vector<std::string>>;

class Weights {
public:
    Weights(Weights&&) noexcept;
    auto operator=(Weights&&) noexcept -> Weights&;
    ~Weights();

    Weights(const Weights&) = delete;
    auto operator=(const Weights&) -> Weights& = delete;

    /// Loads one Safetensors/GGML file, or every shard listed by a `*.safetensors.index.json`.
    static auto load(const std::filesystem::path& path, std::span<const StateMappingSpec> mappings = {})
        -> Result<Weights>;
    static auto save(const std::filesystem::path& path, const StateDict& state) -> Result<void>;

    /// Returns a view with declarative model state mappings (renaming, projection fusion, scalar checks, ignores)
    /// applied without copying untouched tensors.
    auto mapped(std::span<const StateMappingSpec> mappings) const -> Result<Weights>;

    /// Returns a view that leaves out `names`; absent names are ignored.
    auto without(std::span<const std::string> names) const -> Weights;

    /// Adds a tensor supplied by the embedder rather than the file, such as a table kept outside linear memory.
    auto add(std::string name, tensor::Tensor value) -> Result<void>;
    auto contains(std::string_view name) const -> bool;
    auto size() const noexcept -> std::size_t;
    auto names() const -> std::vector<std::string>;
    auto tensor(std::string_view name) const -> Result<tensor::Tensor>;
    /// Binds aligned safetensors views read-only on Metal with a possible nonzero offset.
    /// Other storage uses the normal device transfer.
    auto tensor(std::string_view name, tensor::Device device) const -> Result<tensor::Tensor>;
    /// Expands FP16/BF16 checkpoint parameters to FP32; FP32 parameters remain zero-copy.
    auto float32_tensor(std::string_view name) const -> Result<tensor::Tensor>;
    auto state_dict() const -> Result<StateDict>;

private:
    struct Impl;
    explicit Weights(std::shared_ptr<Impl> impl);

    std::shared_ptr<Impl> impl_;
};

} // namespace kidi::checkpoint