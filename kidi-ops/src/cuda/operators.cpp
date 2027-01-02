#include "kidi/runtime/operator.h"
#include "kidi/graph/compiler.h"
#include "kidi/graph/graph.h"
#include "kidi/ops/context.h"
#include "cuda/storage.h"
#include "cuda/runtime.h"
#include "ynnpack/composites/vq_linear.h"
#include <cuda_runtime_api.h>
#include <bit>
#include <chrono>
#include <cstring>
#include <iostream>
#include <map>
#include <tuple>

namespace kidi::cuda {
namespace {
using ops::require;
using runtime::AllocationStats;
using runtime::Operation;
using runtime::operation_name;
using runtime::Operator;
using runtime::OperatorBackend;
using runtime::OperatorSpec;
using runtime::OutputPool;
using runtime::TensorInputs;
using tensor::Device;
using tensor::Tensor;
static_assert(static_cast<int>(Operation::SILU_GATE) == static_cast<int>(kidi::cuda::Op::SILU_GATE));
static_assert(static_cast<int>(Operation::RELATIVE_ATTENTION) ==
              static_cast<int>(kidi::cuda::Op::RELATIVE_ATTENTION));
static_assert(static_cast<int>(Operation::BLEND_PROLOGUE) == static_cast<int>(kidi::cuda::Op::BLEND_PROLOGUE));
static_assert(static_cast<int>(Operation::BLEND_EPILOGUE) == static_cast<int>(kidi::cuda::Op::BLEND_EPILOGUE));
static_assert(static_cast<int>(Operation::GATED_DELTA_RULE) == static_cast<int>(kidi::cuda::Op::GATED_DELTA_RULE));
static_assert(static_cast<int>(Operation::RMS_NORM_SIGMOID_GATE) ==
              static_cast<int>(kidi::cuda::Op::RMS_NORM_SIGMOID_GATE));
static_assert(static_cast<int>(tensor::DType::E5M2) == static_cast<int>(kidi::cuda::Type::E5M2));

auto view(const Tensor& tensor, bool bind = true) -> kidi::cuda::Tensor {
    if (tensor.dimensions() > 8)
        throw ops::Failure({ErrorCode::UNSUPPORTED, "CUDA tensors support at most eight dimensions"});
    kidi::cuda::Tensor result;
    result.type = static_cast<kidi::cuda::Type>(tensor.dtype());
    result.rank = static_cast<int>(tensor.dimensions());
    result.device = tensor.device().index;
    std::copy(tensor.shape().begin(), tensor.shape().end(), result.shape.begin());
    if (bind) result.data = require(buffer_view(tensor)).data;
    return result;
}

// Operands a node writes in place besides its outputs. A U64 operand is a table of per-request pointers that the node
// writes through; it is not itself modified, but treating it as written orders the readers of the same table.
auto updated_operands(const graph::Node& node) -> std::vector<std::size_t> {
    switch (node.operation) {
        case Operation::SHORT_CONVOLUTION:
            if (node.attributes.size() >= 3 && (node.attributes[2] & 4)) return {1};
            return {};
        case Operation::SCATTER_KV:
            return {0, 1};
        case Operation::QUANTIZE_CACHE:
            return {2, 3};
        case Operation::CAUSAL_CONVOLUTION:
            return {2};
        case Operation::GATED_DELTA_RULE:
            return {5};
        case Operation::NGRAM_LOOKUP:
            return {1};
        default:
            return {};
    }
}
class CudaOperator final : public Operator {
public:
    /// `pool` is shared by every operator of a backend. Eager operators run in order on one stream, so a buffer can be
    /// reused as soon as no tensor refers to it, and repeated layers need no output buffers of their own.
    CudaOperator(kidi::cuda::Descriptor descriptor, std::vector<Tensor> constants, Device device,
                 std::shared_ptr<OutputPool> pool)
        : program_(descriptor, device.index),
          constants_(std::move(constants)),
          selected_(
              descriptor.operation == kidi::cuda::Op::GREEDY_TOKEN &&
              (!descriptor.attribute_count || descriptor.attributes[0] == static_cast<int>(ops::TokenOutput::HOST))),
          scatter_(descriptor.operation == kidi::cuda::Op::SCATTER),
          inplace_first_(
              descriptor.operation == kidi::cuda::Op::ADD || descriptor.operation == kidi::cuda::Op::MULTIPLY ||
              descriptor.operation == kidi::cuda::Op::GELU || descriptor.operation == kidi::cuda::Op::TANH ||
              descriptor.operation == kidi::cuda::Op::STATIC_ROUND ||
              descriptor.operation == kidi::cuda::Op::RMS_NORM || descriptor.operation == kidi::cuda::Op::LAYER_NORM ||
              descriptor.operation == kidi::cuda::Op::SOFTMAX || descriptor.operation == kidi::cuda::Op::LOG_SOFTMAX ||
              descriptor.operation == kidi::cuda::Op::L2_CLIP),
          device_(device),
          pool_(std::move(pool)) {
        const auto& output = program_.output();
        shape_.assign(output.shape.begin(), output.shape.begin() + output.rank);
        dtype_ = static_cast<tensor::DType>(output.type);
        if (descriptor.operation == kidi::cuda::Op::RESIDUAL_NORM) {
            auto sum = descriptor;
            sum.operation = kidi::cuda::Op::ADD;
            sum.input_count = 2;
            residual_ = std::make_unique<kidi::cuda::Program>(sum, device.index);
        } else if (descriptor.operation == kidi::cuda::Op::STREAM_NORM && descriptor.input_count == 4) {
            const auto& streams = descriptor.inputs[0];
            fused_residual_shape_.assign(streams.shape.begin(), streams.shape.begin() + streams.rank);
        }
    }
    auto run(TensorInputs inputs) -> Tensor override {
        auto output = pool_->acquire(shape_, dtype_, device_);
        run_into(inputs, {&output, 1});
        return selected_ ? require(output.to(Device::cpu())) : output;
    }
    auto run_(TensorInputs inputs, Tensor& destination) -> Tensor override {
        if (destination.device() != device_ || destination.dtype() != dtype_ ||
            !std::ranges::equal(destination.shape(), shape_))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "CUDA in-place output shape or dtype changed"});
        if (scatter_ && inputs.size() == 3 && inputs[0].storage_identity() == destination.storage_identity() &&
            inputs[0].storage_offset() == destination.storage_offset() &&
            inputs[1].storage_identity() != destination.storage_identity() &&
            inputs[2].storage_identity() != destination.storage_identity()) {
            run_into(inputs, {&destination, 1});
            return destination;
        }
        if (inplace_first_ && inputs.size() && inputs[0].storage_identity() == destination.storage_identity() &&
            inputs[0].storage_offset() == destination.storage_offset() &&
            std::ranges::equal(inputs[0].shape(), destination.shape())) {
            bool distinct = true;
            for (std::size_t index = 1; index < inputs.size(); ++index)
                if (inputs[index].storage_identity() == destination.storage_identity()) distinct = false;
            if (distinct) {
                run_into(inputs, {&destination, 1});
                return destination;
            }
        }
        auto result = run(inputs);
        if (destination.device() != device_ || result.dtype() != destination.dtype() ||
            !std::ranges::equal(result.shape(), destination.shape()))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "CUDA in-place output shape or dtype changed"});
        kidi::cuda::copy_device(require(buffer_view(destination)).data, require(buffer_view(result)).data,
                                result.nbytes(), device_.index);
        return destination;
    }
    auto run_pair(TensorInputs inputs) -> std::array<Tensor, 2> override {
        const bool fused = !fused_residual_shape_.empty();
        if (!residual_ && !fused) return {Tensor{}, run(inputs)};
        auto sum = pool_->acquire(fused ? fused_residual_shape_ : shape_, fused ? tensor::DType::F32 : dtype_, device_);
        auto normalized = pool_->acquire(shape_, dtype_, device_);
        std::array outputs{sum, normalized};
        run_into(inputs, outputs);
        return outputs;
    }
    auto run_into(TensorInputs inputs, std::span<Tensor> outputs) -> void override {
        if (selected_ && outputs.size() == 1 && outputs[0].device() == Device::cpu()) {
            auto temporary = pool_->acquire(shape_, dtype_, device_);
            run_into(inputs, {&temporary, 1});
            require(outputs[0].copy_from_host(require(temporary.copy_to_host())));
            return;
        }
        if (inputs.size() != constants_.size())
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "CUDA operand count changed after preparation"});
        const bool fused = !fused_residual_shape_.empty();
        if ((fused ? outputs.size() != 2 : outputs.size() != 1 && !(residual_ && outputs.size() == 2)) ||
            std::ranges::any_of(outputs, [&](const auto& output) { return output.device() != device_; }))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "CUDA output count or device changed after preparation"});
        const auto validate = [](const Tensor& output, const auto& shape, tensor::DType dtype) {
            if (output.dtype() != dtype || !std::ranges::equal(output.shape(), shape))
                throw ops::Failure(
                    {ErrorCode::INVALID_ARGUMENT, "CUDA output shape or dtype changed after preparation"});
        };
        validate(outputs.back(), shape_, dtype_);
        if (outputs.size() == 2)
            validate(outputs[0], fused ? fused_residual_shape_ : shape_, fused ? tensor::DType::F32 : dtype_);
        std::array<kidi::cuda::Tensor, kidi::cuda::MAX_INPUTS> bindings{};
        for (std::size_t index = 0; index < inputs.size(); ++index)
            bindings[index] = view(constants_[index].defined() ? constants_[index] : inputs[index]);
        try {
            if (!fused && outputs.size() == 2)
                residual_->run(bindings.data(), 2, require(buffer_view(outputs[0])).data);
            auto* updated_streams = fused ? static_cast<float*>(require(buffer_view(outputs[0])).data) : nullptr;
            program_.run(bindings.data(), static_cast<int>(inputs.size()), require(buffer_view(outputs.back())).data,
                         updated_streams);
        } catch (const std::exception& error) {
            throw ops::Failure({ErrorCode::RUNTIME, error.what()});
        }
    }
    auto allocations() const -> AllocationStats override { return pool_->allocations(); }

private:
    kidi::cuda::Program program_;
    std::vector<Tensor> constants_;
    std::vector<std::int64_t> shape_;
    std::vector<std::int64_t> fused_residual_shape_;
    tensor::DType dtype_;
    bool selected_, scatter_, inplace_first_;
    Device device_;
    std::shared_ptr<OutputPool> pool_;
    std::unique_ptr<kidi::cuda::Program> residual_;
};

auto check_cuda(cudaError_t status) -> void {
    if (status != cudaSuccess) throw ops::Failure({ErrorCode::RUNTIME, cudaGetErrorString(status)});
}

class CudaDeviceScope {
public:
    explicit CudaDeviceScope(Device device) {
        check_cuda(cudaGetDevice(&previous_));
        if (device.index != previous_) check_cuda(cudaSetDevice(device.index));
    }
    ~CudaDeviceScope() { cudaSetDevice(previous_); }

private:
    int previous_ = 0;
};

struct CudaUpload;

struct CudaGraphResources {
    int device = 0;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cudaEvent_t before = nullptr, after = nullptr;
    void* selection = nullptr;
    std::vector<std::shared_ptr<CudaUpload>> bindings;
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> profiles;
    std::array<cudaEvent_t, 4> phases{};
    ~CudaGraphResources() {
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        if (stream) cudaStreamSynchronize(stream);
        if (selection) cudaFreeHost(selection);
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        for (const auto& [begin, end] : profiles) {
            if (begin) cudaEventDestroy(begin);
            if (end) cudaEventDestroy(end);
        }
        for (const auto phase : phases)
            if (phase) cudaEventDestroy(phase);
        if (before) cudaEventDestroy(before);
        if (after) cudaEventDestroy(after);
        if (stream) cudaStreamDestroy(stream);
        cudaSetDevice(previous);
    }
};

struct CudaGraphInput {
    Tensor value;
    bool direct = false;
};

struct ProjectionWeights {
    Tensor values, scales;
};
using ProjectionKey = std::tuple<std::vector<std::tuple<const void*, std::int64_t, const void*, std::int64_t>>,
                                 std::int64_t, tensor::DType>;
using ProjectionCache = std::map<ProjectionKey, std::weak_ptr<ProjectionWeights>>;

struct CudaUpload {
    int device = 0;
    void* data = nullptr;
    std::size_t capacity = 0;
    cudaEvent_t ready = nullptr;
    ~CudaUpload() {
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        if (ready) cudaEventSynchronize(ready);
        if (data) cudaFreeHost(data);
        if (ready) cudaEventDestroy(ready);
        cudaSetDevice(previous);
    }
};

class CudaExecutable final : public graph::Executable {
public:
    CudaExecutable(const graph::Graph& source, Device device, std::vector<std::shared_ptr<CudaGraphInput>> bindings,
                   std::string key, ProjectionCache& projection_cache)
        : device_(device),
          graph_(source),
          bindings_(std::move(bindings)),
          key_(std::move(key)),
          resources_(std::make_unique<CudaGraphResources>()) {
        const CudaDeviceScope selected(device_);
        resources_->device = device_.index;
        check_cuda(cudaStreamCreateWithFlags(&resources_->stream, cudaStreamNonBlocking));
        check_cuda(cudaEventCreateWithFlags(&resources_->before, cudaEventDisableTiming));
        check_cuda(cudaEventCreateWithFlags(&resources_->after, cudaEventDisableTiming));
        std::vector<Tensor> staged;
        for (const auto& binding : bindings_) staged.push_back(binding->value);
        graph_.rebind(staged);
        for (std::size_t index = 0; index < bindings_.size(); ++index)
            if (bindings_[index]->direct) direct_slots_.push_back(index);
        if (!direct_slots_.empty()) {
            binding_table_ =
                require(Tensor::empty({static_cast<std::int64_t>(direct_slots_.size())}, tensor::DType::U64, device_));
            auto* table = static_cast<void**>(require(buffer_view(binding_table_)).data);
            latest_bindings_.resize(direct_slots_.size());
            for (std::size_t index = 0; index < direct_slots_.size(); ++index) {
                const auto& input = bindings_[direct_slots_[index]]->value;
                dynamic_bindings_.push_back({require(buffer_view(input)).data, input.nbytes(), table + index});
            }
        }
        prepare_projections(projection_cache);
        prepare_scatter_pairs();
        if (projections_.empty()) graph_.plan_intermediates();
        const auto profile = ops::profile_options().mode;
        if (profile == ops::ProfileMode::GRAPH)
            for (auto& phase : resources_->phases) check_cuda(cudaEventCreate(&phase));
        if (profile == ops::ProfileMode::EVENTS) {
            resources_->profiles.resize(graph_.nodes().size());
            for (auto& [begin, end] : resources_->profiles) {
                check_cuda(cudaEventCreate(&begin));
                check_cuda(cudaEventCreate(&end));
            }
        }
        for (const auto& node : graph_.nodes())
            if (node.mode == graph::Mode::IN_PLACE) {
                const auto slot = node.sources[node.input_count].index;
                if (!bindings_[slot]->direct && std::ranges::find(mutated_, slot) == mutated_.end())
                    mutated_.push_back(slot);
            }
        for (const auto& output : graph_.outputs()) {
            if (output.device() == Device::cpu()) {
                selection_ =
                    require(Tensor::empty({output.shape().begin(), output.shape().end()}, output.dtype(), device_));
                exports_.push_back(output);
            } else {
                exports_.push_back(
                    require(Tensor::empty({output.shape().begin(), output.shape().end()}, output.dtype(), device_)));
            }
        }
        if (selection_.defined())
            check_cuda(cudaHostAlloc(&resources_->selection, selection_.nbytes(), cudaHostAllocDefault));
        check_cuda(cudaEventRecord(resources_->before, nullptr));
        check_cuda(cudaStreamWaitEvent(resources_->stream, resources_->before, 0));
        const kidi::cuda::StreamScope stream(resources_->stream);
        copy_inputs(source.inputs());
        // Every node already ran while the step was recorded, and running one again could advance a recurrent state
        // twice. Only programs fused here are new. Fused projections write scratch buffers, so they can run once before
        // capture; fused scatters would overwrite live caches.
        if (!projections_.empty()) {
            warm_projections();
            check_cuda(cudaStreamSynchronize(resources_->stream));
        }
        check_cuda(cudaStreamBeginCapture(resources_->stream, cudaStreamCaptureModeThreadLocal));
        try {
            if (resources_->profiles.empty())
                capture_nodes_parallel();
            else
                execute_nodes();
        } catch (...) {
            cudaGraph_t abandoned = nullptr;
            cudaStreamEndCapture(resources_->stream, &abandoned);
            if (abandoned) cudaGraphDestroy(abandoned);
            throw;
        }
        check_cuda(cudaStreamEndCapture(resources_->stream, &resources_->graph));
        check_cuda(cudaGraphInstantiateWithFlags(&resources_->executable, resources_->graph, 0));
    }

    auto projection_groups() const noexcept -> std::size_t { return projections_.size(); }
    auto scatter_groups() const noexcept -> std::size_t { return scatter_groups_.size(); }
    auto direct_inputs() const noexcept -> std::size_t { return direct_slots_.size(); }

    auto run(std::span<const Tensor> inputs, std::span<Tensor> outputs) -> void override {
        const auto started = std::chrono::steady_clock::now();
        if (outputs.size() != exports_.size())
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "CUDA graph output count changed"});
        const CudaDeviceScope selected(device_);
        check_cuda(cudaEventRecord(resources_->before, nullptr));
        check_cuda(cudaStreamWaitEvent(resources_->stream, resources_->before, 0));
        const kidi::cuda::StreamScope stream(resources_->stream);
        if (resources_->phases[0]) check_cuda(cudaEventRecord(resources_->phases[0], resources_->stream));
        copy_inputs(inputs);
        if (resources_->phases[1]) check_cuda(cudaEventRecord(resources_->phases[1], resources_->stream));
        check_cuda(cudaGraphLaunch(resources_->executable, resources_->stream));
        if (resources_->phases[2]) check_cuda(cudaEventRecord(resources_->phases[2], resources_->stream));
        destinations_.resize(mutated_.size());
        sources_.resize(mutated_.size());
        sizes_.resize(mutated_.size());
        for (std::size_t index = 0; index < mutated_.size(); ++index) {
            const auto slot = mutated_[index];
            destinations_[index] = require(buffer_view(inputs[slot])).data;
            sources_[index] = require(buffer_view(bindings_[slot]->value)).data;
            sizes_[index] = inputs[slot].nbytes();
        }
        kidi::cuda::copy_device_batch(destinations_.data(), sources_.data(), sizes_.data(), sizes_.size(),
                                      device_.index);
        if (selection_.defined())
            check_cuda(cudaMemcpyAsync(resources_->selection, require(buffer_view(selection_)).data,
                                       selection_.nbytes(), cudaMemcpyDeviceToHost, resources_->stream));
        for (std::size_t index = 0; index < outputs.size(); ++index) {
            auto& output = exports_[index];
            if (output.device() != Device::cpu()) {
                kidi::cuda::copy_device(require(buffer_view(output)).data,
                                        require(buffer_view(graph_.outputs()[index])).data, output.nbytes(),
                                        device_.index);
            }
            outputs[index] = output;
        }
        if (resources_->phases[3]) check_cuda(cudaEventRecord(resources_->phases[3], resources_->stream));
        check_cuda(cudaEventRecord(resources_->after, resources_->stream));
        if (selection_.defined()) {
            check_cuda(cudaEventSynchronize(resources_->after));
            for (auto& output : outputs)
                if (output.device() == Device::cpu()) {
                    auto destination = require(output.host_bytes());
                    std::memcpy(destination.data(), resources_->selection, destination.size());
                }
        } else {
            check_cuda(cudaStreamWaitEvent(nullptr, resources_->after, 0));
        }
        if (resources_->phases[0]) {
            check_cuda(cudaStreamSynchronize(resources_->stream));
            std::array<float, 3> milliseconds{};
            for (std::size_t index = 0; index < milliseconds.size(); ++index)
                check_cuda(cudaEventElapsedTime(&milliseconds[index], resources_->phases[index],
                                                resources_->phases[index + 1]));
            const auto wall =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count();
            std::cerr << "kidi_cuda_replay|key=" << key_ << "|input_us=" << milliseconds[0] * 1000
                      << "|compute_us=" << milliseconds[1] * 1000 << "|output_us=" << milliseconds[2] * 1000
                      << "|wall_us=" << wall << '\n';
        }
        if (!resources_->profiles.empty() && !profiled_) {
            check_cuda(cudaStreamSynchronize(resources_->stream));
            for (std::size_t index = 0; index < graph_.nodes().size(); ++index) {
                float milliseconds = 0;
                check_cuda(cudaEventElapsedTime(&milliseconds, resources_->profiles[index].first,
                                                resources_->profiles[index].second));
                const auto& node = graph_.nodes()[index];
                std::cerr << "kidi_cuda_node|key=" << key_ << "|op=" << operation_name(node.operation) << "|shapes=";
                for (const auto& input : node.inputs()) {
                    std::cerr << '[';
                    for (const auto extent : input.shape()) std::cerr << extent << ',';
                    std::cerr << ']';
                }
                std::cerr << "|us=" << milliseconds * 1000 << '\n';
            }
            profiled_ = true;
        }
    }

private:
    struct ProjectionGroup {
        std::vector<std::size_t> nodes;
        std::shared_ptr<ProjectionWeights> weights;
        Tensor output;
        bool packed = false;
        std::unique_ptr<kidi::cuda::Program> program;
    };
    struct ScatterGroup {
        std::array<std::size_t, 2> nodes{};
        std::unique_ptr<kidi::cuda::Program> program;
    };
    auto prepare_projections(ProjectionCache& cache) -> void {
        auto nodes = graph_.nodes();
        projection_nodes_.assign(nodes.size(), SIZE_MAX);
        const auto eligible_bf16 = [&](const graph::Node& node) {
            return node.operation == Operation::LINEAR && node.input_count == 2 && node.attributes.size() == 1 &&
                   node.attributes[0] == 1 && node.inputs()[0].dtype() == tensor::DType::BF16 &&
                   node.inputs()[1].dtype() == tensor::DType::BF16 && node.inputs()[1].device() == device_ &&
                   node.inputs()[1].dimensions() == 2 && node.inputs()[0].numel() == node.inputs()[0].size(-1) &&
                   node.outputs()[0].dtype() == tensor::DType::BF16 &&
                   node.sources[0].kind == graph::Source::Kind::NODE &&
                   node.sources[1].kind == graph::Source::Kind::EXTERNAL &&
                   std::ranges::none_of(graph_.outputs(), [&](const auto& output) {
                       return output.storage_identity() == node.outputs()[0].storage_identity();
                   });
        };
        const auto eligible_packed = [&](const graph::Node& node) {
            if (node.operation != Operation::PACKED_LINEAR || node.input_count != 3 || node.attributes.size() != 3 ||
                node.attributes[0] != 8 || node.attributes[1] <= 0)
                return false;
            const auto& activation = node.inputs()[0];
            const auto& weight = node.inputs()[1];
            const auto& scales = node.inputs()[2];
            const auto width = activation.dimensions() > 0 ? static_cast<std::int64_t>(activation.size(-1)) : 0;
            const auto group_size = node.attributes[1];
            const bool w8a16 = activation.dtype() == tensor::DType::BF16 &&
                               node.outputs()[0].dtype() == tensor::DType::BF16 && node.attributes[2] == 0 &&
                               node.epsilon == 0.F;
            const bool w8a8 = (activation.dtype() == tensor::DType::F32 || activation.dtype() == tensor::DType::BF16) &&
                              node.outputs()[0].dtype() == tensor::DType::F32 && group_size == width;
            return (w8a16 || w8a8) && activation.numel() == width && width > 0 && width % group_size == 0 &&
                   (weight.dtype() == tensor::DType::U8 || weight.dtype() == tensor::DType::I8) &&
                   weight.device() == device_ && weight.dimensions() == 2 && weight.size(1) == width &&
                   scales.dtype() == tensor::DType::F32 && scales.device() == device_ &&
                   scales.numel() == weight.size(0) * (width / group_size) &&
                   node.sources[0].kind == graph::Source::Kind::NODE &&
                   node.sources[1].kind == graph::Source::Kind::EXTERNAL &&
                   node.sources[2].kind == graph::Source::Kind::EXTERNAL &&
                   std::ranges::none_of(graph_.outputs(), [&](const auto& output) {
                       return output.storage_identity() == node.outputs()[0].storage_identity();
                   });
        };
        for (std::size_t first = 0; first < nodes.size(); ++first) {
            const bool bf16 = eligible_bf16(nodes[first]);
            const bool packed = !bf16 && eligible_packed(nodes[first]);
            if (projection_nodes_[first] != SIZE_MAX || (!bf16 && !packed)) continue;
            ProjectionGroup group;
            group.packed = packed;
            const auto& source = nodes[first].sources[0];
            std::int64_t columns = 0;
            for (std::size_t index = first; index < nodes.size(); ++index) {
                if (projection_nodes_[index] != SIZE_MAX) continue;
                if (bf16 ? !eligible_bf16(nodes[index]) : !eligible_packed(nodes[index])) continue;
                const auto& other = nodes[index].sources[0];
                if (source.kind != other.kind || source.index != other.index || source.output != other.output ||
                    source.offset != other.offset ||
                    !std::ranges::equal(nodes[first].inputs()[0].shape(), nodes[index].inputs()[0].shape()))
                    continue;
                if (packed && (nodes[first].inputs()[0].dtype() != nodes[index].inputs()[0].dtype() ||
                               nodes[first].outputs()[0].dtype() != nodes[index].outputs()[0].dtype() ||
                               nodes[first].attributes[1] != nodes[index].attributes[1] ||
                               nodes[first].attributes[2] != nodes[index].attributes[2] ||
                               nodes[first].epsilon != nodes[index].epsilon ||
                               nodes[first].inputs()[1].dtype() != nodes[index].inputs()[1].dtype()))
                    continue;
                group.nodes.push_back(index);
                columns += nodes[index].inputs()[1].size(0);
            }
            if (group.nodes.size() < 2) continue;
            const auto width = static_cast<std::int64_t>(nodes[first].inputs()[0].size(-1));
            const auto group_size = packed ? nodes[first].attributes[1] : width;
            const auto groups = width / group_size;
            std::vector<std::tuple<const void*, std::int64_t, const void*, std::int64_t>> identities;
            for (const auto index : group.nodes) {
                const auto& weight = nodes[index].inputs()[1];
                const auto& scales = packed ? nodes[index].inputs()[2] : Tensor{};
                identities.emplace_back(weight.storage_identity(), weight.storage_offset(), scales.storage_identity(),
                                        scales.storage_offset());
            }
            auto& cached = cache[{std::move(identities), group_size, nodes[first].inputs()[1].dtype()}];
            group.weights = cached.lock();
            const bool fresh = !group.weights;
            if (!group.weights) {
                // Graphs own their outputs/programs, but identical source projections share this weight copy.
                group.weights = std::make_shared<ProjectionWeights>();
                group.weights->values =
                    require(Tensor::empty({columns, width}, nodes[first].inputs()[1].dtype(), device_));
                if (packed)
                    group.weights->scales = require(Tensor::empty({columns, groups}, tensor::DType::F32, device_));
                cached = group.weights;
            }
            auto shape = std::vector<std::int64_t>(nodes[first].outputs()[0].shape().begin(),
                                                   nodes[first].outputs()[0].shape().end());
            shape.back() = columns;
            group.output = require(Tensor::empty(shape, nodes[first].outputs()[0].dtype(), device_));
            std::int64_t start = 0;
            for (const auto index : group.nodes) {
                const auto original = nodes[index].outputs()[0];
                const auto length = static_cast<std::int64_t>(original.size(-1));
                const auto elem_bytes = static_cast<std::int64_t>(tensor::element_size(group.weights->values.dtype()));
                auto* dst_weight = static_cast<std::byte*>(require(buffer_view(group.weights->values)).data) +
                                   start * width * elem_bytes;
                if (fresh) {
                    kidi::cuda::copy_device(dst_weight, require(buffer_view(nodes[index].inputs()[1])).data,
                                            nodes[index].inputs()[1].nbytes(), device_.index);
                }
                if (packed && fresh) {
                    auto* packed_scales = static_cast<std::byte*>(require(buffer_view(group.weights->scales)).data) +
                                          start * groups * static_cast<std::int64_t>(sizeof(float));
                    kidi::cuda::copy_device(packed_scales, require(buffer_view(nodes[index].inputs()[2])).data,
                                            nodes[index].inputs()[2].nbytes(), device_.index);
                }
                const auto flat = require(group.output.reshape({columns}));
                for (auto& node : nodes)
                    for (auto& operand : node.operands) {
                        if (operand.storage_identity() != original.storage_identity()) continue;
                        const auto offset = operand.storage_offset() - original.storage_offset();
                        if (offset < 0 || offset + operand.numel() > original.numel())
                            throw ops::Failure(
                                {ErrorCode::INVALID_ARGUMENT, "CUDA projection output alias exceeds its source"});
                        operand =
                            require(require(flat.narrow(0, start + offset, static_cast<std::int64_t>(operand.numel())))
                                        .reshape({operand.shape().begin(), operand.shape().end()}));
                    }
                projection_nodes_[index] = projections_.size();
                start += length;
            }
            kidi::cuda::Descriptor descriptor;
            if (packed) {
                descriptor.operation = kidi::cuda::Op::PACKED_LINEAR;
                descriptor.input_count = 3;
                descriptor.inputs[0] = view(nodes[first].inputs()[0]);
                descriptor.inputs[1] = view(group.weights->values);
                descriptor.inputs[2] = view(group.weights->scales);
                descriptor.output.type = static_cast<kidi::cuda::Type>(nodes[first].outputs()[0].dtype());
                descriptor.attribute_count = 3;
                descriptor.attributes[0] = 8;
                descriptor.attributes[1] = group_size;
                descriptor.attributes[2] = nodes[first].attributes[2];
                descriptor.epsilon = nodes[first].epsilon;
            } else {
                descriptor.operation = kidi::cuda::Op::LINEAR;
                descriptor.input_count = 2;
                descriptor.inputs[0] = view(nodes[first].inputs()[0]);
                descriptor.inputs[1] = view(group.weights->values);
                descriptor.output.type = kidi::cuda::Type::BF16;
                descriptor.attribute_count = 1;
                descriptor.attributes[0] = 1;
            }
            group.program = std::make_unique<kidi::cuda::Program>(descriptor, device_.index);
            projections_.push_back(std::move(group));
        }
    }
    auto prepare_scatter_pairs() -> void {
        const auto nodes = graph_.nodes();
        scatter_nodes_.assign(nodes.size(), SIZE_MAX);
        const auto eligible = [&](const graph::Node& node) {
            return node.operation == Operation::SCATTER && node.mode == graph::Mode::IN_PLACE &&
                   node.input_count == 3 && node.attributes.size() == 1 && node.attributes[0] == 1 &&
                   node.outputs().size() == 1 && node.sources.size() == 4 &&
                   node.inputs()[0].device() == device_ && node.inputs()[1].device() == device_ &&
                   node.inputs()[2].device() == device_ &&
                   node.inputs()[0].storage_identity() == node.outputs()[0].storage_identity() &&
                   node.inputs()[0].storage_offset() == node.outputs()[0].storage_offset();
        };
        const auto same_source = [](const graph::Source& left, const graph::Source& right) {
            return left.kind == right.kind && left.index == right.index && left.output == right.output &&
                   left.storage == right.storage && left.offset == right.offset;
        };
        for (std::size_t first = 0; first + 1 < nodes.size(); ++first) {
            const auto& key = nodes[first];
            const auto& value = nodes[first + 1];
            if (!eligible(key) || !eligible(value) || !same_source(key.sources[2], value.sources[2]) ||
                !std::ranges::equal(key.inputs()[0].shape(), value.inputs()[0].shape()) ||
                !std::ranges::equal(key.inputs()[1].shape(), value.inputs()[1].shape()) ||
                !std::ranges::equal(key.inputs()[2].shape(), value.inputs()[2].shape()) ||
                key.inputs()[0].storage_identity() == value.inputs()[0].storage_identity())
                continue;
            ScatterGroup group;
            group.nodes = {first, first + 1};
            kidi::cuda::Descriptor descriptor;
            descriptor.operation = kidi::cuda::Op::SCATTER_KV;
            descriptor.input_count = 5;
            descriptor.inputs[0] = view(key.inputs()[0]);
            descriptor.inputs[1] = view(value.inputs()[0]);
            descriptor.inputs[2] = view(key.inputs()[1]);
            descriptor.inputs[3] = view(value.inputs()[1]);
            descriptor.inputs[4] = view(key.inputs()[2]);
            descriptor.output = view(key.outputs()[0], false);
            descriptor.attribute_count = 1;
            descriptor.attributes[0] = 1;
            group.program = std::make_unique<kidi::cuda::Program>(descriptor, device_.index);
            const auto group_index = scatter_groups_.size();
            scatter_nodes_[first] = group_index;
            scatter_nodes_[first + 1] = group_index;
            scatter_groups_.push_back(std::move(group));
            ++first;
        }
    }
    auto copy_inputs(std::span<const Tensor> inputs) -> void {
        bool changed = false;
        for (std::size_t index = 0; index < direct_slots_.size(); ++index) {
            const auto pointer = require(buffer_view(inputs[direct_slots_[index]])).data;
            if (pointer != latest_bindings_[index]) changed = true;
        }
        if (changed) {
            CudaUpload* upload = nullptr;
            const auto count = resources_->bindings.size();
            for (std::size_t offset = 0; offset < count; ++offset) {
                const auto idx = (next_binding_ + offset) % count;
                auto& candidate = resources_->bindings[idx];
                const auto status = cudaEventQuery(candidate->ready);
                if (status == cudaErrorNotReady) continue;
                check_cuda(status);
                upload = candidate.get();
                next_binding_ = (idx + 1) % count;
                break;
            }
            if (!upload) {
                if (count < 64) {
                    auto created = std::make_shared<CudaUpload>();
                    created->device = device_.index;
                    created->capacity = direct_slots_.size() * sizeof(void*);
                    check_cuda(cudaHostAlloc(&created->data, created->capacity, cudaHostAllocDefault));
                    check_cuda(cudaEventCreateWithFlags(&created->ready, cudaEventDisableTiming));
                    upload = created.get();
                    resources_->bindings.push_back(std::move(created));
                    next_binding_ = 0;
                } else {
                    // All 64 pinned upload slots are still in flight (e.g. concurrent serving alternating graph
                    // bindings); wait for the oldest recorded copy to finish instead of failing the request.
                    auto& oldest = resources_->bindings[next_binding_];
                    check_cuda(cudaEventSynchronize(oldest->ready));
                    upload = oldest.get();
                    next_binding_ = (next_binding_ + 1) % count;
                }
            }
            for (std::size_t index = 0; index < direct_slots_.size(); ++index)
                latest_bindings_[index] = require(buffer_view(inputs[direct_slots_[index]])).data;
            std::memcpy(upload->data, latest_bindings_.data(), latest_bindings_.size() * sizeof(void*));
            check_cuda(cudaMemcpyAsync(require(buffer_view(binding_table_)).data, upload->data,
                                       latest_bindings_.size() * sizeof(void*), cudaMemcpyHostToDevice,
                                       resources_->stream));
            check_cuda(cudaEventRecord(upload->ready, resources_->stream));
        }
        destinations_.resize(inputs.size());
        sources_.resize(inputs.size());
        sizes_.resize(inputs.size());
        std::size_t copies = 0;
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            if (bindings_[index]->direct) continue;
            destinations_[copies] = require(buffer_view(bindings_[index]->value)).data;
            sources_[copies] = require(buffer_view(inputs[index])).data;
            sizes_[copies++] = inputs[index].nbytes();
        }
        kidi::cuda::copy_device_batch(destinations_.data(), sources_.data(), sizes_.data(), copies, device_.index);
    }
    auto run_node(std::size_t index) -> void {
        const auto& node = graph_.nodes()[index];
        std::vector<Tensor> outputs(node.outputs().begin(), node.outputs().end());
        if (node.operation == Operation::GREEDY_TOKEN && selection_.defined()) outputs[0] = selection_;
        if (scatter_nodes_[index] != SIZE_MAX) {
            auto& group = scatter_groups_[scatter_nodes_[index]];
            if (group.nodes.front() == index) {
                const auto& key = graph_.nodes()[group.nodes[0]];
                const auto& value = graph_.nodes()[group.nodes[1]];
                const std::array bindings{view(key.inputs()[0]), view(value.inputs()[0]), view(key.inputs()[1]),
                                          view(value.inputs()[1]), view(key.inputs()[2])};
                group.program->run(bindings.data(), static_cast<int>(bindings.size()),
                                   require(buffer_view(key.outputs()[0])).data);
            }
        } else if (projection_nodes_[index] == SIZE_MAX) {
            node.prepared->run_into(node.inputs(), outputs);
        } else {
            auto& group = projections_[projection_nodes_[index]];
            if (group.nodes.front() == index) {
                if (group.packed) {
                    const std::array bindings{view(node.inputs()[0]), view(group.weights->values),
                                              view(group.weights->scales)};
                    group.program->run(bindings.data(), 3, require(buffer_view(group.output)).data);
                } else {
                    const std::array bindings{view(node.inputs()[0]), view(group.weights->values)};
                    group.program->run(bindings.data(), 2, require(buffer_view(group.output)).data);
                }
            }
        }
    }
    auto warm_projections() -> void {
        const kidi::cuda::BindingScope bindings(dynamic_bindings_.data(), dynamic_bindings_.size());
        for (const auto& group : projections_) run_node(group.nodes.front());
    }
    auto execute_nodes() -> void {
        const kidi::cuda::BindingScope bindings(dynamic_bindings_.data(), dynamic_bindings_.size());
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        if (!resources_->profiles.empty()) check_cuda(cudaStreamIsCapturing(resources_->stream, &status));
        const auto flags = status == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault;
        for (std::size_t index = 0; index < graph_.nodes().size(); ++index) {
            if (!resources_->profiles.empty())
                check_cuda(cudaEventRecordWithFlags(resources_->profiles[index].first, resources_->stream, flags));
            run_node(index);
            if (!resources_->profiles.empty())
                check_cuda(cudaEventRecordWithFlags(resources_->profiles[index].second, resources_->stream, flags));
        }
    }
    // Captures independent branches (e.g. parallel Q/K/V blends, convolutions, L2 clips, KV scatters) across
    // multiple worker streams so the resulting cudaGraph_t executes concurrent small kernels in hardware.
    auto capture_nodes_parallel() -> void {
        constexpr int WORKERS = 8;
        struct OpStep {
            std::size_t node_index;
            std::vector<const void*> reads, writes;
            std::vector<std::size_t> preds;
            int stream = 0;
            bool needs_event = false;
        };
        const int shared_workspace_tag = 0;
        const void* shared_workspace_key = &shared_workspace_tag;
        const auto add_unique = [](std::vector<const void*>& list, const void* key) {
            if (key && std::ranges::find(list, key) == list.end()) list.push_back(key);
        };
        std::vector<OpStep> steps;
        steps.reserve(graph_.nodes().size());
        for (std::size_t index = 0; index < graph_.nodes().size(); ++index) {
            const auto& node = graph_.nodes()[index];
            if (scatter_nodes_[index] != SIZE_MAX) {
                const auto& group = scatter_groups_[scatter_nodes_[index]];
                if (group.nodes.front() != index) continue;
                OpStep step{.node_index = index};
                for (const auto member : group.nodes) {
                    const auto& n = graph_.nodes()[member];
                    for (const auto& in : n.inputs()) add_unique(step.reads, in.storage_identity());
                    for (const auto& out : n.outputs()) add_unique(step.writes, out.storage_identity());
                    if (!n.inputs().empty()) add_unique(step.writes, n.inputs()[0].storage_identity());
                }
                steps.push_back(std::move(step));
                continue;
            }
            if (projection_nodes_[index] != SIZE_MAX) {
                const auto& group = projections_[projection_nodes_[index]];
                if (group.nodes.front() != index) continue;
                OpStep step{.node_index = index};
                add_unique(step.reads, node.inputs()[0].storage_identity());
                add_unique(step.writes, group.output.storage_identity());
                for (const auto member : group.nodes)
                    for (const auto& out : graph_.nodes()[member].outputs())
                        add_unique(step.writes, out.storage_identity());
                if (!group.packed) add_unique(step.writes, shared_workspace_key);
                steps.push_back(std::move(step));
                continue;
            }
            OpStep step{.node_index = index};
            for (const auto& in : node.inputs()) add_unique(step.reads, in.storage_identity());
            for (const auto& out : node.outputs()) add_unique(step.writes, out.storage_identity());
            if (node.operation == Operation::GREEDY_TOKEN && selection_.defined())
                add_unique(step.writes, selection_.storage_identity());
            for (const auto operand : updated_operands(node))
                if (operand < node.inputs().size()) add_unique(step.writes, node.inputs()[operand].storage_identity());
            const auto op = node.operation;
            const auto rows = (!node.inputs().empty() && node.inputs()[0].dimensions() > 0 && node.inputs()[0].size(-1))
                                  ? node.inputs()[0].numel() / node.inputs()[0].size(-1)
                                  : std::size_t{0};
            const bool uses_shared_workspace =
                op == Operation::EXPERT_LINEAR || op == Operation::RELATIVE_ATTENTION || op == Operation::LINEAR ||
                op == Operation::MATMUL || op == Operation::GREEDY_TOKEN || op == Operation::GATED_DELTA_RULE ||
                ((op == Operation::PACKED_LINEAR || op == Operation::QUANTIZED_LINEAR) && rows > 4 &&
                 node.inputs()[0].size(-1) % 64 == 0);
            if (uses_shared_workspace) add_unique(step.writes, shared_workspace_key);
            const bool has_program_scratch =
                op == Operation::QUANTIZED_LINEAR || op == Operation::CONV1D || op == Operation::SNAKE_CONV1D ||
                op == Operation::SNAKE_QUANTIZED_LINEAR || op == Operation::ATTENTION ||
                op == Operation::DIFFUSION_UPDATE || op == Operation::GREEDY_TOKEN ||
                (op == Operation::PACKED_LINEAR && !node.outputs().empty() &&
                 node.outputs()[0].dtype() != tensor::DType::BF16);
            if (has_program_scratch) add_unique(step.writes, node.prepared.get());
            steps.push_back(std::move(step));
        }

        // Compute RAW, WAR, and WAW dependencies and schedule onto WORKERS streams.
        std::unordered_map<const void*, std::size_t> last_writer;
        std::unordered_map<const void*, std::vector<std::size_t>> last_readers;
        std::array<std::int64_t, WORKERS> stream_last;
        stream_last.fill(-1);
        std::vector<int> depth(steps.size(), 0);
        for (std::size_t i = 0; i < steps.size(); ++i) {
            auto& step = steps[i];
            const auto add_pred = [&](std::size_t p) {
                if (std::ranges::find(step.preds, p) == step.preds.end()) step.preds.push_back(p);
            };
            for (const auto* key : step.reads) {
                if (const auto it = last_writer.find(key); it != last_writer.end()) add_pred(it->second);
            }
            for (const auto* key : step.writes) {
                if (const auto it = last_writer.find(key); it != last_writer.end()) add_pred(it->second);
                if (const auto it = last_readers.find(key); it != last_readers.end())
                    for (const auto reader : it->second) add_pred(reader);
            }
            int d = 0;
            for (const auto p : step.preds) d = std::max(d, depth[p] + 1);
            depth[i] = d;

            // Prefer continuing directly on the deepest ready predecessor's stream (0 cross-stream sync);
            // otherwise pick the least-recently-used stream to run sibling branches concurrently.
            int chosen = -1, best_depth = -1;
            for (const auto p : step.preds) {
                const int ps = steps[p].stream;
                if (stream_last[ps] == static_cast<std::int64_t>(p) && depth[p] > best_depth) {
                    best_depth = depth[p];
                    chosen = ps;
                }
            }
            if (chosen < 0) {
                chosen = 0;
                for (int w = 1; w < WORKERS; ++w)
                    if (stream_last[w] < stream_last[chosen]) chosen = w;
            }
            step.stream = chosen;
            stream_last[chosen] = static_cast<std::int64_t>(i);
            for (const auto p : step.preds)
                if (steps[p].stream != chosen) steps[p].needs_event = true;

            for (const auto* key : step.reads) last_readers[key].push_back(i);
            for (const auto* key : step.writes) {
                last_writer[key] = i;
                last_readers.erase(key);
            }
        }

        // Only create worker streams that were actually assigned at least one op.
        int active_workers = 1;
        for (const auto& s : steps) active_workers = std::max(active_workers, s.stream + 1);
        if (active_workers == 1) {
            execute_nodes();
            return;
        }

        std::array<cudaStream_t, WORKERS> streams{};
        streams[0] = resources_->stream;
        std::vector<cudaEvent_t> op_events(steps.size(), nullptr);
        cudaEvent_t fork_event = nullptr;
        std::array<cudaEvent_t, WORKERS> join_events{};
        const auto cleanup = [&] {
            if (fork_event) cudaEventDestroy(fork_event);
            for (int w = 1; w < active_workers; ++w)
                if (join_events[w]) cudaEventDestroy(join_events[w]);
            for (auto& ev : op_events)
                if (ev) cudaEventDestroy(ev);
            for (int w = 1; w < active_workers; ++w)
                if (streams[w]) cudaStreamDestroy(streams[w]);
        };
        try {
            check_cuda(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
            for (int w = 1; w < active_workers; ++w) {
                check_cuda(cudaStreamCreateWithFlags(&streams[w], cudaStreamNonBlocking));
                check_cuda(cudaEventCreateWithFlags(&join_events[w], cudaEventDisableTiming));
            }
            for (std::size_t i = 0; i < steps.size(); ++i)
                if (steps[i].needs_event) check_cuda(cudaEventCreateWithFlags(&op_events[i], cudaEventDisableTiming));

            check_cuda(cudaEventRecord(fork_event, streams[0]));
            for (int w = 1; w < active_workers; ++w) check_cuda(cudaStreamWaitEvent(streams[w], fork_event, 0));

            const kidi::cuda::BindingScope bindings(dynamic_bindings_.data(), dynamic_bindings_.size());
            std::array<std::array<std::int64_t, WORKERS>, WORKERS> synced{};
            for (auto& row : synced) row.fill(-1);
            std::vector<std::array<std::int64_t, WORKERS>> op_clock(steps.size());
            for (std::size_t i = 0; i < steps.size(); ++i) {
                const auto& step = steps[i];
                const int w = step.stream;
                for (const auto p : step.preds) {
                    const int ps = steps[p].stream;
                    if (ps != w && static_cast<std::int64_t>(p) > synced[w][ps]) {
                        check_cuda(cudaStreamWaitEvent(streams[w], op_events[p], 0));
                        for (int k = 0; k < active_workers; ++k)
                            if (k != w) synced[w][k] = std::max(synced[w][k], op_clock[p][k]);
                    }
                }
                const kidi::cuda::StreamScope scope(streams[w]);
                run_node(step.node_index);
                synced[w][w] = static_cast<std::int64_t>(i);
                op_clock[i] = synced[w];
                if (step.needs_event) check_cuda(cudaEventRecord(op_events[i], streams[w]));
            }
            for (int w = 1; w < active_workers; ++w) {
                check_cuda(cudaEventRecord(join_events[w], streams[w]));
                check_cuda(cudaStreamWaitEvent(streams[0], join_events[w], 0));
            }
        } catch (...) {
            cleanup();
            throw;
        }
        cleanup();
    }
    Device device_;
    graph::Graph graph_;
    std::vector<std::shared_ptr<CudaGraphInput>> bindings_;
    std::vector<std::size_t> mutated_;
    std::vector<std::size_t> direct_slots_;
    std::vector<void*> latest_bindings_;
    std::vector<kidi::cuda::TensorBinding> dynamic_bindings_;
    std::vector<Tensor> exports_;
    std::vector<void*> destinations_;
    std::vector<const void*> sources_;
    std::vector<std::size_t> sizes_;
    std::vector<ProjectionGroup> projections_;
    std::vector<std::size_t> projection_nodes_;
    std::vector<ScatterGroup> scatter_groups_;
    std::vector<std::size_t> scatter_nodes_;
    Tensor selection_;
    Tensor binding_table_;
    std::string key_;
    bool profiled_ = false;
    std::size_t next_binding_ = 0;
    std::unique_ptr<CudaGraphResources> resources_;
};

class CudaCompiler final : public graph::Compiler {
public:
    explicit CudaCompiler(Device device) : device_(device) {}
    auto name() const -> std::string_view override { return "cuda-graph"; }
    auto captures_prefill() const -> bool override { return false; }
    auto compile(const graph::Graph& source, std::string_view key) -> std::unique_ptr<graph::Executable> override {
        if (source.nodes().empty() || key.starts_with("prefill:") ||
            std::ranges::any_of(source.inputs(), [&](const auto& input) { return input.device() != device_; }))
            return nullptr;
        std::erase_if(projection_weights_, [](const auto& entry) { return entry.second.expired(); });
        for (std::size_t index = 0; index < source.nodes().size(); ++index) {
            const auto& node = source.nodes()[index];
            if (node.mode == graph::Mode::IN_PLACE &&
                (node.operation != Operation::SCATTER ||
                 node.sources[node.input_count].kind != graph::Source::Kind::INPUT))
                return nullptr;
            if (node.operation == Operation::GREEDY_TOKEN && index + 1 != source.nodes().size()) return nullptr;
        }
        for (const auto& output : source.outputs())
            if (output.device() != device_ &&
                (output.device() != Device::cpu() || source.nodes().back().operation != Operation::GREEDY_TOKEN ||
                 output.storage_identity() != source.nodes().back().outputs()[0].storage_identity()))
                return nullptr;
        std::erase_if(inputs_, [](const auto& entry) { return entry.second.expired(); });
        std::vector<std::shared_ptr<CudaGraphInput>> bindings;
        for (std::size_t index = 0; index < source.inputs().size(); ++index) {
            const auto& input = source.inputs()[index];
            // `updated`: an operation writes this input as a side effect, so the write must reach the caller's tensor.
            bool direct = false, supported = true, updated = false;
            bool position = input.dtype() == tensor::DType::I32 && input.numel() == 1, position_used = false;
            for (const auto& node : source.nodes()) {
                if (node.mode == graph::Mode::IN_PLACE && node.sources[node.input_count].index == index) direct = true;
                // Pointer tables are read, not written, so only real state operands need the caller's tensor.
                if (input.dtype() != tensor::DType::U64)
                    for (const auto operand : updated_operands(node))
                        if (operand < node.input_count && node.sources[operand].kind == graph::Source::Kind::INPUT &&
                            node.sources[operand].index == index)
                            direct = updated = true;
                for (std::size_t operand = 0; operand < node.input_count; ++operand) {
                    const auto& origin = node.sources[operand];
                    if (origin.kind != graph::Source::Kind::INPUT || origin.index != index) continue;
                    if (position) {
                        position_used = true;
                        if (!((node.operation == Operation::QUANTIZE_CACHE && operand == 1) ||
                              (node.operation == Operation::SCATTER && operand == 2) ||
                              (node.operation == Operation::SCATTER_KV && operand == 4) ||
                              (node.operation == Operation::ATTENTION && operand == 3 &&
                               node.inputs()[0].size(1) == 1)))
                            position = false;
                    }
                    const bool recurrent = (node.operation == Operation::CAUSAL_CONVOLUTION && operand == 2) ||
                                           (node.operation == Operation::GATED_DELTA_RULE && operand == 5) ||
                                           (node.operation == Operation::NGRAM_LOOKUP && operand == 1);
                    if ((!recurrent && node.operation != Operation::SCATTER && node.operation != Operation::SCATTER_KV &&
                         node.operation != Operation::ATTENTION && node.operation != Operation::RELATIVE_ATTENTION &&
                         node.operation != Operation::SHORT_CONVOLUTION &&
                         node.operation != Operation::QUANTIZE_CACHE) ||
                        (node.operation == Operation::ATTENTION && node.inputs()[0].size(1) != 1) ||
                        (node.operation == Operation::SHORT_CONVOLUTION && operand != 1))
                        supported = false;
                }
            }
            const bool exported = std::ranges::any_of(source.outputs(), [&](const auto& output) {
                return output.storage_identity() == input.storage_identity();
            });
            if (updated && (!supported || exported)) return nullptr;
            if ((direct || (position && position_used)) && supported && !exported) {
                auto binding = std::make_shared<CudaGraphInput>();
                binding->value = input;
                binding->direct = true;
                bindings.push_back(std::move(binding));
                continue;
            }
            auto layout =
                std::tuple{index, input.dtype(), std::vector<std::int64_t>(input.shape().begin(), input.shape().end())};
            auto& cached = inputs_[layout];
            auto binding = cached.lock();
            if (!binding) {
                binding = std::make_shared<CudaGraphInput>();
                binding->value =
                    require(Tensor::empty({input.shape().begin(), input.shape().end()}, input.dtype(), device_));
                cached = binding;
            }
            bindings.push_back(std::move(binding));
        }
        auto executable = std::make_unique<CudaExecutable>(source, device_, std::move(bindings), std::string(key),
                                                           projection_weights_);
        // Parsed by benchmarks/cuda/compare_gemma.py.
        if (ops::profile_options().log_graph_captures) {
            const auto timestamp = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch())
                                       .count();
            std::cerr << "kidi_cuda_graph|key=" << key << "|nodes=" << source.nodes().size()
                      << "|projection_groups=" << executable->projection_groups()
                      << "|scatter_groups=" << executable->scatter_groups()
                      << "|capture=completed|steady_ns=" << timestamp
                      << "|direct_inputs=" << executable->direct_inputs() << '\n';
        }
        return executable;
    }

private:
    Device device_;
    ProjectionCache projection_weights_;
    using Layout = std::tuple<std::size_t, tensor::DType, std::vector<std::int64_t>>;
    std::map<Layout, std::weak_ptr<CudaGraphInput>> inputs_;
};

class CudaBackend final : public OperatorBackend {
public:
    explicit CudaBackend(Device device) : device_(device), compiler_(std::make_shared<CudaCompiler>(device)) {
        kidi::cuda::set_vq_codebooks(::ynn::vq3d_codebook(), ::ynn::vq4d_codebook());
    }
    auto supports_replay() const noexcept -> bool override { return true; }
    auto graph_compiler() -> std::shared_ptr<graph::Compiler> override { return compiler_; }
    auto device_address(const Tensor& tensor) const noexcept -> std::uint64_t override {
        const auto view = buffer_view(tensor);
        return view ? static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(view->data)) : 0;
    }
    auto stage_inputs(std::span<const Tensor> inputs, Device device) -> std::vector<Tensor> override {
        if (device != device_)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "CUDA staging destination belongs to a different device"});
        const CudaDeviceScope selected(device_);
        std::vector<Tensor> staged;
        std::vector<std::size_t> offsets(inputs.size());
        staged.reserve(inputs.size());
        std::size_t bytes = 0;
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            const auto& input = inputs[index];
            if (!input.defined() || !input.is_contiguous())
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "CUDA staging requires defined contiguous tensors"});
            if (input.device() != Device::cpu()) {
                staged.push_back(require(input.to(device_)));
                continue;
            }
            offsets[index] = bytes;
            bytes += (input.nbytes() + 15) / 16 * 16;
            staged.push_back(staging_.acquire(input.shape(), input.dtype(), device_));
        }
        if (!bytes) return staged;
        std::size_t selected_index = SIZE_MAX;
        for (std::size_t index = 0; index < uploads_.size(); ++index) {
            const auto status = cudaEventQuery(uploads_[index]->ready);
            if (status == cudaErrorNotReady) continue;
            check_cuda(status);
            if (selected_index == SIZE_MAX || uploads_[index]->capacity > uploads_[selected_index]->capacity)
                selected_index = index;
            if (uploads_[index]->capacity >= bytes) {
                selected_index = index;
                break;
            }
        }
        if (selected_index == SIZE_MAX) {
            if (uploads_.size() < 256) {
                auto created = std::make_unique<CudaUpload>();
                created->device = device_.index;
                check_cuda(cudaEventCreateWithFlags(&created->ready, cudaEventDisableTiming));
                selected_index = uploads_.size();
                uploads_.push_back(std::move(created));
            } else {
                check_cuda(cudaEventSynchronize(uploads_.front()->ready));
                selected_index = 0;
            }
        }
        auto* upload = uploads_[selected_index].get();
        if (bytes > upload->capacity) {
            if (upload->data) {
                check_cuda(cudaFreeHost(upload->data));
                upload->data = nullptr;
                upload->capacity = 0;
            }
            const auto allocated = std::max<std::size_t>(65536, std::max(std::bit_ceil(bytes), upload->capacity * 2));
            check_cuda(cudaHostAlloc(&upload->data, allocated, cudaHostAllocDefault));
            upload->capacity = allocated;
        }
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            if (inputs[index].device() != Device::cpu() || !inputs[index].nbytes()) continue;
            const auto source = require(inputs[index].host_bytes());
            auto* pinned = static_cast<std::byte*>(upload->data) + offsets[index];
            std::memcpy(pinned, source.data(), source.size());
            check_cuda(cudaMemcpyAsync(require(buffer_view(staged[index])).data, pinned, source.size(),
                                       cudaMemcpyHostToDevice, nullptr));
        }
        check_cuda(cudaEventRecord(upload->ready, nullptr));
        std::rotate(uploads_.begin() + static_cast<std::ptrdiff_t>(selected_index),
                    uploads_.begin() + static_cast<std::ptrdiff_t>(selected_index + 1), uploads_.end());
        return staged;
    }
    auto release_cached_buffers() -> void override {
        staging_.clear();
        outputs_->clear();
        std::erase_if(constants_, [](const auto& entry) { return entry.second.second.owns_unique_storage(); });
    }
    auto activation_dtype(tensor::DType parameters) const noexcept -> tensor::DType override {
        return parameters == tensor::DType::BF16 ? tensor::DType::BF16 : tensor::DType::F32;
    }
    auto prepare(const OperatorSpec& spec, TensorInputs inputs) -> std::unique_ptr<Operator> override {
        if (inputs.size() > kidi::cuda::MAX_INPUTS || spec.attributes.size() > 32)
            throw ops::Failure({ErrorCode::UNSUPPORTED, "CUDA operand or attribute count exceeded"});
        kidi::cuda::Descriptor descriptor;
        descriptor.operation = static_cast<kidi::cuda::Op>(spec.operation);
        descriptor.output.type = static_cast<kidi::cuda::Type>(spec.dtype);
        descriptor.input_count = static_cast<int>(inputs.size());
        descriptor.attribute_count = static_cast<int>(spec.attributes.size());
        descriptor.epsilon = spec.epsilon;
        descriptor.immutable_weights = !spec.dynamic_parameters;
        descriptor.projection_cache = projection_cache_;
        std::copy(spec.attributes.begin(), spec.attributes.end(), descriptor.attributes.begin());
        std::vector<Tensor> constants(inputs.size());
        for (std::size_t index = 0; index < inputs.size(); ++index) {
            descriptor.inputs[index] = view(inputs[index], false);
            if (inputs[index].device() == device_) continue;
            if (inputs[index].device().kind != tensor::DeviceKind::CPU)
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT,
                                    "CUDA operands belong to different devices; transfer parameters explicitly"});
            const auto key =
                std::tuple{inputs[index].storage_identity(), inputs[index].storage_offset(), inputs[index].dtype(),
                           std::vector<std::int64_t>(inputs[index].shape().begin(), inputs[index].shape().end())};
            auto found = constants_.find(key);
            if (found == constants_.end())
                found = constants_.emplace(key, std::pair{inputs[index], require(inputs[index].to(device_))}).first;
            constants[index] = found->second.second;
        }
        try {
            return std::make_unique<CudaOperator>(descriptor, std::move(constants), device_, outputs_);
        } catch (const std::exception& error) {
            throw ops::Failure({ErrorCode::UNSUPPORTED, error.what()});
        }
    }
    auto synchronize() -> void override {
        const CudaDeviceScope selected(device_);
        check_cuda(cudaStreamSynchronize(nullptr));
    }
    auto pack_weight(const Tensor& weight, std::int32_t bits, std::int32_t group_size)
        -> std::optional<std::pair<Tensor, Tensor>> override {
        if (!weight.defined() || weight.dimensions() != 2 || !weight.is_contiguous() ||
            (weight.dtype() != tensor::DType::F16 && weight.dtype() != tensor::DType::BF16 &&
             weight.dtype() != tensor::DType::F32) ||
            (bits != 2 && bits != 4 && bits != 8) || group_size <= 0 || group_size % (8 / bits) ||
            weight.size(1) % group_size || !weight.size(0) || !weight.size(1))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid packed weight dimensions, precision or group size"});
        const CudaDeviceScope selected(device_);
        const auto source = weight.device() == device_ ? weight : require(weight.to(device_));
        const auto rows = static_cast<std::int64_t>(weight.size(0)), width = static_cast<std::int64_t>(weight.size(1));
        auto values = require(Tensor::empty({rows, width / (8 / bits)}, tensor::DType::U8, device_));
        auto scales = require(Tensor::empty({rows, width / group_size}, tensor::DType::F32, device_));
        try {
            if (!kidi::cuda::pack_weight(require(buffer_view(source)).data, static_cast<kidi::cuda::Type>(weight.dtype()),
                                         rows, width, bits, group_size,
                                         static_cast<std::uint8_t*>(require(buffer_view(values)).data),
                                         static_cast<float*>(require(buffer_view(scales)).data), device_.index))
                throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "non-finite weight or quantization scale underflow"});
        } catch (const std::runtime_error& error) {
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, error.what()});
        }
        return std::pair{std::move(values), std::move(scales)};
    }
    auto pack_asymmetric_int4(const Tensor& weight, std::int32_t group)
        -> std::optional<ops::PackedWeight> override {
        if (!weight.defined() || weight.dimensions() != 2 || !weight.is_contiguous() || !weight.size(0) ||
            !weight.size(1) || group <= 0 || group % 2 || weight.size(1) % group ||
            (weight.dtype() != tensor::DType::F32 && weight.dtype() != tensor::DType::BF16 &&
             weight.dtype() != tensor::DType::F16))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid CUDA asymmetric INT4 geometry"});
        const auto source = weight.device() == device_ ? weight : require(weight.to(device_));
        const auto rows = static_cast<std::int64_t>(weight.size(0)), width = static_cast<std::int64_t>(weight.size(1));
        auto values = require(Tensor::empty({rows, width / 2}, tensor::DType::U8, device_));
        auto scales = require(Tensor::empty({rows, width / group}, tensor::DType::U8, device_));
        auto zeros = require(Tensor::empty({rows, width / group}, tensor::DType::U8, device_));
        auto global = require(Tensor::empty({rows, 1}, tensor::DType::F32, device_));
        if (!kidi::cuda::pack_asymmetric_int4(require(buffer_view(source)).data,
                                              static_cast<kidi::cuda::Type>(weight.dtype()), rows, width, group,
                                              static_cast<std::uint8_t*>(require(buffer_view(values)).data),
                                              static_cast<std::uint8_t*>(require(buffer_view(scales)).data),
                                              static_cast<std::uint8_t*>(require(buffer_view(zeros)).data),
                                              static_cast<float*>(require(buffer_view(global)).data), device_.index))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "non-finite asymmetric INT4 weight"});
        return ops::PackedWeight{std::move(values), std::move(scales), std::move(zeros), 4, group, std::move(global)};
    }
    auto pack_nvfp4(const Tensor& weight, float global) -> std::optional<ops::BlockScaledWeight> override {
        if (!weight.defined() || weight.dimensions() != 2 || !weight.is_contiguous() || !weight.size(0) ||
            !weight.size(1) || weight.size(1) % 16 ||
            (weight.dtype() != tensor::DType::F32 && weight.dtype() != tensor::DType::BF16 &&
             weight.dtype() != tensor::DType::F16 && weight.dtype() != tensor::DType::E4M3))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "invalid CUDA NVFP4 geometry"});
        const auto source = weight.device() == device_ ? weight : require(weight.to(device_));
        const auto rows = static_cast<std::int64_t>(weight.size(0)), width = static_cast<std::int64_t>(weight.size(1));
        auto values = require(Tensor::empty({rows, width / 2}, tensor::DType::U8, device_));
        auto scales = require(Tensor::empty({rows, width / 16}, tensor::DType::E4M3, device_));
        auto factor = require(Tensor::from_host({}, std::span<const float>(&global, 1), device_));
        if (!kidi::cuda::pack_nvfp4(require(buffer_view(source)).data, static_cast<kidi::cuda::Type>(weight.dtype()),
                                    rows, width, global, static_cast<std::uint8_t*>(require(buffer_view(values)).data),
                                    static_cast<std::uint8_t*>(require(buffer_view(scales)).data), device_.index))
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "non-finite NVFP4 weight"});
        return ops::BlockScaledWeight{ops::BlockScaledFormat::NVFP4, std::move(values), std::move(scales),
                                      std::move(factor), 16};
    }
    auto copy_slice_(Tensor& destination, const Tensor& source, std::size_t outer, std::size_t source_bytes,
                     std::size_t destination_bytes, std::size_t offset) -> void override {
        if (destination.device() != device_ || source.device() != device_)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "CUDA slice operands belong to different devices"});
        auto* target = static_cast<std::byte*>(require(buffer_view(destination)).data);
        const auto* input = static_cast<const std::byte*>(require(buffer_view(source)).data);
        if (outer * source_bytes > source.nbytes() || outer * destination_bytes > destination.nbytes() ||
            offset > destination_bytes || source_bytes > destination_bytes - offset)
            throw ops::Failure({ErrorCode::INVALID_ARGUMENT, "CUDA slice copy is out of bounds"});
        for (std::size_t index = 0; index < outer; ++index)
            kidi::cuda::copy_device(target + index * destination_bytes + offset, input + index * source_bytes,
                                    source_bytes, device_.index);
    }

private:
    Device device_;
    std::shared_ptr<graph::Compiler> compiler_;
    std::shared_ptr<kidi::cuda::ProjectionCache> projection_cache_ = kidi::cuda::make_projection_cache();
    using ConstantKey = std::tuple<const void*, std::int64_t, tensor::DType, std::vector<std::int64_t>>;
    std::map<ConstantKey, std::pair<Tensor, Tensor>> constants_;
    OutputPool staging_;
    std::shared_ptr<OutputPool> outputs_ = std::make_shared<OutputPool>();
    std::vector<std::unique_ptr<CudaUpload>> uploads_;
};
} // namespace
} // namespace kidi::cuda

auto kidi::runtime::cuda_operators(tensor::Device device) -> std::unique_ptr<OperatorBackend> {
    return std::make_unique<cuda::CudaBackend>(device);
}