#include "kidi/model/registry.h"
#include "kidi/model/rtg_transformer/model.h"

namespace kidi::model {
namespace {

constexpr std::array DESCRIPTORS{
    Descriptor{
        .type = "rtg_transformer_nmt",
        .tasks = TRANSLATION_TASKS,
        .kind = ModelKind::SEQ2SEQ_LM,
        .validate_config = TransformerImpl::validate_config,
        .create = construct_model<Transformer, TransformerImpl::create>,
        .parameter_dtype = TransformerImpl::checkpoint_dtype,
    },
};

} // namespace

auto rtg_transformer_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
