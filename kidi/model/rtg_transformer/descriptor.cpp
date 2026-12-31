#include "kidi/model/registry.h"
#include "kidi/model/rtg_transformer/model.h"

namespace kidi::model {
namespace {

const std::array DESCRIPTORS{
    Descriptor{"rtg_transformer_nmt", TRANSLATION_TASKS, ModelKind::SEQ2SEQ_LM, TransformerImpl::validate_config,
               construct_model<Transformer, TransformerImpl::create>},
};

} // namespace

auto rtg_transformer_descriptors() -> std::span<const Descriptor> { return DESCRIPTORS; }

} // namespace kidi::model
