#pragma once

#include "kidi/runtime/operator.h"

namespace kidi::runtime {

// Eager accelerator operators share OperatorBackend; QNN currently supports graph execution only.
auto accelerator_operators(tensor::Device device) -> Result<std::unique_ptr<OperatorBackend>>;

} // namespace kidi::runtime
