#pragma once

// REQ-019-06, REQ-008, REQ-019-01.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "gguf/Quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace herald::runner {

/// @brief Returns `true` when routed expert quantization supports fused SwiGLU (`REQ-019-06`).
/// @param[in] gateType Gate tensor quantization type.
/// @param[in] upType Up tensor quantization type.
/// @return `true` when `gateType == upType` and matches `Q4_K`, `Q5_K`, `IQ4_XS`, or sub-4-bit `IQ*`.
/// @throws None (noexcept).
/// @satisfies REQ-019-10
[[nodiscard]] inline bool supportsFusedMoeSwiGluTp(gguf::TensorType gateType, gguf::TensorType upType) noexcept
{
    if (gateType != upType) {
        return false;
    }
    return (gateType == gguf::TensorType::Q4_K)
        || (gateType == gguf::TensorType::Q5_K)
        || (gateType == gguf::TensorType::IQ4_XS)
        || (gateType == gguf::TensorType::IQ2_XXS)
        || (gateType == gguf::TensorType::IQ2_XS)
        || (gateType == gguf::TensorType::IQ2_S)
        || (gateType == gguf::TensorType::IQ3_XXS)
        || (gateType == gguf::TensorType::IQ3_S)
        || (gateType == gguf::TensorType::IQ1_M);
}

} // namespace herald::runner
