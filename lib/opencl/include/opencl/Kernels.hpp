#pragma once

#include <string_view>

namespace OpenCL {

/// @brief Returns the embedded OpenCL C 1.2 kernel source implementing all 46 GPU compute kernels (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details Generated at build time from `lib/opencl/src/Kernels.cl` and uses strictly OpenCL C 1.2 core features
///          (no vendor extensions, no `cl_khr_fp16` pragma, no subgroups, all `__local` arrays at outermost kernel scope)
///          so kernels compile cleanly across AMD `gfx1200`, Polaris, NVIDIA Kepler, and NVIDIA Maxwell. Covers core
///          `Compute::Backend` HAL primitives, fused decode ops, batched prefill GEMM/layer ops, on-device argmax/filtering,
///          and Split-K FlashDecoding.
/// @return Null-terminated string view of the OpenCL C 1.2 program source.
/// @throws None (noexcept).
[[nodiscard]] std::string_view embeddedKernelSource() noexcept;

} // namespace OpenCL
