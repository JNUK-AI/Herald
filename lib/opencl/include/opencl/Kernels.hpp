#pragma once

#include <string_view>

namespace OpenCL {

/// @brief Returns the embedded OpenCL C 1.2 kernel source implementing all 10 HAL ops (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details Uses strictly OpenCL 1.2 C99 core features (no extensions, no fp16 pragma, no subgroups)
///          so kernels compile cleanly across AMD `gfx1200`, Polaris, NVIDIA Kepler, and NVIDIA Maxwell.
/// @return Null-terminated string view of the OpenCL C 1.2 program source.
/// @throws None (noexcept).
[[nodiscard]] std::string_view embeddedKernelSource() noexcept;

} // namespace OpenCL
