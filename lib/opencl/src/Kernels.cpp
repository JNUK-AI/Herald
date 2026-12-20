// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / OCL-002.
#include "opencl/Kernels.hpp"

#include "EmbeddedKernels.hpp"

namespace OpenCL {

std::string_view embeddedKernelSource() noexcept
{
    return Detail::embeddedKernelSourceLiteral;
}

} // namespace OpenCL
