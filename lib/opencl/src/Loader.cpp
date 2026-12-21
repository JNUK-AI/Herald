// REQ-007, REQ-008, REQ-010, REQ-011 / OCL-001, OCL-003.
#include "opencl/Loader.hpp"

#include <cstring>
#include <dlfcn.h>
#include <string>
#include <utility>

namespace OpenCL {

namespace {

    /// @brief Resolves one OpenCL symbol from `handle` into a typed function pointer without `-Wpedantic` warnings.
    /// @tparam Fn Function-pointer type.
    /// @param[in] handle Shared-library handle returned by `dlopen`.
    /// @param[in] name Exact exported symbol name.
    /// @param[out] out Destination function pointer.
    /// @return `true` if symbol resolved non-null, otherwise `false`.
    /// @throws None (noexcept).
    template <typename Fn>
    [[nodiscard]] bool resolveSymbol(void* handle, const char* name, Fn& out) noexcept
    {
        void* sym = ::dlsym(handle, name);
        if (!sym)
            return false;
        static_assert(sizeof(Fn) == sizeof(void*));
        std::memcpy(&out, &sym, sizeof(Fn));
        return true;
    }

    /// @brief Resolves all 25 required OpenCL 1.2 entry points into `api`.
    /// @param[in] handle Shared-library handle returned by `dlopen`.
    /// @param[out] api Table to populate.
    /// @return `true` if every required symbol resolved, otherwise `false`.
    /// @throws None (noexcept).
    [[nodiscard]] bool resolveApiTable(void* handle, ApiTable& api) noexcept
    {
        return resolveSymbol(handle, "clGetPlatformIDs", api.getPlatformIDs)
            && resolveSymbol(handle, "clGetPlatformInfo", api.getPlatformInfo)
            && resolveSymbol(handle, "clGetDeviceIDs", api.getDeviceIDs)
            && resolveSymbol(handle, "clGetDeviceInfo", api.getDeviceInfo)
            && resolveSymbol(handle, "clCreateContext", api.createContext)
            && resolveSymbol(handle, "clReleaseContext", api.releaseContext)
            && resolveSymbol(handle, "clCreateCommandQueue", api.createCommandQueue)
            && resolveSymbol(handle, "clReleaseCommandQueue", api.releaseCommandQueue)
            && resolveSymbol(handle, "clFlush", api.flush)
            && resolveSymbol(handle, "clFinish", api.finish)
            && resolveSymbol(handle, "clCreateBuffer", api.createBuffer)
            && resolveSymbol(handle, "clReleaseMemObject", api.releaseMemObject)
            && resolveSymbol(handle, "clEnqueueReadBuffer", api.enqueueReadBuffer)
            && resolveSymbol(handle, "clEnqueueWriteBuffer", api.enqueueWriteBuffer)
            && resolveSymbol(handle, "clEnqueueCopyBuffer", api.enqueueCopyBuffer)
            && resolveSymbol(handle, "clEnqueueMapBuffer", api.enqueueMapBuffer)
            && resolveSymbol(handle, "clEnqueueUnmapMemObject", api.enqueueUnmapMemObject)
            && resolveSymbol(handle, "clCreateProgramWithSource", api.createProgramWithSource)
            && resolveSymbol(handle, "clBuildProgram", api.buildProgram)
            && resolveSymbol(handle, "clGetProgramBuildInfo", api.getProgramBuildInfo)
            && resolveSymbol(handle, "clReleaseProgram", api.releaseProgram)
            && resolveSymbol(handle, "clCreateKernel", api.createKernel)
            && resolveSymbol(handle, "clReleaseKernel", api.releaseKernel)
            && resolveSymbol(handle, "clSetKernelArg", api.setKernelArg)
            && resolveSymbol(handle, "clEnqueueNDRangeKernel", api.enqueueNDRangeKernel);
    }

} // namespace

std::expected<Library, Compute::ErrorCode> Library::load(std::string_view customPath)
{
    void* handle = nullptr;
    if (!customPath.empty()) {
        std::string pathStr(customPath);
        handle = ::dlopen(pathStr.c_str(), RTLD_LAZY | RTLD_LOCAL);
    } else {
        handle = ::dlopen("libOpenCL.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!handle)
            handle = ::dlopen("libOpenCL.so", RTLD_LAZY | RTLD_LOCAL);
    }

    if (!handle)
        return std::unexpected(Compute::ErrorCode::NotSupported);

    ApiTable api { };
    if (!resolveApiTable(handle, api)) {
        ::dlclose(handle);
        return std::unexpected(Compute::ErrorCode::NotSupported);
    }

    return Library(handle, api);
}

Library::~Library() noexcept
{
    if (m_handle)
        ::dlclose(m_handle);
}

Library::Library(Library&& other) noexcept
    : m_handle(std::exchange(other.m_handle, nullptr))
    , m_api(std::exchange(other.m_api, ApiTable { }))
{
}

Library& Library::operator=(Library&& other) noexcept
{
    if (this != &other) {
        if (m_handle)
            ::dlclose(m_handle);
        m_handle = std::exchange(other.m_handle, nullptr);
        m_api = std::exchange(other.m_api, ApiTable { });
    }
    return *this;
}

} // namespace OpenCL
