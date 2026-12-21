#pragma once

#include "compute/Backend.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string_view>

/// @brief Reusable, zero-SDK `dlopen` OpenCL 1.2/3.0 compute backend (`REQ-007`, `REQ-008`, `REQ-010`, `REQ-011`).
/// @details Declares ABI-compatible OpenCL 1.2 C types and loads `libOpenCL.so.1` / `libOpenCL.so`
///          at runtime via POSIX.1-2024 `dlopen`/`dlsym` (`OCL-001`). Portable across AMD `gfx1200`,
///          Polaris, NVIDIA Kepler, and NVIDIA Maxwell without link-time SDK dependencies.
namespace OpenCL {

/// @brief OpenCL signed 32-bit status code (`cl_int`).
using ClInt = std::int32_t;
/// @brief OpenCL unsigned 32-bit integer (`cl_uint`).
using ClUInt = std::uint32_t;
/// @brief OpenCL unsigned 64-bit integer (`cl_ulong`).
using ClULong = std::uint64_t;
/// @brief OpenCL boolean flag (`cl_bool`).
using ClBool = ClUInt;
/// @brief OpenCL bitfield type (`cl_bitfield`).
using ClBitfield = ClULong;
/// @brief OpenCL device type bitmask (`cl_device_type`).
using ClDeviceType = ClBitfield;
/// @brief OpenCL memory flags bitmask (`cl_mem_flags`).
using ClMemFlags = ClBitfield;
/// @brief OpenCL buffer map flags bitmask (`cl_map_flags`).
using ClMapFlags = ClBitfield;
/// @brief OpenCL command-queue properties bitmask (`cl_command_queue_properties`).
using ClQueueProperties = ClBitfield;
/// @brief OpenCL platform info enum (`cl_platform_info`).
using ClPlatformInfo = ClUInt;
/// @brief OpenCL device info enum (`cl_device_info`).
using ClDeviceInfo = ClUInt;
/// @brief OpenCL program build info enum (`cl_program_build_info`).
using ClProgramBuildInfo = ClUInt;
/// @brief OpenCL context properties word (`cl_context_properties`).
using ClContextProperties = std::intptr_t;

/// @brief Opaque OpenCL platform handle (`cl_platform_id`).
using ClPlatformId = struct _cl_platform_id*;
/// @brief Opaque OpenCL device handle (`cl_device_id`).
using ClDeviceId = struct _cl_device_id*;
/// @brief Opaque OpenCL context handle (`cl_context`).
using ClContext = struct _cl_context*;
/// @brief Opaque OpenCL command queue handle (`cl_command_queue`).
using ClCommandQueue = struct _cl_command_queue*;
/// @brief Opaque OpenCL memory object handle (`cl_mem`).
using ClMem = struct _cl_mem*;
/// @brief Opaque OpenCL program handle (`cl_program`).
using ClProgram = struct _cl_program*;
/// @brief Opaque OpenCL kernel handle (`cl_kernel`).
using ClKernel = struct _cl_kernel*;
/// @brief Opaque OpenCL event handle (`cl_event`).
using ClEvent = struct _cl_event*;

/// @brief OpenCL success status code (`CL_SUCCESS`).
inline constexpr ClInt clSuccess { 0 };
/// @brief OpenCL boolean false (`CL_FALSE`).
inline constexpr ClBool clFalse { 0 };
/// @brief OpenCL boolean true (`CL_TRUE`).
inline constexpr ClBool clTrue { 1 };
/// @brief OpenCL GPU device type mask (`CL_DEVICE_TYPE_GPU`).
inline constexpr ClDeviceType clDeviceTypeGpu { 1ULL << 2 };
/// @brief OpenCL all-devices mask (`CL_DEVICE_TYPE_ALL`).
inline constexpr ClDeviceType clDeviceTypeAll { 0xFFFFFFFFULL };
/// @brief OpenCL read/write buffer flag (`CL_MEM_READ_WRITE`).
inline constexpr ClMemFlags clMemReadWrite { 1ULL << 0 };
/// @brief OpenCL host-accessible pinned buffer flag (`CL_MEM_ALLOC_HOST_PTR`).
inline constexpr ClMemFlags clMemAllocHostPtr { 1ULL << 4 };
/// @brief OpenCL map-for-read flag (`CL_MAP_READ`).
inline constexpr ClMapFlags clMapRead { 1ULL << 0 };
/// @brief OpenCL map-for-write flag (`CL_MAP_WRITE`).
inline constexpr ClMapFlags clMapWrite { 1ULL << 1 };
/// @brief OpenCL platform name query constant (`CL_PLATFORM_NAME`).
inline constexpr ClPlatformInfo clPlatformName { 0x0902U };
/// @brief OpenCL device global memory size query constant (`CL_DEVICE_GLOBAL_MEM_SIZE`).
inline constexpr ClDeviceInfo clDeviceGlobalMemSize { 0x101FU };
/// @brief OpenCL device name query constant (`CL_DEVICE_NAME`).
inline constexpr ClDeviceInfo clDeviceName { 0x102BU };
/// @brief OpenCL device vendor query constant (`CL_DEVICE_VENDOR`, `OCL-005`).
inline constexpr ClDeviceInfo clDeviceVendor { 0x102CU };
/// @brief OpenCL program build log query constant (`CL_PROGRAM_BUILD_LOG`).
inline constexpr ClProgramBuildInfo clProgramBuildLog { 0x1183U };

/// @brief Table of OpenCL 1.2 C API function pointers resolved via `dlsym` (`OCL-001`).
struct ApiTable {
    /// @brief Pointer to `clGetPlatformIDs`.
    ClInt (*getPlatformIDs)(ClUInt, ClPlatformId*, ClUInt*) { nullptr };
    /// @brief Pointer to `clGetPlatformInfo`.
    ClInt (*getPlatformInfo)(ClPlatformId, ClPlatformInfo, std::size_t, void*, std::size_t*) { nullptr };
    /// @brief Pointer to `clGetDeviceIDs`.
    ClInt (*getDeviceIDs)(ClPlatformId, ClDeviceType, ClUInt, ClDeviceId*, ClUInt*) { nullptr };
    /// @brief Pointer to `clGetDeviceInfo`.
    ClInt (*getDeviceInfo)(ClDeviceId, ClDeviceInfo, std::size_t, void*, std::size_t*) { nullptr };
    /// @brief Pointer to `clCreateContext`.
    ClContext (*createContext)(const ClContextProperties*, ClUInt, const ClDeviceId*, void (*)(const char*, const void*, std::size_t, void*), void*, ClInt*) { nullptr };
    /// @brief Pointer to `clReleaseContext`.
    ClInt (*releaseContext)(ClContext) { nullptr };
    /// @brief Pointer to `clCreateCommandQueue` (OpenCL 1.2).
    ClCommandQueue (*createCommandQueue)(ClContext, ClDeviceId, ClQueueProperties, ClInt*) { nullptr };
    /// @brief Pointer to `clReleaseCommandQueue`.
    ClInt (*releaseCommandQueue)(ClCommandQueue) { nullptr };
    /// @brief Pointer to `clFlush`.
    ClInt (*flush)(ClCommandQueue) { nullptr };
    /// @brief Pointer to `clFinish`.
    ClInt (*finish)(ClCommandQueue) { nullptr };
    /// @brief Pointer to `clCreateBuffer`.
    ClMem (*createBuffer)(ClContext, ClMemFlags, std::size_t, void*, ClInt*) { nullptr };
    /// @brief Pointer to `clReleaseMemObject`.
    ClInt (*releaseMemObject)(ClMem) { nullptr };
    /// @brief Pointer to `clEnqueueReadBuffer`.
    ClInt (*enqueueReadBuffer)(ClCommandQueue, ClMem, ClBool, std::size_t, std::size_t, void*, ClUInt, const ClEvent*, ClEvent*) { nullptr };
    /// @brief Pointer to `clEnqueueWriteBuffer`.
    ClInt (*enqueueWriteBuffer)(ClCommandQueue, ClMem, ClBool, std::size_t, std::size_t, const void*, ClUInt, const ClEvent*, ClEvent*) { nullptr };
    /// @brief Pointer to `clEnqueueCopyBuffer` (OpenCL 1.2 device-to-device copy).
    ClInt (*enqueueCopyBuffer)(ClCommandQueue, ClMem, ClMem, std::size_t, std::size_t, std::size_t, ClUInt, const ClEvent*, ClEvent*) { nullptr };
    /// @brief Pointer to `clEnqueueMapBuffer` (OpenCL 1.2 host mapping for pinned staging).
    void* (*enqueueMapBuffer)(ClCommandQueue, ClMem, ClBool, ClMapFlags, std::size_t, std::size_t, ClUInt, const ClEvent*, ClEvent*, ClInt*) { nullptr };
    /// @brief Pointer to `clEnqueueUnmapMemObject` (OpenCL 1.2 host unmapping).
    ClInt (*enqueueUnmapMemObject)(ClCommandQueue, ClMem, void*, ClUInt, const ClEvent*, ClEvent*) { nullptr };
    /// @brief Pointer to `clCreateProgramWithSource`.
    ClProgram (*createProgramWithSource)(ClContext, ClUInt, const char**, const std::size_t*, ClInt*) { nullptr };
    /// @brief Pointer to `clBuildProgram`.
    ClInt (*buildProgram)(ClProgram, ClUInt, const ClDeviceId*, const char*, void (*)(ClProgram, void*), void*) { nullptr };
    /// @brief Pointer to `clGetProgramBuildInfo`.
    ClInt (*getProgramBuildInfo)(ClProgram, ClDeviceId, ClProgramBuildInfo, std::size_t, void*, std::size_t*) { nullptr };
    /// @brief Pointer to `clReleaseProgram`.
    ClInt (*releaseProgram)(ClProgram) { nullptr };
    /// @brief Pointer to `clCreateKernel`.
    ClKernel (*createKernel)(ClProgram, const char*, ClInt*) { nullptr };
    /// @brief Pointer to `clReleaseKernel`.
    ClInt (*releaseKernel)(ClKernel) { nullptr };
    /// @brief Pointer to `clSetKernelArg`.
    ClInt (*setKernelArg)(ClKernel, ClUInt, std::size_t, const void*) { nullptr };
    /// @brief Pointer to `clEnqueueNDRangeKernel`.
    ClInt (*enqueueNDRangeKernel)(ClCommandQueue, ClKernel, ClUInt, const std::size_t*, const std::size_t*, const std::size_t*, ClUInt, const ClEvent*, ClEvent*) { nullptr };
};

/// @brief Move-only RAII wrapper around a dynamically loaded OpenCL ICD library (`OCL-001`, `OCL-003`).
/// @details Uses POSIX.1-2024 `dlopen`/`dlsym`/`dlclose` and calls `dlclose` deterministically
///          on destruction (`ClosedReleasesAllInv`).
class Library {
public:
    /// @brief Dynamically loads OpenCL and resolves all 25 OpenCL 1.2 entry points.
    /// @param[in] customPath Optional explicit shared-library path; empty searches `libOpenCL.so.1` and `libOpenCL.so`.
    /// @return Loaded `Library` on success, or `Compute::ErrorCode::NotSupported` if unavailable.
    /// @throws std::bad_alloc if copying `customPath` fails.
    [[nodiscard]] static std::expected<Library, Compute::ErrorCode> load(std::string_view customPath = { });

    /// @brief Closes the dynamic library handle if loaded.
    /// @throws None (noexcept).
    ~Library() noexcept;

    /// @brief Deleted copy constructor (library owns unique `dlopen` handle).
    Library(const Library&) = delete;
    /// @brief Deleted copy assignment operator (library owns unique `dlopen` handle).
    Library& operator=(const Library&) = delete;

    /// @brief Transfers ownership of the loaded library handle and API table.
    /// @param[in,out] other Source handle (left unloaded after move).
    /// @throws None (noexcept).
    Library(Library&& other) noexcept;

    /// @brief Replaces this handle with `other`, closing any previously loaded library.
    /// @param[in,out] other Source handle (left unloaded after move).
    /// @return Reference to `*this`.
    /// @throws None (noexcept).
    Library& operator=(Library&& other) noexcept;

    /// @brief Returns the resolved OpenCL 1.2 API function-pointer table.
    /// @return Const reference to `ApiTable`.
    /// @throws None (noexcept).
    [[nodiscard]] const ApiTable& api() const noexcept { return m_api; }

private:
    /// @brief Constructs a `Library` owning `handle` and `api`.
    /// @param[in] handle Handle returned by `dlopen`.
    /// @param[in] api Resolved OpenCL 1.2 function-pointer table.
    /// @throws None (noexcept).
    Library(void* handle, ApiTable api) noexcept
        : m_handle(handle)
        , m_api(api)
    {
    }

    void* m_handle { nullptr }; ///< Handle returned by `dlopen`, or `nullptr` if closed.
    ApiTable m_api { }; ///< Resolved OpenCL 1.2 entry points.
};

} // namespace OpenCL
