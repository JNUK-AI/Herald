// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / OCL-001, OCL-002, OCL-003.
#include "opencl/OpenCLBackend.hpp"

#include "opencl/Kernels.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace OpenCL {

namespace {

    /// @brief Overflow-checked multiplication of two `std::size_t` values.
    /// @param[in] lhs First factor.
    /// @param[in] rhs Second factor.
    /// @return Product on success, or `std::nullopt` on overflow.
    /// @throws None (noexcept).
    [[nodiscard]] std::optional<std::size_t> checkedMul(std::size_t lhs, std::size_t rhs) noexcept
    {
        if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs)
            return std::nullopt;
        return lhs * rhs;
    }

    /// @brief Overflow-checked byte count for `count` floats.
    /// @param[in] count Float element count.
    /// @return Byte count, or `std::nullopt` on overflow.
    /// @throws None (noexcept).
    [[nodiscard]] std::optional<std::size_t> floatBytes(std::size_t count) noexcept
    {
        return checkedMul(count, sizeof(float));
    }

    /// @brief Queries a string property from an OpenCL device.
    /// @param[in] api Resolved OpenCL API table.
    /// @param[in] device Target OpenCL device.
    /// @param[in] param Info parameter constant.
    /// @return Device string value, or fallback `"unknown"`.
    /// @throws std::bad_alloc if string allocation fails.
    [[nodiscard]] std::string queryDeviceString(const ApiTable& api, ClDeviceId device, ClDeviceInfo param)
    {
        std::size_t size = 0;
        if (api.getDeviceInfo(device, param, 0, nullptr, &size) != clSuccess || size == 0)
            return "unknown";
        std::string out(size, '\0');
        if (api.getDeviceInfo(device, param, size, out.data(), nullptr) != clSuccess)
            return "unknown";
        while (!out.empty() && out.back() == '\0')
            out.pop_back();
        return out;
    }

    /// @brief Enumerates devices across all OpenCL platforms matching `deviceType`.
    /// @param[in] api Resolved OpenCL API table.
    /// @param[in] deviceType Device mask (`CL_DEVICE_TYPE_GPU` or `CL_DEVICE_TYPE_ALL`).
    /// @return Collected OpenCL device IDs.
    /// @throws std::bad_alloc if vector growth fails.
    [[nodiscard]] std::vector<ClDeviceId> collectDevices(const ApiTable& api, ClDeviceType deviceType)
    {
        std::vector<ClDeviceId> devices;
        ClUInt platformCount = 0;
        if (api.getPlatformIDs(0, nullptr, &platformCount) != clSuccess || platformCount == 0)
            return devices;

        std::vector<ClPlatformId> platforms(platformCount, nullptr);
        if (api.getPlatformIDs(platformCount, platforms.data(), nullptr) != clSuccess)
            return devices;

        for (ClPlatformId platform : platforms) {
            ClUInt count = 0;
            if (api.getDeviceIDs(platform, deviceType, 0, nullptr, &count) != clSuccess || count == 0)
                continue;
            const std::size_t oldSize = devices.size();
            devices.resize(oldSize + count, nullptr);
            if (api.getDeviceIDs(platform, deviceType, count, devices.data() + oldSize, nullptr) != clSuccess)
                devices.resize(oldSize);
        }
        return devices;
    }

    /// @brief Convenience helper setting a single typed kernel argument.
    /// @tparam T Argument type (buffer handle or scalar).
    /// @param[in] api Resolved OpenCL API table.
    /// @param[in] kernel Target kernel handle.
    /// @param[in] index Zero-based argument index.
    /// @param[in] value Value passed to `clSetKernelArg`.
    /// @return `true` if `clSetKernelArg` returned `CL_SUCCESS`.
    /// @throws None (noexcept).
    template <typename T>
    [[nodiscard]] bool setArg(const ApiTable& api, ClKernel kernel, ClUInt index, const T& value) noexcept
    {
        return api.setKernelArg(kernel, index, sizeof(T), &value) == clSuccess;
    }

} // namespace

std::expected<std::unique_ptr<OpenCLBackend>, Compute::ErrorCode> OpenCLBackend::create(
    const DeviceSelection& selection)
{
    auto lib = Library::load(selection.libraryPath);
    if (!lib)
        return std::unexpected(lib.error());

    const auto& api = lib->api();
    std::vector<ClDeviceId> devices;
    if (selection.preferGpu)
        devices = collectDevices(api, clDeviceTypeGpu);
    if (devices.empty())
        devices = collectDevices(api, clDeviceTypeAll);
    if (selection.deviceIndex >= devices.size())
        return std::unexpected(Compute::ErrorCode::NotSupported);

    std::unique_ptr<OpenCLBackend> backend(new OpenCLBackend(std::move(*lib)));
    const auto& bApi = backend->m_lib.api();
    backend->m_device = devices[selection.deviceIndex];

    ClInt err = clSuccess;
    backend->m_context = bApi.createContext(nullptr, 1, &backend->m_device, nullptr, nullptr, &err);
    if (err != clSuccess || !backend->m_context)
        return std::unexpected(Compute::ErrorCode::BackendFailure);

    backend->m_queue = bApi.createCommandQueue(backend->m_context, backend->m_device, 0, &err);
    if (err != clSuccess || !backend->m_queue)
        return std::unexpected(Compute::ErrorCode::BackendFailure);

    const std::string_view src = embeddedKernelSource();
    const char* srcPtr = src.data();
    const std::size_t srcLen = src.size();
    backend->m_program = bApi.createProgramWithSource(backend->m_context, 1, &srcPtr, &srcLen, &err);
    if (err != clSuccess || !backend->m_program)
        return std::unexpected(Compute::ErrorCode::BackendFailure);

    const ClInt buildErr = bApi.buildProgram(
        backend->m_program,
        1,
        &backend->m_device,
        "-cl-mad-enable -cl-no-signed-zeros",
        nullptr,
        nullptr);
    std::size_t logSize = 0;
    if (bApi.getProgramBuildInfo(backend->m_program, backend->m_device, clProgramBuildLog, 0, nullptr, &logSize) == clSuccess
        && logSize > 0) {
        backend->m_buildLog.resize(logSize, '\0');
        (void)bApi.getProgramBuildInfo(
            backend->m_program,
            backend->m_device,
            clProgramBuildLog,
            logSize,
            backend->m_buildLog.data(),
            nullptr);
        while (!backend->m_buildLog.empty() && backend->m_buildLog.back() == '\0')
            backend->m_buildLog.pop_back();
    }
    if (buildErr != clSuccess)
        return std::unexpected(Compute::ErrorCode::BackendFailure);

    auto makeKernel = [&](const char* name, ClKernel& out) -> bool {
        ClInt kErr = clSuccess;
        out = bApi.createKernel(backend->m_program, name, &kErr);
        return kErr == clSuccess && out != nullptr;
    };

    if (!makeKernel("herald_add", backend->m_kAdd)
        || !makeKernel("herald_rms_norm", backend->m_kRmsNorm)
        || !makeKernel("herald_silu_mul", backend->m_kSiluMul)
        || !makeKernel("herald_softmax", backend->m_kSoftmax)
        || !makeKernel("herald_rope", backend->m_kRope)
        || !makeKernel("herald_matvec_f32", backend->m_kMatVecF32)
        || !makeKernel("herald_matvec_q4_k", backend->m_kMatVecQ4K)
        || !makeKernel("herald_matvec_q5_k", backend->m_kMatVecQ5K)
        || !makeKernel("herald_matvec_q6_k", backend->m_kMatVecQ6K)
        || !makeKernel("herald_gated_deltanet_step", backend->m_kGatedDeltaNet)
        || !makeKernel("herald_gqa_attention", backend->m_kGqaAttention)
        || !makeKernel("herald_split_interleaved", backend->m_kSplitInterleaved)
        || !makeKernel("herald_head_rms_norm", backend->m_kHeadRmsNorm)
        || !makeKernel("herald_sigmoid_mul", backend->m_kSigmoidMul)
        || !makeKernel("herald_kv_cache_append", backend->m_kKvCacheAppend)
        || !makeKernel("herald_causal_conv1d_silu", backend->m_kCausalConv1dSilu)
        || !makeKernel("herald_deltanet_prepare", backend->m_kDeltaNetPrepare)
        || !makeKernel("herald_gated_rms_norm_silu", backend->m_kGatedRmsNormSilu)
        || !makeKernel("herald_add_rms_norm", backend->m_kAddRmsNorm)
        || !makeKernel("herald_fused_swiglu_q4_k", backend->m_kFusedSwiGluQ4K)
        || !makeKernel("herald_embedding_lookup_f32", backend->m_kEmbF32)
        || !makeKernel("herald_embedding_lookup_q4_k", backend->m_kEmbQ4K)
        || !makeKernel("herald_embedding_lookup_q5_k", backend->m_kEmbQ5K)
        || !makeKernel("herald_embedding_lookup_q6_k", backend->m_kEmbQ6K)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }

    backend->m_info = Compute::BackendInfo {
        .kind = Compute::BackendKind::OpenCL,
        .name = "opencl-1.2-dlopen",
        .deviceName = queryDeviceString(bApi, backend->m_device, clDeviceName)
    };
    return backend;
}

OpenCLBackend::~OpenCLBackend() noexcept
{
    const auto& api = m_lib.api();
    // Drain any asynchronously enqueued kernels before releasing cl_mem handles (OCL-003).
    if (m_queue && api.finish)
        (void)api.finish(m_queue);
    for (const auto& [id, entry] : m_buffers) {
        (void)id;
        if (entry.handle && api.releaseMemObject)
            (void)api.releaseMemObject(entry.handle);
    }
    m_buffers.clear();

    auto relKernel = [&](ClKernel& k) {
        if (k && api.releaseKernel) {
            (void)api.releaseKernel(k);
            k = nullptr;
        }
    };
    relKernel(m_kAdd);
    relKernel(m_kRmsNorm);
    relKernel(m_kSiluMul);
    relKernel(m_kSoftmax);
    relKernel(m_kRope);
    relKernel(m_kMatVecF32);
    relKernel(m_kMatVecQ4K);
    relKernel(m_kMatVecQ5K);
    relKernel(m_kMatVecQ6K);
    relKernel(m_kGatedDeltaNet);
    relKernel(m_kGqaAttention);
    relKernel(m_kSplitInterleaved);
    relKernel(m_kHeadRmsNorm);
    relKernel(m_kSigmoidMul);
    relKernel(m_kKvCacheAppend);
    relKernel(m_kCausalConv1dSilu);
    relKernel(m_kDeltaNetPrepare);
    relKernel(m_kGatedRmsNormSilu);
    relKernel(m_kAddRmsNorm);
    relKernel(m_kFusedSwiGluQ4K);
    relKernel(m_kEmbF32);
    relKernel(m_kEmbQ4K);
    relKernel(m_kEmbQ5K);
    relKernel(m_kEmbQ6K);

    if (m_program && api.releaseProgram)
        (void)api.releaseProgram(m_program);
    if (m_queue && api.releaseCommandQueue)
        (void)api.releaseCommandQueue(m_queue);
    if (m_context && api.releaseContext)
        (void)api.releaseContext(m_context);
}

std::expected<ClMem, Compute::ErrorCode> OpenCLBackend::requireBuffer(
    Compute::BufferId id,
    std::size_t requiredBytes) const noexcept
{
    if (id == Compute::invalidBufferId)
        return std::unexpected(Compute::ErrorCode::InvalidBuffer);
    const auto it = m_buffers.find(id.value);
    if (it == m_buffers.end())
        return std::unexpected(Compute::ErrorCode::InvalidBuffer);
    if (it->second.byteSize < requiredBytes)
        return std::unexpected(Compute::ErrorCode::OutOfBounds);
    return it->second.handle;
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::launch1D(
    ClKernel kernel,
    std::size_t globalWorkSize) const noexcept
{
    const auto& api = m_lib.api();
    const std::size_t global = globalWorkSize;
    // In-order command queue preserves kernel dependency order without a host clFinish() stall.
    if (api.enqueueNDRangeKernel(m_queue, kernel, 1, nullptr, &global, nullptr, 0, nullptr, nullptr) != clSuccess)
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return { };
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::launch1DWithLocal(
    ClKernel kernel,
    std::size_t globalWorkSize,
    std::size_t localWorkSize) const noexcept
{
    const auto& api = m_lib.api();
    const std::size_t global = globalWorkSize;
    const std::size_t local = localWorkSize;
    // In-order command queue preserves kernel dependency order without a host clFinish() stall.
    if (api.enqueueNDRangeKernel(m_queue, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr) != clSuccess)
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return { };
}

std::expected<Compute::BufferId, Compute::ErrorCode> OpenCLBackend::allocate(std::size_t byteSize)
{
    if (byteSize == 0)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    ClInt err = clSuccess;
    ClMem mem = m_lib.api().createBuffer(m_context, clMemReadWrite, byteSize, nullptr, &err);
    if (err != clSuccess || !mem)
        return std::unexpected(Compute::ErrorCode::BackendFailure);

    const std::uint64_t id = m_nextId++;
    m_buffers.emplace(id, BufferEntry { .handle = mem, .byteSize = byteSize });
    return Compute::BufferId { id };
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::free(Compute::BufferId id) noexcept
{
    if (id == Compute::invalidBufferId)
        return std::unexpected(Compute::ErrorCode::InvalidBuffer);
    const auto it = m_buffers.find(id.value);
    if (it == m_buffers.end())
        return std::unexpected(Compute::ErrorCode::InvalidBuffer);
    // Ensure queued kernels finish using this cl_mem before releasing it (OCL-003).
    if (m_queue && m_lib.api().finish)
        (void)m_lib.api().finish(m_queue);
    (void)m_lib.api().releaseMemObject(it->second.handle);
    m_buffers.erase(it);
    return { };
}

std::expected<std::size_t, Compute::ErrorCode> OpenCLBackend::bufferSize(Compute::BufferId id) const noexcept
{
    if (id == Compute::invalidBufferId)
        return std::unexpected(Compute::ErrorCode::InvalidBuffer);
    const auto it = m_buffers.find(id.value);
    if (it == m_buffers.end())
        return std::unexpected(Compute::ErrorCode::InvalidBuffer);
    return it->second.byteSize;
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::upload(
    Compute::BufferId dst,
    std::span<const std::byte> src,
    std::size_t dstOffset) noexcept
{
    const auto it = (dst == Compute::invalidBufferId) ? m_buffers.end() : m_buffers.find(dst.value);
    if (it == m_buffers.end())
        return std::unexpected(Compute::ErrorCode::InvalidBuffer);
    if (dstOffset > it->second.byteSize || src.size() > it->second.byteSize - dstOffset)
        return std::unexpected(Compute::ErrorCode::OutOfBounds);
    if (src.empty())
        return { };
    if (m_lib.api().enqueueWriteBuffer(m_queue, it->second.handle, clTrue, dstOffset, src.size(), src.data(), 0, nullptr, nullptr) != clSuccess)
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return { };
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::download(
    Compute::BufferId src,
    std::span<std::byte> dst,
    std::size_t srcOffset) const noexcept
{
    const auto it = (src == Compute::invalidBufferId) ? m_buffers.end() : m_buffers.find(src.value);
    if (it == m_buffers.end())
        return std::unexpected(Compute::ErrorCode::InvalidBuffer);
    if (srcOffset > it->second.byteSize || dst.size() > it->second.byteSize - srcOffset)
        return std::unexpected(Compute::ErrorCode::OutOfBounds);
    if (dst.empty())
        return { };
    if (m_lib.api().enqueueReadBuffer(m_queue, it->second.handle, clTrue, srcOffset, dst.size(), dst.data(), 0, nullptr, nullptr) != clSuccess)
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return { };
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::add(
    Compute::BufferId dst,
    Compute::BufferId a,
    Compute::BufferId b,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *bytes);
    auto aBuf = requireBuffer(a, *bytes);
    auto bBuf = requireBuffer(b, *bytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!aBuf)
        return std::unexpected(aBuf.error());
    if (!bBuf)
        return std::unexpected(bBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(count);
    if (!setArg(api, m_kAdd, 0, *dBuf) || !setArg(api, m_kAdd, 1, *aBuf) || !setArg(api, m_kAdd, 2, *bBuf) || !setArg(api, m_kAdd, 3, c))
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return launch1D(m_kAdd, count);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::rmsNorm(
    Compute::BufferId dst,
    Compute::BufferId x,
    Compute::BufferId weight,
    std::size_t count,
    float eps) noexcept
{
    if (count == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *bytes);
    auto xBuf = requireBuffer(x, *bytes);
    auto wBuf = requireBuffer(weight, *bytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(count);
    if (!setArg(api, m_kRmsNorm, 0, *dBuf) || !setArg(api, m_kRmsNorm, 1, *xBuf) || !setArg(api, m_kRmsNorm, 2, *wBuf) || !setArg(api, m_kRmsNorm, 3, c) || !setArg(api, m_kRmsNorm, 4, eps))
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return launch1DWithLocal(m_kRmsNorm, 256, 256);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::siluMul(
    Compute::BufferId dst,
    Compute::BufferId gate,
    Compute::BufferId up,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *bytes);
    auto gBuf = requireBuffer(gate, *bytes);
    auto uBuf = requireBuffer(up, *bytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!gBuf)
        return std::unexpected(gBuf.error());
    if (!uBuf)
        return std::unexpected(uBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(count);
    if (!setArg(api, m_kSiluMul, 0, *dBuf) || !setArg(api, m_kSiluMul, 1, *gBuf) || !setArg(api, m_kSiluMul, 2, *uBuf) || !setArg(api, m_kSiluMul, 3, c))
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return launch1D(m_kSiluMul, count);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::softmax(
    Compute::BufferId dst,
    Compute::BufferId x,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *bytes);
    auto xBuf = requireBuffer(x, *bytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(count);
    if (!setArg(api, m_kSoftmax, 0, *dBuf) || !setArg(api, m_kSoftmax, 1, *xBuf) || !setArg(api, m_kSoftmax, 2, c))
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return launch1DWithLocal(m_kSoftmax, 64, 64);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::rope(
    Compute::BufferId dst,
    Compute::BufferId src,
    std::size_t numHeads,
    std::size_t headDim,
    std::size_t position,
    float thetaBase,
    std::size_t rotaryDim) noexcept
{
    const std::size_t effectiveRotary = (rotaryDim == 0) ? headDim : rotaryDim;
    if (numHeads == 0 || headDim == 0 || (headDim % 2) != 0 || effectiveRotary == 0 || effectiveRotary > headDim || (effectiveRotary % 2) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(thetaBase) || thetaBase <= 0.0F)
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto totalElems = checkedMul(numHeads, headDim);
    const auto bytes = totalElems ? floatBytes(*totalElems) : std::nullopt;
    if (!bytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *bytes);
    auto sBuf = requireBuffer(src, *bytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());

    const auto& api = m_lib.api();
    const auto nh = static_cast<ClUInt>(numHeads);
    const auto hd = static_cast<ClUInt>(headDim);
    const auto rd = static_cast<ClUInt>(effectiveRotary);
    const auto pos = static_cast<ClUInt>(position);
    if (!setArg(api, m_kRope, 0, *dBuf) || !setArg(api, m_kRope, 1, *sBuf) || !setArg(api, m_kRope, 2, nh) || !setArg(api, m_kRope, 3, hd) || !setArg(api, m_kRope, 4, rd) || !setArg(api, m_kRope, 5, pos) || !setArg(api, m_kRope, 6, thetaBase))
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    const std::size_t stride = headDim - (effectiveRotary / 2);
    return launch1D(m_kRope, numHeads * stride);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::matVecF32(
    Compute::BufferId dst,
    Compute::BufferId weights,
    Compute::BufferId vec,
    std::size_t rows,
    std::size_t cols) noexcept
{
    if (rows == 0 || cols == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto matElems = checkedMul(rows, cols);
    const auto dBytes = floatBytes(rows);
    const auto wBytes = matElems ? floatBytes(*matElems) : std::nullopt;
    const auto vBytes = floatBytes(cols);
    if (!dBytes || !wBytes || !vBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(weights, *wBytes);
    auto vBuf = requireBuffer(vec, *vBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());

    const auto& api = m_lib.api();
    const auto r = static_cast<ClUInt>(rows);
    const auto c = static_cast<ClUInt>(cols);
    if (!setArg(api, m_kMatVecF32, 0, *dBuf) || !setArg(api, m_kMatVecF32, 1, *wBuf) || !setArg(api, m_kMatVecF32, 2, *vBuf) || !setArg(api, m_kMatVecF32, 3, r) || !setArg(api, m_kMatVecF32, 4, c))
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return launch1DWithLocal(m_kMatVecF32, rows * 32, 32);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::matVecQ4K(
    Compute::BufferId dst,
    Compute::BufferId q4kWeights,
    Compute::BufferId vec,
    std::size_t rows,
    std::size_t cols) noexcept
{
    if (rows == 0 || cols == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto blocks = checkedMul(rows, cols / 256);
    const auto wBytes = blocks ? checkedMul(*blocks, 144) : std::nullopt;
    const auto dBytes = floatBytes(rows);
    const auto vBytes = floatBytes(cols);
    if (!wBytes || !dBytes || !vBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q4kWeights, *wBytes);
    auto vBuf = requireBuffer(vec, *vBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());

    const auto& api = m_lib.api();
    const auto r = static_cast<ClUInt>(rows);
    const auto c = static_cast<ClUInt>(cols);
    if (!setArg(api, m_kMatVecQ4K, 0, *dBuf) || !setArg(api, m_kMatVecQ4K, 1, *wBuf) || !setArg(api, m_kMatVecQ4K, 2, *vBuf) || !setArg(api, m_kMatVecQ4K, 3, r) || !setArg(api, m_kMatVecQ4K, 4, c))
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return launch1DWithLocal(m_kMatVecQ4K, rows * 32, 32);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::matVecQ5K(
    Compute::BufferId dst,
    Compute::BufferId q5kWeights,
    Compute::BufferId vec,
    std::size_t rows,
    std::size_t cols) noexcept
{
    if (rows == 0 || cols == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto blocks = checkedMul(rows, cols / 256);
    const auto wBytes = blocks ? checkedMul(*blocks, 176) : std::nullopt;
    const auto dBytes = floatBytes(rows);
    const auto vBytes = floatBytes(cols);
    if (!wBytes || !dBytes || !vBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q5kWeights, *wBytes);
    auto vBuf = requireBuffer(vec, *vBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());

    const auto& api = m_lib.api();
    const auto r = static_cast<ClUInt>(rows);
    const auto c = static_cast<ClUInt>(cols);
    if (!setArg(api, m_kMatVecQ5K, 0, *dBuf) || !setArg(api, m_kMatVecQ5K, 1, *wBuf) || !setArg(api, m_kMatVecQ5K, 2, *vBuf) || !setArg(api, m_kMatVecQ5K, 3, r) || !setArg(api, m_kMatVecQ5K, 4, c))
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return launch1DWithLocal(m_kMatVecQ5K, rows * 32, 32);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::matVecQ6K(
    Compute::BufferId dst,
    Compute::BufferId q6kWeights,
    Compute::BufferId vec,
    std::size_t rows,
    std::size_t cols) noexcept
{
    if (rows == 0 || cols == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto blocks = checkedMul(rows, cols / 256);
    const auto wBytes = blocks ? checkedMul(*blocks, 210) : std::nullopt;
    const auto dBytes = floatBytes(rows);
    const auto vBytes = floatBytes(cols);
    if (!wBytes || !dBytes || !vBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q6kWeights, *wBytes);
    auto vBuf = requireBuffer(vec, *vBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());

    const auto& api = m_lib.api();
    const auto r = static_cast<ClUInt>(rows);
    const auto c = static_cast<ClUInt>(cols);
    if (!setArg(api, m_kMatVecQ6K, 0, *dBuf) || !setArg(api, m_kMatVecQ6K, 1, *wBuf) || !setArg(api, m_kMatVecQ6K, 2, *vBuf) || !setArg(api, m_kMatVecQ6K, 3, r) || !setArg(api, m_kMatVecQ6K, 4, c))
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return launch1DWithLocal(m_kMatVecQ6K, rows * 32, 32);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::gatedDeltaNetStep(
    Compute::BufferId out,
    Compute::BufferId stateBuf,
    Compute::BufferId q,
    Compute::BufferId k,
    Compute::BufferId v,
    Compute::BufferId decay,
    Compute::BufferId beta,
    std::size_t numHeads,
    std::size_t headDim) noexcept
{
    if (numHeads == 0 || headDim == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto vecElems = checkedMul(numHeads, headDim);
    const auto stateElems = vecElems ? checkedMul(*vecElems, headDim) : std::nullopt;
    const auto vecBytes = vecElems ? floatBytes(*vecElems) : std::nullopt;
    const auto stateBytes = stateElems ? floatBytes(*stateElems) : std::nullopt;
    const auto headBytes = floatBytes(numHeads);
    if (!vecBytes || !stateBytes || !headBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);

    auto outBuf = requireBuffer(out, *vecBytes);
    auto sBuf = requireBuffer(stateBuf, *stateBytes);
    auto qBuf = requireBuffer(q, *vecBytes);
    auto kBuf = requireBuffer(k, *vecBytes);
    auto vBuf = requireBuffer(v, *vecBytes);
    auto dBuf = requireBuffer(decay, *headBytes);
    auto bBuf = requireBuffer(beta, *headBytes);
    if (!outBuf)
        return std::unexpected(outBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    if (!qBuf)
        return std::unexpected(qBuf.error());
    if (!kBuf)
        return std::unexpected(kBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!bBuf)
        return std::unexpected(bBuf.error());

    const auto& api = m_lib.api();
    const auto nh = static_cast<ClUInt>(numHeads);
    const auto hd = static_cast<ClUInt>(headDim);
    if (!setArg(api, m_kGatedDeltaNet, 0, *outBuf)
        || !setArg(api, m_kGatedDeltaNet, 1, *sBuf)
        || !setArg(api, m_kGatedDeltaNet, 2, *qBuf)
        || !setArg(api, m_kGatedDeltaNet, 3, *kBuf)
        || !setArg(api, m_kGatedDeltaNet, 4, *vBuf)
        || !setArg(api, m_kGatedDeltaNet, 5, *dBuf)
        || !setArg(api, m_kGatedDeltaNet, 6, *bBuf)
        || !setArg(api, m_kGatedDeltaNet, 7, nh)
        || !setArg(api, m_kGatedDeltaNet, 8, hd)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kGatedDeltaNet, numHeads * 128, 128);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::gqaAttention(
    Compute::BufferId out,
    Compute::BufferId q,
    Compute::BufferId kCache,
    Compute::BufferId vCache,
    std::size_t numQHeads,
    std::size_t numKVHeads,
    std::size_t headDim,
    std::size_t seqLen,
    float scale)
{
    if (numQHeads == 0 || numKVHeads == 0 || headDim == 0 || seqLen == 0 || (numQHeads % numKVHeads) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(scale))
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto qElems = checkedMul(numQHeads, headDim);
    const auto kvHeadDim = checkedMul(numKVHeads, headDim);
    const auto kvElems = kvHeadDim ? checkedMul(seqLen, *kvHeadDim) : std::nullopt;
    const auto qBytes = qElems ? floatBytes(*qElems) : std::nullopt;
    const auto kvBytes = kvElems ? floatBytes(*kvElems) : std::nullopt;
    if (!qBytes || !kvBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);

    auto outBuf = requireBuffer(out, *qBytes);
    auto qBuf = requireBuffer(q, *qBytes);
    auto kBuf = requireBuffer(kCache, *kvBytes);
    auto vBuf = requireBuffer(vCache, *kvBytes);
    if (!outBuf)
        return std::unexpected(outBuf.error());
    if (!qBuf)
        return std::unexpected(qBuf.error());
    if (!kBuf)
        return std::unexpected(kBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());

    const auto& api = m_lib.api();
    const auto nqh = static_cast<ClUInt>(numQHeads);
    const auto nkvh = static_cast<ClUInt>(numKVHeads);
    const auto hd = static_cast<ClUInt>(headDim);
    const auto sl = static_cast<ClUInt>(seqLen);
    if (!setArg(api, m_kGqaAttention, 0, *outBuf)
        || !setArg(api, m_kGqaAttention, 1, *qBuf)
        || !setArg(api, m_kGqaAttention, 2, *kBuf)
        || !setArg(api, m_kGqaAttention, 3, *vBuf)
        || !setArg(api, m_kGqaAttention, 4, nqh)
        || !setArg(api, m_kGqaAttention, 5, nkvh)
        || !setArg(api, m_kGqaAttention, 6, hd)
        || !setArg(api, m_kGqaAttention, 7, sl)
        || !setArg(api, m_kGqaAttention, 8, scale)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    constexpr std::size_t localWorkSize = 64;
    return launch1DWithLocal(m_kGqaAttention, numQHeads * localWorkSize, localWorkSize);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::splitInterleaved(
    Compute::BufferId firstOut,
    Compute::BufferId secondOut,
    Compute::BufferId src,
    std::size_t numGroups,
    std::size_t halfWidth) noexcept
{
    if (numGroups == 0 || halfWidth == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto halfElems = checkedMul(numGroups, halfWidth);
    const auto srcElems = halfElems ? checkedMul(*halfElems, 2) : std::nullopt;
    const auto halfBytes = halfElems ? floatBytes(*halfElems) : std::nullopt;
    const auto srcBytes = srcElems ? floatBytes(*srcElems) : std::nullopt;
    if (!halfBytes || !srcBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);

    auto fBuf = requireBuffer(firstOut, *halfBytes);
    auto sBuf = requireBuffer(secondOut, *halfBytes);
    auto inBuf = requireBuffer(src, *srcBytes);
    if (!fBuf)
        return std::unexpected(fBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    if (!inBuf)
        return std::unexpected(inBuf.error());

    const auto& api = m_lib.api();
    const auto ng = static_cast<ClUInt>(numGroups);
    const auto hw = static_cast<ClUInt>(halfWidth);
    if (!setArg(api, m_kSplitInterleaved, 0, *fBuf)
        || !setArg(api, m_kSplitInterleaved, 1, *sBuf)
        || !setArg(api, m_kSplitInterleaved, 2, *inBuf)
        || !setArg(api, m_kSplitInterleaved, 3, ng)
        || !setArg(api, m_kSplitInterleaved, 4, hw)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kSplitInterleaved, *halfElems);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::headRmsNorm(
    Compute::BufferId dst,
    Compute::BufferId src,
    Compute::BufferId weight,
    std::size_t numHeads,
    std::size_t headDim,
    float eps) noexcept
{
    if (numHeads == 0 || headDim == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto totalElems = checkedMul(numHeads, headDim);
    const auto totalBytes = totalElems ? floatBytes(*totalElems) : std::nullopt;
    const auto wBytes = floatBytes(headDim);
    if (!totalBytes || !wBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);

    auto dBuf = requireBuffer(dst, *totalBytes);
    auto sBuf = requireBuffer(src, *totalBytes);
    auto wBuf = requireBuffer(weight, *wBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    const auto& api = m_lib.api();
    const auto nh = static_cast<ClUInt>(numHeads);
    const auto hd = static_cast<ClUInt>(headDim);
    if (!setArg(api, m_kHeadRmsNorm, 0, *dBuf)
        || !setArg(api, m_kHeadRmsNorm, 1, *sBuf)
        || !setArg(api, m_kHeadRmsNorm, 2, *wBuf)
        || !setArg(api, m_kHeadRmsNorm, 3, nh)
        || !setArg(api, m_kHeadRmsNorm, 4, hd)
        || !setArg(api, m_kHeadRmsNorm, 5, eps)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kHeadRmsNorm, numHeads * 64, 64);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::sigmoidMul(
    Compute::BufferId dst,
    Compute::BufferId a,
    Compute::BufferId gate,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);

    auto dBuf = requireBuffer(dst, *bytes);
    auto aBuf = requireBuffer(a, *bytes);
    auto gBuf = requireBuffer(gate, *bytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!aBuf)
        return std::unexpected(aBuf.error());
    if (!gBuf)
        return std::unexpected(gBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(count);
    if (!setArg(api, m_kSigmoidMul, 0, *dBuf)
        || !setArg(api, m_kSigmoidMul, 1, *aBuf)
        || !setArg(api, m_kSigmoidMul, 2, *gBuf)
        || !setArg(api, m_kSigmoidMul, 3, c)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kSigmoidMul, count);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::kvCacheAppend(
    Compute::BufferId kCache,
    Compute::BufferId vCache,
    Compute::BufferId kSrc,
    Compute::BufferId vSrc,
    std::size_t position,
    std::size_t kvDim) noexcept
{
    if (kvDim == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto nextPos = (position < std::numeric_limits<std::size_t>::max())
        ? std::optional<std::size_t>(position + 1)
        : std::nullopt;
    const auto cacheElems = nextPos ? checkedMul(*nextPos, kvDim) : std::nullopt;
    const auto cacheBytes = cacheElems ? floatBytes(*cacheElems) : std::nullopt;
    const auto srcBytes = floatBytes(kvDim);
    if (!cacheBytes || !srcBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);

    auto kcBuf = requireBuffer(kCache, *cacheBytes);
    auto vcBuf = requireBuffer(vCache, *cacheBytes);
    auto ksBuf = requireBuffer(kSrc, *srcBytes);
    auto vsBuf = requireBuffer(vSrc, *srcBytes);
    if (!kcBuf)
        return std::unexpected(kcBuf.error());
    if (!vcBuf)
        return std::unexpected(vcBuf.error());
    if (!ksBuf)
        return std::unexpected(ksBuf.error());
    if (!vsBuf)
        return std::unexpected(vsBuf.error());

    const auto& api = m_lib.api();
    const auto pos = static_cast<ClUInt>(position);
    const auto dim = static_cast<ClUInt>(kvDim);
    if (!setArg(api, m_kKvCacheAppend, 0, *kcBuf)
        || !setArg(api, m_kKvCacheAppend, 1, *vcBuf)
        || !setArg(api, m_kKvCacheAppend, 2, *ksBuf)
        || !setArg(api, m_kKvCacheAppend, 3, *vsBuf)
        || !setArg(api, m_kKvCacheAppend, 4, pos)
        || !setArg(api, m_kKvCacheAppend, 5, dim)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kKvCacheAppend, kvDim);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::causalConv1dSilu(
    Compute::BufferId out,
    Compute::BufferId convState,
    Compute::BufferId input,
    Compute::BufferId weights,
    std::size_t convDim,
    std::size_t kernelSize) noexcept
{
    if (convDim == 0 || kernelSize < 2)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t stateWidth = kernelSize - 1;
    const auto stateElems = checkedMul(convDim, stateWidth);
    const auto wElems = checkedMul(convDim, kernelSize);
    const auto vecBytes = floatBytes(convDim);
    const auto stateBytes = stateElems ? floatBytes(*stateElems) : std::nullopt;
    const auto wBytes = wElems ? floatBytes(*wElems) : std::nullopt;
    if (!vecBytes || !stateBytes || !wBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);

    auto oBuf = requireBuffer(out, *vecBytes);
    auto sBuf = requireBuffer(convState, *stateBytes);
    auto iBuf = requireBuffer(input, *vecBytes);
    auto wBuf = requireBuffer(weights, *wBytes);
    if (!oBuf)
        return std::unexpected(oBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    if (!iBuf)
        return std::unexpected(iBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    const auto& api = m_lib.api();
    const auto cd = static_cast<ClUInt>(convDim);
    const auto ks = static_cast<ClUInt>(kernelSize);
    if (!setArg(api, m_kCausalConv1dSilu, 0, *oBuf)
        || !setArg(api, m_kCausalConv1dSilu, 1, *sBuf)
        || !setArg(api, m_kCausalConv1dSilu, 2, *iBuf)
        || !setArg(api, m_kCausalConv1dSilu, 3, *wBuf)
        || !setArg(api, m_kCausalConv1dSilu, 4, cd)
        || !setArg(api, m_kCausalConv1dSilu, 5, ks)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kCausalConv1dSilu, convDim);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::deltaNetPrepare(
    Compute::BufferId qOut,
    Compute::BufferId kOut,
    Compute::BufferId vOut,
    Compute::BufferId decayOut,
    Compute::BufferId betaOut,
    Compute::BufferId convQkv,
    Compute::BufferId alphaRaw,
    Compute::BufferId betaRaw,
    Compute::BufferId dtBias,
    Compute::BufferId ssmA,
    std::size_t numKHeads,
    std::size_t numVHeads,
    std::size_t stateDim,
    float eps) noexcept
{
    if (numKHeads == 0 || numVHeads == 0 || stateDim == 0 || (numVHeads % numKHeads) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(Compute::ErrorCode::InvalidParameter);

    const auto kElems = checkedMul(numKHeads, stateDim);
    const auto vElems = checkedMul(numVHeads, stateDim);
    const auto qkvElems = (kElems && vElems)
        ? ((2 * *kElems <= std::numeric_limits<std::size_t>::max() - *vElems && *kElems <= std::numeric_limits<std::size_t>::max() / 2)
                  ? std::optional<std::size_t>(2 * *kElems + *vElems)
                  : std::nullopt)
        : std::nullopt;
    const auto vBytes = vElems ? floatBytes(*vElems) : std::nullopt;
    const auto qkvBytes = qkvElems ? floatBytes(*qkvElems) : std::nullopt;
    const auto hBytes = floatBytes(numVHeads);
    if (!vBytes || !qkvBytes || !hBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);

    auto qoBuf = requireBuffer(qOut, *vBytes);
    auto koBuf = requireBuffer(kOut, *vBytes);
    auto voBuf = requireBuffer(vOut, *vBytes);
    auto doBuf = requireBuffer(decayOut, *hBytes);
    auto boBuf = requireBuffer(betaOut, *hBytes);
    auto cBuf = requireBuffer(convQkv, *qkvBytes);
    auto alBuf = requireBuffer(alphaRaw, *hBytes);
    auto brBuf = requireBuffer(betaRaw, *hBytes);
    auto dtBuf = requireBuffer(dtBias, *hBytes);
    auto aBuf = requireBuffer(ssmA, *hBytes);
    if (!qoBuf)
        return std::unexpected(qoBuf.error());
    if (!koBuf)
        return std::unexpected(koBuf.error());
    if (!voBuf)
        return std::unexpected(voBuf.error());
    if (!doBuf)
        return std::unexpected(doBuf.error());
    if (!boBuf)
        return std::unexpected(boBuf.error());
    if (!cBuf)
        return std::unexpected(cBuf.error());
    if (!alBuf)
        return std::unexpected(alBuf.error());
    if (!brBuf)
        return std::unexpected(brBuf.error());
    if (!dtBuf)
        return std::unexpected(dtBuf.error());
    if (!aBuf)
        return std::unexpected(aBuf.error());

    const auto& api = m_lib.api();
    const auto nkh = static_cast<ClUInt>(numKHeads);
    const auto nvh = static_cast<ClUInt>(numVHeads);
    const auto sd = static_cast<ClUInt>(stateDim);
    if (!setArg(api, m_kDeltaNetPrepare, 0, *qoBuf)
        || !setArg(api, m_kDeltaNetPrepare, 1, *koBuf)
        || !setArg(api, m_kDeltaNetPrepare, 2, *voBuf)
        || !setArg(api, m_kDeltaNetPrepare, 3, *doBuf)
        || !setArg(api, m_kDeltaNetPrepare, 4, *boBuf)
        || !setArg(api, m_kDeltaNetPrepare, 5, *cBuf)
        || !setArg(api, m_kDeltaNetPrepare, 6, *alBuf)
        || !setArg(api, m_kDeltaNetPrepare, 7, *brBuf)
        || !setArg(api, m_kDeltaNetPrepare, 8, *dtBuf)
        || !setArg(api, m_kDeltaNetPrepare, 9, *aBuf)
        || !setArg(api, m_kDeltaNetPrepare, 10, nkh)
        || !setArg(api, m_kDeltaNetPrepare, 11, nvh)
        || !setArg(api, m_kDeltaNetPrepare, 12, sd)
        || !setArg(api, m_kDeltaNetPrepare, 13, eps)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kDeltaNetPrepare, numVHeads * 64, 64);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::gatedRmsNormSilu(
    Compute::BufferId dst,
    Compute::BufferId src,
    Compute::BufferId weight,
    Compute::BufferId gate,
    std::size_t numHeads,
    std::size_t headDim,
    float eps) noexcept
{
    if (numHeads == 0 || headDim == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto totalElems = checkedMul(numHeads, headDim);
    const auto totalBytes = totalElems ? floatBytes(*totalElems) : std::nullopt;
    const auto wBytes = floatBytes(headDim);
    if (!totalBytes || !wBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);

    auto dBuf = requireBuffer(dst, *totalBytes);
    auto sBuf = requireBuffer(src, *totalBytes);
    auto wBuf = requireBuffer(weight, *wBytes);
    auto gBuf = requireBuffer(gate, *totalBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!gBuf)
        return std::unexpected(gBuf.error());

    const auto& api = m_lib.api();
    const auto nh = static_cast<ClUInt>(numHeads);
    const auto hd = static_cast<ClUInt>(headDim);
    if (!setArg(api, m_kGatedRmsNormSilu, 0, *dBuf)
        || !setArg(api, m_kGatedRmsNormSilu, 1, *sBuf)
        || !setArg(api, m_kGatedRmsNormSilu, 2, *wBuf)
        || !setArg(api, m_kGatedRmsNormSilu, 3, *gBuf)
        || !setArg(api, m_kGatedRmsNormSilu, 4, nh)
        || !setArg(api, m_kGatedRmsNormSilu, 5, hd)
        || !setArg(api, m_kGatedRmsNormSilu, 6, eps)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kGatedRmsNormSilu, numHeads * 64, 64);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::addRmsNorm(
    Compute::BufferId normOut,
    Compute::BufferId xInOut,
    Compute::BufferId residual,
    Compute::BufferId weight,
    std::size_t count,
    float eps) noexcept
{
    if (count == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto bytes = floatBytes(count);
    if (!bytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto outBuf = requireBuffer(normOut, *bytes);
    auto xBuf = requireBuffer(xInOut, *bytes);
    auto rBuf = requireBuffer(residual, *bytes);
    auto wBuf = requireBuffer(weight, *bytes);
    if (!outBuf)
        return std::unexpected(outBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    if (!rBuf)
        return std::unexpected(rBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(count);
    if (!setArg(api, m_kAddRmsNorm, 0, *outBuf)
        || !setArg(api, m_kAddRmsNorm, 1, *xBuf)
        || !setArg(api, m_kAddRmsNorm, 2, *rBuf)
        || !setArg(api, m_kAddRmsNorm, 3, *wBuf)
        || !setArg(api, m_kAddRmsNorm, 4, c)
        || !setArg(api, m_kAddRmsNorm, 5, eps)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kAddRmsNorm, 256, 256);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::fusedSwiGluQ4K(
    Compute::BufferId dst,
    Compute::BufferId gateWeights,
    Compute::BufferId upWeights,
    Compute::BufferId vec,
    std::size_t rows,
    std::size_t cols) noexcept
{
    if (rows == 0 || cols == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto blocks = checkedMul(rows, cols / 256);
    const auto wBytes = blocks ? checkedMul(*blocks, 144) : std::nullopt;
    const auto dBytes = floatBytes(rows);
    const auto vBytes = floatBytes(cols);
    if (!wBytes || !dBytes || !vBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto gBuf = requireBuffer(gateWeights, *wBytes);
    auto uBuf = requireBuffer(upWeights, *wBytes);
    auto vBuf = requireBuffer(vec, *vBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!gBuf)
        return std::unexpected(gBuf.error());
    if (!uBuf)
        return std::unexpected(uBuf.error());
    if (!vBuf)
        return std::unexpected(vBuf.error());

    const auto& api = m_lib.api();
    const auto r = static_cast<ClUInt>(rows);
    const auto c = static_cast<ClUInt>(cols);
    if (!setArg(api, m_kFusedSwiGluQ4K, 0, *dBuf)
        || !setArg(api, m_kFusedSwiGluQ4K, 1, *gBuf)
        || !setArg(api, m_kFusedSwiGluQ4K, 2, *uBuf)
        || !setArg(api, m_kFusedSwiGluQ4K, 3, *vBuf)
        || !setArg(api, m_kFusedSwiGluQ4K, 4, r)
        || !setArg(api, m_kFusedSwiGluQ4K, 5, c)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kFusedSwiGluQ4K, rows * 32, 32);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::embeddingLookupF32(
    Compute::BufferId dst,
    Compute::BufferId weights,
    std::size_t tokenId,
    std::size_t vocabSize,
    std::size_t cols) noexcept
{
    if (vocabSize == 0 || cols == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (tokenId >= vocabSize)
        return std::unexpected(Compute::ErrorCode::OutOfBounds);
    const auto matElems = checkedMul(vocabSize, cols);
    const auto dBytes = floatBytes(cols);
    const auto wBytes = matElems ? floatBytes(*matElems) : std::nullopt;
    if (!dBytes || !wBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(weights, *wBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    const auto& api = m_lib.api();
    const auto tid = static_cast<ClUInt>(tokenId);
    const auto c = static_cast<ClUInt>(cols);
    if (!setArg(api, m_kEmbF32, 0, *dBuf)
        || !setArg(api, m_kEmbF32, 1, *wBuf)
        || !setArg(api, m_kEmbF32, 2, tid)
        || !setArg(api, m_kEmbF32, 3, c)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kEmbF32, cols);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::embeddingLookupQ4K(
    Compute::BufferId dst,
    Compute::BufferId q4kWeights,
    std::size_t tokenId,
    std::size_t vocabSize,
    std::size_t cols) noexcept
{
    if (vocabSize == 0 || cols == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (tokenId >= vocabSize)
        return std::unexpected(Compute::ErrorCode::OutOfBounds);
    const std::size_t blocksPerRow = cols / 256;
    const auto totalBlocks = checkedMul(vocabSize, blocksPerRow);
    const auto wBytes = totalBlocks ? checkedMul(*totalBlocks, 144) : std::nullopt;
    const auto dBytes = floatBytes(cols);
    if (!wBytes || !dBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q4kWeights, *wBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    const auto& api = m_lib.api();
    const auto tid = static_cast<ClUInt>(tokenId);
    const auto c = static_cast<ClUInt>(cols);
    if (!setArg(api, m_kEmbQ4K, 0, *dBuf)
        || !setArg(api, m_kEmbQ4K, 1, *wBuf)
        || !setArg(api, m_kEmbQ4K, 2, tid)
        || !setArg(api, m_kEmbQ4K, 3, c)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kEmbQ4K, blocksPerRow * 32, 32);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::embeddingLookupQ5K(
    Compute::BufferId dst,
    Compute::BufferId q5kWeights,
    std::size_t tokenId,
    std::size_t vocabSize,
    std::size_t cols) noexcept
{
    if (vocabSize == 0 || cols == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (tokenId >= vocabSize)
        return std::unexpected(Compute::ErrorCode::OutOfBounds);
    const std::size_t blocksPerRow = cols / 256;
    const auto totalBlocks = checkedMul(vocabSize, blocksPerRow);
    const auto wBytes = totalBlocks ? checkedMul(*totalBlocks, 176) : std::nullopt;
    const auto dBytes = floatBytes(cols);
    if (!wBytes || !dBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q5kWeights, *wBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    const auto& api = m_lib.api();
    const auto tid = static_cast<ClUInt>(tokenId);
    const auto c = static_cast<ClUInt>(cols);
    if (!setArg(api, m_kEmbQ5K, 0, *dBuf)
        || !setArg(api, m_kEmbQ5K, 1, *wBuf)
        || !setArg(api, m_kEmbQ5K, 2, tid)
        || !setArg(api, m_kEmbQ5K, 3, c)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kEmbQ5K, blocksPerRow * 32, 32);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::embeddingLookupQ6K(
    Compute::BufferId dst,
    Compute::BufferId q6kWeights,
    std::size_t tokenId,
    std::size_t vocabSize,
    std::size_t cols) noexcept
{
    if (vocabSize == 0 || cols == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (tokenId >= vocabSize)
        return std::unexpected(Compute::ErrorCode::OutOfBounds);
    const std::size_t blocksPerRow = cols / 256;
    const auto totalBlocks = checkedMul(vocabSize, blocksPerRow);
    const auto wBytes = totalBlocks ? checkedMul(*totalBlocks, 210) : std::nullopt;
    const auto dBytes = floatBytes(cols);
    if (!wBytes || !dBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q6kWeights, *wBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    const auto& api = m_lib.api();
    const auto tid = static_cast<ClUInt>(tokenId);
    const auto c = static_cast<ClUInt>(cols);
    if (!setArg(api, m_kEmbQ6K, 0, *dBuf)
        || !setArg(api, m_kEmbQ6K, 1, *wBuf)
        || !setArg(api, m_kEmbQ6K, 2, tid)
        || !setArg(api, m_kEmbQ6K, 3, c)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kEmbQ6K, blocksPerRow * 32, 32);
}

} // namespace OpenCL
