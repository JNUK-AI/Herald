// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / OCL-001, OCL-002, OCL-003.
#include "opencl/OpenCLBackend.hpp"

#include "opencl/Kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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

std::size_t OpenCLBackend::enumerateDeviceCount(const DeviceSelection& selection) noexcept
{
    try {
        auto lib = Library::load(selection.libraryPath);
        if (!lib)
            return 0;
        const auto& api = lib->api();
        std::vector<ClDeviceId> devices;
        if (selection.preferGpu)
            devices = collectDevices(api, clDeviceTypeGpu);
        if (devices.empty())
            devices = collectDevices(api, clDeviceTypeAll);
        return devices.size();
    } catch (...) {
        return 0;
    }
}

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

    const std::string deviceVendor = queryDeviceString(bApi, backend->m_device, clDeviceVendor);
    const std::string deviceName = queryDeviceString(bApi, backend->m_device, clDeviceName);
    std::uint64_t globalMem = 0;
    if (bApi.getDeviceInfo(backend->m_device, clDeviceGlobalMemSize, sizeof(globalMem), &globalMem, nullptr) == clSuccess)
        backend->m_globalMemBytes = static_cast<std::size_t>(globalMem);
    const std::string_view activeProfile = (selection.kernelProfile == Compute::KernelProfile::Generic
                                               || selection.profileOverride == "generic")
        ? std::string_view { "generic" }
        : detectHardwareProfile(deviceVendor, deviceName);

    const std::vector<std::string_view> sources = kernelSourcesForProfile(activeProfile);
    std::vector<const char*> srcPtrs;
    std::vector<std::size_t> srcLens;
    srcPtrs.reserve(sources.size());
    srcLens.reserve(sources.size());
    for (const std::string_view s : sources) {
        srcPtrs.push_back(s.data());
        srcLens.push_back(s.size());
    }
    backend->m_program = bApi.createProgramWithSource(
        backend->m_context,
        static_cast<ClUInt>(srcPtrs.size()),
        srcPtrs.data(),
        srcLens.data(),
        &err);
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
        || !makeKernel("herald_kv_cache_append_quant", backend->m_kKvCacheAppendQuant)
        || !makeKernel("herald_causal_conv1d_silu", backend->m_kCausalConv1dSilu)
        || !makeKernel("herald_deltanet_prepare", backend->m_kDeltaNetPrepare)
        || !makeKernel("herald_gated_rms_norm_silu", backend->m_kGatedRmsNormSilu)
        || !makeKernel("herald_add_rms_norm", backend->m_kAddRmsNorm)
        || !makeKernel("herald_fused_swiglu_q4_k", backend->m_kFusedSwiGluQ4K)
        || !makeKernel("herald_embedding_lookup_f32", backend->m_kEmbF32)
        || !makeKernel("herald_embedding_lookup_q4_k", backend->m_kEmbQ4K)
        || !makeKernel("herald_embedding_lookup_q5_k", backend->m_kEmbQ5K)
        || !makeKernel("herald_embedding_lookup_q6_k", backend->m_kEmbQ6K)
        || !makeKernel("herald_argmax_stage1", backend->m_kArgmaxStage1)
        || !makeKernel("herald_argmax_stage2", backend->m_kArgmaxStage2)
        || !makeKernel("herald_filter_logits_above", backend->m_kFilterLogits)
        || !makeKernel("herald_apply_token_penalties", backend->m_kApplyTokenPenalties)
        || !makeKernel("herald_topk_stage1", backend->m_kTopKStage1)
        || !makeKernel("herald_topk_stage2", backend->m_kTopKStage2)
        || !makeKernel("herald_copy_float_slice", backend->m_kCopyFloatSlice)
        || !makeKernel("herald_matmat_f32", backend->m_kMatMatF32)
        || !makeKernel("herald_matmat_q4_k", backend->m_kMatMatQ4K)
        || !makeKernel("herald_matmat_q5_k", backend->m_kMatMatQ5K)
        || !makeKernel("herald_matmat_q6_k", backend->m_kMatMatQ6K)
        || !makeKernel("herald_embedding_lookup_batch_f32", backend->m_kEmbBatchF32)
        || !makeKernel("herald_embedding_lookup_batch_q4_k", backend->m_kEmbBatchQ4K)
        || !makeKernel("herald_embedding_lookup_batch_q5_k", backend->m_kEmbBatchQ5K)
        || !makeKernel("herald_embedding_lookup_batch_q6_k", backend->m_kEmbBatchQ6K)
        || !makeKernel("herald_rms_norm_batch", backend->m_kRmsNormBatch)
        || !makeKernel("herald_add_rms_norm_batch", backend->m_kAddRmsNormBatch)
        || !makeKernel("herald_rope_batch", backend->m_kRopeBatch)
        || !makeKernel("herald_kv_cache_append_batch", backend->m_kKvCacheAppendBatch)
        || !makeKernel("herald_kv_cache_append_batch_quant", backend->m_kKvCacheAppendBatchQuant)
        || !makeKernel("herald_causal_conv1d_silu_batch", backend->m_kCausalConv1dSiluBatch)
        || !makeKernel("herald_deltanet_prepare_batch", backend->m_kDeltaNetPrepareBatch)
        || !makeKernel("herald_gated_deltanet_batch", backend->m_kGatedDeltaNetBatch)
        || !makeKernel("herald_gqa_attention_batch", backend->m_kGqaAttentionBatch)
        || !makeKernel("herald_matvec_q8_0", backend->m_kMatVecQ80)
        || !makeKernel("herald_matmat_q8_0", backend->m_kMatMatQ80)
        || !makeKernel("herald_causal_conv1d_silu_batch_snap", backend->m_kCausalConv1dSiluBatchSnap)
        || !makeKernel("herald_gated_deltanet_batch_snap", backend->m_kGatedDeltaNetBatchSnap)
        || !makeKernel("herald_grouped_rms_norm", backend->m_kGroupedRmsNorm)
        || !makeKernel("herald_hc_activate_lo", backend->m_kHcActivateLo)
        || !makeKernel("herald_hc_combine_streams", backend->m_kHcCombineStreams)
        || !makeKernel("herald_hc_residual_inject", backend->m_kHcResidualInject)
        || !makeKernel("herald_hc_residual_inject_and_norm", backend->m_kHcResidualInjectAndNorm)
        || !makeKernel("herald_f32_to_f16", backend->m_kF32ToF16)
        || !makeKernel("herald_f16_to_f32", backend->m_kF16ToF32)
        || !makeKernel("herald_head_rms_norm_rope", backend->m_kHeadRmsNormRope)
        || !makeKernel("herald_k_norm_rope_kv_store", backend->m_kKNormRopeKvStore)
        || !makeKernel("herald_mtp_concat_hc", backend->m_kMtpConcatHc)
        || !makeKernel("herald_qsa_pool_keys", backend->m_kQsaPoolKeys)
        || !makeKernel("herald_qsa_update_raw_ring", backend->m_kQsaUpdateRawRing)
        || !makeKernel("herald_qsa_score_pools", backend->m_kQsaScorePools)
        || !makeKernel("herald_qsa_select_topk_pools", backend->m_kQsaSelectTopKPools)
        || !makeKernel("herald_gqa_attention_sparse", backend->m_kGqaAttentionSparse)
        || !makeKernel("herald_gqa_attention_batch_sparse", backend->m_kGqaAttentionBatchSparse)
        || !makeKernel("herald_moe_topk_router", backend->m_kMoeTopKRouter)
        || !makeKernel("herald_moe_weighted_combine", backend->m_kMoeWeightedCombine)
        || !makeKernel("herald_moe_matvec_f32", backend->m_kMoeMatVecF32)
        || !makeKernel("herald_moe_matvec_q4_k", backend->m_kMoeMatVecQ4K)
        || !makeKernel("herald_moe_matvec_q5_k", backend->m_kMoeMatVecQ5K)
        || !makeKernel("herald_moe_matvec_q6_k", backend->m_kMoeMatVecQ6K)
        || !makeKernel("herald_moe_matvec_q8_0", backend->m_kMoeMatVecQ80)
        || !makeKernel("herald_moe_matvec_iq4_xs", backend->m_kMoeMatVecIQ4XS)
        || !makeKernel("herald_moe_fused_swiglu_q4_k", backend->m_kMoeFusedSwiGluQ4K)
        || !makeKernel("herald_moe_fused_swiglu_q5_k", backend->m_kMoeFusedSwiGluQ5K)
        || !makeKernel("herald_moe_fused_swiglu_iq4_xs", backend->m_kMoeFusedSwiGluIQ4XS)
        || !makeKernel("herald_copy_float_slice_batch", backend->m_kCopyFloatSliceBatch)
        || !makeKernel("herald_moe_build_schedule", backend->m_kMoeBuildSchedule)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }

    // Apply manufacturer/model-specific kernel overrides when active (OCL-005).
    if (activeProfile == "amd/gfx1200") {
        auto overrideKernel = [&](const char* name, ClKernel& target) -> bool {
            ClInt kErr = clSuccess;
            ClKernel k = bApi.createKernel(backend->m_program, name, &kErr);
            if (kErr != clSuccess || !k)
                return false;
            if (target && bApi.releaseKernel)
                (void)bApi.releaseKernel(target);
            target = k;
            return true;
        };
        if (!overrideKernel("herald_amd_gfx1200_matvec_q4_k", backend->m_kMatVecQ4K)
            || !overrideKernel("herald_amd_gfx1200_matvec_q5_k", backend->m_kMatVecQ5K)
            || !overrideKernel("herald_amd_gfx1200_matvec_q6_k", backend->m_kMatVecQ6K)
            || !overrideKernel("herald_amd_gfx1200_matvec_q8_0", backend->m_kMatVecQ80)
            || !overrideKernel("herald_amd_gfx1200_fused_swiglu_q4_k", backend->m_kFusedSwiGluQ4K)
            || !makeKernel("herald_amd_gfx1200_matmat_small_q4_k", backend->m_kMatMatSmallQ4K)
            || !makeKernel("herald_amd_gfx1200_matmat_small_q5_k", backend->m_kMatMatSmallQ5K)
            || !makeKernel("herald_amd_gfx1200_matmat_small_q6_k", backend->m_kMatMatSmallQ6K)
            || !makeKernel("herald_amd_gfx1200_matmat_wmma_q4_k", backend->m_kMatMatWmmaQ4K)
            || !makeKernel("herald_amd_gfx1200_matmat_wmma_q5_k", backend->m_kMatMatWmmaQ5K)
            || !makeKernel("herald_amd_gfx1200_matmat_wmma_q6_k", backend->m_kMatMatWmmaQ6K)
            || !makeKernel("herald_amd_gfx1200_gated_deltanet_batch", backend->m_kGatedDeltaNetBatchRDNA4)
            || !makeKernel("herald_amd_gfx1200_gated_deltanet_wy_chunk16", backend->m_kGatedDeltaNetWyChunk16RDNA4)
            || !makeKernel("herald_amd_gfx1200_gqa_flash_wmma_256", backend->m_kGqaFlashWmma256RDNA4)
            || !makeKernel("herald_amd_gfx1200_gqa_splitk_stage1", backend->m_kGqaSplitKStage1)
            || !makeKernel("herald_amd_gfx1200_gqa_sparse_splitk_stage1", backend->m_kGqaSparseSplitKStage1RDNA4)
            || !makeKernel("herald_amd_gfx1200_gqa_batch_sparse", backend->m_kGqaBatchSparseRDNA4)
            || !makeKernel("herald_amd_gfx1200_gqa_splitk_combine", backend->m_kGqaSplitKCombine)
            || !overrideKernel("herald_amd_gfx1200_moe_matvec_q4_k", backend->m_kMoeMatVecQ4K)
            || !overrideKernel("herald_amd_gfx1200_moe_matvec_q5_k", backend->m_kMoeMatVecQ5K)
            || !overrideKernel("herald_amd_gfx1200_moe_matvec_q6_k", backend->m_kMoeMatVecQ6K)
            || !overrideKernel("herald_amd_gfx1200_moe_matvec_q8_0", backend->m_kMoeMatVecQ80)
            || !overrideKernel("herald_amd_gfx1200_moe_matvec_iq4_xs", backend->m_kMoeMatVecIQ4XS)
            || !overrideKernel("herald_amd_gfx1200_moe_fused_swiglu_q4_k", backend->m_kMoeFusedSwiGluQ4K)
            || !overrideKernel("herald_amd_gfx1200_moe_fused_swiglu_q5_k", backend->m_kMoeFusedSwiGluQ5K)
            || !overrideKernel("herald_amd_gfx1200_moe_fused_swiglu_iq4_xs", backend->m_kMoeFusedSwiGluIQ4XS)
            || !makeKernel("herald_amd_gfx1200_matmat_wmma_q8_0", backend->m_kMatMatWmmaQ80)
            || !makeKernel("herald_amd_gfx1200_moe_wmma_swiglu_q4_k", backend->m_kMoeWmmaSwiGluQ4K)
            || !makeKernel("herald_amd_gfx1200_moe_wmma_swiglu_q5_k", backend->m_kMoeWmmaSwiGluQ5K)
            || !makeKernel("herald_amd_gfx1200_moe_wmma_swiglu_iq4_xs", backend->m_kMoeWmmaSwiGluIQ4XS)
            || !makeKernel("herald_amd_gfx1200_moe_wmma_q4_k", backend->m_kMoeWmmaQ4K)
            || !makeKernel("herald_amd_gfx1200_moe_wmma_q5_k", backend->m_kMoeWmmaQ5K)
            || !makeKernel("herald_amd_gfx1200_moe_wmma_q6_k", backend->m_kMoeWmmaQ6K)
            || !makeKernel("herald_amd_gfx1200_moe_wmma_iq4_xs", backend->m_kMoeWmmaIQ4XS)
            || !makeKernel("herald_amd_gfx1200_moe_matvec_q5_k_smallk", backend->m_kMoeMatVecQ5KSmallK)
            || !makeKernel("herald_amd_gfx1200_moe_dedup_swiglu_q4_k", backend->m_kMoeDedupSwiGluQ4K)
            || !makeKernel("herald_amd_gfx1200_moe_dedup_swiglu_q5_k", backend->m_kMoeDedupSwiGluQ5K)
            || !makeKernel("herald_amd_gfx1200_moe_dedup_swiglu_iq4_xs", backend->m_kMoeDedupSwiGluIQ4XS)
            || !makeKernel("herald_amd_gfx1200_moe_dedup_matvec_q4_k", backend->m_kMoeDedupMatVecQ4K)
            || !makeKernel("herald_amd_gfx1200_moe_dedup_matvec_q5_k", backend->m_kMoeDedupMatVecQ5K)
            || !makeKernel("herald_amd_gfx1200_moe_dedup_matvec_q6_k", backend->m_kMoeDedupMatVecQ6K)
            || !makeKernel("herald_amd_gfx1200_moe_dedup_matvec_iq4_xs", backend->m_kMoeDedupMatVecIQ4XS)
            || !makeKernel("herald_amd_gfx1200_qsa_score_pools_wmma", backend->m_kQsaScorePoolsWmma)
            || !makeKernel("herald_amd_gfx1200_qsa_score_pools_wave32", backend->m_kQsaScorePoolsWave32)
            || !makeKernel("herald_amd_gfx1200_matmat_small_q8_0", backend->m_kMatMatSmallQ80)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
    }

    backend->m_argmaxVals = bApi.createBuffer(backend->m_context, clMemReadWrite, 64 * sizeof(float), nullptr, &err);
    if (err != clSuccess || !backend->m_argmaxVals)
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    backend->m_argmaxIds = bApi.createBuffer(backend->m_context, clMemReadWrite, 64 * sizeof(ClUInt), nullptr, &err);
    if (err != clSuccess || !backend->m_argmaxIds)
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    backend->m_topKStage1Vals = bApi.createBuffer(backend->m_context, clMemReadWrite, 64 * 256 * sizeof(float), nullptr, &err);
    if (err != clSuccess || !backend->m_topKStage1Vals)
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    backend->m_topKStage1Ids = bApi.createBuffer(backend->m_context, clMemReadWrite, 64 * 256 * sizeof(ClUInt), nullptr, &err);
    if (err != clSuccess || !backend->m_topKStage1Ids)
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    backend->m_gqaPartialOut = bApi.createBuffer(backend->m_context, clMemReadWrite, 64 * 16 * 256 * sizeof(float), nullptr, &err);
    if (err != clSuccess || !backend->m_gqaPartialOut)
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    backend->m_gqaPartialMax = bApi.createBuffer(backend->m_context, clMemReadWrite, 64 * 16 * sizeof(float), nullptr, &err);
    if (err != clSuccess || !backend->m_gqaPartialMax)
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    backend->m_gqaPartialDenom = bApi.createBuffer(backend->m_context, clMemReadWrite, 64 * 16 * sizeof(float), nullptr, &err);
    if (err != clSuccess || !backend->m_gqaPartialDenom)
        return std::unexpected(Compute::ErrorCode::BackendFailure);

    // Optional persistent pinned/mapped staging buffer (64 KiB) for low-latency small PCIe transfers (REQ-008, OCL-001).
    // Larger transfers bypass host memcpy so ROCm DMA streams directly from the caller buffer.
    if (bApi.enqueueMapBuffer && bApi.enqueueUnmapMemObject) {
        constexpr std::size_t stagingBytes = 64ULL * 1024ULL;
        ClInt pinErr = clSuccess;
        ClMem pinBuf = bApi.createBuffer(backend->m_context, clMemReadWrite | clMemAllocHostPtr, stagingBytes, nullptr, &pinErr);
        if (pinErr == clSuccess && pinBuf) {
            void* mapped = bApi.enqueueMapBuffer(backend->m_queue, pinBuf, clTrue, clMapRead | clMapWrite, 0, stagingBytes, 0, nullptr, nullptr, &pinErr);
            if (pinErr == clSuccess && mapped) {
                backend->m_pinnedBuf = pinBuf;
                backend->m_pinnedPtr = static_cast<std::byte*>(mapped);
                backend->m_pinnedSize = stagingBytes;
            } else if (bApi.releaseMemObject) {
                (void)bApi.releaseMemObject(pinBuf);
            }
        }
    }

    backend->m_info = Compute::BackendInfo {
        .kind = Compute::BackendKind::OpenCL,
        .name = "opencl-1.2-dlopen",
        .deviceName = deviceName,
        .kernelProfile = std::string(activeProfile)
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
    relKernel(m_kKvCacheAppendQuant);
    relKernel(m_kCausalConv1dSilu);
    relKernel(m_kDeltaNetPrepare);
    relKernel(m_kGatedRmsNormSilu);
    relKernel(m_kAddRmsNorm);
    relKernel(m_kFusedSwiGluQ4K);
    relKernel(m_kEmbF32);
    relKernel(m_kEmbQ4K);
    relKernel(m_kEmbQ5K);
    relKernel(m_kEmbQ6K);
    relKernel(m_kArgmaxStage1);
    relKernel(m_kArgmaxStage2);
    relKernel(m_kFilterLogits);
    relKernel(m_kApplyTokenPenalties);
    relKernel(m_kTopKStage1);
    relKernel(m_kTopKStage2);
    relKernel(m_kCopyFloatSlice);
    relKernel(m_kMatMatF32);
    relKernel(m_kMatMatQ4K);
    relKernel(m_kMatMatQ5K);
    relKernel(m_kMatMatQ6K);
    relKernel(m_kEmbBatchF32);
    relKernel(m_kEmbBatchQ4K);
    relKernel(m_kEmbBatchQ5K);
    relKernel(m_kEmbBatchQ6K);
    relKernel(m_kRmsNormBatch);
    relKernel(m_kAddRmsNormBatch);
    relKernel(m_kRopeBatch);
    relKernel(m_kKvCacheAppendBatch);
    relKernel(m_kKvCacheAppendBatchQuant);
    relKernel(m_kCausalConv1dSiluBatch);
    relKernel(m_kDeltaNetPrepareBatch);
    relKernel(m_kGatedDeltaNetBatch);
    relKernel(m_kGqaAttentionBatch);
    relKernel(m_kGqaSplitKStage1);
    relKernel(m_kGqaSplitKCombine);
    relKernel(m_kMatVecQ80);
    relKernel(m_kMatMatQ80);
    relKernel(m_kMatMatSmallQ4K);
    relKernel(m_kMatMatSmallQ5K);
    relKernel(m_kMatMatSmallQ6K);
    relKernel(m_kMatMatWmmaQ4K);
    relKernel(m_kMatMatWmmaQ5K);
    relKernel(m_kMatMatWmmaQ6K);
    relKernel(m_kGatedDeltaNetBatchRDNA4);
    relKernel(m_kGatedDeltaNetWyChunk16RDNA4);
    relKernel(m_kGqaFlashWmma256RDNA4);
    relKernel(m_kCausalConv1dSiluBatchSnap);
    relKernel(m_kGatedDeltaNetBatchSnap);
    relKernel(m_kGroupedRmsNorm);
    relKernel(m_kHcActivateLo);
    relKernel(m_kHcCombineStreams);
    relKernel(m_kHcResidualInject);
    relKernel(m_kHcResidualInjectAndNorm);
    relKernel(m_kF32ToF16);
    relKernel(m_kF16ToF32);
    relKernel(m_kMoeTopKRouter);
    relKernel(m_kMoeWeightedCombine);
    relKernel(m_kMoeMatVecF32);
    relKernel(m_kMoeMatVecQ4K);
    relKernel(m_kMoeMatVecQ5K);
    relKernel(m_kMoeMatVecQ6K);
    relKernel(m_kMoeMatVecQ80);
    relKernel(m_kMoeMatVecIQ4XS);
    relKernel(m_kMoeFusedSwiGluQ4K);
    relKernel(m_kMoeFusedSwiGluQ5K);
    relKernel(m_kMoeFusedSwiGluIQ4XS);
    relKernel(m_kCopyFloatSliceBatch);
    relKernel(m_kMatMatWmmaQ80);
    relKernel(m_kMoeBuildSchedule);
    relKernel(m_kMoeWmmaSwiGluQ4K);
    relKernel(m_kMoeWmmaSwiGluQ5K);
    relKernel(m_kMoeWmmaSwiGluIQ4XS);
    relKernel(m_kMoeWmmaQ4K);
    relKernel(m_kMoeWmmaQ5K);
    relKernel(m_kMoeWmmaQ6K);
    relKernel(m_kMoeWmmaIQ4XS);
    relKernel(m_kHeadRmsNormRope);
    relKernel(m_kKNormRopeKvStore);
    relKernel(m_kMtpConcatHc);
    relKernel(m_kQsaPoolKeys);
    relKernel(m_kQsaUpdateRawRing);
    relKernel(m_kQsaScorePools);
    relKernel(m_kQsaScorePoolsWmma);
    relKernel(m_kQsaScorePoolsWave32);
    relKernel(m_kQsaSelectTopKPools);
    relKernel(m_kGqaAttentionSparse);
    relKernel(m_kGqaAttentionBatchSparse);
    relKernel(m_kGqaSparseSplitKStage1RDNA4);
    relKernel(m_kGqaBatchSparseRDNA4);
    if (m_qsaScoresBuf && api.releaseMemObject)
        (void)api.releaseMemObject(m_qsaScoresBuf);
    m_qsaScoresBuf = nullptr;
    m_qsaScoresCap = 0;
    relKernel(m_kMoeMatVecQ5KSmallK);
    relKernel(m_kMoeDedupSwiGluQ4K);
    relKernel(m_kMoeDedupSwiGluQ5K);
    relKernel(m_kMoeDedupSwiGluIQ4XS);
    relKernel(m_kMoeDedupMatVecQ4K);
    relKernel(m_kMoeDedupMatVecQ5K);
    relKernel(m_kMoeDedupMatVecQ6K);
    relKernel(m_kMoeDedupMatVecIQ4XS);

    relKernel(m_kMatMatSmallQ80);
    if (m_pinnedBuf) {
        if (m_pinnedPtr && api.enqueueUnmapMemObject && m_queue)
            (void)api.enqueueUnmapMemObject(m_queue, m_pinnedBuf, m_pinnedPtr, 0, nullptr, nullptr);
        if (m_queue && api.finish)
            (void)api.finish(m_queue);
        if (api.releaseMemObject)
            (void)api.releaseMemObject(m_pinnedBuf);
        m_pinnedBuf = nullptr;
        m_pinnedPtr = nullptr;
        m_pinnedSize = 0;
    }

    if (m_argmaxVals && api.releaseMemObject)
        (void)api.releaseMemObject(m_argmaxVals);
    if (m_argmaxIds && api.releaseMemObject)
        (void)api.releaseMemObject(m_argmaxIds);
    if (m_topKStage1Vals && api.releaseMemObject)
        (void)api.releaseMemObject(m_topKStage1Vals);
    if (m_topKStage1Ids && api.releaseMemObject)
        (void)api.releaseMemObject(m_topKStage1Ids);
    if (m_gqaPartialOut && api.releaseMemObject)
        (void)api.releaseMemObject(m_gqaPartialOut);
    if (m_gqaPartialMax && api.releaseMemObject)
        (void)api.releaseMemObject(m_gqaPartialMax);
    if (m_gqaPartialDenom && api.releaseMemObject)
        (void)api.releaseMemObject(m_gqaPartialDenom);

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

std::expected<void, Compute::ErrorCode> OpenCLBackend::launch2DWithLocal(
    ClKernel kernel,
    std::size_t global0,
    std::size_t global1,
    std::size_t local0,
    std::size_t local1) const noexcept
{
    const auto& api = m_lib.api();
    const std::size_t global[2] { global0, global1 };
    const std::size_t local[2] { local0, local1 };
    if (api.enqueueNDRangeKernel(m_queue, kernel, 2, nullptr, global, local, 0, nullptr, nullptr) != clSuccess)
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
    const auto& api = m_lib.api();
    if (m_pinnedPtr && src.size() <= m_pinnedSize) {
        std::memcpy(m_pinnedPtr, src.data(), src.size());
        if (api.enqueueWriteBuffer(m_queue, it->second.handle, clTrue, dstOffset, src.size(), m_pinnedPtr, 0, nullptr, nullptr) != clSuccess)
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        return { };
    }
    if (api.enqueueWriteBuffer(m_queue, it->second.handle, clTrue, dstOffset, src.size(), src.data(), 0, nullptr, nullptr) != clSuccess)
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
    const auto& api = m_lib.api();
    if (m_pinnedPtr && dst.size() <= m_pinnedSize) {
        if (api.enqueueReadBuffer(m_queue, it->second.handle, clTrue, srcOffset, dst.size(), m_pinnedPtr, 0, nullptr, nullptr) != clSuccess)
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        std::memcpy(dst.data(), m_pinnedPtr, dst.size());
        return { };
    }
    if (api.enqueueReadBuffer(m_queue, it->second.handle, clTrue, srcOffset, dst.size(), dst.data(), 0, nullptr, nullptr) != clSuccess)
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
    return launch1DWithLocal(m_kMatVecF32, rows * 128, 128);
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
    float scale,
    Compute::KvCacheType kvType)
{
    if (numQHeads == 0 || numKVHeads == 0 || headDim == 0 || seqLen == 0 || (numQHeads % numKVHeads) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if ((kvType == Compute::KvCacheType::Q8_0 || kvType == Compute::KvCacheType::Q4_0) && (headDim % 32) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(scale))
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto qElems = checkedMul(numQHeads, headDim);
    const auto kvHeadDim = checkedMul(numKVHeads, headDim);
    const auto qBytes = qElems ? floatBytes(*qElems) : std::nullopt;
    const std::size_t rowBytes = kvHeadDim ? Compute::kvCacheRowBytes(kvType, *kvHeadDim) : 0;
    const auto kvBytes = (rowBytes > 0) ? checkedMul(seqLen, rowBytes) : std::nullopt;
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
    const auto kvt = static_cast<ClUInt>(kvType);

    // Wave32 ds_bpermute GQA-grouped Split-K FlashDecoding distributes long KV sequences across up to 64 splits/head.
    if (m_kGqaSplitKStage1 && m_kGqaSplitKCombine && headDim == 256 && numQHeads <= 64 && seqLen >= 128) {
        const ClUInt maxSplitK = std::min<ClUInt>(64U, static_cast<ClUInt>(1024U / numQHeads));
        const ClUInt splitK = std::clamp<ClUInt>(static_cast<ClUInt>(seqLen / 128U), 1U, maxSplitK);
        const std::size_t groupSize = numQHeads / numKVHeads;
        const std::size_t localWaves = (groupSize <= 8) ? groupSize : 1;
        if (!setArg(api, m_kGqaSplitKStage1, 0, m_gqaPartialOut)
            || !setArg(api, m_kGqaSplitKStage1, 1, m_gqaPartialMax)
            || !setArg(api, m_kGqaSplitKStage1, 2, m_gqaPartialDenom)
            || !setArg(api, m_kGqaSplitKStage1, 3, *qBuf)
            || !setArg(api, m_kGqaSplitKStage1, 4, *kBuf)
            || !setArg(api, m_kGqaSplitKStage1, 5, *vBuf)
            || !setArg(api, m_kGqaSplitKStage1, 6, nqh)
            || !setArg(api, m_kGqaSplitKStage1, 7, nkvh)
            || !setArg(api, m_kGqaSplitKStage1, 8, sl)
            || !setArg(api, m_kGqaSplitKStage1, 9, splitK)
            || !setArg(api, m_kGqaSplitKStage1, 10, scale)
            || !setArg(api, m_kGqaSplitKStage1, 11, kvt)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        if (auto ok = launch2DWithLocal(m_kGqaSplitKStage1, numQHeads * 32, splitK, localWaves * 32, 1); !ok)
            return ok;

        if (!setArg(api, m_kGqaSplitKCombine, 0, *outBuf)
            || !setArg(api, m_kGqaSplitKCombine, 1, m_gqaPartialOut)
            || !setArg(api, m_kGqaSplitKCombine, 2, m_gqaPartialMax)
            || !setArg(api, m_kGqaSplitKCombine, 3, m_gqaPartialDenom)
            || !setArg(api, m_kGqaSplitKCombine, 4, nqh)
            || !setArg(api, m_kGqaSplitKCombine, 5, splitK)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch1DWithLocal(m_kGqaSplitKCombine, numQHeads * 32, 32);
    }

    if (!setArg(api, m_kGqaAttention, 0, *outBuf)
        || !setArg(api, m_kGqaAttention, 1, *qBuf)
        || !setArg(api, m_kGqaAttention, 2, *kBuf)
        || !setArg(api, m_kGqaAttention, 3, *vBuf)
        || !setArg(api, m_kGqaAttention, 4, nqh)
        || !setArg(api, m_kGqaAttention, 5, nkvh)
        || !setArg(api, m_kGqaAttention, 6, hd)
        || !setArg(api, m_kGqaAttention, 7, sl)
        || !setArg(api, m_kGqaAttention, 8, scale)
        || !setArg(api, m_kGqaAttention, 9, kvt)) {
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
    std::size_t kvDim,
    Compute::KvCacheType kvType) noexcept
{
    if (kvDim == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t rowBytes = Compute::kvCacheRowBytes(kvType, kvDim);
    if (rowBytes == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto nextPos = (position < std::numeric_limits<std::size_t>::max())
        ? std::optional<std::size_t>(position + 1)
        : std::nullopt;
    const auto cacheBytes = nextPos ? checkedMul(*nextPos, rowBytes) : std::nullopt;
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
    if (kvType == Compute::KvCacheType::F32) {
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

    const auto kvt = static_cast<ClUInt>(kvType);
    if (!setArg(api, m_kKvCacheAppendQuant, 0, *kcBuf)
        || !setArg(api, m_kKvCacheAppendQuant, 1, *vcBuf)
        || !setArg(api, m_kKvCacheAppendQuant, 2, *ksBuf)
        || !setArg(api, m_kKvCacheAppendQuant, 3, *vsBuf)
        || !setArg(api, m_kKvCacheAppendQuant, 4, pos)
        || !setArg(api, m_kKvCacheAppendQuant, 5, dim)
        || !setArg(api, m_kKvCacheAppendQuant, 6, kvt)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    const std::size_t workItems = (kvType == Compute::KvCacheType::F16) ? kvDim : (kvDim / 32);
    return launch1D(m_kKvCacheAppendQuant, workItems);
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

std::expected<void, Compute::ErrorCode> OpenCLBackend::argmax(
    Compute::BufferId outVal,
    Compute::BufferId outIdx,
    Compute::BufferId x,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto xBytes = floatBytes(count);
    if (!xBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto vBuf = requireBuffer(outVal, sizeof(float));
    auto iBuf = requireBuffer(outIdx, sizeof(ClUInt));
    auto xBuf = requireBuffer(x, *xBytes);
    if (!vBuf)
        return std::unexpected(vBuf.error());
    if (!iBuf)
        return std::unexpected(iBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(count);
    constexpr ClUInt numGroups = 64;
    if (!setArg(api, m_kArgmaxStage1, 0, m_argmaxVals)
        || !setArg(api, m_kArgmaxStage1, 1, m_argmaxIds)
        || !setArg(api, m_kArgmaxStage1, 2, *xBuf)
        || !setArg(api, m_kArgmaxStage1, 3, c)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    if (auto ok = launch1DWithLocal(m_kArgmaxStage1, numGroups * 256, 256); !ok)
        return ok;

    if (!setArg(api, m_kArgmaxStage2, 0, *vBuf)
        || !setArg(api, m_kArgmaxStage2, 1, *iBuf)
        || !setArg(api, m_kArgmaxStage2, 2, m_argmaxVals)
        || !setArg(api, m_kArgmaxStage2, 3, m_argmaxIds)
        || !setArg(api, m_kArgmaxStage2, 4, numGroups)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kArgmaxStage2, 64, 64);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::filterLogitsAbove(
    Compute::BufferId outVals,
    Compute::BufferId outIds,
    Compute::BufferId outCount,
    Compute::BufferId x,
    Compute::BufferId maxValBuf,
    std::size_t count,
    float margin,
    std::size_t maxOut) noexcept
{
    if (count == 0 || maxOut == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(margin) || margin < 0.0F)
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto xBytes = floatBytes(count);
    const auto ovBytes = floatBytes(maxOut);
    const auto oiBytes = checkedMul(maxOut, sizeof(ClUInt));
    if (!xBytes || !ovBytes || !oiBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto ovBuf = requireBuffer(outVals, *ovBytes);
    auto oiBuf = requireBuffer(outIds, *oiBytes);
    auto ocBuf = requireBuffer(outCount, sizeof(ClUInt));
    auto xBuf = requireBuffer(x, *xBytes);
    auto mBuf = requireBuffer(maxValBuf, sizeof(float));
    if (!ovBuf)
        return std::unexpected(ovBuf.error());
    if (!oiBuf)
        return std::unexpected(oiBuf.error());
    if (!ocBuf)
        return std::unexpected(ocBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    if (!mBuf)
        return std::unexpected(mBuf.error());

    const auto& api = m_lib.api();
    const ClUInt zero = 0;
    if (api.enqueueWriteBuffer(m_queue, *ocBuf, clTrue, 0, sizeof(zero), &zero, 0, nullptr, nullptr) != clSuccess)
        return std::unexpected(Compute::ErrorCode::BackendFailure);

    const auto c = static_cast<ClUInt>(count);
    const auto mo = static_cast<ClUInt>(maxOut);
    if (!setArg(api, m_kFilterLogits, 0, *ovBuf)
        || !setArg(api, m_kFilterLogits, 1, *oiBuf)
        || !setArg(api, m_kFilterLogits, 2, *ocBuf)
        || !setArg(api, m_kFilterLogits, 3, *xBuf)
        || !setArg(api, m_kFilterLogits, 4, *mBuf)
        || !setArg(api, m_kFilterLogits, 5, c)
        || !setArg(api, m_kFilterLogits, 6, margin)
        || !setArg(api, m_kFilterLogits, 7, mo)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kFilterLogits, count);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::applyTokenPenalties(
    Compute::BufferId logits,
    std::size_t vocabCount,
    Compute::BufferId seenIds,
    std::size_t seenCount,
    float repetitionPenalty,
    float presencePenalty,
    std::size_t tokenOffset) noexcept
{
    if (vocabCount == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(repetitionPenalty) || repetitionPenalty <= 0.0F || !std::isfinite(presencePenalty))
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto lBytes = floatBytes(vocabCount);
    if (!lBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto lBuf = requireBuffer(logits, *lBytes);
    if (!lBuf)
        return std::unexpected(lBuf.error());
    if (seenCount == 0)
        return { };
    const auto sBytes = checkedMul(seenCount, sizeof(ClUInt));
    if (!sBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto sBuf = requireBuffer(seenIds, *sBytes);
    if (!sBuf)
        return std::unexpected(sBuf.error());

    const bool applyRep = std::abs(repetitionPenalty - 1.0F) > 1e-6F;
    if (!applyRep && presencePenalty == 0.0F)
        return { };

    const auto& api = m_lib.api();
    const auto v = static_cast<ClUInt>(vocabCount);
    const auto sc = static_cast<ClUInt>(seenCount);
    const ClUInt applyRepU = applyRep ? 1U : 0U;
    const auto tokOff = static_cast<ClUInt>(tokenOffset);
    if (!setArg(api, m_kApplyTokenPenalties, 0, *lBuf)
        || !setArg(api, m_kApplyTokenPenalties, 1, v)
        || !setArg(api, m_kApplyTokenPenalties, 2, *sBuf)
        || !setArg(api, m_kApplyTokenPenalties, 3, sc)
        || !setArg(api, m_kApplyTokenPenalties, 4, repetitionPenalty)
        || !setArg(api, m_kApplyTokenPenalties, 5, presencePenalty)
        || !setArg(api, m_kApplyTokenPenalties, 6, applyRepU)
        || !setArg(api, m_kApplyTokenPenalties, 7, tokOff)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kApplyTokenPenalties, seenCount);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::topKSelect(
    Compute::BufferId outVals,
    Compute::BufferId outIds,
    Compute::BufferId x,
    std::size_t count,
    std::size_t k) noexcept
{
    if (count == 0 || k == 0 || k > 256 || k > count)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto xBytes = floatBytes(count);
    const auto ovBytes = floatBytes(k);
    const auto oiBytes = checkedMul(k, sizeof(ClUInt));
    if (!xBytes || !ovBytes || !oiBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto ovBuf = requireBuffer(outVals, *ovBytes);
    auto oiBuf = requireBuffer(outIds, *oiBytes);
    auto xBuf = requireBuffer(x, *xBytes);
    if (!ovBuf)
        return std::unexpected(ovBuf.error());
    if (!oiBuf)
        return std::unexpected(oiBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(count);
    const auto ku = static_cast<ClUInt>(k);
    const ClUInt numGroups = std::clamp<ClUInt>(static_cast<ClUInt>((count + 511U) / 512U), 1U, 64U);
    if (numGroups == 1U) {
        if (!setArg(api, m_kTopKStage1, 0, *ovBuf)
            || !setArg(api, m_kTopKStage1, 1, *oiBuf)
            || !setArg(api, m_kTopKStage1, 2, *xBuf)
            || !setArg(api, m_kTopKStage1, 3, c)
            || !setArg(api, m_kTopKStage1, 4, ku)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch1DWithLocal(m_kTopKStage1, 256, 256);
    }

    if (!setArg(api, m_kTopKStage1, 0, m_topKStage1Vals)
        || !setArg(api, m_kTopKStage1, 1, m_topKStage1Ids)
        || !setArg(api, m_kTopKStage1, 2, *xBuf)
        || !setArg(api, m_kTopKStage1, 3, c)
        || !setArg(api, m_kTopKStage1, 4, ku)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    if (auto ok = launch1DWithLocal(m_kTopKStage1, static_cast<std::size_t>(numGroups) * 256U, 256); !ok)
        return ok;

    const ClUInt stage1Count = numGroups * ku;
    if (!setArg(api, m_kTopKStage2, 0, *ovBuf)
        || !setArg(api, m_kTopKStage2, 1, *oiBuf)
        || !setArg(api, m_kTopKStage2, 2, m_topKStage1Vals)
        || !setArg(api, m_kTopKStage2, 3, m_topKStage1Ids)
        || !setArg(api, m_kTopKStage2, 4, stage1Count)
        || !setArg(api, m_kTopKStage2, 5, ku)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kTopKStage2, 256, 256);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::copyFloatSlice(
    Compute::BufferId dst,
    Compute::BufferId src,
    std::size_t srcOffsetElems,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (srcOffsetElems > std::numeric_limits<std::size_t>::max() - count)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    const auto dBytes = floatBytes(count);
    const auto sBytes = floatBytes(srcOffsetElems + count);
    if (!dBytes || !sBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto sBuf = requireBuffer(src, *sBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());

    const auto& api = m_lib.api();
    const auto off = static_cast<ClUInt>(srcOffsetElems);
    const auto c = static_cast<ClUInt>(count);
    if (!setArg(api, m_kCopyFloatSlice, 0, *dBuf)
        || !setArg(api, m_kCopyFloatSlice, 1, *sBuf)
        || !setArg(api, m_kCopyFloatSlice, 2, off)
        || !setArg(api, m_kCopyFloatSlice, 3, c)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kCopyFloatSlice, count);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::matMatF32(
    Compute::BufferId dst,
    Compute::BufferId weights,
    Compute::BufferId mat,
    std::size_t rows,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (rows == 0 || cols == 0 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto dstElems = checkedMul(batch, rows);
    const auto wElems = checkedMul(rows, cols);
    const auto mElems = checkedMul(batch, cols);
    const auto dBytes = dstElems ? floatBytes(*dstElems) : std::nullopt;
    const auto wBytes = wElems ? floatBytes(*wElems) : std::nullopt;
    const auto mBytes = mElems ? floatBytes(*mElems) : std::nullopt;
    if (!dBytes || !wBytes || !mBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(weights, *wBytes);
    auto mBuf = requireBuffer(mat, *mBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!mBuf)
        return std::unexpected(mBuf.error());

    const auto& api = m_lib.api();
    const auto r = static_cast<ClUInt>(rows);
    const auto c = static_cast<ClUInt>(cols);
    const auto b = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kMatMatF32, 0, *dBuf)
        || !setArg(api, m_kMatMatF32, 1, *wBuf)
        || !setArg(api, m_kMatMatF32, 2, *mBuf)
        || !setArg(api, m_kMatMatF32, 3, r)
        || !setArg(api, m_kMatMatF32, 4, c)
        || !setArg(api, m_kMatMatF32, 5, b)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kMatMatF32, ((rows + 63) / 64) * 128, (batch + 31) / 32, 128, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::matMatQ4K(
    Compute::BufferId dst,
    Compute::BufferId q4kWeights,
    Compute::BufferId mat,
    std::size_t rows,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (rows == 0 || cols == 0 || batch == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto blocks = checkedMul(rows, cols / 256);
    const auto wBytes = blocks ? checkedMul(*blocks, 144) : std::nullopt;
    const auto dstElems = checkedMul(batch, rows);
    const auto mElems = checkedMul(batch, cols);
    const auto dBytes = dstElems ? floatBytes(*dstElems) : std::nullopt;
    const auto mBytes = mElems ? floatBytes(*mElems) : std::nullopt;
    if (!wBytes || !dBytes || !mBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q4kWeights, *wBytes);
    auto mBuf = requireBuffer(mat, *mBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!mBuf)
        return std::unexpected(mBuf.error());

    const auto& api = m_lib.api();
    const auto r = static_cast<ClUInt>(rows);
    const auto c = static_cast<ClUInt>(cols);
    const auto b = static_cast<ClUInt>(batch);
    if (m_kMatMatSmallQ4K && batch <= 4) {
        if (!setArg(api, m_kMatMatSmallQ4K, 0, *dBuf)
            || !setArg(api, m_kMatMatSmallQ4K, 1, *wBuf)
            || !setArg(api, m_kMatMatSmallQ4K, 2, *mBuf)
            || !setArg(api, m_kMatMatSmallQ4K, 3, r)
            || !setArg(api, m_kMatMatSmallQ4K, 4, c)
            || !setArg(api, m_kMatMatSmallQ4K, 5, b)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch1DWithLocal(m_kMatMatSmallQ4K, rows * 32, 32);
    }
    if (m_kMatMatWmmaQ4K) {
        if (!setArg(api, m_kMatMatWmmaQ4K, 0, *dBuf)
            || !setArg(api, m_kMatMatWmmaQ4K, 1, *wBuf)
            || !setArg(api, m_kMatMatWmmaQ4K, 2, *mBuf)
            || !setArg(api, m_kMatMatWmmaQ4K, 3, r)
            || !setArg(api, m_kMatMatWmmaQ4K, 4, c)
            || !setArg(api, m_kMatMatWmmaQ4K, 5, b)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch2DWithLocal(m_kMatMatWmmaQ4K, ((rows + 63) / 64) * 128, (batch + 63) / 64, 128, 1);
    }
    if (!setArg(api, m_kMatMatQ4K, 0, *dBuf)
        || !setArg(api, m_kMatMatQ4K, 1, *wBuf)
        || !setArg(api, m_kMatMatQ4K, 2, *mBuf)
        || !setArg(api, m_kMatMatQ4K, 3, r)
        || !setArg(api, m_kMatMatQ4K, 4, c)
        || !setArg(api, m_kMatMatQ4K, 5, b)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kMatMatQ4K, ((rows + 63) / 64) * 128, (batch + 31) / 32, 128, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::matMatQ5K(
    Compute::BufferId dst,
    Compute::BufferId q5kWeights,
    Compute::BufferId mat,
    std::size_t rows,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (rows == 0 || cols == 0 || batch == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto blocks = checkedMul(rows, cols / 256);
    const auto wBytes = blocks ? checkedMul(*blocks, 176) : std::nullopt;
    const auto dstElems = checkedMul(batch, rows);
    const auto mElems = checkedMul(batch, cols);
    const auto dBytes = dstElems ? floatBytes(*dstElems) : std::nullopt;
    const auto mBytes = mElems ? floatBytes(*mElems) : std::nullopt;
    if (!wBytes || !dBytes || !mBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q5kWeights, *wBytes);
    auto mBuf = requireBuffer(mat, *mBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!mBuf)
        return std::unexpected(mBuf.error());

    const auto& api = m_lib.api();
    const auto r = static_cast<ClUInt>(rows);
    const auto c = static_cast<ClUInt>(cols);
    const auto b = static_cast<ClUInt>(batch);
    if (m_kMatMatSmallQ5K && batch <= 4) {
        if (!setArg(api, m_kMatMatSmallQ5K, 0, *dBuf)
            || !setArg(api, m_kMatMatSmallQ5K, 1, *wBuf)
            || !setArg(api, m_kMatMatSmallQ5K, 2, *mBuf)
            || !setArg(api, m_kMatMatSmallQ5K, 3, r)
            || !setArg(api, m_kMatMatSmallQ5K, 4, c)
            || !setArg(api, m_kMatMatSmallQ5K, 5, b)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch1DWithLocal(m_kMatMatSmallQ5K, rows * 32, 32);
    }
    if (m_kMatMatWmmaQ5K) {
        if (!setArg(api, m_kMatMatWmmaQ5K, 0, *dBuf)
            || !setArg(api, m_kMatMatWmmaQ5K, 1, *wBuf)
            || !setArg(api, m_kMatMatWmmaQ5K, 2, *mBuf)
            || !setArg(api, m_kMatMatWmmaQ5K, 3, r)
            || !setArg(api, m_kMatMatWmmaQ5K, 4, c)
            || !setArg(api, m_kMatMatWmmaQ5K, 5, b)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch2DWithLocal(m_kMatMatWmmaQ5K, ((rows + 63) / 64) * 128, (batch + 63) / 64, 128, 1);
    }
    if (!setArg(api, m_kMatMatQ5K, 0, *dBuf)
        || !setArg(api, m_kMatMatQ5K, 1, *wBuf)
        || !setArg(api, m_kMatMatQ5K, 2, *mBuf)
        || !setArg(api, m_kMatMatQ5K, 3, r)
        || !setArg(api, m_kMatMatQ5K, 4, c)
        || !setArg(api, m_kMatMatQ5K, 5, b)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kMatMatQ5K, ((rows + 63) / 64) * 128, (batch + 31) / 32, 128, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::matMatQ6K(
    Compute::BufferId dst,
    Compute::BufferId q6kWeights,
    Compute::BufferId mat,
    std::size_t rows,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (rows == 0 || cols == 0 || batch == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto blocks = checkedMul(rows, cols / 256);
    const auto wBytes = blocks ? checkedMul(*blocks, 210) : std::nullopt;
    const auto dstElems = checkedMul(batch, rows);
    const auto mElems = checkedMul(batch, cols);
    const auto dBytes = dstElems ? floatBytes(*dstElems) : std::nullopt;
    const auto mBytes = mElems ? floatBytes(*mElems) : std::nullopt;
    if (!wBytes || !dBytes || !mBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q6kWeights, *wBytes);
    auto mBuf = requireBuffer(mat, *mBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!mBuf)
        return std::unexpected(mBuf.error());

    const auto& api = m_lib.api();
    const auto r = static_cast<ClUInt>(rows);
    const auto c = static_cast<ClUInt>(cols);
    const auto b = static_cast<ClUInt>(batch);
    if (m_kMatMatSmallQ6K && batch <= 4) {
        if (!setArg(api, m_kMatMatSmallQ6K, 0, *dBuf)
            || !setArg(api, m_kMatMatSmallQ6K, 1, *wBuf)
            || !setArg(api, m_kMatMatSmallQ6K, 2, *mBuf)
            || !setArg(api, m_kMatMatSmallQ6K, 3, r)
            || !setArg(api, m_kMatMatSmallQ6K, 4, c)
            || !setArg(api, m_kMatMatSmallQ6K, 5, b)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch1DWithLocal(m_kMatMatSmallQ6K, rows * 32, 32);
    }
    if (m_kMatMatWmmaQ6K) {
        if (!setArg(api, m_kMatMatWmmaQ6K, 0, *dBuf)
            || !setArg(api, m_kMatMatWmmaQ6K, 1, *wBuf)
            || !setArg(api, m_kMatMatWmmaQ6K, 2, *mBuf)
            || !setArg(api, m_kMatMatWmmaQ6K, 3, r)
            || !setArg(api, m_kMatMatWmmaQ6K, 4, c)
            || !setArg(api, m_kMatMatWmmaQ6K, 5, b)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch2DWithLocal(m_kMatMatWmmaQ6K, ((rows + 63) / 64) * 128, (batch + 63) / 64, 128, 1);
    }
    if (!setArg(api, m_kMatMatQ6K, 0, *dBuf)
        || !setArg(api, m_kMatMatQ6K, 1, *wBuf)
        || !setArg(api, m_kMatMatQ6K, 2, *mBuf)
        || !setArg(api, m_kMatMatQ6K, 3, r)
        || !setArg(api, m_kMatMatQ6K, 4, c)
        || !setArg(api, m_kMatMatQ6K, 5, b)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kMatMatQ6K, ((rows + 63) / 64) * 128, (batch + 31) / 32, 128, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::embeddingLookupBatchF32(
    Compute::BufferId dst,
    Compute::BufferId weights,
    Compute::BufferId tokenIds,
    std::size_t vocabSize,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (vocabSize == 0 || cols == 0 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto dstElems = checkedMul(batch, cols);
    const auto wElems = checkedMul(vocabSize, cols);
    const auto dBytes = dstElems ? floatBytes(*dstElems) : std::nullopt;
    const auto wBytes = wElems ? floatBytes(*wElems) : std::nullopt;
    const auto tBytes = checkedMul(batch, sizeof(ClUInt));
    if (!dBytes || !wBytes || !tBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(weights, *wBytes);
    auto tBuf = requireBuffer(tokenIds, *tBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!tBuf)
        return std::unexpected(tBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(cols);
    const auto b = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kEmbBatchF32, 0, *dBuf)
        || !setArg(api, m_kEmbBatchF32, 1, *wBuf)
        || !setArg(api, m_kEmbBatchF32, 2, *tBuf)
        || !setArg(api, m_kEmbBatchF32, 3, c)
        || !setArg(api, m_kEmbBatchF32, 4, b)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kEmbBatchF32, *dstElems);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::embeddingLookupBatchQ4K(
    Compute::BufferId dst,
    Compute::BufferId q4kWeights,
    Compute::BufferId tokenIds,
    std::size_t vocabSize,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (vocabSize == 0 || cols == 0 || batch == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t bpr = cols / 256;
    const auto totalBlocks = checkedMul(vocabSize, bpr);
    const auto wBytes = totalBlocks ? checkedMul(*totalBlocks, 144) : std::nullopt;
    const auto dstElems = checkedMul(batch, cols);
    const auto dBytes = dstElems ? floatBytes(*dstElems) : std::nullopt;
    const auto tBytes = checkedMul(batch, sizeof(ClUInt));
    if (!wBytes || !dBytes || !tBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q4kWeights, *wBytes);
    auto tBuf = requireBuffer(tokenIds, *tBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!tBuf)
        return std::unexpected(tBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(cols);
    if (!setArg(api, m_kEmbBatchQ4K, 0, *dBuf)
        || !setArg(api, m_kEmbBatchQ4K, 1, *wBuf)
        || !setArg(api, m_kEmbBatchQ4K, 2, *tBuf)
        || !setArg(api, m_kEmbBatchQ4K, 3, c)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kEmbBatchQ4K, bpr * 32, batch, 32, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::embeddingLookupBatchQ5K(
    Compute::BufferId dst,
    Compute::BufferId q5kWeights,
    Compute::BufferId tokenIds,
    std::size_t vocabSize,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (vocabSize == 0 || cols == 0 || batch == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t bpr = cols / 256;
    const auto totalBlocks = checkedMul(vocabSize, bpr);
    const auto wBytes = totalBlocks ? checkedMul(*totalBlocks, 176) : std::nullopt;
    const auto dstElems = checkedMul(batch, cols);
    const auto dBytes = dstElems ? floatBytes(*dstElems) : std::nullopt;
    const auto tBytes = checkedMul(batch, sizeof(ClUInt));
    if (!wBytes || !dBytes || !tBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q5kWeights, *wBytes);
    auto tBuf = requireBuffer(tokenIds, *tBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!tBuf)
        return std::unexpected(tBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(cols);
    if (!setArg(api, m_kEmbBatchQ5K, 0, *dBuf)
        || !setArg(api, m_kEmbBatchQ5K, 1, *wBuf)
        || !setArg(api, m_kEmbBatchQ5K, 2, *tBuf)
        || !setArg(api, m_kEmbBatchQ5K, 3, c)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kEmbBatchQ5K, bpr * 32, batch, 32, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::embeddingLookupBatchQ6K(
    Compute::BufferId dst,
    Compute::BufferId q6kWeights,
    Compute::BufferId tokenIds,
    std::size_t vocabSize,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (vocabSize == 0 || cols == 0 || batch == 0 || (cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t bpr = cols / 256;
    const auto totalBlocks = checkedMul(vocabSize, bpr);
    const auto wBytes = totalBlocks ? checkedMul(*totalBlocks, 210) : std::nullopt;
    const auto dstElems = checkedMul(batch, cols);
    const auto dBytes = dstElems ? floatBytes(*dstElems) : std::nullopt;
    const auto tBytes = checkedMul(batch, sizeof(ClUInt));
    if (!wBytes || !dBytes || !tBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q6kWeights, *wBytes);
    auto tBuf = requireBuffer(tokenIds, *tBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!tBuf)
        return std::unexpected(tBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(cols);
    if (!setArg(api, m_kEmbBatchQ6K, 0, *dBuf)
        || !setArg(api, m_kEmbBatchQ6K, 1, *wBuf)
        || !setArg(api, m_kEmbBatchQ6K, 2, *tBuf)
        || !setArg(api, m_kEmbBatchQ6K, 3, c)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kEmbBatchQ6K, bpr * 32, batch, 32, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::rmsNormBatch(
    Compute::BufferId dst,
    Compute::BufferId x,
    Compute::BufferId weight,
    std::size_t count,
    std::size_t batch,
    float eps) noexcept
{
    if (count == 0 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto totalElems = checkedMul(batch, count);
    const auto totalBytes = totalElems ? floatBytes(*totalElems) : std::nullopt;
    const auto wBytes = floatBytes(count);
    if (!totalBytes || !wBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *totalBytes);
    auto xBuf = requireBuffer(x, *totalBytes);
    auto wBuf = requireBuffer(weight, *wBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!xBuf)
        return std::unexpected(xBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());

    const auto& api = m_lib.api();
    const auto c = static_cast<ClUInt>(count);
    if (!setArg(api, m_kRmsNormBatch, 0, *dBuf)
        || !setArg(api, m_kRmsNormBatch, 1, *xBuf)
        || !setArg(api, m_kRmsNormBatch, 2, *wBuf)
        || !setArg(api, m_kRmsNormBatch, 3, c)
        || !setArg(api, m_kRmsNormBatch, 4, eps)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kRmsNormBatch, batch * 256, 256);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::addRmsNormBatch(
    Compute::BufferId normOut,
    Compute::BufferId xInOut,
    Compute::BufferId residual,
    Compute::BufferId weight,
    std::size_t count,
    std::size_t batch,
    float eps) noexcept
{
    if (count == 0 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto totalElems = checkedMul(batch, count);
    const auto totalBytes = totalElems ? floatBytes(*totalElems) : std::nullopt;
    const auto wBytes = floatBytes(count);
    if (!totalBytes || !wBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto outBuf = requireBuffer(normOut, *totalBytes);
    auto xBuf = requireBuffer(xInOut, *totalBytes);
    auto rBuf = requireBuffer(residual, *totalBytes);
    auto wBuf = requireBuffer(weight, *wBytes);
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
    if (!setArg(api, m_kAddRmsNormBatch, 0, *outBuf)
        || !setArg(api, m_kAddRmsNormBatch, 1, *xBuf)
        || !setArg(api, m_kAddRmsNormBatch, 2, *rBuf)
        || !setArg(api, m_kAddRmsNormBatch, 3, *wBuf)
        || !setArg(api, m_kAddRmsNormBatch, 4, c)
        || !setArg(api, m_kAddRmsNormBatch, 5, eps)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kAddRmsNormBatch, batch * 256, 256);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::ropeBatch(
    Compute::BufferId dst,
    Compute::BufferId src,
    std::size_t numHeads,
    std::size_t headDim,
    std::size_t posStart,
    float thetaBase,
    std::size_t rotaryDim,
    std::size_t batch) noexcept
{
    const std::size_t effectiveRotary = (rotaryDim == 0) ? headDim : rotaryDim;
    if (batch == 0 || numHeads == 0 || headDim == 0 || (headDim % 2) != 0 || effectiveRotary == 0 || effectiveRotary > headDim || (effectiveRotary % 2) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(thetaBase) || thetaBase <= 0.0F)
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto tokElems = checkedMul(numHeads, headDim);
    const auto totalElems = tokElems ? checkedMul(batch, *tokElems) : std::nullopt;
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
    const auto ps = static_cast<ClUInt>(posStart);
    const auto b = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kRopeBatch, 0, *dBuf)
        || !setArg(api, m_kRopeBatch, 1, *sBuf)
        || !setArg(api, m_kRopeBatch, 2, nh)
        || !setArg(api, m_kRopeBatch, 3, hd)
        || !setArg(api, m_kRopeBatch, 4, rd)
        || !setArg(api, m_kRopeBatch, 5, ps)
        || !setArg(api, m_kRopeBatch, 6, thetaBase)
        || !setArg(api, m_kRopeBatch, 7, b)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    const std::size_t stride = headDim - (effectiveRotary / 2);
    return launch1D(m_kRopeBatch, batch * numHeads * stride);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::kvCacheAppendBatch(
    Compute::BufferId kCache,
    Compute::BufferId vCache,
    Compute::BufferId kSrc,
    Compute::BufferId vSrc,
    std::size_t posStart,
    std::size_t kvDim,
    std::size_t batch,
    Compute::KvCacheType kvType) noexcept
{
    if (kvDim == 0 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t rowBytes = Compute::kvCacheRowBytes(kvType, kvDim);
    if (rowBytes == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (posStart > std::numeric_limits<std::size_t>::max() - batch)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    const auto srcElems = checkedMul(batch, kvDim);
    const auto cacheBytes = checkedMul(posStart + batch, rowBytes);
    const auto srcBytes = srcElems ? floatBytes(*srcElems) : std::nullopt;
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
    const auto ps = static_cast<ClUInt>(posStart);
    const auto dim = static_cast<ClUInt>(kvDim);
    const auto b = static_cast<ClUInt>(batch);
    if (kvType == Compute::KvCacheType::F32) {
        if (!setArg(api, m_kKvCacheAppendBatch, 0, *kcBuf)
            || !setArg(api, m_kKvCacheAppendBatch, 1, *vcBuf)
            || !setArg(api, m_kKvCacheAppendBatch, 2, *ksBuf)
            || !setArg(api, m_kKvCacheAppendBatch, 3, *vsBuf)
            || !setArg(api, m_kKvCacheAppendBatch, 4, ps)
            || !setArg(api, m_kKvCacheAppendBatch, 5, dim)
            || !setArg(api, m_kKvCacheAppendBatch, 6, b)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch1D(m_kKvCacheAppendBatch, *srcElems);
    }

    const auto kvt = static_cast<ClUInt>(kvType);
    if (!setArg(api, m_kKvCacheAppendBatchQuant, 0, *kcBuf)
        || !setArg(api, m_kKvCacheAppendBatchQuant, 1, *vcBuf)
        || !setArg(api, m_kKvCacheAppendBatchQuant, 2, *ksBuf)
        || !setArg(api, m_kKvCacheAppendBatchQuant, 3, *vsBuf)
        || !setArg(api, m_kKvCacheAppendBatchQuant, 4, ps)
        || !setArg(api, m_kKvCacheAppendBatchQuant, 5, dim)
        || !setArg(api, m_kKvCacheAppendBatchQuant, 6, b)
        || !setArg(api, m_kKvCacheAppendBatchQuant, 7, kvt)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    const std::size_t workItems = (kvType == Compute::KvCacheType::F16) ? *srcElems : (batch * (kvDim / 32));
    return launch1D(m_kKvCacheAppendBatchQuant, workItems);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::causalConv1dSiluBatch(
    Compute::BufferId out,
    Compute::BufferId convState,
    Compute::BufferId input,
    Compute::BufferId weights,
    std::size_t convDim,
    std::size_t kernelSize,
    std::size_t batch) noexcept
{
    if (convDim == 0 || kernelSize < 2 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t stateWidth = kernelSize - 1;
    const auto vecElems = checkedMul(batch, convDim);
    const auto stateElems = checkedMul(convDim, stateWidth);
    const auto wElems = checkedMul(convDim, kernelSize);
    const auto vecBytes = vecElems ? floatBytes(*vecElems) : std::nullopt;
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
    const auto b = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kCausalConv1dSiluBatch, 0, *oBuf)
        || !setArg(api, m_kCausalConv1dSiluBatch, 1, *sBuf)
        || !setArg(api, m_kCausalConv1dSiluBatch, 2, *iBuf)
        || !setArg(api, m_kCausalConv1dSiluBatch, 3, *wBuf)
        || !setArg(api, m_kCausalConv1dSiluBatch, 4, cd)
        || !setArg(api, m_kCausalConv1dSiluBatch, 5, ks)
        || !setArg(api, m_kCausalConv1dSiluBatch, 6, b)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kCausalConv1dSiluBatch, convDim);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::deltaNetPrepareBatch(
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
    float eps,
    std::size_t batch) noexcept
{
    if (batch == 0 || numKHeads == 0 || numVHeads == 0 || stateDim == 0 || (numVHeads % numKHeads) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const auto kElems = checkedMul(numKHeads, stateDim);
    const auto vElems = checkedMul(numVHeads, stateDim);
    const auto qkvElems = (kElems && vElems && *kElems <= std::numeric_limits<std::size_t>::max() / 2 && 2 * *kElems <= std::numeric_limits<std::size_t>::max() - *vElems)
        ? std::optional<std::size_t>(2 * *kElems + *vElems)
        : std::nullopt;
    const auto bvElems = vElems ? checkedMul(batch, *vElems) : std::nullopt;
    const auto bqkvElems = qkvElems ? checkedMul(batch, *qkvElems) : std::nullopt;
    const auto bhElems = checkedMul(batch, numVHeads);
    const auto bvBytes = bvElems ? floatBytes(*bvElems) : std::nullopt;
    const auto bqkvBytes = bqkvElems ? floatBytes(*bqkvElems) : std::nullopt;
    const auto bhBytes = bhElems ? floatBytes(*bhElems) : std::nullopt;
    const auto hBytes = floatBytes(numVHeads);
    if (!bvBytes || !bqkvBytes || !bhBytes || !hBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);

    auto qoBuf = requireBuffer(qOut, *bvBytes);
    auto koBuf = requireBuffer(kOut, *bvBytes);
    auto voBuf = requireBuffer(vOut, *bvBytes);
    auto doBuf = requireBuffer(decayOut, *bhBytes);
    auto boBuf = requireBuffer(betaOut, *bhBytes);
    auto cBuf = requireBuffer(convQkv, *bqkvBytes);
    auto alBuf = requireBuffer(alphaRaw, *bhBytes);
    auto brBuf = requireBuffer(betaRaw, *bhBytes);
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
    if (!setArg(api, m_kDeltaNetPrepareBatch, 0, *qoBuf)
        || !setArg(api, m_kDeltaNetPrepareBatch, 1, *koBuf)
        || !setArg(api, m_kDeltaNetPrepareBatch, 2, *voBuf)
        || !setArg(api, m_kDeltaNetPrepareBatch, 3, *doBuf)
        || !setArg(api, m_kDeltaNetPrepareBatch, 4, *boBuf)
        || !setArg(api, m_kDeltaNetPrepareBatch, 5, *cBuf)
        || !setArg(api, m_kDeltaNetPrepareBatch, 6, *alBuf)
        || !setArg(api, m_kDeltaNetPrepareBatch, 7, *brBuf)
        || !setArg(api, m_kDeltaNetPrepareBatch, 8, *dtBuf)
        || !setArg(api, m_kDeltaNetPrepareBatch, 9, *aBuf)
        || !setArg(api, m_kDeltaNetPrepareBatch, 10, nkh)
        || !setArg(api, m_kDeltaNetPrepareBatch, 11, nvh)
        || !setArg(api, m_kDeltaNetPrepareBatch, 12, sd)
        || !setArg(api, m_kDeltaNetPrepareBatch, 13, eps)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kDeltaNetPrepareBatch, numVHeads * 64, batch, 64, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::gatedDeltaNetBatch(
    Compute::BufferId out,
    Compute::BufferId stateBuf,
    Compute::BufferId q,
    Compute::BufferId k,
    Compute::BufferId v,
    Compute::BufferId decay,
    Compute::BufferId beta,
    std::size_t numHeads,
    std::size_t headDim,
    std::size_t batch) noexcept
{
    if (batch == 0 || numHeads == 0 || headDim == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto vecElems = checkedMul(numHeads, headDim);
    const auto bVecElems = vecElems ? checkedMul(batch, *vecElems) : std::nullopt;
    const auto stateElems = vecElems ? checkedMul(*vecElems, headDim) : std::nullopt;
    const auto bhElems = checkedMul(batch, numHeads);
    const auto bVecBytes = bVecElems ? floatBytes(*bVecElems) : std::nullopt;
    const auto stateBytes = stateElems ? floatBytes(*stateElems) : std::nullopt;
    const auto bhBytes = bhElems ? floatBytes(*bhElems) : std::nullopt;
    if (!bVecBytes || !stateBytes || !bhBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto outBuf = requireBuffer(out, *bVecBytes);
    auto sBuf = requireBuffer(stateBuf, *stateBytes);
    auto qBuf = requireBuffer(q, *bVecBytes);
    auto kBuf = requireBuffer(k, *bVecBytes);
    auto vBuf = requireBuffer(v, *bVecBytes);
    auto dBuf = requireBuffer(decay, *bhBytes);
    auto bBuf = requireBuffer(beta, *bhBytes);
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
    const auto ba = static_cast<ClUInt>(batch);
    if (m_kGatedDeltaNetWyChunk16RDNA4 && headDim == 128 && batch >= 16) {
        if (!setArg(api, m_kGatedDeltaNetWyChunk16RDNA4, 0, *outBuf)
            || !setArg(api, m_kGatedDeltaNetWyChunk16RDNA4, 1, *sBuf)
            || !setArg(api, m_kGatedDeltaNetWyChunk16RDNA4, 2, *qBuf)
            || !setArg(api, m_kGatedDeltaNetWyChunk16RDNA4, 3, *kBuf)
            || !setArg(api, m_kGatedDeltaNetWyChunk16RDNA4, 4, *vBuf)
            || !setArg(api, m_kGatedDeltaNetWyChunk16RDNA4, 5, *dBuf)
            || !setArg(api, m_kGatedDeltaNetWyChunk16RDNA4, 6, *bBuf)
            || !setArg(api, m_kGatedDeltaNetWyChunk16RDNA4, 7, nh)
            || !setArg(api, m_kGatedDeltaNetWyChunk16RDNA4, 8, hd)
            || !setArg(api, m_kGatedDeltaNetWyChunk16RDNA4, 9, ba)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch1DWithLocal(m_kGatedDeltaNetWyChunk16RDNA4, numHeads * 2 * 128, 128);
    }
    if (m_kGatedDeltaNetBatchRDNA4 && headDim == 128) {
        if (!setArg(api, m_kGatedDeltaNetBatchRDNA4, 0, *outBuf)
            || !setArg(api, m_kGatedDeltaNetBatchRDNA4, 1, *sBuf)
            || !setArg(api, m_kGatedDeltaNetBatchRDNA4, 2, *qBuf)
            || !setArg(api, m_kGatedDeltaNetBatchRDNA4, 3, *kBuf)
            || !setArg(api, m_kGatedDeltaNetBatchRDNA4, 4, *vBuf)
            || !setArg(api, m_kGatedDeltaNetBatchRDNA4, 5, *dBuf)
            || !setArg(api, m_kGatedDeltaNetBatchRDNA4, 6, *bBuf)
            || !setArg(api, m_kGatedDeltaNetBatchRDNA4, 7, nh)
            || !setArg(api, m_kGatedDeltaNetBatchRDNA4, 8, hd)
            || !setArg(api, m_kGatedDeltaNetBatchRDNA4, 9, ba)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch1DWithLocal(m_kGatedDeltaNetBatchRDNA4, numHeads * 256, 256);
    }
    if (!setArg(api, m_kGatedDeltaNetBatch, 0, *outBuf)
        || !setArg(api, m_kGatedDeltaNetBatch, 1, *sBuf)
        || !setArg(api, m_kGatedDeltaNetBatch, 2, *qBuf)
        || !setArg(api, m_kGatedDeltaNetBatch, 3, *kBuf)
        || !setArg(api, m_kGatedDeltaNetBatch, 4, *vBuf)
        || !setArg(api, m_kGatedDeltaNetBatch, 5, *dBuf)
        || !setArg(api, m_kGatedDeltaNetBatch, 6, *bBuf)
        || !setArg(api, m_kGatedDeltaNetBatch, 7, nh)
        || !setArg(api, m_kGatedDeltaNetBatch, 8, hd)
        || !setArg(api, m_kGatedDeltaNetBatch, 9, ba)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kGatedDeltaNetBatch, numHeads * 128, 128);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::gqaAttentionBatch(
    Compute::BufferId out,
    Compute::BufferId q,
    Compute::BufferId kCache,
    Compute::BufferId vCache,
    std::size_t numQHeads,
    std::size_t numKVHeads,
    std::size_t headDim,
    std::size_t posStart,
    std::size_t batch,
    float scale,
    Compute::KvCacheType kvType)
{
    if (batch == 0 || numQHeads == 0 || numKVHeads == 0 || headDim == 0 || (numQHeads % numKVHeads) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if ((kvType == Compute::KvCacheType::Q8_0 || kvType == Compute::KvCacheType::Q4_0) && (headDim % 32) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(scale))
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    if (posStart > std::numeric_limits<std::size_t>::max() - batch)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    const std::size_t maxSeq = posStart + batch;
    const auto qTokElems = checkedMul(numQHeads, headDim);
    const auto qElems = qTokElems ? checkedMul(batch, *qTokElems) : std::nullopt;
    const auto kvHeadDim = checkedMul(numKVHeads, headDim);
    const auto qBytes = qElems ? floatBytes(*qElems) : std::nullopt;
    const std::size_t rowBytes = kvHeadDim ? Compute::kvCacheRowBytes(kvType, *kvHeadDim) : 0;
    const auto kvBytes = (rowBytes > 0) ? checkedMul(maxSeq, rowBytes) : std::nullopt;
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
    const auto ps = static_cast<ClUInt>(posStart);
    const auto kvt = static_cast<ClUInt>(kvType);
    if (m_kGqaFlashWmma256RDNA4 && headDim == 256 && batch >= 16) {
        const auto ba = static_cast<ClUInt>(batch);
        if (!setArg(api, m_kGqaFlashWmma256RDNA4, 0, *outBuf)
            || !setArg(api, m_kGqaFlashWmma256RDNA4, 1, *qBuf)
            || !setArg(api, m_kGqaFlashWmma256RDNA4, 2, *kBuf)
            || !setArg(api, m_kGqaFlashWmma256RDNA4, 3, *vBuf)
            || !setArg(api, m_kGqaFlashWmma256RDNA4, 4, nqh)
            || !setArg(api, m_kGqaFlashWmma256RDNA4, 5, nkvh)
            || !setArg(api, m_kGqaFlashWmma256RDNA4, 6, hd)
            || !setArg(api, m_kGqaFlashWmma256RDNA4, 7, ps)
            || !setArg(api, m_kGqaFlashWmma256RDNA4, 8, scale)
            || !setArg(api, m_kGqaFlashWmma256RDNA4, 9, kvt)
            || !setArg(api, m_kGqaFlashWmma256RDNA4, 10, ba)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch2DWithLocal(m_kGqaFlashWmma256RDNA4, numQHeads * 128, (batch + 31U) / 32U, 128, 1);
    }
    if (!setArg(api, m_kGqaAttentionBatch, 0, *outBuf)
        || !setArg(api, m_kGqaAttentionBatch, 1, *qBuf)
        || !setArg(api, m_kGqaAttentionBatch, 2, *kBuf)
        || !setArg(api, m_kGqaAttentionBatch, 3, *vBuf)
        || !setArg(api, m_kGqaAttentionBatch, 4, nqh)
        || !setArg(api, m_kGqaAttentionBatch, 5, nkvh)
        || !setArg(api, m_kGqaAttentionBatch, 6, hd)
        || !setArg(api, m_kGqaAttentionBatch, 7, ps)
        || !setArg(api, m_kGqaAttentionBatch, 8, scale)
        || !setArg(api, m_kGqaAttentionBatch, 9, kvt)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kGqaAttentionBatch, numQHeads * 64, batch, 64, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::copyBuffer(
    Compute::BufferId dst,
    Compute::BufferId src,
    std::size_t byteSize,
    std::size_t dstOffset,
    std::size_t srcOffset) noexcept
{
    if (byteSize == 0)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    if (dstOffset > std::numeric_limits<std::size_t>::max() - byteSize
        || srcOffset > std::numeric_limits<std::size_t>::max() - byteSize) {
        return std::unexpected(Compute::ErrorCode::OutOfBounds);
    }
    auto dBuf = requireBuffer(dst, dstOffset + byteSize);
    auto sBuf = requireBuffer(src, srcOffset + byteSize);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!sBuf)
        return std::unexpected(sBuf.error());
    if (m_lib.api().enqueueCopyBuffer(m_queue, *sBuf, *dBuf, srcOffset, dstOffset, byteSize, 0, nullptr, nullptr) != clSuccess)
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return { };
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::matVecQ80(
    Compute::BufferId dst,
    Compute::BufferId q80Weights,
    Compute::BufferId vec,
    std::size_t rows,
    std::size_t cols) noexcept
{
    if (rows == 0 || cols == 0 || (cols % 32) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto blocks = checkedMul(rows, cols / 32);
    const auto wBytes = blocks ? checkedMul(*blocks, 34) : std::nullopt;
    const auto dBytes = floatBytes(rows);
    const auto vBytes = floatBytes(cols);
    if (!wBytes || !dBytes || !vBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q80Weights, *wBytes);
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
    if (!setArg(api, m_kMatVecQ80, 0, *dBuf)
        || !setArg(api, m_kMatVecQ80, 1, *wBuf)
        || !setArg(api, m_kMatVecQ80, 2, *vBuf)
        || !setArg(api, m_kMatVecQ80, 3, r)
        || !setArg(api, m_kMatVecQ80, 4, c)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kMatVecQ80, rows * 32, 32);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::matMatQ80(
    Compute::BufferId dst,
    Compute::BufferId q80Weights,
    Compute::BufferId mat,
    std::size_t rows,
    std::size_t cols,
    std::size_t batch) noexcept
{
    if (rows == 0 || cols == 0 || batch == 0 || (cols % 32) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (batch == 1)
        return matVecQ80(dst, q80Weights, mat, rows, cols);
    const auto blocks = checkedMul(rows, cols / 32);
    const auto wBytes = blocks ? checkedMul(*blocks, 34) : std::nullopt;
    const auto dstElems = checkedMul(batch, rows);
    const auto mElems = checkedMul(batch, cols);
    const auto dBytes = dstElems ? floatBytes(*dstElems) : std::nullopt;
    const auto mBytes = mElems ? floatBytes(*mElems) : std::nullopt;
    if (!wBytes || !dBytes || !mBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dBuf = requireBuffer(dst, *dBytes);
    auto wBuf = requireBuffer(q80Weights, *wBytes);
    auto mBuf = requireBuffer(mat, *mBytes);
    if (!dBuf)
        return std::unexpected(dBuf.error());
    if (!wBuf)
        return std::unexpected(wBuf.error());
    if (!mBuf)
        return std::unexpected(mBuf.error());

    const auto& api = m_lib.api();
    const auto r = static_cast<ClUInt>(rows);
    const auto c = static_cast<ClUInt>(cols);
    const auto b = static_cast<ClUInt>(batch);
    if (m_kMatMatSmallQ80 && (batch < 16 || !m_kMatMatWmmaQ80 || (cols % 64) != 0)) {
        if (!setArg(api, m_kMatMatSmallQ80, 0, *dBuf)
            || !setArg(api, m_kMatMatSmallQ80, 1, *wBuf)
            || !setArg(api, m_kMatMatSmallQ80, 2, *mBuf)
            || !setArg(api, m_kMatMatSmallQ80, 3, r)
            || !setArg(api, m_kMatMatSmallQ80, 4, c)
            || !setArg(api, m_kMatMatSmallQ80, 5, b)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch1DWithLocal(m_kMatMatSmallQ80, rows * 32, 32);
    }
    if (m_kMatMatWmmaQ80 && batch >= 16 && (cols % 64) == 0) {
        if (!setArg(api, m_kMatMatWmmaQ80, 0, *dBuf)
            || !setArg(api, m_kMatMatWmmaQ80, 1, *wBuf)
            || !setArg(api, m_kMatMatWmmaQ80, 2, *mBuf)
            || !setArg(api, m_kMatMatWmmaQ80, 3, r)
            || !setArg(api, m_kMatMatWmmaQ80, 4, c)
            || !setArg(api, m_kMatMatWmmaQ80, 5, b)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch2DWithLocal(m_kMatMatWmmaQ80, ((rows + 63) / 64) * 128, (batch + 63) / 64, 128, 1);
    }
    if (!setArg(api, m_kMatMatQ80, 0, *dBuf)
        || !setArg(api, m_kMatMatQ80, 1, *wBuf)
        || !setArg(api, m_kMatMatQ80, 2, *mBuf)
        || !setArg(api, m_kMatMatQ80, 3, r)
        || !setArg(api, m_kMatMatQ80, 4, c)
        || !setArg(api, m_kMatMatQ80, 5, b)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kMatMatQ80, rows * 32, batch, 32, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::causalConv1dSiluBatchSnap(
    Compute::BufferId out,
    Compute::BufferId convState,
    Compute::BufferId input,
    Compute::BufferId weights,
    std::span<const Compute::BufferId> snapBuffers,
    std::size_t convDim,
    std::size_t kernelSize,
    std::size_t batch) noexcept
{
    if (convDim == 0 || kernelSize < 2 || batch < 2 || batch > 4 || snapBuffers.size() < batch - 1)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t stateBytes = convDim * (kernelSize - 1) * sizeof(float);
    const std::size_t vecBytes = batch * convDim * sizeof(float);
    const std::size_t wBytes = convDim * kernelSize * sizeof(float);
    auto oB = requireBuffer(out, vecBytes);
    auto sB = requireBuffer(convState, stateBytes);
    auto iB = requireBuffer(input, vecBytes);
    auto wB = requireBuffer(weights, wBytes);
    auto sn0 = requireBuffer(snapBuffers[0], stateBytes);
    auto sn1 = (batch > 2) ? requireBuffer(snapBuffers[1], stateBytes) : sn0;
    auto sn2 = (batch > 3) ? requireBuffer(snapBuffers[2], stateBytes) : sn0;
    if (!oB)
        return std::unexpected(oB.error());
    if (!sB)
        return std::unexpected(sB.error());
    if (!iB)
        return std::unexpected(iB.error());
    if (!wB)
        return std::unexpected(wB.error());
    if (!sn0)
        return std::unexpected(sn0.error());
    if (!sn1)
        return std::unexpected(sn1.error());
    if (!sn2)
        return std::unexpected(sn2.error());

    const auto& api = m_lib.api();
    const auto cd = static_cast<ClUInt>(convDim);
    const auto ks = static_cast<ClUInt>(kernelSize);
    const auto b = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kCausalConv1dSiluBatchSnap, 0, *oB)
        || !setArg(api, m_kCausalConv1dSiluBatchSnap, 1, *sB)
        || !setArg(api, m_kCausalConv1dSiluBatchSnap, 2, *iB)
        || !setArg(api, m_kCausalConv1dSiluBatchSnap, 3, *wB)
        || !setArg(api, m_kCausalConv1dSiluBatchSnap, 4, *sn0)
        || !setArg(api, m_kCausalConv1dSiluBatchSnap, 5, *sn1)
        || !setArg(api, m_kCausalConv1dSiluBatchSnap, 6, *sn2)
        || !setArg(api, m_kCausalConv1dSiluBatchSnap, 7, cd)
        || !setArg(api, m_kCausalConv1dSiluBatchSnap, 8, ks)
        || !setArg(api, m_kCausalConv1dSiluBatchSnap, 9, b)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kCausalConv1dSiluBatchSnap, convDim);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::gatedDeltaNetBatchSnap(
    Compute::BufferId out,
    Compute::BufferId stateBuf,
    Compute::BufferId q,
    Compute::BufferId k,
    Compute::BufferId v,
    Compute::BufferId decay,
    Compute::BufferId beta,
    std::span<const Compute::BufferId> snapBuffers,
    std::size_t numHeads,
    std::size_t headDim,
    std::size_t batch) noexcept
{
    if (numHeads == 0 || headDim == 0 || batch < 2 || batch > 4 || snapBuffers.size() < batch - 1)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t vecBytes = batch * numHeads * headDim * sizeof(float);
    const std::size_t scalarBytes = batch * numHeads * sizeof(float);
    const std::size_t stateBytes = numHeads * headDim * headDim * sizeof(float);
    auto oB = requireBuffer(out, vecBytes);
    auto sB = requireBuffer(stateBuf, stateBytes);
    auto qB = requireBuffer(q, vecBytes);
    auto kB = requireBuffer(k, vecBytes);
    auto vB = requireBuffer(v, vecBytes);
    auto dB = requireBuffer(decay, scalarBytes);
    auto bB = requireBuffer(beta, scalarBytes);
    auto sn0 = requireBuffer(snapBuffers[0], stateBytes);
    auto sn1 = (batch > 2) ? requireBuffer(snapBuffers[1], stateBytes) : sn0;
    auto sn2 = (batch > 3) ? requireBuffer(snapBuffers[2], stateBytes) : sn0;
    if (!oB)
        return std::unexpected(oB.error());
    if (!sB)
        return std::unexpected(sB.error());
    if (!qB)
        return std::unexpected(qB.error());
    if (!kB)
        return std::unexpected(kB.error());
    if (!vB)
        return std::unexpected(vB.error());
    if (!dB)
        return std::unexpected(dB.error());
    if (!bB)
        return std::unexpected(bB.error());
    if (!sn0)
        return std::unexpected(sn0.error());
    if (!sn1)
        return std::unexpected(sn1.error());
    if (!sn2)
        return std::unexpected(sn2.error());

    const auto& api = m_lib.api();
    const auto nh = static_cast<ClUInt>(numHeads);
    const auto hd = static_cast<ClUInt>(headDim);
    const auto b = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kGatedDeltaNetBatchSnap, 0, *oB)
        || !setArg(api, m_kGatedDeltaNetBatchSnap, 1, *sB)
        || !setArg(api, m_kGatedDeltaNetBatchSnap, 2, *qB)
        || !setArg(api, m_kGatedDeltaNetBatchSnap, 3, *kB)
        || !setArg(api, m_kGatedDeltaNetBatchSnap, 4, *vB)
        || !setArg(api, m_kGatedDeltaNetBatchSnap, 5, *dB)
        || !setArg(api, m_kGatedDeltaNetBatchSnap, 6, *bB)
        || !setArg(api, m_kGatedDeltaNetBatchSnap, 7, *sn0)
        || !setArg(api, m_kGatedDeltaNetBatchSnap, 8, *sn1)
        || !setArg(api, m_kGatedDeltaNetBatchSnap, 9, *sn2)
        || !setArg(api, m_kGatedDeltaNetBatchSnap, 10, nh)
        || !setArg(api, m_kGatedDeltaNetBatchSnap, 11, hd)
        || !setArg(api, m_kGatedDeltaNetBatchSnap, 12, b)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kGatedDeltaNetBatchSnap, numHeads * 128, 128);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::groupedRmsNorm(
    Compute::BufferId dst,
    Compute::BufferId x,
    Compute::BufferId weight,
    std::size_t groups,
    std::size_t groupSize,
    bool weightBroadcast,
    float eps,
    std::size_t weightGroups) noexcept
{
    if (groups == 0 || groupSize == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!std::isfinite(eps) || eps <= 0.0F)
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const std::size_t wrapGroups = (weightGroups > 0) ? weightGroups : groups;
    const std::size_t bytes = groups * groupSize * sizeof(float);
    const std::size_t wBytes = (weightBroadcast ? groupSize : (wrapGroups * groupSize)) * sizeof(float);
    auto dB = requireBuffer(dst, bytes);
    auto xB = requireBuffer(x, bytes);
    auto wB = requireBuffer(weight, wBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!xB)
        return std::unexpected(xB.error());
    if (!wB)
        return std::unexpected(wB.error());
    const auto& api = m_lib.api();
    const auto gs = static_cast<ClUInt>(groupSize);
    const auto bc = static_cast<ClUInt>(weightBroadcast ? 1U : 0U);
    const auto wg = static_cast<ClUInt>(wrapGroups);
    if (!setArg(api, m_kGroupedRmsNorm, 0, *dB)
        || !setArg(api, m_kGroupedRmsNorm, 1, *xB)
        || !setArg(api, m_kGroupedRmsNorm, 2, *wB)
        || !setArg(api, m_kGroupedRmsNorm, 3, gs)
        || !setArg(api, m_kGroupedRmsNorm, 4, bc)
        || !setArg(api, m_kGroupedRmsNorm, 5, wg)
        || !setArg(api, m_kGroupedRmsNorm, 6, eps)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kGroupedRmsNorm, groups * 128, 128);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::copyFloatSliceBatch(
    Compute::BufferId dst,
    Compute::BufferId src,
    std::size_t srcStride,
    std::size_t srcOffset,
    std::size_t sliceLen,
    std::size_t batch) noexcept
{
    if (sliceLen == 0 || batch == 0 || srcOffset + sliceLen > srcStride)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    auto dB = requireBuffer(dst, batch * sliceLen * sizeof(float));
    auto sB = requireBuffer(src, batch * srcStride * sizeof(float));
    if (!dB)
        return std::unexpected(dB.error());
    if (!sB)
        return std::unexpected(sB.error());
    const auto& api = m_lib.api();
    const auto ss = static_cast<ClUInt>(srcStride);
    const auto so = static_cast<ClUInt>(srcOffset);
    const auto sl = static_cast<ClUInt>(sliceLen);
    const auto bU = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kCopyFloatSliceBatch, 0, *dB)
        || !setArg(api, m_kCopyFloatSliceBatch, 1, *sB)
        || !setArg(api, m_kCopyFloatSliceBatch, 2, ss)
        || !setArg(api, m_kCopyFloatSliceBatch, 3, so)
        || !setArg(api, m_kCopyFloatSliceBatch, 4, sl)
        || !setArg(api, m_kCopyFloatSliceBatch, 5, bU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kCopyFloatSliceBatch, batch * sliceLen);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::hcActivateLo(
    Compute::BufferId loInject,
    std::size_t loDim,
    std::size_t hcCount,
    std::size_t batch,
    Compute::BufferId loOnlyDst) noexcept
{
    if (loDim == 0 || hcCount == 0 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t total = batch * (loDim + hcCount);
    auto buf = requireBuffer(loInject, total * sizeof(float));
    if (!buf)
        return std::unexpected(buf.error());
    ClMem loOnlyMem = *buf;
    ClUInt writeLoOnly = 0U;
    if (loOnlyDst != Compute::invalidBufferId) {
        auto loOnlyBuf = requireBuffer(loOnlyDst, batch * loDim * sizeof(float));
        if (!loOnlyBuf)
            return std::unexpected(loOnlyBuf.error());
        loOnlyMem = *loOnlyBuf;
        writeLoOnly = 1U;
    }
    const auto& api = m_lib.api();
    const auto ld = static_cast<ClUInt>(loDim);
    const auto hc = static_cast<ClUInt>(hcCount);
    const auto bU = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kHcActivateLo, 0, *buf)
        || !setArg(api, m_kHcActivateLo, 1, loOnlyMem)
        || !setArg(api, m_kHcActivateLo, 2, ld)
        || !setArg(api, m_kHcActivateLo, 3, hc)
        || !setArg(api, m_kHcActivateLo, 4, bU)
        || !setArg(api, m_kHcActivateLo, 5, writeLoOnly)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kHcActivateLo, total);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::hcCombineStreams(
    Compute::BufferId mixedOut,
    Compute::BufferId xn,
    Compute::BufferId gate,
    std::size_t hcCount,
    std::size_t hiddenDim,
    std::size_t batch) noexcept
{
    if (hcCount == 0 || hiddenDim == 0 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t hcBytes = batch * hcCount * hiddenDim * sizeof(float);
    const std::size_t hBytes = batch * hiddenDim * sizeof(float);
    auto mB = requireBuffer(mixedOut, hBytes);
    auto xB = requireBuffer(xn, hcBytes);
    auto gB = requireBuffer(gate, hcBytes);
    if (!mB)
        return std::unexpected(mB.error());
    if (!xB)
        return std::unexpected(xB.error());
    if (!gB)
        return std::unexpected(gB.error());
    const auto& api = m_lib.api();
    const auto hc = static_cast<ClUInt>(hcCount);
    const auto hd = static_cast<ClUInt>(hiddenDim);
    const auto bU = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kHcCombineStreams, 0, *mB)
        || !setArg(api, m_kHcCombineStreams, 1, *xB)
        || !setArg(api, m_kHcCombineStreams, 2, *gB)
        || !setArg(api, m_kHcCombineStreams, 3, hc)
        || !setArg(api, m_kHcCombineStreams, 4, hd)
        || !setArg(api, m_kHcCombineStreams, 5, bU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kHcCombineStreams, batch * hiddenDim);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::hcResidualInject(
    Compute::BufferId resHc,
    Compute::BufferId blockOut,
    Compute::BufferId loInject,
    std::size_t loDim,
    std::size_t hcCount,
    std::size_t hiddenDim,
    std::size_t batch) noexcept
{
    if (hcCount == 0 || hiddenDim == 0 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t total = batch * hcCount * hiddenDim;
    auto rB = requireBuffer(resHc, total * sizeof(float));
    auto bB = requireBuffer(blockOut, batch * hiddenDim * sizeof(float));
    auto lB = requireBuffer(loInject, batch * (loDim + hcCount) * sizeof(float));
    if (!rB)
        return std::unexpected(rB.error());
    if (!bB)
        return std::unexpected(bB.error());
    if (!lB)
        return std::unexpected(lB.error());
    const auto& api = m_lib.api();
    const auto ld = static_cast<ClUInt>(loDim);
    const auto hc = static_cast<ClUInt>(hcCount);
    const auto hd = static_cast<ClUInt>(hiddenDim);
    const auto bU = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kHcResidualInject, 0, *rB)
        || !setArg(api, m_kHcResidualInject, 1, *bB)
        || !setArg(api, m_kHcResidualInject, 2, *lB)
        || !setArg(api, m_kHcResidualInject, 3, ld)
        || !setArg(api, m_kHcResidualInject, 4, hc)
        || !setArg(api, m_kHcResidualInject, 5, hd)
        || !setArg(api, m_kHcResidualInject, 6, bU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kHcResidualInject, total);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::hcResidualInjectAndNorm(
    Compute::BufferId resHc,
    Compute::BufferId normOut,
    Compute::BufferId blockOut,
    Compute::BufferId loInject,
    Compute::BufferId normWeight,
    std::size_t loDim,
    std::size_t hcCount,
    std::size_t hiddenDim,
    bool weightBroadcast,
    float eps,
    std::size_t weightGroups,
    std::size_t batch) noexcept
{
    if (hcCount == 0 || hiddenDim == 0 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (!(eps > 0.0F) || !std::isfinite(eps))
        return std::unexpected(Compute::ErrorCode::InvalidParameter);
    const std::size_t groups = (weightGroups == 0) ? hcCount : weightGroups;
    const std::size_t total = batch * hcCount * hiddenDim;
    const std::size_t wElems = weightBroadcast ? hiddenDim : (groups * hiddenDim);
    auto rB = requireBuffer(resHc, total * sizeof(float));
    auto nB = requireBuffer(normOut, total * sizeof(float));
    auto bB = requireBuffer(blockOut, batch * hiddenDim * sizeof(float));
    auto lB = requireBuffer(loInject, batch * (loDim + hcCount) * sizeof(float));
    auto wB = requireBuffer(normWeight, wElems * sizeof(float));
    if (!rB)
        return std::unexpected(rB.error());
    if (!nB)
        return std::unexpected(nB.error());
    if (!bB)
        return std::unexpected(bB.error());
    if (!lB)
        return std::unexpected(lB.error());
    if (!wB)
        return std::unexpected(wB.error());
    const auto& api = m_lib.api();
    const auto ld = static_cast<ClUInt>(loDim);
    const auto hc = static_cast<ClUInt>(hcCount);
    const auto hd = static_cast<ClUInt>(hiddenDim);
    const ClUInt wb = weightBroadcast ? 1U : 0U;
    const auto wg = static_cast<ClUInt>(groups);
    const auto bU = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kHcResidualInjectAndNorm, 0, *rB)
        || !setArg(api, m_kHcResidualInjectAndNorm, 1, *nB)
        || !setArg(api, m_kHcResidualInjectAndNorm, 2, *bB)
        || !setArg(api, m_kHcResidualInjectAndNorm, 3, *lB)
        || !setArg(api, m_kHcResidualInjectAndNorm, 4, *wB)
        || !setArg(api, m_kHcResidualInjectAndNorm, 5, ld)
        || !setArg(api, m_kHcResidualInjectAndNorm, 6, hc)
        || !setArg(api, m_kHcResidualInjectAndNorm, 7, hd)
        || !setArg(api, m_kHcResidualInjectAndNorm, 8, wb)
        || !setArg(api, m_kHcResidualInjectAndNorm, 9, eps)
        || !setArg(api, m_kHcResidualInjectAndNorm, 10, wg)
        || !setArg(api, m_kHcResidualInjectAndNorm, 11, bU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kHcResidualInjectAndNorm, batch * hcCount * 128, 128);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::moeTopKRouter(
    Compute::BufferId expertIdsOut,
    Compute::BufferId expertWeightsOut,
    Compute::BufferId routerLogits,
    std::size_t numExperts,
    std::size_t topK,
    std::size_t batch) noexcept
{
    if (numExperts == 0 || topK == 0 || topK > numExperts || topK > 16 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    auto iB = requireBuffer(expertIdsOut, batch * topK * sizeof(std::uint32_t));
    auto wB = requireBuffer(expertWeightsOut, batch * topK * sizeof(float));
    auto lB = requireBuffer(routerLogits, batch * numExperts * sizeof(float));
    if (!iB)
        return std::unexpected(iB.error());
    if (!wB)
        return std::unexpected(wB.error());
    if (!lB)
        return std::unexpected(lB.error());
    const auto& api = m_lib.api();
    const auto ne = static_cast<ClUInt>(numExperts);
    const auto tk = static_cast<ClUInt>(topK);
    if (!setArg(api, m_kMoeTopKRouter, 0, *iB)
        || !setArg(api, m_kMoeTopKRouter, 1, *wB)
        || !setArg(api, m_kMoeTopKRouter, 2, *lB)
        || !setArg(api, m_kMoeTopKRouter, 3, ne)
        || !setArg(api, m_kMoeTopKRouter, 4, tk)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kMoeTopKRouter, 256, batch, 256, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::moeMatVec(
    Compute::BufferId dst,
    Compute::BufferId weights,
    Gguf::TensorType weightType,
    Compute::BufferId x,
    Compute::BufferId expertIds,
    std::size_t rows,
    std::size_t cols,
    std::size_t activeCount,
    bool xStrided,
    std::size_t xGroupSize) noexcept
{
    if (rows == 0 || cols == 0 || activeCount == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    ClKernel kernel = nullptr;
    std::size_t blockElems = 1;
    switch (weightType) {
    case Gguf::TensorType::F32:
        kernel = m_kMoeMatVecF32;
        blockElems = 1;
        break;
    case Gguf::TensorType::Q4_K:
        kernel = m_kMoeMatVecQ4K;
        blockElems = 256;
        break;
    case Gguf::TensorType::Q5_K:
        kernel = m_kMoeMatVecQ5K;
        blockElems = 256;
        break;
    case Gguf::TensorType::Q6_K:
        kernel = m_kMoeMatVecQ6K;
        blockElems = 256;
        break;
    case Gguf::TensorType::Q8_0:
        kernel = m_kMoeMatVecQ80;
        blockElems = 32;
        break;
    case Gguf::TensorType::IQ4_XS:
        kernel = m_kMoeMatVecIQ4XS;
        blockElems = 256;
        break;
    case Gguf::TensorType::F16:
    case Gguf::TensorType::BF16:
    case Gguf::TensorType::Q4_0:
    case Gguf::TensorType::Q4_1:
    case Gguf::TensorType::Q5_0:
    case Gguf::TensorType::Q5_1:
    case Gguf::TensorType::Q8_1:
    case Gguf::TensorType::Q2_K:
    case Gguf::TensorType::Q3_K:
    case Gguf::TensorType::Q8_K:
    case Gguf::TensorType::IQ4_NL:
        return std::unexpected(Compute::ErrorCode::NotSupported);
    }
    if ((cols % blockElems) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t groupSize = (xGroupSize > 0) ? xGroupSize : (xStrided ? 1 : activeCount);
    const std::size_t xTokens = (activeCount + groupSize - 1) / groupSize;
    auto dB = requireBuffer(dst, activeCount * rows * sizeof(float));
    auto wB = requireBuffer(weights, 1);
    auto xB = requireBuffer(x, xTokens * cols * sizeof(float));
    auto iB = requireBuffer(expertIds, activeCount * sizeof(std::uint32_t));
    if (!dB)
        return std::unexpected(dB.error());
    if (!wB)
        return std::unexpected(wB.error());
    if (!xB)
        return std::unexpected(xB.error());
    if (!iB)
        return std::unexpected(iB.error());

    const bool useSmallK = (m_kMoeMatVecQ5KSmallK != nullptr)
        && (weightType == Gguf::TensorType::Q5_K)
        && (cols == 512)
        && ((rows % 2) == 0);
    ClKernel launchKernel = useSmallK ? m_kMoeMatVecQ5KSmallK : kernel;
    const auto& api = m_lib.api();
    const auto rU = static_cast<ClUInt>(rows);
    const auto cU = static_cast<ClUInt>(cols);
    const auto gsU = static_cast<ClUInt>(groupSize);
    if (!setArg(api, launchKernel, 0, *dB)
        || !setArg(api, launchKernel, 1, *wB)
        || !setArg(api, launchKernel, 2, *xB)
        || !setArg(api, launchKernel, 3, *iB)
        || !setArg(api, launchKernel, 4, rU)
        || !setArg(api, launchKernel, 5, cU)
        || !setArg(api, launchKernel, 6, gsU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(launchKernel, (useSmallK ? (rows / 2) : rows) * 32, activeCount, 32, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::moeWeightedCombine(
    Compute::BufferId dst,
    Compute::BufferId expertOuts,
    Compute::BufferId expertWeights,
    Compute::BufferId sharedOut,
    Compute::BufferId sharedGateLogit,
    std::size_t hiddenDim,
    std::size_t topK,
    std::size_t batch) noexcept
{
    if (hiddenDim == 0 || topK == 0 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    auto dB = requireBuffer(dst, batch * hiddenDim * sizeof(float));
    auto eoB = requireBuffer(expertOuts, batch * topK * hiddenDim * sizeof(float));
    auto ewB = requireBuffer(expertWeights, batch * topK * sizeof(float));
    auto sB = requireBuffer(sharedOut, batch * hiddenDim * sizeof(float));
    auto sgB = requireBuffer(sharedGateLogit, batch * sizeof(float));
    if (!dB)
        return std::unexpected(dB.error());
    if (!eoB)
        return std::unexpected(eoB.error());
    if (!ewB)
        return std::unexpected(ewB.error());
    if (!sB)
        return std::unexpected(sB.error());
    if (!sgB)
        return std::unexpected(sgB.error());
    const auto& api = m_lib.api();
    const auto hd = static_cast<ClUInt>(hiddenDim);
    const auto tk = static_cast<ClUInt>(topK);
    const auto bU = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kMoeWeightedCombine, 0, *dB)
        || !setArg(api, m_kMoeWeightedCombine, 1, *eoB)
        || !setArg(api, m_kMoeWeightedCombine, 2, *ewB)
        || !setArg(api, m_kMoeWeightedCombine, 3, *sB)
        || !setArg(api, m_kMoeWeightedCombine, 4, *sgB)
        || !setArg(api, m_kMoeWeightedCombine, 5, hd)
        || !setArg(api, m_kMoeWeightedCombine, 6, tk)
        || !setArg(api, m_kMoeWeightedCombine, 7, bU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kMoeWeightedCombine, batch * hiddenDim);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::moeFusedSwiGlu(
    Compute::BufferId dst,
    Compute::BufferId gateWeights,
    Compute::BufferId upWeights,
    Gguf::TensorType weightType,
    Compute::BufferId x,
    Compute::BufferId expertIds,
    std::size_t rows,
    std::size_t cols,
    std::size_t activeCount,
    std::size_t topK) noexcept
{
    if (rows == 0 || cols == 0 || activeCount == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    ClKernel kernel = nullptr;
    switch (weightType) {
    case Gguf::TensorType::Q4_K:
        kernel = m_kMoeFusedSwiGluQ4K;
        break;
    case Gguf::TensorType::Q5_K:
        kernel = m_kMoeFusedSwiGluQ5K;
        break;
    case Gguf::TensorType::IQ4_XS:
        kernel = m_kMoeFusedSwiGluIQ4XS;
        break;
    case Gguf::TensorType::F32:
    case Gguf::TensorType::F16:
    case Gguf::TensorType::BF16:
    case Gguf::TensorType::Q4_0:
    case Gguf::TensorType::Q4_1:
    case Gguf::TensorType::Q5_0:
    case Gguf::TensorType::Q5_1:
    case Gguf::TensorType::Q8_0:
    case Gguf::TensorType::Q8_1:
    case Gguf::TensorType::Q2_K:
    case Gguf::TensorType::Q3_K:
    case Gguf::TensorType::Q6_K:
    case Gguf::TensorType::Q8_K:
    case Gguf::TensorType::IQ4_NL:
        return std::unexpected(Compute::ErrorCode::NotSupported);
    }
    if ((cols % 256) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t effTopK = (topK > 0) ? topK : activeCount;
    const std::size_t xTokens = (activeCount + effTopK - 1) / effTopK;
    auto dB = requireBuffer(dst, activeCount * rows * sizeof(float));
    auto gB = requireBuffer(gateWeights, 1);
    auto uB = requireBuffer(upWeights, 1);
    auto xB = requireBuffer(x, xTokens * cols * sizeof(float));
    auto iB = requireBuffer(expertIds, activeCount * sizeof(std::uint32_t));
    if (!dB)
        return std::unexpected(dB.error());
    if (!gB)
        return std::unexpected(gB.error());
    if (!uB)
        return std::unexpected(uB.error());
    if (!xB)
        return std::unexpected(xB.error());
    if (!iB)
        return std::unexpected(iB.error());

    const auto& api = m_lib.api();
    const auto rU = static_cast<ClUInt>(rows);
    const auto cU = static_cast<ClUInt>(cols);
    const auto tkU = static_cast<ClUInt>(effTopK);
    if (!setArg(api, kernel, 0, *dB)
        || !setArg(api, kernel, 1, *gB)
        || !setArg(api, kernel, 2, *uB)
        || !setArg(api, kernel, 3, *xB)
        || !setArg(api, kernel, 4, *iB)
        || !setArg(api, kernel, 5, rU)
        || !setArg(api, kernel, 6, cU)
        || !setArg(api, kernel, 7, tkU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(kernel, rows * 32, activeCount, 32, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::moeBuildExpertSchedule(
    Compute::BufferId expertOffsets,
    Compute::BufferId sortedSlots,
    Compute::BufferId expertIds,
    std::size_t activeCount,
    std::size_t numExperts) noexcept
{
    if (activeCount == 0 || numExperts == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto offBytes = checkedMul(numExperts + 1, sizeof(std::uint32_t));
    const auto slotBytes = checkedMul(activeCount, sizeof(std::uint32_t));
    if (!offBytes || !slotBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto offB = requireBuffer(expertOffsets, *offBytes);
    auto slotB = requireBuffer(sortedSlots, *slotBytes);
    auto idB = requireBuffer(expertIds, *slotBytes);
    if (!offB)
        return std::unexpected(offB.error());
    if (!slotB)
        return std::unexpected(slotB.error());
    if (!idB)
        return std::unexpected(idB.error());

    const auto& api = m_lib.api();
    const auto actU = static_cast<ClUInt>(activeCount);
    const auto neU = static_cast<ClUInt>(numExperts);
    if (!setArg(api, m_kMoeBuildSchedule, 0, *offB)
        || !setArg(api, m_kMoeBuildSchedule, 1, *slotB)
        || !setArg(api, m_kMoeBuildSchedule, 2, *idB)
        || !setArg(api, m_kMoeBuildSchedule, 3, actU)
        || !setArg(api, m_kMoeBuildSchedule, 4, neU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kMoeBuildSchedule, 256, 256);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::moeGroupedFusedSwiGlu(
    Compute::BufferId dst,
    Compute::BufferId gateWeights,
    Compute::BufferId upWeights,
    Gguf::TensorType weightType,
    Compute::BufferId x,
    Compute::BufferId expertIds,
    Compute::BufferId expertOffsets,
    Compute::BufferId sortedSlots,
    std::size_t rows,
    std::size_t cols,
    std::size_t numExperts,
    std::size_t activeCount,
    std::size_t topK) noexcept
{
    if (rows == 0 || cols == 0 || numExperts == 0 || activeCount == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    ClKernel wmmaKernel = nullptr;
    ClKernel dedupKernel = nullptr;
    switch (weightType) {
    case Gguf::TensorType::Q4_K:
        wmmaKernel = m_kMoeWmmaSwiGluQ4K;
        dedupKernel = m_kMoeDedupSwiGluQ4K;
        break;
    case Gguf::TensorType::Q5_K:
        wmmaKernel = m_kMoeWmmaSwiGluQ5K;
        dedupKernel = m_kMoeDedupSwiGluQ5K;
        break;
    case Gguf::TensorType::IQ4_XS:
        wmmaKernel = m_kMoeWmmaSwiGluIQ4XS;
        dedupKernel = m_kMoeDedupSwiGluIQ4XS;
        break;
    case Gguf::TensorType::F32:
    case Gguf::TensorType::F16:
    case Gguf::TensorType::BF16:
    case Gguf::TensorType::Q4_0:
    case Gguf::TensorType::Q4_1:
    case Gguf::TensorType::Q5_0:
    case Gguf::TensorType::Q5_1:
    case Gguf::TensorType::Q8_0:
    case Gguf::TensorType::Q8_1:
    case Gguf::TensorType::Q2_K:
    case Gguf::TensorType::Q3_K:
    case Gguf::TensorType::Q6_K:
    case Gguf::TensorType::Q8_K:
    case Gguf::TensorType::IQ4_NL:
        break;
    }
    const bool useDedup = (dedupKernel != nullptr) && (activeCount < 64 || activeCount < numExperts * 2);
    ClKernel selKernel = useDedup ? dedupKernel : wmmaKernel;
    if (!selKernel || (cols % 256) != 0)
        return moeFusedSwiGlu(dst, gateWeights, upWeights, weightType, x, expertIds, rows, cols, activeCount, topK);

    const std::size_t effTopK = (topK > 0) ? topK : activeCount;
    const std::size_t xTokens = (activeCount + effTopK - 1) / effTopK;
    const auto offBytes = checkedMul(numExperts + 1, sizeof(std::uint32_t));
    const auto slotBytes = checkedMul(activeCount, sizeof(std::uint32_t));
    if (!offBytes || !slotBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dB = requireBuffer(dst, activeCount * rows * sizeof(float));
    auto gB = requireBuffer(gateWeights, 1);
    auto uB = requireBuffer(upWeights, 1);
    auto xB = requireBuffer(x, xTokens * cols * sizeof(float));
    auto offB = requireBuffer(expertOffsets, *offBytes);
    auto slotB = requireBuffer(sortedSlots, *slotBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!gB)
        return std::unexpected(gB.error());
    if (!uB)
        return std::unexpected(uB.error());
    if (!xB)
        return std::unexpected(xB.error());
    if (!offB)
        return std::unexpected(offB.error());
    if (!slotB)
        return std::unexpected(slotB.error());

    const auto& api = m_lib.api();
    const auto rU = static_cast<ClUInt>(rows);
    const auto cU = static_cast<ClUInt>(cols);
    const auto tkU = static_cast<ClUInt>(effTopK);
    if (!setArg(api, selKernel, 0, *dB)
        || !setArg(api, selKernel, 1, *gB)
        || !setArg(api, selKernel, 2, *uB)
        || !setArg(api, selKernel, 3, *xB)
        || !setArg(api, selKernel, 4, *offB)
        || !setArg(api, selKernel, 5, *slotB)
        || !setArg(api, selKernel, 6, rU)
        || !setArg(api, selKernel, 7, cU)
        || !setArg(api, selKernel, 8, tkU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    if (useDedup) {
        // Coarsen rows per 4-wave workgroup to bound empty-expert launches when numExperts is large (REQ-008, OCL-005).
        const std::size_t rowsPerWg = (rows >= 1024 && numExperts >= 64)
            ? std::size_t { 64 }
            : ((rows >= 256 && numExperts >= 64) ? std::size_t { 16 } : std::size_t { 4 });
        const std::size_t rowGroups = (rows + rowsPerWg - 1) / rowsPerWg;
        return launch2DWithLocal(selKernel, rowGroups * 128, numExperts, 128, 1);
    }
    return launch2DWithLocal(selKernel, ((rows + 63) / 64) * 128, numExperts, 128, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::moeGroupedMatMul(
    Compute::BufferId dst,
    Compute::BufferId weights,
    Gguf::TensorType weightType,
    Compute::BufferId x,
    Compute::BufferId expertIds,
    Compute::BufferId expertOffsets,
    Compute::BufferId sortedSlots,
    std::size_t rows,
    std::size_t cols,
    std::size_t numExperts,
    std::size_t activeCount,
    std::size_t xGroupSize) noexcept
{
    if (rows == 0 || cols == 0 || numExperts == 0 || activeCount == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    ClKernel wmmaKernel = nullptr;
    ClKernel dedupKernel = nullptr;
    switch (weightType) {
    case Gguf::TensorType::Q4_K:
        wmmaKernel = m_kMoeWmmaQ4K;
        dedupKernel = m_kMoeDedupMatVecQ4K;
        break;
    case Gguf::TensorType::Q5_K:
        wmmaKernel = m_kMoeWmmaQ5K;
        dedupKernel = m_kMoeDedupMatVecQ5K;
        break;
    case Gguf::TensorType::Q6_K:
        wmmaKernel = m_kMoeWmmaQ6K;
        dedupKernel = m_kMoeDedupMatVecQ6K;
        break;
    case Gguf::TensorType::IQ4_XS:
        wmmaKernel = m_kMoeWmmaIQ4XS;
        dedupKernel = m_kMoeDedupMatVecIQ4XS;
        break;
    case Gguf::TensorType::F32:
    case Gguf::TensorType::F16:
    case Gguf::TensorType::BF16:
    case Gguf::TensorType::Q4_0:
    case Gguf::TensorType::Q4_1:
    case Gguf::TensorType::Q5_0:
    case Gguf::TensorType::Q5_1:
    case Gguf::TensorType::Q8_0:
    case Gguf::TensorType::Q8_1:
    case Gguf::TensorType::Q2_K:
    case Gguf::TensorType::Q3_K:
    case Gguf::TensorType::Q8_K:
    case Gguf::TensorType::IQ4_NL:
        break;
    }
    const std::size_t groupSize = (xGroupSize > 0) ? xGroupSize : 1;
    const bool useDedup = (dedupKernel != nullptr) && (activeCount < 64 || activeCount < numExperts);
    ClKernel selKernel = useDedup ? dedupKernel : wmmaKernel;
    if (!selKernel || (cols % 256) != 0)
        return moeMatVec(dst, weights, weightType, x, expertIds, rows, cols, activeCount, groupSize == 1, groupSize);

    const std::size_t xTokens = (activeCount + groupSize - 1) / groupSize;
    const auto offBytes = checkedMul(numExperts + 1, sizeof(std::uint32_t));
    const auto slotBytes = checkedMul(activeCount, sizeof(std::uint32_t));
    if (!offBytes || !slotBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dB = requireBuffer(dst, activeCount * rows * sizeof(float));
    auto wB = requireBuffer(weights, 1);
    auto xB = requireBuffer(x, xTokens * cols * sizeof(float));
    auto offB = requireBuffer(expertOffsets, *offBytes);
    auto slotB = requireBuffer(sortedSlots, *slotBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!wB)
        return std::unexpected(wB.error());
    if (!xB)
        return std::unexpected(xB.error());
    if (!offB)
        return std::unexpected(offB.error());
    if (!slotB)
        return std::unexpected(slotB.error());

    const auto& api = m_lib.api();
    const auto rU = static_cast<ClUInt>(rows);
    const auto cU = static_cast<ClUInt>(cols);
    const auto gsU = static_cast<ClUInt>(groupSize);
    if (!setArg(api, selKernel, 0, *dB)
        || !setArg(api, selKernel, 1, *wB)
        || !setArg(api, selKernel, 2, *xB)
        || !setArg(api, selKernel, 3, *offB)
        || !setArg(api, selKernel, 4, *slotB)
        || !setArg(api, selKernel, 5, rU)
        || !setArg(api, selKernel, 6, cU)
        || !setArg(api, selKernel, 7, gsU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    if (useDedup) {
        // Coarsen rows per 4-wave workgroup to bound empty-expert launches when numExperts is large (REQ-008, OCL-005).
        const std::size_t rowsPerWg = (rows >= 1024 && numExperts >= 64)
            ? std::size_t { 64 }
            : ((rows >= 256 && numExperts >= 64) ? std::size_t { 16 } : std::size_t { 4 });
        const std::size_t rowGroups = (rows + rowsPerWg - 1) / rowsPerWg;
        return launch2DWithLocal(selKernel, rowGroups * 128, numExperts, 128, 1);
    }
    return launch2DWithLocal(selKernel, ((rows + 63) / 64) * 128, numExperts, 128, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::flush() noexcept
{
    if (!m_queue || !m_lib.api().flush)
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    return (m_lib.api().flush(m_queue) == clSuccess)
        ? std::expected<void, Compute::ErrorCode> { }
        : std::unexpected(Compute::ErrorCode::BackendFailure);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::f32ToF16(
    Compute::BufferId dstF16,
    Compute::BufferId srcF32,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    auto dB = requireBuffer(dstF16, count * sizeof(std::uint16_t));
    auto sB = requireBuffer(srcF32, count * sizeof(float));
    if (!dB)
        return std::unexpected(dB.error());
    if (!sB)
        return std::unexpected(sB.error());
    const auto& api = m_lib.api();
    const auto nU = static_cast<ClUInt>(count);
    if (!setArg(api, m_kF32ToF16, 0, *dB)
        || !setArg(api, m_kF32ToF16, 1, *sB)
        || !setArg(api, m_kF32ToF16, 2, nU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kF32ToF16, count);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::f16ToF32(
    Compute::BufferId dstF32,
    Compute::BufferId srcF16,
    std::size_t count) noexcept
{
    if (count == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    auto dB = requireBuffer(dstF32, count * sizeof(float));
    auto sB = requireBuffer(srcF16, count * sizeof(std::uint16_t));
    if (!dB)
        return std::unexpected(dB.error());
    if (!sB)
        return std::unexpected(sB.error());
    const auto& api = m_lib.api();
    const auto nU = static_cast<ClUInt>(count);
    if (!setArg(api, m_kF16ToF32, 0, *dB)
        || !setArg(api, m_kF16ToF32, 1, *sB)
        || !setArg(api, m_kF16ToF32, 2, nU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kF16ToF32, count);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::headRmsNormRope(
    Compute::BufferId dst,
    Compute::BufferId src,
    Compute::BufferId weight,
    std::size_t numHeads,
    std::size_t headDim,
    std::size_t posStart,
    float freqBase,
    std::size_t ropeDim,
    std::size_t batch,
    float eps) noexcept
{
    if (numHeads == 0 || headDim == 0 || batch == 0 || (headDim % 2) != 0 || ropeDim > headDim || (ropeDim % 2) != 0 || !(freqBase > 0.0F) || !(eps > 0.0F))
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if (headDim > 256 || !m_kHeadRmsNormRope) {
        if (auto ok = headRmsNorm(dst, src, weight, batch * numHeads, headDim, eps); !ok)
            return ok;
        return ropeBatch(dst, dst, numHeads, headDim, posStart, freqBase, ropeDim, batch);
    }
    const auto elems = checkedMul(checkedMul(batch, numHeads).value_or(0), headDim);
    const auto bytes = elems ? floatBytes(*elems) : std::nullopt;
    const auto wBytes = floatBytes(headDim);
    if (!bytes || !wBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dB = requireBuffer(dst, *bytes);
    auto sB = requireBuffer(src, *bytes);
    auto wB = requireBuffer(weight, *wBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!sB)
        return std::unexpected(sB.error());
    if (!wB)
        return std::unexpected(wB.error());
    const auto& api = m_lib.api();
    const auto nhU = static_cast<ClUInt>(numHeads);
    const auto hdU = static_cast<ClUInt>(headDim);
    const auto psU = static_cast<ClUInt>(posStart);
    const auto rdU = static_cast<ClUInt>(ropeDim);
    if (!setArg(api, m_kHeadRmsNormRope, 0, *dB)
        || !setArg(api, m_kHeadRmsNormRope, 1, *sB)
        || !setArg(api, m_kHeadRmsNormRope, 2, *wB)
        || !setArg(api, m_kHeadRmsNormRope, 3, nhU)
        || !setArg(api, m_kHeadRmsNormRope, 4, hdU)
        || !setArg(api, m_kHeadRmsNormRope, 5, psU)
        || !setArg(api, m_kHeadRmsNormRope, 6, freqBase)
        || !setArg(api, m_kHeadRmsNormRope, 7, rdU)
        || !setArg(api, m_kHeadRmsNormRope, 8, eps)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kHeadRmsNormRope, numHeads * 64, batch, 64, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::kNormRopeKvStore(
    Compute::BufferId kCache,
    Compute::BufferId vCache,
    Compute::BufferId kIn,
    Compute::BufferId vIn,
    Compute::BufferId kNormWeight,
    std::size_t numKVHeads,
    std::size_t headDim,
    std::size_t posStart,
    float freqBase,
    std::size_t ropeDim,
    std::size_t batch,
    float eps,
    Compute::KvCacheType kvType) noexcept
{
    if (numKVHeads == 0 || headDim == 0 || batch == 0 || (headDim % 2) != 0 || ropeDim > headDim || (ropeDim % 2) != 0 || !(freqBase > 0.0F) || !(eps > 0.0F))
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    if ((kvType == Compute::KvCacheType::Q8_0 || kvType == Compute::KvCacheType::Q4_0) && (headDim % 32) != 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t kvDim = numKVHeads * headDim;
    if (headDim > 256 || !m_kKNormRopeKvStore) {
        if (auto ok = headRmsNormRope(kIn, kIn, kNormWeight, numKVHeads, headDim, posStart, freqBase, ropeDim, batch, eps); !ok)
            return ok;
        return kvCacheAppendBatch(kCache, vCache, kIn, vIn, posStart, kvDim, batch, kvType);
    }
    const auto rowBytes = Compute::kvCacheRowBytes(kvType, kvDim);
    const auto cacheBytes = checkedMul(posStart + batch, rowBytes);
    const auto srcBytes = floatBytes(batch * kvDim);
    const auto wBytes = floatBytes(headDim);
    if (!cacheBytes || !srcBytes || !wBytes || rowBytes == 0)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto kcB = requireBuffer(kCache, *cacheBytes);
    auto vcB = requireBuffer(vCache, *cacheBytes);
    auto kB = requireBuffer(kIn, *srcBytes);
    auto vB = requireBuffer(vIn, *srcBytes);
    auto wB = requireBuffer(kNormWeight, *wBytes);
    if (!kcB)
        return std::unexpected(kcB.error());
    if (!vcB)
        return std::unexpected(vcB.error());
    if (!kB)
        return std::unexpected(kB.error());
    if (!vB)
        return std::unexpected(vB.error());
    if (!wB)
        return std::unexpected(wB.error());
    const auto& api = m_lib.api();
    const auto nkvU = static_cast<ClUInt>(numKVHeads);
    const auto hdU = static_cast<ClUInt>(headDim);
    const auto psU = static_cast<ClUInt>(posStart);
    const auto rdU = static_cast<ClUInt>(ropeDim);
    const auto ktU = static_cast<ClUInt>(kvType);
    if (!setArg(api, m_kKNormRopeKvStore, 0, *kcB)
        || !setArg(api, m_kKNormRopeKvStore, 1, *vcB)
        || !setArg(api, m_kKNormRopeKvStore, 2, *kB)
        || !setArg(api, m_kKNormRopeKvStore, 3, *vB)
        || !setArg(api, m_kKNormRopeKvStore, 4, *wB)
        || !setArg(api, m_kKNormRopeKvStore, 5, nkvU)
        || !setArg(api, m_kKNormRopeKvStore, 6, hdU)
        || !setArg(api, m_kKNormRopeKvStore, 7, psU)
        || !setArg(api, m_kKNormRopeKvStore, 8, freqBase)
        || !setArg(api, m_kKNormRopeKvStore, 9, rdU)
        || !setArg(api, m_kKNormRopeKvStore, 10, eps)
        || !setArg(api, m_kKNormRopeKvStore, 11, ktU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kKNormRopeKvStore, numKVHeads * 256, batch, 256, 1);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::mtpConcatHc(
    Compute::BufferId dst,
    Compute::BufferId eNorm,
    Compute::BufferId hNorm,
    std::size_t hcCount,
    std::size_t hiddenDim,
    std::size_t batch) noexcept
{
    if (hcCount == 0 || hiddenDim == 0 || batch == 0)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const auto bHc = checkedMul(batch, hcCount);
    const auto eElems = checkedMul(batch, hiddenDim);
    const auto hElems = bHc ? checkedMul(*bHc, hiddenDim) : std::nullopt;
    const auto dElems = hElems ? checkedMul(*hElems, 2) : std::nullopt;
    const auto eBytes = eElems ? floatBytes(*eElems) : std::nullopt;
    const auto hBytes = hElems ? floatBytes(*hElems) : std::nullopt;
    const auto dBytes = dElems ? floatBytes(*dElems) : std::nullopt;
    if (!eBytes || !hBytes || !dBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto dB = requireBuffer(dst, *dBytes);
    auto eB = requireBuffer(eNorm, *eBytes);
    auto hB = requireBuffer(hNorm, *hBytes);
    if (!dB)
        return std::unexpected(dB.error());
    if (!eB)
        return std::unexpected(eB.error());
    if (!hB)
        return std::unexpected(hB.error());
    const auto& api = m_lib.api();
    const auto hcU = static_cast<ClUInt>(hcCount);
    const auto hdU = static_cast<ClUInt>(hiddenDim);
    const auto bU = static_cast<ClUInt>(batch);
    if (!setArg(api, m_kMtpConcatHc, 0, *dB)
        || !setArg(api, m_kMtpConcatHc, 1, *eB)
        || !setArg(api, m_kMtpConcatHc, 2, *hB)
        || !setArg(api, m_kMtpConcatHc, 3, hcU)
        || !setArg(api, m_kMtpConcatHc, 4, hdU)
        || !setArg(api, m_kMtpConcatHc, 5, bU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kMtpConcatHc, *dElems);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::qsaAppendAndPoolKeys(
    Compute::BufferId idxKPoolCache,
    Compute::BufferId idxKRawRing,
    Compute::BufferId kRaw,
    Compute::BufferId kNorm,
    std::size_t posStart,
    std::size_t batch,
    std::size_t idxDim,
    std::size_t compressRatio,
    std::size_t ropePosOffset,
    float thetaBase,
    std::size_t rotaryDim,
    float eps) noexcept
{
    if (batch == 0 || idxDim == 0 || (idxDim % 2) != 0 || idxDim > 256 || compressRatio == 0 || compressRatio > 8
        || (16 % compressRatio) != 0 || rotaryDim > idxDim || (rotaryDim % 2) != 0
        || !(thetaBase > 0.0F) || !(eps > 0.0F)) {
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    }
    const std::size_t endPos = posStart + batch;
    const std::size_t numPoolsAfter = endPos / compressRatio;
    const auto poolBytes = checkedMul(checkedMul(numPoolsAfter, idxDim).value_or(0), sizeof(std::uint16_t));
    const auto ringBytes = floatBytes(16 * idxDim);
    const auto kRawBytes = floatBytes(batch * idxDim);
    const auto normBytes = floatBytes(idxDim);
    if (!poolBytes || !ringBytes || !kRawBytes || !normBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto pB = requireBuffer(idxKPoolCache, numPoolsAfter == 0 ? 0 : *poolBytes);
    auto rB = requireBuffer(idxKRawRing, *ringBytes);
    auto kB = requireBuffer(kRaw, *kRawBytes);
    auto nB = requireBuffer(kNorm, *normBytes);
    if (!pB)
        return std::unexpected(pB.error());
    if (!rB)
        return std::unexpected(rB.error());
    if (!kB)
        return std::unexpected(kB.error());
    if (!nB)
        return std::unexpected(nB.error());

    const auto& api = m_lib.api();
    const std::size_t firstBlock = (posStart / compressRatio) + (((posStart % compressRatio) == 0 && compressRatio > 1) ? 0 : 0);
    std::size_t poolStart = numPoolsAfter;
    for (std::size_t b = firstBlock; b < numPoolsAfter; ++b) {
        const std::size_t bEnd = (b + 1) * compressRatio;
        if (bEnd > posStart && bEnd <= endPos) {
            poolStart = b;
            break;
        }
    }
    if (poolStart < numPoolsAfter) {
        const std::size_t numBlocks = numPoolsAfter - poolStart;
        const auto fbU = static_cast<ClUInt>(poolStart);
        const auto psU = static_cast<ClUInt>(posStart);
        const auto idU = static_cast<ClUInt>(idxDim);
        const auto crU = static_cast<ClUInt>(compressRatio);
        const auto roU = static_cast<ClUInt>(ropePosOffset);
        const auto rdU = static_cast<ClUInt>(rotaryDim);
        if (!setArg(api, m_kQsaPoolKeys, 0, *pB)
            || !setArg(api, m_kQsaPoolKeys, 1, *rB)
            || !setArg(api, m_kQsaPoolKeys, 2, *kB)
            || !setArg(api, m_kQsaPoolKeys, 3, *nB)
            || !setArg(api, m_kQsaPoolKeys, 4, fbU)
            || !setArg(api, m_kQsaPoolKeys, 5, psU)
            || !setArg(api, m_kQsaPoolKeys, 6, idU)
            || !setArg(api, m_kQsaPoolKeys, 7, crU)
            || !setArg(api, m_kQsaPoolKeys, 8, roU)
            || !setArg(api, m_kQsaPoolKeys, 9, thetaBase)
            || !setArg(api, m_kQsaPoolKeys, 10, rdU)
            || !setArg(api, m_kQsaPoolKeys, 11, eps)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        if (auto ok = launch1DWithLocal(m_kQsaPoolKeys, numBlocks * 64, 64); !ok)
            return ok;
    }

    const std::size_t copyCount = std::min<std::size_t>(batch, 16);
    const std::size_t copyStart = batch - copyCount;
    const auto psU = static_cast<ClUInt>(posStart);
    const auto csU = static_cast<ClUInt>(copyStart);
    const auto ccU = static_cast<ClUInt>(copyCount);
    const auto idU = static_cast<ClUInt>(idxDim);
    if (!setArg(api, m_kQsaUpdateRawRing, 0, *rB)
        || !setArg(api, m_kQsaUpdateRawRing, 1, *kB)
        || !setArg(api, m_kQsaUpdateRawRing, 2, psU)
        || !setArg(api, m_kQsaUpdateRawRing, 3, csU)
        || !setArg(api, m_kQsaUpdateRawRing, 4, ccU)
        || !setArg(api, m_kQsaUpdateRawRing, 5, idU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1D(m_kQsaUpdateRawRing, copyCount * idxDim);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::qsaScoreAndSelectTopK(
    Compute::BufferId outSelectedIndices,
    Compute::BufferId outSelectedCounts,
    Compute::BufferId idxQ,
    Compute::BufferId idxKPoolCache,
    std::size_t posStart,
    std::size_t batch,
    std::size_t idxHeads,
    std::size_t idxDim,
    std::size_t compressRatio,
    std::size_t topK) noexcept
{
    if (batch == 0 || idxHeads == 0 || idxDim == 0 || compressRatio == 0 || topK < compressRatio)
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    const std::size_t topPools = topK / compressRatio;
    const std::size_t maxSelected = topPools * compressRatio + (compressRatio - 1);
    const std::size_t maxPools = (posStart + batch) / compressRatio;
    const auto idxBytes = checkedMul(checkedMul(batch, maxSelected).value_or(0), sizeof(std::uint32_t));
    const auto cntBytes = checkedMul(batch, sizeof(std::uint32_t));
    const auto qBytes = floatBytes(batch * idxHeads * idxDim);
    const auto poolBytes = checkedMul(checkedMul(maxPools, idxDim).value_or(0), sizeof(std::uint16_t));
    if (!idxBytes || !cntBytes || !qBytes || !poolBytes)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto outIB = requireBuffer(outSelectedIndices, *idxBytes);
    auto outCB = requireBuffer(outSelectedCounts, *cntBytes);
    auto qB = requireBuffer(idxQ, *qBytes);
    auto pB = requireBuffer(idxKPoolCache, maxPools == 0 ? 0 : *poolBytes);
    if (!outIB)
        return std::unexpected(outIB.error());
    if (!outCB)
        return std::unexpected(outCB.error());
    if (!qB)
        return std::unexpected(qB.error());
    if (!pB)
        return std::unexpected(pB.error());

    const auto& api = m_lib.api();
    const std::size_t scoreStride = std::max<std::size_t>(1, maxPools);
    const std::size_t needScoreBytes = batch * scoreStride * sizeof(float);
    if (maxPools > topPools && needScoreBytes > m_qsaScoresCap) {
        const std::size_t newCap = std::max<std::size_t>(needScoreBytes, m_qsaScoresCap * 2);
        ClInt err = clSuccess;
        ClMem buf = api.createBuffer(m_context, clMemReadWrite, newCap, nullptr, &err);
        if (err != clSuccess || !buf)
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        if (m_qsaScoresBuf && api.releaseMemObject)
            (void)api.releaseMemObject(m_qsaScoresBuf);
        m_qsaScoresBuf = buf;
        m_qsaScoresCap = newCap;
    }

    if (maxPools > topPools) {
        const auto psU = static_cast<ClUInt>(posStart);
        const auto mpU = static_cast<ClUInt>(scoreStride);
        const auto ihU = static_cast<ClUInt>(idxHeads);
        const auto idU = static_cast<ClUInt>(idxDim);
        const auto crU = static_cast<ClUInt>(compressRatio);
        if (m_kQsaScorePoolsWmma && batch >= 8 && (idxDim % 16) == 0) {
            const auto bU = static_cast<ClUInt>(batch);
            if (!setArg(api, m_kQsaScorePoolsWmma, 0, m_qsaScoresBuf)
                || !setArg(api, m_kQsaScorePoolsWmma, 1, *qB)
                || !setArg(api, m_kQsaScorePoolsWmma, 2, *pB)
                || !setArg(api, m_kQsaScorePoolsWmma, 3, psU)
                || !setArg(api, m_kQsaScorePoolsWmma, 4, mpU)
                || !setArg(api, m_kQsaScorePoolsWmma, 5, ihU)
                || !setArg(api, m_kQsaScorePoolsWmma, 6, idU)
                || !setArg(api, m_kQsaScorePoolsWmma, 7, crU)
                || !setArg(api, m_kQsaScorePoolsWmma, 8, bU)) {
                return std::unexpected(Compute::ErrorCode::BackendFailure);
            }
            const std::size_t g0 = ((scoreStride + 63U) / 64U) * 128U;
            const std::size_t g1 = (batch + 31U) / 32U;
            if (auto ok = launch2DWithLocal(m_kQsaScorePoolsWmma, g0, g1, 128, 1); !ok)
                return ok;
        } else if (m_kQsaScorePoolsWave32 && (idxDim % 128) == 0) {
            if (!setArg(api, m_kQsaScorePoolsWave32, 0, m_qsaScoresBuf)
                || !setArg(api, m_kQsaScorePoolsWave32, 1, *qB)
                || !setArg(api, m_kQsaScorePoolsWave32, 2, *pB)
                || !setArg(api, m_kQsaScorePoolsWave32, 3, psU)
                || !setArg(api, m_kQsaScorePoolsWave32, 4, mpU)
                || !setArg(api, m_kQsaScorePoolsWave32, 5, ihU)
                || !setArg(api, m_kQsaScorePoolsWave32, 6, idU)
                || !setArg(api, m_kQsaScorePoolsWave32, 7, crU)) {
                return std::unexpected(Compute::ErrorCode::BackendFailure);
            }
            const std::size_t g0 = ((scoreStride + 3U) / 4U) * 128U;
            if (auto ok = launch2DWithLocal(m_kQsaScorePoolsWave32, g0, batch, 128, 1); !ok)
                return ok;
        } else {
            if (!setArg(api, m_kQsaScorePools, 0, m_qsaScoresBuf)
                || !setArg(api, m_kQsaScorePools, 1, *qB)
                || !setArg(api, m_kQsaScorePools, 2, *pB)
                || !setArg(api, m_kQsaScorePools, 3, psU)
                || !setArg(api, m_kQsaScorePools, 4, mpU)
                || !setArg(api, m_kQsaScorePools, 5, ihU)
                || !setArg(api, m_kQsaScorePools, 6, idU)
                || !setArg(api, m_kQsaScorePools, 7, crU)) {
                return std::unexpected(Compute::ErrorCode::BackendFailure);
            }
            const std::size_t g0 = ((scoreStride + 63U) / 64U) * 64U;
            if (auto ok = launch2DWithLocal(m_kQsaScorePools, g0, batch, 64, 1); !ok)
                return ok;
        }
    }

    ClMem scoreArg = m_qsaScoresBuf ? m_qsaScoresBuf : *qB;
    const auto psU = static_cast<ClUInt>(posStart);
    const auto mpU = static_cast<ClUInt>(scoreStride);
    const auto crU = static_cast<ClUInt>(compressRatio);
    const auto tpU = static_cast<ClUInt>(topPools);
    const auto msU = static_cast<ClUInt>(maxSelected);
    if (!setArg(api, m_kQsaSelectTopKPools, 0, *outIB)
        || !setArg(api, m_kQsaSelectTopKPools, 1, *outCB)
        || !setArg(api, m_kQsaSelectTopKPools, 2, scoreArg)
        || !setArg(api, m_kQsaSelectTopKPools, 3, psU)
        || !setArg(api, m_kQsaSelectTopKPools, 4, mpU)
        || !setArg(api, m_kQsaSelectTopKPools, 5, crU)
        || !setArg(api, m_kQsaSelectTopKPools, 6, tpU)
        || !setArg(api, m_kQsaSelectTopKPools, 7, msU)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kQsaSelectTopKPools, batch * 256, 256);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::gqaAttentionSparse(
    Compute::BufferId out,
    Compute::BufferId q,
    Compute::BufferId kCache,
    Compute::BufferId vCache,
    Compute::BufferId selectedIndices,
    Compute::BufferId selectedCount,
    std::size_t numQHeads,
    std::size_t numKVHeads,
    std::size_t headDim,
    std::size_t maxSelected,
    float scale,
    Compute::KvCacheType kvType)
{
    if (numQHeads == 0 || numKVHeads == 0 || headDim == 0 || maxSelected == 0
        || (numQHeads % numKVHeads) != 0 || !std::isfinite(scale)) {
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    }
    const std::size_t kvDim = numKVHeads * headDim;
    const std::size_t rowBytes = Compute::kvCacheRowBytes(kvType, kvDim);
    const auto qBytes = floatBytes(numQHeads * headDim);
    const auto iBytes = checkedMul(maxSelected, sizeof(std::uint32_t));
    if (!qBytes || !iBytes || rowBytes == 0)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto oB = requireBuffer(out, *qBytes);
    auto qB = requireBuffer(q, *qBytes);
    auto kB = requireBuffer(kCache, rowBytes);
    auto vB = requireBuffer(vCache, rowBytes);
    auto iB = requireBuffer(selectedIndices, *iBytes);
    auto cB = requireBuffer(selectedCount, sizeof(std::uint32_t));
    if (!oB)
        return std::unexpected(oB.error());
    if (!qB)
        return std::unexpected(qB.error());
    if (!kB)
        return std::unexpected(kB.error());
    if (!vB)
        return std::unexpected(vB.error());
    if (!iB)
        return std::unexpected(iB.error());
    if (!cB)
        return std::unexpected(cB.error());

    const auto& api = m_lib.api();
    const auto nqh = static_cast<ClUInt>(numQHeads);
    const auto nkvh = static_cast<ClUInt>(numKVHeads);
    const auto hd = static_cast<ClUInt>(headDim);
    const auto kvt = static_cast<ClUInt>(kvType);

    if (m_kGqaSparseSplitKStage1RDNA4 && m_kGqaSplitKCombine && headDim == 256 && numQHeads <= 64 && maxSelected >= 128) {
        const ClUInt splitK = (maxSelected >= 1024) ? 16U : 8U;
        const std::size_t localWaves = (numQHeads >= 4) ? 4U : ((numQHeads >= 2) ? 2U : 1U);
        const std::size_t groupHeads = ((numQHeads + localWaves - 1U) / localWaves) * localWaves;
        if (!setArg(api, m_kGqaSparseSplitKStage1RDNA4, 0, m_gqaPartialOut)
            || !setArg(api, m_kGqaSparseSplitKStage1RDNA4, 1, m_gqaPartialMax)
            || !setArg(api, m_kGqaSparseSplitKStage1RDNA4, 2, m_gqaPartialDenom)
            || !setArg(api, m_kGqaSparseSplitKStage1RDNA4, 3, *qB)
            || !setArg(api, m_kGqaSparseSplitKStage1RDNA4, 4, *kB)
            || !setArg(api, m_kGqaSparseSplitKStage1RDNA4, 5, *vB)
            || !setArg(api, m_kGqaSparseSplitKStage1RDNA4, 6, *iB)
            || !setArg(api, m_kGqaSparseSplitKStage1RDNA4, 7, *cB)
            || !setArg(api, m_kGqaSparseSplitKStage1RDNA4, 8, nqh)
            || !setArg(api, m_kGqaSparseSplitKStage1RDNA4, 9, nkvh)
            || !setArg(api, m_kGqaSparseSplitKStage1RDNA4, 10, splitK)
            || !setArg(api, m_kGqaSparseSplitKStage1RDNA4, 11, scale)
            || !setArg(api, m_kGqaSparseSplitKStage1RDNA4, 12, kvt)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        if (auto ok = launch2DWithLocal(m_kGqaSparseSplitKStage1RDNA4, groupHeads * 32, splitK, localWaves * 32, 1); !ok)
            return ok;
        if (!setArg(api, m_kGqaSplitKCombine, 0, *oB)
            || !setArg(api, m_kGqaSplitKCombine, 1, m_gqaPartialOut)
            || !setArg(api, m_kGqaSplitKCombine, 2, m_gqaPartialMax)
            || !setArg(api, m_kGqaSplitKCombine, 3, m_gqaPartialDenom)
            || !setArg(api, m_kGqaSplitKCombine, 4, nqh)
            || !setArg(api, m_kGqaSplitKCombine, 5, splitK)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch1DWithLocal(m_kGqaSplitKCombine, numQHeads * 32, 32);
    }

    if (!setArg(api, m_kGqaAttentionSparse, 0, *oB)
        || !setArg(api, m_kGqaAttentionSparse, 1, *qB)
        || !setArg(api, m_kGqaAttentionSparse, 2, *kB)
        || !setArg(api, m_kGqaAttentionSparse, 3, *vB)
        || !setArg(api, m_kGqaAttentionSparse, 4, *iB)
        || !setArg(api, m_kGqaAttentionSparse, 5, *cB)
        || !setArg(api, m_kGqaAttentionSparse, 6, nqh)
        || !setArg(api, m_kGqaAttentionSparse, 7, nkvh)
        || !setArg(api, m_kGqaAttentionSparse, 8, hd)
        || !setArg(api, m_kGqaAttentionSparse, 9, scale)
        || !setArg(api, m_kGqaAttentionSparse, 10, kvt)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch1DWithLocal(m_kGqaAttentionSparse, numQHeads * 64, 64);
}

std::expected<void, Compute::ErrorCode> OpenCLBackend::gqaAttentionBatchSparse(
    Compute::BufferId out,
    Compute::BufferId q,
    Compute::BufferId kCache,
    Compute::BufferId vCache,
    Compute::BufferId selectedIndices,
    Compute::BufferId selectedCounts,
    std::size_t maxSelected,
    std::size_t numQHeads,
    std::size_t numKVHeads,
    std::size_t headDim,
    std::size_t batch,
    float scale,
    Compute::KvCacheType kvType)
{
    if (batch == 0 || numQHeads == 0 || numKVHeads == 0 || headDim == 0 || maxSelected == 0
        || (numQHeads % numKVHeads) != 0 || !std::isfinite(scale)) {
        return std::unexpected(Compute::ErrorCode::InvalidShape);
    }
    const std::size_t kvDim = numKVHeads * headDim;
    const std::size_t rowBytes = Compute::kvCacheRowBytes(kvType, kvDim);
    const auto qBytes = floatBytes(batch * numQHeads * headDim);
    const auto iBytes = checkedMul(checkedMul(batch, maxSelected).value_or(0), sizeof(std::uint32_t));
    const auto cBytes = checkedMul(batch, sizeof(std::uint32_t));
    if (!qBytes || !iBytes || !cBytes || rowBytes == 0)
        return std::unexpected(Compute::ErrorCode::InvalidSize);
    auto oB = requireBuffer(out, *qBytes);
    auto qB = requireBuffer(q, *qBytes);
    auto kB = requireBuffer(kCache, rowBytes);
    auto vB = requireBuffer(vCache, rowBytes);
    auto iB = requireBuffer(selectedIndices, *iBytes);
    auto cB = requireBuffer(selectedCounts, *cBytes);
    if (!oB)
        return std::unexpected(oB.error());
    if (!qB)
        return std::unexpected(qB.error());
    if (!kB)
        return std::unexpected(kB.error());
    if (!vB)
        return std::unexpected(vB.error());
    if (!iB)
        return std::unexpected(iB.error());
    if (!cB)
        return std::unexpected(cB.error());

    const auto& api = m_lib.api();
    const auto msU = static_cast<ClUInt>(maxSelected);
    const auto nqh = static_cast<ClUInt>(numQHeads);
    const auto nkvh = static_cast<ClUInt>(numKVHeads);
    const auto hd = static_cast<ClUInt>(headDim);
    const auto kvt = static_cast<ClUInt>(kvType);

    if (m_kGqaBatchSparseRDNA4 && headDim == 256) {
        if (!setArg(api, m_kGqaBatchSparseRDNA4, 0, *oB)
            || !setArg(api, m_kGqaBatchSparseRDNA4, 1, *qB)
            || !setArg(api, m_kGqaBatchSparseRDNA4, 2, *kB)
            || !setArg(api, m_kGqaBatchSparseRDNA4, 3, *vB)
            || !setArg(api, m_kGqaBatchSparseRDNA4, 4, *iB)
            || !setArg(api, m_kGqaBatchSparseRDNA4, 5, *cB)
            || !setArg(api, m_kGqaBatchSparseRDNA4, 6, msU)
            || !setArg(api, m_kGqaBatchSparseRDNA4, 7, nqh)
            || !setArg(api, m_kGqaBatchSparseRDNA4, 8, nkvh)
            || !setArg(api, m_kGqaBatchSparseRDNA4, 9, scale)
            || !setArg(api, m_kGqaBatchSparseRDNA4, 10, kvt)) {
            return std::unexpected(Compute::ErrorCode::BackendFailure);
        }
        return launch2DWithLocal(m_kGqaBatchSparseRDNA4, numQHeads * 32, batch, 32, 1);
    }

    if (!setArg(api, m_kGqaAttentionBatchSparse, 0, *oB)
        || !setArg(api, m_kGqaAttentionBatchSparse, 1, *qB)
        || !setArg(api, m_kGqaAttentionBatchSparse, 2, *kB)
        || !setArg(api, m_kGqaAttentionBatchSparse, 3, *vB)
        || !setArg(api, m_kGqaAttentionBatchSparse, 4, *iB)
        || !setArg(api, m_kGqaAttentionBatchSparse, 5, *cB)
        || !setArg(api, m_kGqaAttentionBatchSparse, 6, msU)
        || !setArg(api, m_kGqaAttentionBatchSparse, 7, nqh)
        || !setArg(api, m_kGqaAttentionBatchSparse, 8, nkvh)
        || !setArg(api, m_kGqaAttentionBatchSparse, 9, hd)
        || !setArg(api, m_kGqaAttentionBatchSparse, 10, scale)
        || !setArg(api, m_kGqaAttentionBatchSparse, 11, kvt)) {
        return std::unexpected(Compute::ErrorCode::BackendFailure);
    }
    return launch2DWithLocal(m_kGqaAttentionBatchSparse, numQHeads * 64, batch, 64, 1);
}

} // namespace OpenCL
