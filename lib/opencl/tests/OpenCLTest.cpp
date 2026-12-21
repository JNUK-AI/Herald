// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / OCL-001, OCL-002, OCL-003.
#include "compute/CpuBackend.hpp"
#include "gguf/Quant.hpp"
#include "opencl/Kernels.hpp"
#include "opencl/OpenCLBackend.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <span>
#include <string_view>
#include <vector>

/// @brief Standalone offline and live-GPU oracle parity tests for `lib/opencl` (`REQ-007`..`REQ-011`).
namespace {

/// @brief Verifies a boolean condition and aborts with diagnostics on failure.
/// @param[in] condition Predicate expected to evaluate to `true`.
/// @param[in] label Descriptive assertion label.
/// @throws None (terminates process on failure).
void expect(bool condition, std::string_view label)
{
    if (!condition) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(EXIT_FAILURE);
    }
}

/// @brief Checks approximate floating-point equality against CPU oracle.
/// @param[in] actual GPU output value.
/// @param[in] expected CPU reference value.
/// @param[in] tol Absolute tolerance.
/// @return `true` if `|actual - expected| <= tol`.
/// @throws None (noexcept).
[[nodiscard]] bool approx(float actual, float expected, float tol = 1e-3F) noexcept
{
    return std::abs(actual - expected) <= tol;
}

/// @brief Uploads host floats to a backend buffer.
/// @param[in,out] backend Target backend.
/// @param[in] data Host float values.
/// @return Allocated `Compute::BufferId`.
/// @throws None (aborts via `expect` on failure).
Compute::BufferId uploadFloats(Compute::Backend& backend, const std::vector<float>& data)
{
    const auto id = backend.allocate(data.size() * sizeof(float));
    expect(id.has_value(), "allocate float buffer");
    expect(backend.upload(*id, std::as_bytes(std::span(data))).has_value(), "upload float buffer");
    return *id;
}

/// @brief Downloads floats from a backend buffer.
/// @param[in] backend Source backend.
/// @param[in] id Source buffer handle.
/// @param[in] count Number of floats.
/// @return Host vector of floats.
/// @throws None (aborts via `expect` on failure).
std::vector<float> downloadFloats(const Compute::Backend& backend, Compute::BufferId id, std::size_t count)
{
    std::vector<float> out(count, 0.0F);
    expect(backend.download(id, std::as_writable_bytes(std::span(out))).has_value(), "download float buffer");
    return out;
}

/// @brief Verifies offline loader error handling and embedded OpenCL 1.2 kernel coverage (`OCL-001`, `OCL-002`).
/// @throws None (aborts via `expect` on failure).
void testOfflineLoaderAndKernelSource()
{
    const auto missing = OpenCL::OpenCLBackend::create(OpenCL::DeviceSelection {
        .preferGpu = true,
        .deviceIndex = 0,
        .libraryPath = "/nonexistent/libOpenCL.so.99" });
    expect(!missing.has_value() && missing.error() == Compute::ErrorCode::NotSupported,
        "missing OpenCL ICD returns NotSupported");
    expect(OpenCL::OpenCLBackend::enumerateDeviceCount(OpenCL::DeviceSelection {
               .preferGpu = true,
               .libraryPath = "/nonexistent/libOpenCL.so.99" })
            == 0,
        "enumerateDeviceCount returns 0 for missing OpenCL ICD");

    expect(OpenCL::detectHardwareProfile("Advanced Micro Devices, Inc.", "gfx1200") == "amd/gfx1200",
        "detectHardwareProfile matches AMD gfx1200");
    expect(OpenCL::detectHardwareProfile("", "gfx1200") == "amd/gfx1200",
        "detectHardwareProfile matches gfx1200 with empty vendor");
    expect(OpenCL::detectHardwareProfile("NVIDIA Corporation", "GeForce GTX 970") == "generic",
        "detectHardwareProfile falls back to generic for unknown GPU");

    const auto genericSources = OpenCL::kernelSourcesForProfile("generic");
    expect(genericSources.size() == 4, "generic profile returns 4 OpenCL source units");
    std::string genericAll;
    for (const auto s : genericSources)
        genericAll.append(s);

    constexpr std::array<std::string_view, 66> requiredGenericKernels {
        "herald_add",
        "herald_rms_norm",
        "herald_silu_mul",
        "herald_softmax",
        "herald_rope",
        "herald_matvec_f32",
        "herald_matvec_q4_k",
        "herald_matvec_q5_k",
        "herald_matvec_q6_k",
        "herald_matvec_q8_0",
        "herald_gated_deltanet_step",
        "herald_gqa_attention",
        "herald_split_interleaved",
        "herald_head_rms_norm",
        "herald_sigmoid_mul",
        "herald_kv_cache_append",
        "herald_kv_cache_append_quant",
        "herald_causal_conv1d_silu",
        "herald_deltanet_prepare",
        "herald_gated_rms_norm_silu",
        "herald_add_rms_norm",
        "herald_fused_swiglu_q4_k",
        "herald_embedding_lookup_f32",
        "herald_embedding_lookup_q4_k",
        "herald_embedding_lookup_q5_k",
        "herald_embedding_lookup_q6_k",
        "herald_argmax_stage1",
        "herald_argmax_stage2",
        "herald_filter_logits_above",
        "herald_copy_float_slice",
        "herald_matmat_f32",
        "herald_matmat_q4_k",
        "herald_matmat_q5_k",
        "herald_matmat_q6_k",
        "herald_matmat_q8_0",
        "herald_embedding_lookup_batch_f32",
        "herald_embedding_lookup_batch_q4_k",
        "herald_embedding_lookup_batch_q5_k",
        "herald_embedding_lookup_batch_q6_k",
        "herald_rms_norm_batch",
        "herald_add_rms_norm_batch",
        "herald_rope_batch",
        "herald_kv_cache_append_batch",
        "herald_kv_cache_append_batch_quant",
        "herald_causal_conv1d_silu_batch",
        "herald_causal_conv1d_silu_batch_snap",
        "herald_deltanet_prepare_batch",
        "herald_gated_deltanet_batch",
        "herald_gated_deltanet_batch_snap",
        "herald_gqa_attention_batch",
        "herald_grouped_rms_norm",
        "herald_hc_activate_lo",
        "herald_hc_combine_streams",
        "herald_hc_residual_inject",
        "herald_moe_topk_router",
        "herald_moe_weighted_combine",
        "herald_moe_matvec_f32",
        "herald_moe_matvec_q4_k",
        "herald_moe_matvec_q5_k",
        "herald_moe_matvec_q6_k",
        "herald_moe_matvec_q8_0",
        "herald_moe_matvec_iq4_xs",
        "herald_moe_fused_swiglu_q4_k",
        "herald_moe_fused_swiglu_q5_k",
        "herald_moe_fused_swiglu_iq4_xs",
        "herald_copy_float_slice_batch"
    };
    for (const auto name : requiredGenericKernels)
        expect(genericAll.find(name) != std::string::npos, "generic OpenCL sources contain kernel");

    const auto rdna4Sources = OpenCL::kernelSourcesForProfile("amd/gfx1200");
    expect(rdna4Sources.size() == 5, "amd/gfx1200 profile returns 5 OpenCL source units");
    constexpr std::array<std::string_view, 23> requiredRdna4Overrides {
        "herald_amd_gfx1200_matvec_q4_k",
        "herald_amd_gfx1200_matvec_q5_k",
        "herald_amd_gfx1200_matvec_q6_k",
        "herald_amd_gfx1200_matvec_q8_0",
        "herald_amd_gfx1200_fused_swiglu_q4_k",
        "herald_amd_gfx1200_matmat_small_q4_k",
        "herald_amd_gfx1200_matmat_small_q5_k",
        "herald_amd_gfx1200_matmat_small_q6_k",
        "herald_amd_gfx1200_matmat_wmma_q4_k",
        "herald_amd_gfx1200_matmat_wmma_q5_k",
        "herald_amd_gfx1200_matmat_wmma_q6_k",
        "herald_amd_gfx1200_gated_deltanet_batch",
        "herald_amd_gfx1200_gqa_splitk_stage1",
        "herald_amd_gfx1200_gqa_splitk_combine",
        "herald_amd_gfx1200_moe_matvec_q4_k",
        "herald_amd_gfx1200_moe_matvec_q5_k",
        "herald_amd_gfx1200_moe_matvec_q6_k",
        "herald_amd_gfx1200_moe_matvec_q8_0",
        "herald_amd_gfx1200_moe_matvec_iq4_xs",
        "herald_amd_gfx1200_moe_fused_swiglu_q4_k",
        "herald_amd_gfx1200_moe_fused_swiglu_q5_k",
        "herald_amd_gfx1200_moe_fused_swiglu_iq4_xs",
        "herald_amd_gfx1200_matmat_wmma_q8_0"
    };
    for (const auto name : requiredRdna4Overrides)
        expect(rdna4Sources.back().find(name) != std::string_view::npos, "amd/gfx1200 OpenCL source contains override");
}

/// @brief Compares all OpenCL kernels against `Compute::CpuBackend` when a live OpenCL ICD is present (`OCL-002`, `OCL-003`, `OCL-005`).
/// @param[in] profile Kernel selection profile to verify (`Generic` or `Auto`).
/// @throws None (aborts via `expect` on parity failure).
void testLiveOracleParityIfAvailable(Compute::KernelProfile profile)
{
    auto ocl = OpenCL::OpenCLBackend::create(OpenCL::DeviceSelection { .kernelProfile = profile });
    if (!ocl) {
        std::cout << "OpenCL runtime unavailable in this environment; skipping live GPU parity checks\n";
        return;
    }

    OpenCL::OpenCLBackend& gpu = **ocl;
    if (profile == Compute::KernelProfile::Generic)
        expect(gpu.info().kernelProfile == "generic", "Generic profile forced on OpenCLBackend");
    else if (gpu.info().deviceName.find("gfx1200") != std::string::npos)
        expect(gpu.info().kernelProfile == "amd/gfx1200", "Auto profile selects amd/gfx1200 on gfx1200");

    Compute::CpuBackend cpu(Compute::CpuOptions { .profile = Compute::KernelProfile::Generic });
    std::cout << "Testing live OpenCL device: " << gpu.info().deviceName
              << " (profile=" << gpu.info().kernelProfile << ")\n";

    const auto checkParity = [&](const std::vector<float>& got, const std::vector<float>& ref, std::string_view label, float tol = 1e-3F) {
        expect(got.size() == ref.size(), label);
        for (std::size_t i = 0; i < got.size(); ++i)
            expect(approx(got[i], ref[i], tol), label);
    };

    const std::vector<float> aData { 1.0F, 2.0F, 3.0F, 4.0F };
    const std::vector<float> bData { 0.5F, -1.0F, 2.5F, 3.0F };
    const std::vector<float> wData { 1.0F, 0.5F, 2.0F, 1.5F };

    auto ca = uploadFloats(cpu, aData), cb = uploadFloats(cpu, bData), cw = uploadFloats(cpu, wData);
    auto cd = *cpu.allocate(4 * sizeof(float));
    auto ga = uploadFloats(gpu, aData), gb = uploadFloats(gpu, bData), gw = uploadFloats(gpu, wData);
    auto gd = *gpu.allocate(4 * sizeof(float));

    expect(cpu.add(cd, ca, cb, 4).has_value() && gpu.add(gd, ga, gb, 4).has_value(), "add ok");
    checkParity(downloadFloats(gpu, gd, 4), downloadFloats(cpu, cd, 4), "add parity");

    expect(cpu.rmsNorm(cd, ca, cw, 4, 1e-6F).has_value() && gpu.rmsNorm(gd, ga, gw, 4, 1e-6F).has_value(), "rmsNorm ok");
    checkParity(downloadFloats(gpu, gd, 4), downloadFloats(cpu, cd, 4), "rmsNorm parity");

    expect(cpu.siluMul(cd, ca, cb, 4).has_value() && gpu.siluMul(gd, ga, gb, 4).has_value(), "siluMul ok");
    checkParity(downloadFloats(gpu, gd, 4), downloadFloats(cpu, cd, 4), "siluMul parity");

    expect(cpu.softmax(cd, ca, 4).has_value() && gpu.softmax(gd, ga, 4).has_value(), "softmax ok");
    checkParity(downloadFloats(gpu, gd, 4), downloadFloats(cpu, cd, 4), "softmax parity");

    expect(cpu.rope(cd, ca, 1, 4, 3, 10000.0F).has_value() && gpu.rope(gd, ga, 1, 4, 3, 10000.0F).has_value(), "rope ok");
    checkParity(downloadFloats(gpu, gd, 4), downloadFloats(cpu, cd, 4), "rope parity");

    const std::vector<float> pData { 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F };
    auto cp = uploadFloats(cpu, pData), gp = uploadFloats(gpu, pData);
    auto cpDst = *cpu.allocate(8 * sizeof(float)), gpDst = *gpu.allocate(8 * sizeof(float));
    expect(cpu.rope(cpDst, cp, 1, 8, 3, 10000.0F, 4).has_value()
            && gpu.rope(gpDst, gp, 1, 8, 3, 10000.0F, 4).has_value(),
        "partial rope ok");
    checkParity(downloadFloats(gpu, gpDst, 8), downloadFloats(cpu, cpDst, 8), "partial rope parity");

    const std::vector<float> mData { 1.0F, 2.0F, 3.0F, 4.0F, -1.0F, 0.5F, 2.0F, -2.0F };
    auto cm = uploadFloats(cpu, mData), gm = uploadFloats(gpu, mData);
    auto co2 = *cpu.allocate(2 * sizeof(float)), go2 = *gpu.allocate(2 * sizeof(float));
    expect(cpu.matVecF32(co2, cm, ca, 2, 4).has_value() && gpu.matVecF32(go2, gm, ga, 2, 4).has_value(), "matVecF32 ok");
    checkParity(downloadFloats(gpu, go2, 2), downloadFloats(cpu, co2, 2), "matVecF32 parity");

    Gguf::BlockQ4K q4 { };
    q4.d = 0x3C00U;
    q4.dmin = 0x3800U;
    q4.scales[0] = 3;
    q4.scales[4] = 1;
    std::memset(q4.qs, 0x25, 32);
    auto cq4 = *cpu.allocate(sizeof(q4)), gq4 = *gpu.allocate(sizeof(q4));
    expect(cpu.upload(cq4, std::as_bytes(std::span(&q4, 1))).has_value(), "cpu upload Q4_K");
    expect(gpu.upload(gq4, std::as_bytes(std::span(&q4, 1))).has_value(), "gpu upload Q4_K");
    std::vector<float> v256(256, 0.25F);
    auto cv = uploadFloats(cpu, v256), gv = uploadFloats(gpu, v256);
    auto co1 = *cpu.allocate(sizeof(float)), go1 = *gpu.allocate(sizeof(float));
    expect(cpu.matVecQ4K(co1, cq4, cv, 1, 256).has_value() && gpu.matVecQ4K(go1, gq4, gv, 1, 256).has_value(), "matVecQ4K ok");
    checkParity(downloadFloats(gpu, go1, 1), downloadFloats(cpu, co1, 1), "matVecQ4K parity");

    Gguf::BlockQ5K q5 { };
    q5.d = 0x3C00U;
    q5.dmin = 0x3800U;
    q5.scales[0] = 3;
    q5.scales[1] = 2;
    q5.scales[4] = 1;
    q5.scales[5] = 1;
    std::memset(q5.qs, 0x25, 32);
    std::memset(q5.qh, 0x03, 32);
    auto cq5 = *cpu.allocate(sizeof(q5)), gq5 = *gpu.allocate(sizeof(q5));
    expect(cpu.upload(cq5, std::as_bytes(std::span(&q5, 1))).has_value(), "cpu upload Q5_K");
    expect(gpu.upload(gq5, std::as_bytes(std::span(&q5, 1))).has_value(), "gpu upload Q5_K");
    expect(cpu.matVecQ5K(co1, cq5, cv, 1, 256).has_value() && gpu.matVecQ5K(go1, gq5, gv, 1, 256).has_value(), "matVecQ5K ok");
    checkParity(downloadFloats(gpu, go1, 1), downloadFloats(cpu, co1, 1), "matVecQ5K parity");

    Gguf::BlockQ6K q6 { };
    q6.d = 0x3C00U;
    q6.scales[0] = 2;
    q6.ql[0] = 0x05U;
    q6.qh[0] = 0x02U;
    auto cq6 = *cpu.allocate(sizeof(q6)), gq6 = *gpu.allocate(sizeof(q6));
    expect(cpu.upload(cq6, std::as_bytes(std::span(&q6, 1))).has_value(), "cpu upload Q6_K");
    expect(gpu.upload(gq6, std::as_bytes(std::span(&q6, 1))).has_value(), "gpu upload Q6_K");
    expect(cpu.matVecQ6K(co1, cq6, cv, 1, 256).has_value() && gpu.matVecQ6K(go1, gq6, gv, 1, 256).has_value(), "matVecQ6K ok");
    checkParity(downloadFloats(gpu, go1, 1), downloadFloats(cpu, co1, 1), "matVecQ6K parity");

    const std::vector<float> sInit { 0.1F, 0.2F, 0.3F, 0.4F };
    const std::vector<float> qVec { 1.0F, 0.5F };
    const std::vector<float> kVec { 0.5F, 1.0F };
    const std::vector<float> vVec { 2.0F, -1.0F };
    const std::vector<float> dec { 0.9F };
    const std::vector<float> bet { 0.5F };
    auto cs = uploadFloats(cpu, sInit), cq = uploadFloats(cpu, qVec), ck = uploadFloats(cpu, kVec), cv2 = uploadFloats(cpu, vVec);
    auto cdec = uploadFloats(cpu, dec), cbet = uploadFloats(cpu, bet);
    auto gs = uploadFloats(gpu, sInit), gq = uploadFloats(gpu, qVec), gk = uploadFloats(gpu, kVec), gv2 = uploadFloats(gpu, vVec);
    auto gdec = uploadFloats(gpu, dec), gbet = uploadFloats(gpu, bet);
    expect(cpu.gatedDeltaNetStep(co2, cs, cq, ck, cv2, cdec, cbet, 1, 2).has_value()
            && gpu.gatedDeltaNetStep(go2, gs, gq, gk, gv2, gdec, gbet, 1, 2).has_value(),
        "gatedDeltaNetStep ok");
    checkParity(downloadFloats(gpu, go2, 2), downloadFloats(cpu, co2, 2), "gatedDeltaNetStep parity");

    const std::vector<float> gqaQ { 1.0F, 0.0F, 0.5F, 1.0F };
    const std::vector<float> kCache { 1.0F, 0.0F, 0.0F, 1.0F };
    const std::vector<float> vCache { 2.0F, 4.0F, 6.0F, 8.0F };
    auto cgq = uploadFloats(cpu, gqaQ), ckc = uploadFloats(cpu, kCache), cvc = uploadFloats(cpu, vCache);
    auto ggq = uploadFloats(gpu, gqaQ), gkc = uploadFloats(gpu, kCache), gvc = uploadFloats(gpu, vCache);
    expect(cpu.gqaAttention(cd, cgq, ckc, cvc, 2, 1, 2, 2, 0.7071F).has_value()
            && gpu.gqaAttention(gd, ggq, gkc, gvc, 2, 1, 2, 2, 0.7071F).has_value(),
        "gqaAttention ok");
    checkParity(downloadFloats(gpu, gd, 4), downloadFloats(cpu, cd, 4), "gqaAttention parity");

    // Qwen3.5-scale GQA parity: 16 Q heads, 4 KV heads, headDim = 256, seqLen = 128.
    constexpr std::size_t qwenQHeads = 16;
    constexpr std::size_t qwenKVHeads = 4;
    constexpr std::size_t qwenHeadDim = 256;
    constexpr std::size_t qwenSeqLen = 128;
    const float qwenScale = 1.0F / std::sqrt(static_cast<float>(qwenHeadDim));
    std::vector<float> bigQ(qwenQHeads * qwenHeadDim);
    std::vector<float> bigK(qwenSeqLen * qwenKVHeads * qwenHeadDim);
    std::vector<float> bigV(qwenSeqLen * qwenKVHeads * qwenHeadDim);
    for (std::size_t i = 0; i < bigQ.size(); ++i)
        bigQ[i] = std::sin(static_cast<float>(i) * 0.13F);
    for (std::size_t i = 0; i < bigK.size(); ++i)
        bigK[i] = std::cos(static_cast<float>(i) * 0.07F);
    for (std::size_t i = 0; i < bigV.size(); ++i)
        bigV[i] = std::sin(static_cast<float>(i) * 0.03F + 0.5F);
    auto cbq = uploadFloats(cpu, bigQ), cbk = uploadFloats(cpu, bigK), cbv = uploadFloats(cpu, bigV);
    auto cbo = *cpu.allocate(bigQ.size() * sizeof(float));
    auto gbq = uploadFloats(gpu, bigQ), gbk = uploadFloats(gpu, bigK), gbv = uploadFloats(gpu, bigV);
    auto gbo = *gpu.allocate(bigQ.size() * sizeof(float));
    expect(cpu.gqaAttention(cbo, cbq, cbk, cbv, qwenQHeads, qwenKVHeads, qwenHeadDim, qwenSeqLen, qwenScale).has_value()
            && gpu.gqaAttention(gbo, gbq, gbk, gbv, qwenQHeads, qwenKVHeads, qwenHeadDim, qwenSeqLen, qwenScale).has_value(),
        "qwen3.5-scale gqaAttention ok");
    checkParity(downloadFloats(gpu, gbo, bigQ.size()), downloadFloats(cpu, cbo, bigQ.size()),
        "qwen3.5-scale gqaAttention parity");

    // Qwen3.5-scale rmsNorm (2560) and softmax (256) parity.
    constexpr std::size_t qwenHidden = 2560;
    std::vector<float> rnX(qwenHidden), rnW(qwenHidden);
    for (std::size_t i = 0; i < qwenHidden; ++i) {
        rnX[i] = std::sin(static_cast<float>(i) * 0.05F);
        rnW[i] = 0.5F + 0.5F * std::cos(static_cast<float>(i) * 0.03F);
    }
    auto crx = uploadFloats(cpu, rnX), crw = uploadFloats(cpu, rnW);
    auto crd = *cpu.allocate(qwenHidden * sizeof(float));
    auto grx = uploadFloats(gpu, rnX), grw = uploadFloats(gpu, rnW);
    auto grd = *gpu.allocate(qwenHidden * sizeof(float));
    expect(cpu.rmsNorm(crd, crx, crw, qwenHidden, 1e-6F).has_value()
            && gpu.rmsNorm(grd, grx, grw, qwenHidden, 1e-6F).has_value(),
        "qwen3.5-scale rmsNorm ok");
    checkParity(downloadFloats(gpu, grd, qwenHidden), downloadFloats(cpu, crd, qwenHidden),
        "qwen3.5-scale rmsNorm parity");

    constexpr std::size_t smLen = 256;
    std::vector<float> smX(smLen);
    for (std::size_t i = 0; i < smLen; ++i)
        smX[i] = std::sin(static_cast<float>(i) * 0.21F) * 4.0F;
    auto csx = uploadFloats(cpu, smX), csd = *cpu.allocate(smLen * sizeof(float));
    auto gsx = uploadFloats(gpu, smX), gsd = *gpu.allocate(smLen * sizeof(float));
    expect(cpu.softmax(csd, csx, smLen).has_value() && gpu.softmax(gsd, gsx, smLen).has_value(),
        "qwen3.5-scale softmax ok");
    checkParity(downloadFloats(gpu, gsd, smLen), downloadFloats(cpu, csd, smLen),
        "qwen3.5-scale softmax parity");

    // Qwen3.5-scale gatedDeltaNetStep parity: 32 heads, headDim = 128 (both out and state).
    constexpr std::size_t gdnHeads = 32;
    constexpr std::size_t gdnDim = 128;
    std::vector<float> gdnS(gdnHeads * gdnDim * gdnDim);
    std::vector<float> gdnQ(gdnHeads * gdnDim), gdnK(gdnHeads * gdnDim), gdnV(gdnHeads * gdnDim);
    std::vector<float> gdnDec(gdnHeads), gdnBet(gdnHeads);
    for (std::size_t i = 0; i < gdnS.size(); ++i)
        gdnS[i] = 0.01F * std::sin(static_cast<float>(i) * 0.017F);
    for (std::size_t i = 0; i < gdnQ.size(); ++i) {
        gdnQ[i] = 0.1F * std::cos(static_cast<float>(i) * 0.09F);
        gdnK[i] = 0.1F * std::sin(static_cast<float>(i) * 0.11F);
        gdnV[i] = 0.2F * std::sin(static_cast<float>(i) * 0.07F + 0.3F);
    }
    for (std::size_t h = 0; h < gdnHeads; ++h) {
        gdnDec[h] = 0.85F + 0.004F * static_cast<float>(h);
        gdnBet[h] = 0.3F + 0.015F * static_cast<float>(h);
    }
    auto cgs = uploadFloats(cpu, gdnS), cgq2 = uploadFloats(cpu, gdnQ), cgk = uploadFloats(cpu, gdnK), cgv = uploadFloats(cpu, gdnV);
    auto cgd = uploadFloats(cpu, gdnDec), cgb = uploadFloats(cpu, gdnBet);
    auto cgo = *cpu.allocate(gdnQ.size() * sizeof(float));
    auto ggs = uploadFloats(gpu, gdnS), ggq2 = uploadFloats(gpu, gdnQ), ggk = uploadFloats(gpu, gdnK), ggv = uploadFloats(gpu, gdnV);
    auto ggd = uploadFloats(gpu, gdnDec), ggb = uploadFloats(gpu, gdnBet);
    auto ggo = *gpu.allocate(gdnQ.size() * sizeof(float));
    expect(cpu.gatedDeltaNetStep(cgo, cgs, cgq2, cgk, cgv, cgd, cgb, gdnHeads, gdnDim).has_value()
            && gpu.gatedDeltaNetStep(ggo, ggs, ggq2, ggk, ggv, ggd, ggb, gdnHeads, gdnDim).has_value(),
        "qwen3.5-scale gatedDeltaNetStep ok");
    checkParity(downloadFloats(gpu, ggo, gdnQ.size()), downloadFloats(cpu, cgo, gdnQ.size()),
        "qwen3.5-scale gatedDeltaNetStep out parity");
    checkParity(downloadFloats(gpu, ggs, gdnS.size()), downloadFloats(cpu, cgs, gdnS.size()),
        "qwen3.5-scale gatedDeltaNetStep state parity");

    // Multi-block quantized matVec parity: 8 rows x 2560 cols (10 super-blocks per row).
    constexpr std::size_t mvRows = 8;
    constexpr std::size_t mvCols = 2560;
    constexpr std::size_t blocksPerRow = mvCols / 256;
    std::vector<float> mvVec(mvCols);
    for (std::size_t i = 0; i < mvCols; ++i)
        mvVec[i] = 0.05F * std::sin(static_cast<float>(i) * 0.19F);
    auto cmv = uploadFloats(cpu, mvVec), gmv = uploadFloats(gpu, mvVec);
    auto cmvo = *cpu.allocate(mvRows * sizeof(float)), gmvo = *gpu.allocate(mvRows * sizeof(float));
    std::vector<Gguf::BlockQ4K> q4Mat(mvRows * blocksPerRow, q4);
    std::vector<Gguf::BlockQ5K> q5Mat(mvRows * blocksPerRow, q5);
    std::vector<Gguf::BlockQ6K> q6Mat(mvRows * blocksPerRow, q6);
    auto cm4 = *cpu.allocate(q4Mat.size() * sizeof(Gguf::BlockQ4K));
    auto gm4 = *gpu.allocate(q4Mat.size() * sizeof(Gguf::BlockQ4K));
    auto cm5 = *cpu.allocate(q5Mat.size() * sizeof(Gguf::BlockQ5K));
    auto gm5 = *gpu.allocate(q5Mat.size() * sizeof(Gguf::BlockQ5K));
    auto cm6 = *cpu.allocate(q6Mat.size() * sizeof(Gguf::BlockQ6K));
    auto gm6 = *gpu.allocate(q6Mat.size() * sizeof(Gguf::BlockQ6K));
    expect(cpu.upload(cm4, std::as_bytes(std::span(q4Mat))).has_value()
            && gpu.upload(gm4, std::as_bytes(std::span(q4Mat))).has_value()
            && cpu.upload(cm5, std::as_bytes(std::span(q5Mat))).has_value()
            && gpu.upload(gm5, std::as_bytes(std::span(q5Mat))).has_value()
            && cpu.upload(cm6, std::as_bytes(std::span(q6Mat))).has_value()
            && gpu.upload(gm6, std::as_bytes(std::span(q6Mat))).has_value(),
        "upload multi-block quantized matrices");
    expect(cpu.matVecQ4K(cmvo, cm4, cmv, mvRows, mvCols).has_value()
            && gpu.matVecQ4K(gmvo, gm4, gmv, mvRows, mvCols).has_value(),
        "multi-block matVecQ4K ok");
    checkParity(downloadFloats(gpu, gmvo, mvRows), downloadFloats(cpu, cmvo, mvRows), "multi-block matVecQ4K parity");
    expect(cpu.matVecQ5K(cmvo, cm5, cmv, mvRows, mvCols).has_value()
            && gpu.matVecQ5K(gmvo, gm5, gmv, mvRows, mvCols).has_value(),
        "multi-block matVecQ5K ok");
    checkParity(downloadFloats(gpu, gmvo, mvRows), downloadFloats(cpu, cmvo, mvRows), "multi-block matVecQ5K parity");
    expect(cpu.matVecQ6K(cmvo, cm6, cmv, mvRows, mvCols).has_value()
            && gpu.matVecQ6K(gmvo, gm6, gmv, mvRows, mvCols).has_value(),
        "multi-block matVecQ6K ok");
    checkParity(downloadFloats(gpu, gmvo, mvRows), downloadFloats(cpu, cmvo, mvRows), "multi-block matVecQ6K parity");

    // On-device Qwen3.5 fusion/utility kernels parity at production dimensions.
    constexpr std::size_t qwenConvDim = 8192;
    constexpr std::size_t qwenConvK = 4;
    constexpr std::size_t qwenKHeads = 16;
    constexpr std::size_t qwenVHeads = 32;
    constexpr std::size_t qwenSsmDim = 128;

    // 1. splitInterleaved (16 x 256).
    std::vector<float> siSrc(qwenQHeads * qwenHeadDim * 2);
    for (std::size_t i = 0; i < siSrc.size(); ++i)
        siSrc[i] = std::sin(static_cast<float>(i) * 0.04F);
    auto csi = uploadFloats(cpu, siSrc), csi0 = *cpu.allocate(qwenQHeads * qwenHeadDim * sizeof(float)), csi1 = *cpu.allocate(qwenQHeads * qwenHeadDim * sizeof(float));
    auto gsi = uploadFloats(gpu, siSrc), gsi0 = *gpu.allocate(qwenQHeads * qwenHeadDim * sizeof(float)), gsi1 = *gpu.allocate(qwenQHeads * qwenHeadDim * sizeof(float));
    expect(cpu.splitInterleaved(csi0, csi1, csi, qwenQHeads, qwenHeadDim).has_value()
            && gpu.splitInterleaved(gsi0, gsi1, gsi, qwenQHeads, qwenHeadDim).has_value(),
        "splitInterleaved ok");
    checkParity(downloadFloats(gpu, gsi0, qwenQHeads * qwenHeadDim), downloadFloats(cpu, csi0, qwenQHeads * qwenHeadDim), "splitInterleaved first parity");
    checkParity(downloadFloats(gpu, gsi1, qwenQHeads * qwenHeadDim), downloadFloats(cpu, csi1, qwenQHeads * qwenHeadDim), "splitInterleaved second parity");

    // 2. headRmsNorm (16 x 256).
    std::vector<float> hrW(qwenHeadDim);
    for (std::size_t i = 0; i < qwenHeadDim; ++i)
        hrW[i] = 0.5F + 0.5F * std::cos(static_cast<float>(i) * 0.06F);
    auto chrw = uploadFloats(cpu, hrW), chrd = *cpu.allocate(qwenQHeads * qwenHeadDim * sizeof(float));
    auto ghrw = uploadFloats(gpu, hrW), ghrd = *gpu.allocate(qwenQHeads * qwenHeadDim * sizeof(float));
    expect(cpu.headRmsNorm(chrd, csi0, chrw, qwenQHeads, qwenHeadDim, 1e-6F).has_value()
            && gpu.headRmsNorm(ghrd, gsi0, ghrw, qwenQHeads, qwenHeadDim, 1e-6F).has_value(),
        "headRmsNorm ok");
    checkParity(downloadFloats(gpu, ghrd, qwenQHeads * qwenHeadDim), downloadFloats(cpu, chrd, qwenQHeads * qwenHeadDim), "headRmsNorm parity");

    // 3. sigmoidMul (16 x 256).
    auto csmd = *cpu.allocate(qwenQHeads * qwenHeadDim * sizeof(float));
    auto gsmd = *gpu.allocate(qwenQHeads * qwenHeadDim * sizeof(float));
    expect(cpu.sigmoidMul(csmd, chrd, csi1, qwenQHeads * qwenHeadDim).has_value()
            && gpu.sigmoidMul(gsmd, ghrd, gsi1, qwenQHeads * qwenHeadDim).has_value(),
        "sigmoidMul ok");
    checkParity(downloadFloats(gpu, gsmd, qwenQHeads * qwenHeadDim), downloadFloats(cpu, csmd, qwenQHeads * qwenHeadDim), "sigmoidMul parity");

    // 4. kvCacheAppend (kvDim = 4 * 256 = 1024, pos = 3).
    constexpr std::size_t kvDim = qwenKVHeads * qwenHeadDim;
    std::vector<float> kCacheInit(8 * kvDim, 0.0F), vCacheInit(8 * kvDim, 0.0F);
    std::vector<float> kAppend(kvDim), vAppend(kvDim);
    for (std::size_t i = 0; i < kvDim; ++i) {
        kAppend[i] = std::sin(static_cast<float>(i) * 0.11F);
        vAppend[i] = std::cos(static_cast<float>(i) * 0.13F);
    }
    auto cka = uploadFloats(cpu, kCacheInit), cva = uploadFloats(cpu, vCacheInit), cks = uploadFloats(cpu, kAppend), cvs = uploadFloats(cpu, vAppend);
    auto gka = uploadFloats(gpu, kCacheInit), gva = uploadFloats(gpu, vCacheInit), gks = uploadFloats(gpu, kAppend), gvs = uploadFloats(gpu, vAppend);
    expect(cpu.kvCacheAppend(cka, cva, cks, cvs, 3, kvDim).has_value()
            && gpu.kvCacheAppend(gka, gva, gks, gvs, 3, kvDim).has_value(),
        "kvCacheAppend ok");
    checkParity(downloadFloats(gpu, gka, 8 * kvDim), downloadFloats(cpu, cka, 8 * kvDim), "kvCacheAppend k parity");
    checkParity(downloadFloats(gpu, gva, 8 * kvDim), downloadFloats(cpu, cva, 8 * kvDim), "kvCacheAppend v parity");

    // 5. causalConv1dSilu (8192 x 4).
    std::vector<float> ccState(qwenConvDim * (qwenConvK - 1));
    std::vector<float> ccIn(qwenConvDim);
    std::vector<float> ccW(qwenConvDim * qwenConvK);
    for (std::size_t i = 0; i < ccState.size(); ++i)
        ccState[i] = 0.1F * std::sin(static_cast<float>(i) * 0.02F);
    for (std::size_t i = 0; i < ccIn.size(); ++i)
        ccIn[i] = 0.2F * std::cos(static_cast<float>(i) * 0.03F);
    for (std::size_t i = 0; i < ccW.size(); ++i)
        ccW[i] = 0.3F * std::sin(static_cast<float>(i) * 0.01F + 0.2F);
    auto ccs = uploadFloats(cpu, ccState), cci = uploadFloats(cpu, ccIn), ccw = uploadFloats(cpu, ccW), cco = *cpu.allocate(qwenConvDim * sizeof(float));
    auto gcs = uploadFloats(gpu, ccState), gci = uploadFloats(gpu, ccIn), gcw = uploadFloats(gpu, ccW), gco = *gpu.allocate(qwenConvDim * sizeof(float));
    expect(cpu.causalConv1dSilu(cco, ccs, cci, ccw, qwenConvDim, qwenConvK).has_value()
            && gpu.causalConv1dSilu(gco, gcs, gci, gcw, qwenConvDim, qwenConvK).has_value(),
        "causalConv1dSilu ok");
    checkParity(downloadFloats(gpu, gco, qwenConvDim), downloadFloats(cpu, cco, qwenConvDim), "causalConv1dSilu out parity");
    checkParity(downloadFloats(gpu, gcs, ccState.size()), downloadFloats(cpu, ccs, ccState.size()), "causalConv1dSilu state parity");

    // 6. deltaNetPrepare (16 -> 32 x 128).
    std::vector<float> dpAlpha(qwenVHeads), dpBeta(qwenVHeads), dpDt(qwenVHeads), dpA(qwenVHeads);
    for (std::size_t h = 0; h < qwenVHeads; ++h) {
        dpAlpha[h] = 0.1F * static_cast<float>(h) - 1.5F;
        dpBeta[h] = -0.5F + 0.05F * static_cast<float>(h);
        dpDt[h] = 0.2F;
        dpA[h] = -0.4F - 0.01F * static_cast<float>(h);
    }
    auto cal = uploadFloats(cpu, dpAlpha), cbr = uploadFloats(cpu, dpBeta), cdt = uploadFloats(cpu, dpDt), cssm = uploadFloats(cpu, dpA);
    auto cdq = *cpu.allocate(qwenVHeads * qwenSsmDim * sizeof(float)), cdk = *cpu.allocate(qwenVHeads * qwenSsmDim * sizeof(float)), cdv = *cpu.allocate(qwenVHeads * qwenSsmDim * sizeof(float));
    auto cddec = *cpu.allocate(qwenVHeads * sizeof(float)), cdbet = *cpu.allocate(qwenVHeads * sizeof(float));
    auto gal = uploadFloats(gpu, dpAlpha), gbr = uploadFloats(gpu, dpBeta), gdt = uploadFloats(gpu, dpDt), gssm = uploadFloats(gpu, dpA);
    auto gdq = *gpu.allocate(qwenVHeads * qwenSsmDim * sizeof(float)), gdk = *gpu.allocate(qwenVHeads * qwenSsmDim * sizeof(float)), gdv = *gpu.allocate(qwenVHeads * qwenSsmDim * sizeof(float));
    auto gddec = *gpu.allocate(qwenVHeads * sizeof(float)), gdbet = *gpu.allocate(qwenVHeads * sizeof(float));
    expect(cpu.deltaNetPrepare(cdq, cdk, cdv, cddec, cdbet, cco, cal, cbr, cdt, cssm, qwenKHeads, qwenVHeads, qwenSsmDim, 1e-6F).has_value()
            && gpu.deltaNetPrepare(gdq, gdk, gdv, gddec, gdbet, gco, gal, gbr, gdt, gssm, qwenKHeads, qwenVHeads, qwenSsmDim, 1e-6F).has_value(),
        "deltaNetPrepare ok");
    checkParity(downloadFloats(gpu, gdq, qwenVHeads * qwenSsmDim), downloadFloats(cpu, cdq, qwenVHeads * qwenSsmDim), "deltaNetPrepare q parity");
    checkParity(downloadFloats(gpu, gdk, qwenVHeads * qwenSsmDim), downloadFloats(cpu, cdk, qwenVHeads * qwenSsmDim), "deltaNetPrepare k parity");
    checkParity(downloadFloats(gpu, gdv, qwenVHeads * qwenSsmDim), downloadFloats(cpu, cdv, qwenVHeads * qwenSsmDim), "deltaNetPrepare v parity");
    checkParity(downloadFloats(gpu, gddec, qwenVHeads), downloadFloats(cpu, cddec, qwenVHeads), "deltaNetPrepare decay parity");
    checkParity(downloadFloats(gpu, gdbet, qwenVHeads), downloadFloats(cpu, cdbet, qwenVHeads), "deltaNetPrepare beta parity");

    // 7. gatedRmsNormSilu (32 x 128).
    std::vector<float> grnW(qwenSsmDim);
    for (std::size_t i = 0; i < qwenSsmDim; ++i)
        grnW[i] = 0.8F + 0.2F * std::sin(static_cast<float>(i) * 0.09F);
    auto cgrw = uploadFloats(cpu, grnW), cgrd = *cpu.allocate(qwenVHeads * qwenSsmDim * sizeof(float));
    auto ggrw = uploadFloats(gpu, grnW), ggrd = *gpu.allocate(qwenVHeads * qwenSsmDim * sizeof(float));
    expect(cpu.gatedRmsNormSilu(cgrd, cdq, cgrw, cdv, qwenVHeads, qwenSsmDim, 1e-6F).has_value()
            && gpu.gatedRmsNormSilu(ggrd, gdq, ggrw, gdv, qwenVHeads, qwenSsmDim, 1e-6F).has_value(),
        "gatedRmsNormSilu ok");
    checkParity(downloadFloats(gpu, ggrd, qwenVHeads * qwenSsmDim), downloadFloats(cpu, cgrd, qwenVHeads * qwenSsmDim), "gatedRmsNormSilu parity");

    // 8. Phase A fused & on-device embedding kernels parity (24 kernels total).
    auto carx = uploadFloats(cpu, rnX), carr = uploadFloats(cpu, rnW), carn = *cpu.allocate(qwenHidden * sizeof(float));
    auto garx = uploadFloats(gpu, rnX), garr = uploadFloats(gpu, rnW), garn = *gpu.allocate(qwenHidden * sizeof(float));
    expect(cpu.addRmsNorm(carn, carx, carr, crw, qwenHidden, 1e-6F).has_value()
            && gpu.addRmsNorm(garn, garx, garr, grw, qwenHidden, 1e-6F).has_value(),
        "addRmsNorm ok");
    checkParity(downloadFloats(gpu, garx, qwenHidden), downloadFloats(cpu, carx, qwenHidden), "addRmsNorm residual parity");
    checkParity(downloadFloats(gpu, garn, qwenHidden), downloadFloats(cpu, carn, qwenHidden), "addRmsNorm norm parity");

    auto cfsg = *cpu.allocate(mvRows * sizeof(float)), gfsg = *gpu.allocate(mvRows * sizeof(float));
    expect(cpu.fusedSwiGluQ4K(cfsg, cm4, cm4, cmv, mvRows, mvCols).has_value()
            && gpu.fusedSwiGluQ4K(gfsg, gm4, gm4, gmv, mvRows, mvCols).has_value(),
        "fusedSwiGluQ4K ok");
    checkParity(downloadFloats(gpu, gfsg, mvRows), downloadFloats(cpu, cfsg, mvRows), "fusedSwiGluQ4K parity");

    auto cef = *cpu.allocate(4 * sizeof(float)), gef = *gpu.allocate(4 * sizeof(float));
    expect(cpu.embeddingLookupF32(cef, cm, 1, 2, 4).has_value()
            && gpu.embeddingLookupF32(gef, gm, 1, 2, 4).has_value(),
        "embeddingLookupF32 ok");
    checkParity(downloadFloats(gpu, gef, 4), downloadFloats(cpu, cef, 4), "embeddingLookupF32 parity");

    auto ceq = *cpu.allocate(mvCols * sizeof(float)), geq = *gpu.allocate(mvCols * sizeof(float));
    expect(cpu.embeddingLookupQ4K(ceq, cm4, 2, mvRows, mvCols).has_value()
            && gpu.embeddingLookupQ4K(geq, gm4, 2, mvRows, mvCols).has_value(),
        "embeddingLookupQ4K ok");
    checkParity(downloadFloats(gpu, geq, mvCols), downloadFloats(cpu, ceq, mvCols), "embeddingLookupQ4K parity");

    expect(cpu.embeddingLookupQ5K(ceq, cm5, 2, mvRows, mvCols).has_value()
            && gpu.embeddingLookupQ5K(geq, gm5, 2, mvRows, mvCols).has_value(),
        "embeddingLookupQ5K ok");
    checkParity(downloadFloats(gpu, geq, mvCols), downloadFloats(cpu, ceq, mvCols), "embeddingLookupQ5K parity");

    expect(cpu.embeddingLookupQ6K(ceq, cm6, 2, mvRows, mvCols).has_value()
            && gpu.embeddingLookupQ6K(geq, gm6, 2, mvRows, mvCols).has_value(),
        "embeddingLookupQ6K ok");
    checkParity(downloadFloats(gpu, geq, mvCols), downloadFloats(cpu, ceq, mvCols), "embeddingLookupQ6K parity");

    // 9. Phase B on-device argmax, filterLogitsAbove, and batched prefill GEMMs parity (44 kernels total).
    constexpr std::size_t amCount = 4096;
    std::vector<float> amVec(amCount);
    for (std::size_t i = 0; i < amCount; ++i)
        amVec[i] = std::sin(static_cast<float>(i) * 0.13F) * 5.0F;
    amVec[1337] = 12.5F;
    auto camx = uploadFloats(cpu, amVec), camv = *cpu.allocate(sizeof(float)), cami = *cpu.allocate(sizeof(std::uint32_t));
    auto gamx = uploadFloats(gpu, amVec), gamv = *gpu.allocate(sizeof(float)), gami = *gpu.allocate(sizeof(std::uint32_t));
    expect(cpu.argmax(camv, cami, camx, amCount).has_value()
            && gpu.argmax(gamv, gami, gamx, amCount).has_value(),
        "argmax ok");
    std::uint32_t cpuIdx = 0, gpuIdx = 0;
    expect(cpu.download(cami, std::as_writable_bytes(std::span(&cpuIdx, 1))).has_value()
            && gpu.download(gami, std::as_writable_bytes(std::span(&gpuIdx, 1))).has_value(),
        "download argmax idx");
    expect(cpuIdx == 1337U && gpuIdx == 1337U
            && approx(downloadFloats(gpu, gamv, 1)[0], 12.5F),
        "argmax parity");

    auto gfv = *gpu.allocate(64 * sizeof(float)), gfi = *gpu.allocate(64 * sizeof(std::uint32_t)), gfc = *gpu.allocate(sizeof(std::uint32_t));
    expect(gpu.filterLogitsAbove(gfv, gfi, gfc, gamx, gamv, amCount, 1.0F, 64).has_value(), "filterLogitsAbove ok");
    std::uint32_t gfCount = 0;
    expect(gpu.download(gfc, std::as_writable_bytes(std::span(&gfCount, 1))).has_value() && gfCount == 1U, "filterLogitsAbove count parity");

    // Non-multiple tile size batch=37 for matMatF32 / Q4K / Q5K / Q6K (rows=8, cols=2560).
    constexpr std::size_t testBatch = 37;
    std::vector<float> bMat(testBatch * mvCols);
    for (std::size_t i = 0; i < bMat.size(); ++i)
        bMat[i] = 0.05F * std::cos(static_cast<float>(i) * 0.07F);
    auto cbm = uploadFloats(cpu, bMat), gbm = uploadFloats(gpu, bMat);
    auto cboB = *cpu.allocate(testBatch * mvRows * sizeof(float));
    auto gboB = *gpu.allocate(testBatch * mvRows * sizeof(float));

    auto checkMatMatParity = [&](const std::vector<float>& got, const std::vector<float>& ref, std::string_view label) {
        expect(got.size() == ref.size(), label);
        float maxRefAbs = 1.0F;
        for (float v : ref)
            maxRefAbs = std::max(maxRefAbs, std::abs(v));
        // FP16 WMMA inputs on amd/gfx1200 introduce ~1e-4 relative rounding error across K=2560 reductions.
        const float tol = (gpu.info().kernelProfile == "amd/gfx1200")
            ? std::max(1e-3F, 5e-4F * maxRefAbs)
            : 1e-3F;
        for (std::size_t i = 0; i < got.size(); ++i)
            expect(std::abs(got[i] - ref[i]) <= tol, label);
    };

    expect(cpu.matMatQ4K(cboB, cm4, cbm, mvRows, mvCols, testBatch).has_value()
            && gpu.matMatQ4K(gboB, gm4, gbm, mvRows, mvCols, testBatch).has_value(),
        "matMatQ4K ok");
    checkMatMatParity(downloadFloats(gpu, gboB, testBatch * mvRows), downloadFloats(cpu, cboB, testBatch * mvRows), "matMatQ4K batch=37 parity");

    expect(cpu.matMatQ5K(cboB, cm5, cbm, mvRows, mvCols, testBatch).has_value()
            && gpu.matMatQ5K(gboB, gm5, gbm, mvRows, mvCols, testBatch).has_value(),
        "matMatQ5K ok");
    checkMatMatParity(downloadFloats(gpu, gboB, testBatch * mvRows), downloadFloats(cpu, cboB, testBatch * mvRows), "matMatQ5K batch=37 parity");

    expect(cpu.matMatQ6K(cboB, cm6, cbm, mvRows, mvCols, testBatch).has_value()
            && gpu.matMatQ6K(gboB, gm6, gbm, mvRows, mvCols, testBatch).has_value(),
        "matMatQ6K ok");
    checkMatMatParity(downloadFloats(gpu, gboB, testBatch * mvRows), downloadFloats(cpu, cboB, testBatch * mvRows), "matMatQ6K batch=37 parity");

    std::vector<float> f32Mat(mvRows * 12, 0.1F);
    for (std::size_t i = 0; i < f32Mat.size(); ++i)
        f32Mat[i] = 0.2F * std::sin(static_cast<float>(i) * 0.17F);
    std::vector<float> f32In(testBatch * 12);
    for (std::size_t i = 0; i < f32In.size(); ++i)
        f32In[i] = 0.3F * std::cos(static_cast<float>(i) * 0.11F);
    auto cf32w = uploadFloats(cpu, f32Mat), cf32i = uploadFloats(cpu, f32In), cf32o = *cpu.allocate(testBatch * mvRows * sizeof(float));
    auto gf32w = uploadFloats(gpu, f32Mat), gf32i = uploadFloats(gpu, f32In), gf32o = *gpu.allocate(testBatch * mvRows * sizeof(float));
    expect(cpu.matMatF32(cf32o, cf32w, cf32i, mvRows, 12, testBatch).has_value()
            && gpu.matMatF32(gf32o, gf32w, gf32i, mvRows, 12, testBatch).has_value(),
        "matMatF32 ok");
    checkParity(downloadFloats(gpu, gf32o, testBatch * mvRows), downloadFloats(cpu, cf32o, testBatch * mvRows), "matMatF32 batch=37 parity");

    // Batched embedding lookup Q6_K + rmsNormBatch + addRmsNormBatch + causalConv1dSiluBatch + gqaAttentionBatch.
    std::vector<std::uint32_t> batchIds { 0U, 3U, 5U, 2U };
    auto ctid = *cpu.allocate(batchIds.size() * sizeof(std::uint32_t));
    auto gtid = *gpu.allocate(batchIds.size() * sizeof(std::uint32_t));
    expect(cpu.upload(ctid, std::as_bytes(std::span(batchIds))).has_value()
            && gpu.upload(gtid, std::as_bytes(std::span(batchIds))).has_value(),
        "upload batchIds");
    auto cembB = *cpu.allocate(4 * mvCols * sizeof(float)), gembB = *gpu.allocate(4 * mvCols * sizeof(float));
    expect(cpu.embeddingLookupBatchQ6K(cembB, cm6, ctid, mvRows, mvCols, 4).has_value()
            && gpu.embeddingLookupBatchQ6K(gembB, gm6, gtid, mvRows, mvCols, 4).has_value(),
        "embeddingLookupBatchQ6K ok");
    checkParity(downloadFloats(gpu, gembB, 4 * mvCols), downloadFloats(cpu, cembB, 4 * mvCols), "embeddingLookupBatchQ6K parity");

    // Batch causal GQA parity (batch=4, posStart=2, 16 Q, 4 KV, headDim=256).
    constexpr std::size_t gbBatch = 4;
    constexpr std::size_t gbPos = 2;
    std::vector<float> gbQVec(gbBatch * qwenQHeads * qwenHeadDim);
    for (std::size_t i = 0; i < gbQVec.size(); ++i)
        gbQVec[i] = std::sin(static_cast<float>(i) * 0.05F);
    auto cgqB = uploadFloats(cpu, gbQVec), cgoB = *cpu.allocate(gbQVec.size() * sizeof(float));
    auto ggqB = uploadFloats(gpu, gbQVec), ggoB = *gpu.allocate(gbQVec.size() * sizeof(float));
    expect(cpu.gqaAttentionBatch(cgoB, cgqB, cbk, cbv, qwenQHeads, qwenKVHeads, qwenHeadDim, gbPos, gbBatch, qwenScale).has_value()
            && gpu.gqaAttentionBatch(ggoB, ggqB, gbk, gbv, qwenQHeads, qwenKVHeads, qwenHeadDim, gbPos, gbBatch, qwenScale).has_value(),
        "gqaAttentionBatch ok");
    checkParity(downloadFloats(gpu, ggoB, gbQVec.size()), downloadFloats(cpu, cgoB, gbQVec.size()), "gqaAttentionBatch parity");

    // Batch causalConv1dSilu parity (batch=4, convDim=8192, k=4).
    std::vector<float> ccInB(gbBatch * qwenConvDim);
    for (std::size_t i = 0; i < ccInB.size(); ++i)
        ccInB[i] = 0.2F * std::sin(static_cast<float>(i) * 0.03F);
    auto ccsB = uploadFloats(cpu, ccState), cciB = uploadFloats(cpu, ccInB), ccoB = *cpu.allocate(ccInB.size() * sizeof(float));
    auto gcsB = uploadFloats(gpu, ccState), gciB = uploadFloats(gpu, ccInB), gcoB = *gpu.allocate(ccInB.size() * sizeof(float));
    expect(cpu.causalConv1dSiluBatch(ccoB, ccsB, cciB, ccw, qwenConvDim, qwenConvK, gbBatch).has_value()
            && gpu.causalConv1dSiluBatch(gcoB, gcsB, gciB, gcw, qwenConvDim, qwenConvK, gbBatch).has_value(),
        "causalConv1dSiluBatch ok");
    checkParity(downloadFloats(gpu, gcoB, ccInB.size()), downloadFloats(cpu, ccoB, ccInB.size()), "causalConv1dSiluBatch out parity");
    checkParity(downloadFloats(gpu, gcsB, ccState.size()), downloadFloats(cpu, ccsB, ccState.size()), "causalConv1dSiluBatch state parity");

    // 10. Split-K FlashDecoding parity at seqLen = 512 (16 Q heads, 4 KV heads, headDim = 256).
    constexpr std::size_t flashSeq = 512;
    std::vector<float> flK(flashSeq * qwenKVHeads * qwenHeadDim);
    std::vector<float> flV(flashSeq * qwenKVHeads * qwenHeadDim);
    for (std::size_t i = 0; i < flK.size(); ++i) {
        flK[i] = std::cos(static_cast<float>(i) * 0.031F);
        flV[i] = std::sin(static_cast<float>(i) * 0.023F + 0.4F);
    }
    auto cflK = uploadFloats(cpu, flK), cflV = uploadFloats(cpu, flV);
    auto gflK = uploadFloats(gpu, flK), gflV = uploadFloats(gpu, flV);
    expect(cpu.gqaAttention(cbo, cbq, cflK, cflV, qwenQHeads, qwenKVHeads, qwenHeadDim, flashSeq, qwenScale).has_value()
            && gpu.gqaAttention(gbo, gbq, gflK, gflV, qwenQHeads, qwenKVHeads, qwenHeadDim, flashSeq, qwenScale).has_value(),
        "split-k gqaAttention seq=512 ok");
    checkParity(downloadFloats(gpu, gbo, bigQ.size()), downloadFloats(cpu, cbo, bigQ.size()), "split-k gqaAttention seq=512 parity");

    // 11. copyBuffer, matVecQ80, matMatQ80, and Wave32 small-batch Q4_K/Q5_K/Q6_K parity (batch=2,3,4).
    const std::vector<float> zero8(8, 0.0F);
    auto gcpDst = uploadFloats(gpu, zero8);
    auto ccpDst = uploadFloats(cpu, zero8);
    expect(cpu.copyBuffer(ccpDst, cflK, 4 * sizeof(float), 2 * sizeof(float), 1 * sizeof(float)).has_value()
            && gpu.copyBuffer(gcpDst, gflK, 4 * sizeof(float), 2 * sizeof(float), 1 * sizeof(float)).has_value(),
        "copyBuffer ok");
    checkParity(downloadFloats(gpu, gcpDst, 8), downloadFloats(cpu, ccpDst, 8),
        "copyBuffer offset parity");

    constexpr std::size_t q8Rows = 8;
    constexpr std::size_t q8Cols = 256;
    std::vector<Gguf::BlockQ80> q8Mat(q8Rows * (q8Cols / 32));
    for (std::size_t b = 0; b < q8Mat.size(); ++b) {
        q8Mat[b].d = (b % 2 == 0) ? 0x3800U : 0x3400U;
        for (std::size_t j = 0; j < 32; ++j)
            q8Mat[b].qs[j] = static_cast<std::int8_t>(static_cast<int>((b * 7 + j * 3) % 21) - 10);
    }
    auto cq8 = *cpu.allocate(q8Mat.size() * sizeof(Gguf::BlockQ80));
    auto gq8 = *gpu.allocate(q8Mat.size() * sizeof(Gguf::BlockQ80));
    expect(cpu.upload(cq8, std::as_bytes(std::span(q8Mat))).has_value()
            && gpu.upload(gq8, std::as_bytes(std::span(q8Mat))).has_value(),
        "upload Q8_0 matrix");
    std::vector<float> q8In(4 * q8Cols);
    for (std::size_t i = 0; i < q8In.size(); ++i)
        q8In[i] = 0.1F * std::sin(static_cast<float>(i) * 0.13F);
    auto cq8In = uploadFloats(cpu, q8In), gq8In = uploadFloats(gpu, q8In);
    auto cq8Out = *cpu.allocate(4 * q8Rows * sizeof(float)), gq8Out = *gpu.allocate(4 * q8Rows * sizeof(float));
    expect(cpu.matVecQ80(cq8Out, cq8, cq8In, q8Rows, q8Cols).has_value()
            && gpu.matVecQ80(gq8Out, gq8, gq8In, q8Rows, q8Cols).has_value(),
        "matVecQ80 ok");
    checkParity(downloadFloats(gpu, gq8Out, q8Rows), downloadFloats(cpu, cq8Out, q8Rows), "matVecQ80 parity");
    expect(cpu.matMatQ80(cq8Out, cq8, cq8In, q8Rows, q8Cols, 3).has_value()
            && gpu.matMatQ80(gq8Out, gq8, gq8In, q8Rows, q8Cols, 3).has_value(),
        "matMatQ80 batch=3 ok");
    checkParity(downloadFloats(gpu, gq8Out, 3 * q8Rows), downloadFloats(cpu, cq8Out, 3 * q8Rows), "matMatQ80 batch=3 parity");

    std::vector<float> sbIn(4 * mvCols);
    for (std::size_t i = 0; i < sbIn.size(); ++i)
        sbIn[i] = 0.05F * std::cos(static_cast<float>(i) * 0.07F);
    auto csbIn = uploadFloats(cpu, sbIn), gsbIn = uploadFloats(gpu, sbIn);
    auto csbOut = *cpu.allocate(4 * mvRows * sizeof(float)), gsbOut = *gpu.allocate(4 * mvRows * sizeof(float));
    for (std::size_t sbBatch : { std::size_t { 2 }, std::size_t { 3 }, std::size_t { 4 } }) {
        expect(cpu.matMatQ4K(csbOut, cm4, csbIn, mvRows, mvCols, sbBatch).has_value()
                && gpu.matMatQ4K(gsbOut, gm4, gsbIn, mvRows, mvCols, sbBatch).has_value(),
            "small-batch matMatQ4K ok");
        checkParity(downloadFloats(gpu, gsbOut, sbBatch * mvRows), downloadFloats(cpu, csbOut, sbBatch * mvRows),
            "small-batch matMatQ4K parity");
        expect(cpu.matMatQ5K(csbOut, cm5, csbIn, mvRows, mvCols, sbBatch).has_value()
                && gpu.matMatQ5K(gsbOut, gm5, gsbIn, mvRows, mvCols, sbBatch).has_value(),
            "small-batch matMatQ5K ok");
        checkParity(downloadFloats(gpu, gsbOut, sbBatch * mvRows), downloadFloats(cpu, csbOut, sbBatch * mvRows),
            "small-batch matMatQ5K parity");
        expect(cpu.matMatQ6K(csbOut, cm6, csbIn, mvRows, mvCols, sbBatch).has_value()
                && gpu.matMatQ6K(gsbOut, gm6, gsbIn, mvRows, mvCols, sbBatch).has_value(),
            "small-batch matMatQ6K ok");
        checkParity(downloadFloats(gpu, gsbOut, sbBatch * mvRows), downloadFloats(cpu, csbOut, sbBatch * mvRows),
            "small-batch matMatQ6K parity");
    }

    for (auto id : { ga, gb, gw, gd, gp, gpDst, gm, go2, gq4, gq5, gv, go1, gq6, gs, gq, gk, gv2, gdec, gbet, ggq, gkc, gvc, gbq, gbk, gbv, gbo, grx, grw, grd, gsx, gsd, ggs, ggq2, ggk, ggv, ggd, ggb, ggo, gmv, gmvo, gm4, gm5, gm6, gsi, gsi0, gsi1, ghrw, ghrd, gsmd, gka, gva, gks, gvs, gcs, gci, gcw, gco, gal, gbr, gdt, gssm, gdq, gdk, gdv, gddec, gdbet, ggrw, ggrd, garx, garr, garn, gfsg, gef, geq, gamx, gamv, gami, gfv, gfi, gfc, gbm, gboB, gf32w, gf32i, gf32o, gtid, gembB, ggqB, ggoB, gcsB, gciB, gcoB, gflK, gflV, gcpDst, gq8, gq8In, gq8Out, gsbIn, gsbOut })
        expect(gpu.free(id).has_value(), "free gpu buffer");

    // Quantized active KV cache parity (F32, F16, Q8_0, Q4_0) at headDim = 64 and 256 (seqLen = 140 exercises Split-K).
    for (std::size_t hd : { std::size_t { 64 }, std::size_t { 256 } }) {
        constexpr std::size_t nqh = 4;
        constexpr std::size_t nkvh = 2;
        constexpr std::size_t seqLen = 140;
        constexpr std::size_t qBatch = 3;
        constexpr std::size_t posStart = seqLen - qBatch;
        const std::size_t kvDim = nkvh * hd;
        const float attnScale = 1.0F / std::sqrt(static_cast<float>(hd));

        std::vector<float> kSrc(seqLen * kvDim);
        std::vector<float> vSrc(seqLen * kvDim);
        std::vector<float> qSrc(qBatch * nqh * hd);
        for (std::size_t i = 0; i < kSrc.size(); ++i)
            kSrc[i] = std::sin(static_cast<float>(i) * 0.11F) * 0.7F;
        for (std::size_t i = 0; i < vSrc.size(); ++i)
            vSrc[i] = std::cos(static_cast<float>(i) * 0.13F) * 0.5F;
        for (std::size_t i = 0; i < qSrc.size(); ++i)
            qSrc[i] = std::sin(static_cast<float>(i) * 0.19F + 0.3F) * 0.6F;

        auto ckS = uploadFloats(cpu, kSrc), cvS = uploadFloats(cpu, vSrc), cqS = uploadFloats(cpu, qSrc);
        auto gkS = uploadFloats(gpu, kSrc), gvS = uploadFloats(gpu, vSrc), gqS = uploadFloats(gpu, qSrc);

        constexpr std::array<Compute::KvCacheType, 4> kvTypes {
            Compute::KvCacheType::F32,
            Compute::KvCacheType::F16,
            Compute::KvCacheType::Q8_0,
            Compute::KvCacheType::Q4_0
        };
        for (Compute::KvCacheType kt : kvTypes) {
            const std::size_t rowBytes = Compute::kvCacheRowBytes(kt, kvDim);
            auto ckC = *cpu.allocate(seqLen * rowBytes), cvC = *cpu.allocate(seqLen * rowBytes);
            auto gkC = *gpu.allocate(seqLen * rowBytes), gvC = *gpu.allocate(seqLen * rowBytes);
            auto co1 = *cpu.allocate(nqh * hd * sizeof(float)), go1q = *gpu.allocate(nqh * hd * sizeof(float));
            auto coB = *cpu.allocate(qBatch * nqh * hd * sizeof(float)), goBq = *gpu.allocate(qBatch * nqh * hd * sizeof(float));

            expect(cpu.kvCacheAppendBatch(ckC, cvC, ckS, cvS, 0, kvDim, seqLen - 1, kt).has_value()
                    && gpu.kvCacheAppendBatch(gkC, gvC, gkS, gvS, 0, kvDim, seqLen - 1, kt).has_value(),
                "quant kvCacheAppendBatch parity exec");
            auto ckLast = *cpu.allocate(kvDim * sizeof(float)), cvLast = *cpu.allocate(kvDim * sizeof(float));
            auto gkLast = *gpu.allocate(kvDim * sizeof(float)), gvLast = *gpu.allocate(kvDim * sizeof(float));
            const auto kLastSpan = std::as_bytes(std::span(kSrc.data() + (seqLen - 1) * kvDim, kvDim));
            const auto vLastSpan = std::as_bytes(std::span(vSrc.data() + (seqLen - 1) * kvDim, kvDim));
            expect(cpu.upload(ckLast, kLastSpan).has_value() && cpu.upload(cvLast, vLastSpan).has_value()
                    && gpu.upload(gkLast, kLastSpan).has_value() && gpu.upload(gvLast, vLastSpan).has_value(),
                "quant kvCacheAppend last upload");
            expect(cpu.kvCacheAppend(ckC, cvC, ckLast, cvLast, seqLen - 1, kvDim, kt).has_value()
                    && gpu.kvCacheAppend(gkC, gvC, gkLast, gvLast, seqLen - 1, kvDim, kt).has_value(),
                "quant kvCacheAppend parity exec");

            expect(cpu.gqaAttention(co1, cqS, ckC, cvC, nqh, nkvh, hd, seqLen, attnScale, kt).has_value()
                    && gpu.gqaAttention(go1q, gqS, gkC, gvC, nqh, nkvh, hd, seqLen, attnScale, kt).has_value(),
                "quant gqaAttention parity exec");
            expect(cpu.gqaAttentionBatch(coB, cqS, ckC, cvC, nqh, nkvh, hd, posStart, qBatch, attnScale, kt).has_value()
                    && gpu.gqaAttentionBatch(goBq, gqS, gkC, gvC, nqh, nkvh, hd, posStart, qBatch, attnScale, kt).has_value(),
                "quant gqaAttentionBatch parity exec");

            // Allow slight Q4_0 tie-breaking difference on +/- 0.5 rounding boundary between GPU and CPU.
            const float tol = (kt == Compute::KvCacheType::Q4_0) ? 1.5e-2F : 1.5e-3F;
            const auto got1 = downloadFloats(gpu, go1q, nqh * hd);
            const auto ref1 = downloadFloats(cpu, co1, nqh * hd);
            for (std::size_t i = 0; i < ref1.size(); ++i)
                expect(std::fabs(got1[i] - ref1[i]) <= tol, "quant gqaAttention GPU-vs-CPU parity");
            const auto gotB = downloadFloats(gpu, goBq, qBatch * nqh * hd);
            const auto refB = downloadFloats(cpu, coB, qBatch * nqh * hd);
            for (std::size_t i = 0; i < refB.size(); ++i)
                expect(std::fabs(gotB[i] - refB[i]) <= tol, "quant gqaAttentionBatch GPU-vs-CPU parity");

            for (auto id : { ckC, cvC, co1, coB, ckLast, cvLast })
                (void)cpu.free(id);
            for (auto id : { gkC, gvC, go1q, goBq, gkLast, gvLast })
                (void)gpu.free(id);
        }

        for (auto id : { ckS, cvS, cqS })
            (void)cpu.free(id);
        for (auto id : { gkS, gvS, gqS })
            (void)gpu.free(id);
    }

    // Multi-tile non-aligned WMMA parity (rows=73, cols=512, batch=69) and register-resident DeltaNet batch (heads=4, dim=128, batch=17).
    {
        constexpr std::size_t wmRows = 73;
        constexpr std::size_t wmCols = 512;
        constexpr std::size_t wmBatch = 69;
        constexpr std::size_t wmBpr = wmCols / 256;

        std::vector<float> wmIn(wmBatch * wmCols);
        for (std::size_t i = 0; i < wmIn.size(); ++i)
            wmIn[i] = 0.05F * std::cos(static_cast<float>(i) * 0.031F);

        std::vector<Gguf::BlockQ4K> wq4(wmRows * wmBpr);
        std::vector<Gguf::BlockQ5K> wq5(wmRows * wmBpr);
        std::vector<Gguf::BlockQ6K> wq6(wmRows * wmBpr);
        for (std::size_t r = 0; r < wmRows; ++r) {
            for (std::size_t blk = 0; blk < wmBpr; ++blk) {
                const std::size_t idx = r * wmBpr + blk;
                wq4[idx].d = 0x3800U; // 0.5
                wq4[idx].dmin = 0x3400U; // 0.25
                for (std::size_t s = 0; s < 12; ++s)
                    wq4[idx].scales[s] = static_cast<std::uint8_t>(((r + blk + s) & 7U) + 1U);
                for (std::size_t q = 0; q < 128; ++q)
                    wq4[idx].qs[q] = static_cast<std::uint8_t>(((r * 3U + q * 5U + blk) & 0xFFU));

                wq5[idx].d = 0x3800U;
                wq5[idx].dmin = 0x3400U;
                for (std::size_t s = 0; s < 12; ++s)
                    wq5[idx].scales[s] = static_cast<std::uint8_t>(((r + blk + s) & 7U) + 1U);
                for (std::size_t q = 0; q < 32; ++q)
                    wq5[idx].qh[q] = static_cast<std::uint8_t>((r * 7U + q * 11U + blk) & 0xFFU);
                for (std::size_t q = 0; q < 128; ++q)
                    wq5[idx].qs[q] = static_cast<std::uint8_t>((r * 13U + q * 3U + blk) & 0xFFU);

                wq6[idx].d = 0x3000U; // 0.125
                for (std::size_t s = 0; s < 16; ++s)
                    wq6[idx].scales[s] = static_cast<std::int8_t>(static_cast<int>((r + blk + s) % 9U) - 4);
                for (std::size_t q = 0; q < 128; ++q)
                    wq6[idx].ql[q] = static_cast<std::uint8_t>((r * 5U + q * 7U + blk) & 0xFFU);
                for (std::size_t q = 0; q < 64; ++q)
                    wq6[idx].qh[q] = static_cast<std::uint8_t>((r * 11U + q * 9U + blk) & 0xFFU);
            }
        }

        auto cIn = uploadFloats(cpu, wmIn), gIn = uploadFloats(gpu, wmIn);
        auto cOut = *cpu.allocate(wmBatch * wmRows * sizeof(float));
        auto gOut = *gpu.allocate(wmBatch * wmRows * sizeof(float));
        auto cw4 = *cpu.allocate(wq4.size() * sizeof(Gguf::BlockQ4K)), gw4 = *gpu.allocate(wq4.size() * sizeof(Gguf::BlockQ4K));
        auto cw5 = *cpu.allocate(wq5.size() * sizeof(Gguf::BlockQ5K)), gw5 = *gpu.allocate(wq5.size() * sizeof(Gguf::BlockQ5K));
        auto cw6 = *cpu.allocate(wq6.size() * sizeof(Gguf::BlockQ6K)), gw6 = *gpu.allocate(wq6.size() * sizeof(Gguf::BlockQ6K));
        expect(cpu.upload(cw4, std::as_bytes(std::span(wq4))).has_value() && gpu.upload(gw4, std::as_bytes(std::span(wq4))).has_value()
                && cpu.upload(cw5, std::as_bytes(std::span(wq5))).has_value() && gpu.upload(gw5, std::as_bytes(std::span(wq5))).has_value()
                && cpu.upload(cw6, std::as_bytes(std::span(wq6))).has_value() && gpu.upload(gw6, std::as_bytes(std::span(wq6))).has_value(),
            "upload multi-tile WMMA quantized matrices");

        auto checkWmmaParity = [&](const std::vector<float>& got, const std::vector<float>& ref, std::string_view label) {
            expect(got.size() == ref.size(), label);
            float maxRefAbs = 1.0F;
            for (float v : ref)
                maxRefAbs = std::max(maxRefAbs, std::abs(v));
            const float tol = std::max(1e-3F, 5e-4F * maxRefAbs);
            for (std::size_t i = 0; i < got.size(); ++i) {
                if (std::abs(got[i] - ref[i]) > tol) {
                    std::cerr << label << " idx=" << i << " got=" << got[i] << " ref=" << ref[i]
                              << " diff=" << std::abs(got[i] - ref[i]) << " tol=" << tol << '\n';
                    expect(false, label);
                }
            }
        };

        expect(cpu.matMatQ4K(cOut, cw4, cIn, wmRows, wmCols, wmBatch).has_value()
                && gpu.matMatQ4K(gOut, gw4, gIn, wmRows, wmCols, wmBatch).has_value(),
            "multi-tile matMatQ4K ok");
        checkWmmaParity(downloadFloats(gpu, gOut, wmBatch * wmRows), downloadFloats(cpu, cOut, wmBatch * wmRows), "multi-tile matMatQ4K parity");

        expect(cpu.matMatQ5K(cOut, cw5, cIn, wmRows, wmCols, wmBatch).has_value()
                && gpu.matMatQ5K(gOut, gw5, gIn, wmRows, wmCols, wmBatch).has_value(),
            "multi-tile matMatQ5K ok");
        checkWmmaParity(downloadFloats(gpu, gOut, wmBatch * wmRows), downloadFloats(cpu, cOut, wmBatch * wmRows), "multi-tile matMatQ5K parity");

        expect(cpu.matMatQ6K(cOut, cw6, cIn, wmRows, wmCols, wmBatch).has_value()
                && gpu.matMatQ6K(gOut, gw6, gIn, wmRows, wmCols, wmBatch).has_value(),
            "multi-tile matMatQ6K ok");
        checkWmmaParity(downloadFloats(gpu, gOut, wmBatch * wmRows), downloadFloats(cpu, cOut, wmBatch * wmRows), "multi-tile matMatQ6K parity");

        std::vector<Gguf::BlockQ80> wq8(wmRows * (wmCols / 32));
        for (std::size_t r = 0; r < wmRows; ++r) {
            for (std::size_t blk = 0; blk < wmCols / 32; ++blk) {
                const std::size_t idx = r * (wmCols / 32) + blk;
                wq8[idx].d = 0x3000U; // 0.125
                for (std::size_t q = 0; q < 32; ++q)
                    wq8[idx].qs[q] = static_cast<std::int8_t>(static_cast<int>((r * 3U + blk * 7U + q * 5U) % 29U) - 14);
            }
        }
        auto cw8 = *cpu.allocate(wq8.size() * sizeof(Gguf::BlockQ80)), gw8 = *gpu.allocate(wq8.size() * sizeof(Gguf::BlockQ80));
        expect(cpu.upload(cw8, std::as_bytes(std::span(wq8))).has_value()
                && gpu.upload(gw8, std::as_bytes(std::span(wq8))).has_value(),
            "upload multi-tile WMMA Q8_0 matrix");
        expect(cpu.matMatQ80(cOut, cw8, cIn, wmRows, wmCols, wmBatch).has_value()
                && gpu.matMatQ80(gOut, gw8, gIn, wmRows, wmCols, wmBatch).has_value(),
            "multi-tile matMatQ80 ok");
        checkWmmaParity(downloadFloats(gpu, gOut, wmBatch * wmRows), downloadFloats(cpu, cOut, wmBatch * wmRows), "multi-tile matMatQ80 parity");
        (void)cpu.free(cw8);
        (void)gpu.free(gw8);

        for (auto id : { cIn, cOut, cw4, cw5, cw6 })
            (void)cpu.free(id);
        for (auto id : { gIn, gOut, gw4, gw5, gw6 })
            (void)gpu.free(id);

        constexpr std::size_t dnHeads = 4;
        constexpr std::size_t dnDim = 128;
        constexpr std::size_t dnBatch = 17;
        std::vector<float> dnS(dnHeads * dnDim * dnDim);
        std::vector<float> dnQ(dnBatch * dnHeads * dnDim);
        std::vector<float> dnK(dnBatch * dnHeads * dnDim);
        std::vector<float> dnV(dnBatch * dnHeads * dnDim);
        std::vector<float> dnDec(dnBatch * dnHeads);
        std::vector<float> dnBet(dnBatch * dnHeads);
        for (std::size_t i = 0; i < dnS.size(); ++i)
            dnS[i] = 0.02F * std::sin(static_cast<float>(i) * 0.017F);
        for (std::size_t i = 0; i < dnQ.size(); ++i) {
            dnQ[i] = 0.05F * std::sin(static_cast<float>(i) * 0.071F);
            dnK[i] = 0.05F * std::cos(static_cast<float>(i) * 0.053F);
            dnV[i] = 0.10F * std::sin(static_cast<float>(i) * 0.029F + 0.4F);
        }
        for (std::size_t i = 0; i < dnDec.size(); ++i) {
            dnDec[i] = 0.85F + 0.1F * std::sin(static_cast<float>(i) * 0.3F);
            dnBet[i] = 0.25F + 0.2F * std::cos(static_cast<float>(i) * 0.5F);
        }
        auto cdS = uploadFloats(cpu, dnS), cdQ = uploadFloats(cpu, dnQ), cdK = uploadFloats(cpu, dnK), cdV = uploadFloats(cpu, dnV);
        auto cdD = uploadFloats(cpu, dnDec), cdB = uploadFloats(cpu, dnBet), cdO = *cpu.allocate(dnQ.size() * sizeof(float));
        auto gdS = uploadFloats(gpu, dnS), gdQ = uploadFloats(gpu, dnQ), gdK = uploadFloats(gpu, dnK), gdV = uploadFloats(gpu, dnV);
        auto gdD = uploadFloats(gpu, dnDec), gdB = uploadFloats(gpu, dnBet), gdO = *gpu.allocate(dnQ.size() * sizeof(float));

        expect(cpu.gatedDeltaNetBatch(cdO, cdS, cdQ, cdK, cdV, cdD, cdB, dnHeads, dnDim, dnBatch).has_value()
                && gpu.gatedDeltaNetBatch(gdO, gdS, gdQ, gdK, gdV, gdD, gdB, dnHeads, dnDim, dnBatch).has_value(),
            "prod-dim gatedDeltaNetBatch ok");
        checkParity(downloadFloats(gpu, gdO, dnQ.size()), downloadFloats(cpu, cdO, dnQ.size()), "prod-dim gatedDeltaNetBatch out parity");
        checkParity(downloadFloats(gpu, gdS, dnS.size()), downloadFloats(cpu, cdS, dnS.size()), "prod-dim gatedDeltaNetBatch state parity");

        for (auto id : { cdS, cdQ, cdK, cdV, cdD, cdB, cdO })
            (void)cpu.free(id);
        for (auto id : { gdS, gdQ, gdK, gdV, gdD, gdB, gdO })
            (void)gpu.free(id);

        // Multi-chunk WY Gated DeltaNet parity (batch=53, non-multiple of 16, including decay == 0 edge case).
        constexpr std::size_t wyHeads = 4;
        constexpr std::size_t wyDim = 128;
        constexpr std::size_t wyBatch = 53;
        std::vector<float> wyS(wyHeads * wyDim * wyDim);
        std::vector<float> wyQ(wyBatch * wyHeads * wyDim);
        std::vector<float> wyK(wyBatch * wyHeads * wyDim);
        std::vector<float> wyV(wyBatch * wyHeads * wyDim);
        std::vector<float> wyDec(wyBatch * wyHeads);
        std::vector<float> wyBet(wyBatch * wyHeads);
        for (std::size_t i = 0; i < wyS.size(); ++i)
            wyS[i] = 0.02F * std::sin(static_cast<float>(i) * 0.013F);
        for (std::size_t i = 0; i < wyQ.size(); ++i) {
            wyQ[i] = 0.05F * std::sin(static_cast<float>(i) * 0.041F);
            wyK[i] = 0.05F * std::cos(static_cast<float>(i) * 0.037F);
            wyV[i] = 0.08F * std::sin(static_cast<float>(i) * 0.023F + 0.3F);
        }
        for (std::size_t i = 0; i < wyDec.size(); ++i) {
            wyDec[i] = (i == 17U * wyHeads + 1U) ? 0.0F : (0.85F + 0.1F * std::sin(static_cast<float>(i) * 0.27F));
            wyBet[i] = 0.25F + 0.2F * std::cos(static_cast<float>(i) * 0.43F);
        }
        auto cwS = uploadFloats(cpu, wyS), cwQ = uploadFloats(cpu, wyQ), cwK = uploadFloats(cpu, wyK), cwV = uploadFloats(cpu, wyV);
        auto cwD = uploadFloats(cpu, wyDec), cwB = uploadFloats(cpu, wyBet), cwO = *cpu.allocate(wyQ.size() * sizeof(float));
        auto gwS = uploadFloats(gpu, wyS), gwQ = uploadFloats(gpu, wyQ), gwK = uploadFloats(gpu, wyK), gwV = uploadFloats(gpu, wyV);
        auto gwD = uploadFloats(gpu, wyDec), gwB = uploadFloats(gpu, wyBet), gwO = *gpu.allocate(wyQ.size() * sizeof(float));
        expect(cpu.gatedDeltaNetBatch(cwO, cwS, cwQ, cwK, cwV, cwD, cwB, wyHeads, wyDim, wyBatch).has_value()
                && gpu.gatedDeltaNetBatch(gwO, gwS, gwQ, gwK, gwV, gwD, gwB, wyHeads, wyDim, wyBatch).has_value(),
            "WY chunk16 gatedDeltaNetBatch batch=53 ok");
        checkParity(downloadFloats(gpu, gwO, wyQ.size()), downloadFloats(cpu, cwO, wyQ.size()), "WY chunk16 batch=53 out parity", 2e-3F);
        checkParity(downloadFloats(gpu, gwS, wyS.size()), downloadFloats(cpu, cwS, wyS.size()), "WY chunk16 batch=53 state parity", 2e-3F);
        for (auto id : { cwS, cwQ, cwK, cwV, cwD, cwB, cwO })
            (void)cpu.free(id);
        for (auto id : { gwS, gwQ, gwK, gwV, gwD, gwB, gwO })
            (void)gpu.free(id);

        // Tiled FlashAttention-2 WMMA prefill (headDim=256, batch=37, posStart=29) across F32/F16/Q8_0/Q4_0 KV.
        constexpr std::size_t faQHeads = 16;
        constexpr std::size_t faKVHeads = 2;
        constexpr std::size_t faHeadDim = 256;
        constexpr std::size_t faPosStart = 29;
        constexpr std::size_t faBatch = 37;
        constexpr std::size_t faSeq = faPosStart + faBatch;
        constexpr std::size_t faKvDim = faKVHeads * faHeadDim;
        const float faScale = 1.0F / std::sqrt(static_cast<float>(faHeadDim));
        std::vector<float> faK(faSeq * faKvDim), faV(faSeq * faKvDim), faQ(faBatch * faQHeads * faHeadDim);
        for (std::size_t i = 0; i < faK.size(); ++i) {
            faK[i] = 0.4F * std::sin(static_cast<float>(i) * 0.019F);
            faV[i] = 0.4F * std::cos(static_cast<float>(i) * 0.023F + 0.2F);
        }
        for (std::size_t i = 0; i < faQ.size(); ++i)
            faQ[i] = 0.4F * std::sin(static_cast<float>(i) * 0.017F + 0.5F);
        auto cfaK = uploadFloats(cpu, faK), cfaV = uploadFloats(cpu, faV), cfaQ = uploadFloats(cpu, faQ);
        auto gfaK = uploadFloats(gpu, faK), gfaV = uploadFloats(gpu, faV), gfaQ = uploadFloats(gpu, faQ);
        for (const auto kt : { Compute::KvCacheType::F32, Compute::KvCacheType::F16, Compute::KvCacheType::Q8_0, Compute::KvCacheType::Q4_0 }) {
            const std::size_t rb = Compute::kvCacheRowBytes(kt, faKvDim);
            auto ckcF = *cpu.allocate(faSeq * rb), cvcF = *cpu.allocate(faSeq * rb);
            auto gkcF = *gpu.allocate(faSeq * rb), gvcF = *gpu.allocate(faSeq * rb);
            auto cfo = *cpu.allocate(faQ.size() * sizeof(float)), gfo = *gpu.allocate(faQ.size() * sizeof(float));
            expect(cpu.kvCacheAppendBatch(ckcF, cvcF, cfaK, cfaV, 0, faKvDim, faSeq, kt).has_value()
                    && gpu.kvCacheAppendBatch(gkcF, gvcF, gfaK, gfaV, 0, faKvDim, faSeq, kt).has_value(),
                "flash_wmma_256 kv append ok");
            expect(cpu.gqaAttentionBatch(cfo, cfaQ, ckcF, cvcF, faQHeads, faKVHeads, faHeadDim, faPosStart, faBatch, faScale, kt).has_value()
                    && gpu.gqaAttentionBatch(gfo, gfaQ, gkcF, gvcF, faQHeads, faKVHeads, faHeadDim, faPosStart, faBatch, faScale, kt).has_value(),
                "flash_wmma_256 batch=37 ok");
            const float tol = (kt == Compute::KvCacheType::Q4_0) ? 1.5e-2F : 2.5e-3F;
            checkParity(downloadFloats(gpu, gfo, faQ.size()), downloadFloats(cpu, cfo, faQ.size()), "flash_wmma_256 batch=37 parity", tol);
            for (auto id : { ckcF, cvcF, cfo })
                (void)cpu.free(id);
            for (auto id : { gkcF, gvcF, gfo })
                (void)gpu.free(id);
        }
        for (auto id : { cfaK, cfaV, cfaQ })
            (void)cpu.free(id);
        for (auto id : { gfaK, gfaV, gfaQ })
            (void)gpu.free(id);

        // Wave32 ds_bpermute GQA-grouped Split-K decode attention parity (groupSize=8, seqLen=2048 & 8192).
        for (const std::size_t decSeq : { std::size_t { 2048 }, std::size_t { 8192 } }) {
            std::vector<float> dk(decSeq * faKvDim), dv(decSeq * faKvDim), dq(faQHeads * faHeadDim);
            for (std::size_t i = 0; i < dk.size(); ++i) {
                dk[i] = 0.35F * std::cos(static_cast<float>(i) * 0.011F);
                dv[i] = 0.35F * std::sin(static_cast<float>(i) * 0.013F + 0.1F);
            }
            for (std::size_t i = 0; i < dq.size(); ++i)
                dq[i] = 0.35F * std::sin(static_cast<float>(i) * 0.029F);
            auto cdk = uploadFloats(cpu, dk), cdv = uploadFloats(cpu, dv), cdq = uploadFloats(cpu, dq);
            auto gdk = uploadFloats(gpu, dk), gdv = uploadFloats(gpu, dv), gdq = uploadFloats(gpu, dq);
            const std::size_t rb = Compute::kvCacheRowBytes(Compute::KvCacheType::F16, faKvDim);
            auto ckcD = *cpu.allocate(decSeq * rb), cvcD = *cpu.allocate(decSeq * rb);
            auto gkcD = *gpu.allocate(decSeq * rb), gvcD = *gpu.allocate(decSeq * rb);
            auto cdo = *cpu.allocate(dq.size() * sizeof(float)), gdo = *gpu.allocate(dq.size() * sizeof(float));
            expect(cpu.kvCacheAppendBatch(ckcD, cvcD, cdk, cdv, 0, faKvDim, decSeq, Compute::KvCacheType::F16).has_value()
                    && gpu.kvCacheAppendBatch(gkcD, gvcD, gdk, gdv, 0, faKvDim, decSeq, Compute::KvCacheType::F16).has_value(),
                "wave32 split-k kv append ok");
            expect(cpu.gqaAttention(cdo, cdq, ckcD, cvcD, faQHeads, faKVHeads, faHeadDim, decSeq, faScale, Compute::KvCacheType::F16).has_value()
                    && gpu.gqaAttention(gdo, gdq, gkcD, gvcD, faQHeads, faKVHeads, faHeadDim, decSeq, faScale, Compute::KvCacheType::F16).has_value(),
                "wave32 split-k gqaAttention ok");
            checkParity(downloadFloats(gpu, gdo, dq.size()), downloadFloats(cpu, cdo, dq.size()), "wave32 split-k gqaAttention parity", 1.5e-3F);
            for (auto id : { cdk, cdv, cdq, ckcD, cvcD, cdo })
                (void)cpu.free(id);
            for (auto id : { gdk, gdv, gdq, gkcD, gvcD, gdo })
                (void)gpu.free(id);
        }
    }

    // Qwen4Exp Hyper-Connection & Sparse MoE kernel parity (REQ-019, OCL-002).
    {
        constexpr std::size_t hcCount = 4;
        constexpr std::size_t hidden = 64;
        constexpr std::size_t loDim = 16;
        std::vector<float> hcX(hcCount * hidden);
        std::vector<float> hcW(hidden);
        std::vector<float> hcGate(hcCount * hidden);
        std::vector<float> hcLo(loDim + hcCount);
        std::vector<float> blockOut(hidden);
        for (std::size_t i = 0; i < hcX.size(); ++i) {
            hcX[i] = 0.3F * std::sin(static_cast<float>(i) * 0.11F);
            hcGate[i] = 0.4F * std::cos(static_cast<float>(i) * 0.07F);
        }
        for (std::size_t i = 0; i < hidden; ++i) {
            hcW[i] = 0.8F + 0.1F * std::sin(static_cast<float>(i) * 0.19F);
            blockOut[i] = 0.25F * std::cos(static_cast<float>(i) * 0.13F);
        }
        for (std::size_t i = 0; i < hcLo.size(); ++i)
            hcLo[i] = 0.6F * std::sin(static_cast<float>(i) * 0.23F) - 0.1F;

        auto cX = uploadFloats(cpu, hcX), cW = uploadFloats(cpu, hcW), cGate = uploadFloats(cpu, hcGate);
        auto cXn = *cpu.allocate(hcX.size() * sizeof(float));
        auto cLo = uploadFloats(cpu, hcLo), cMix = *cpu.allocate(hidden * sizeof(float));
        auto cRes = uploadFloats(cpu, hcX), cBlk = uploadFloats(cpu, blockOut);

        auto gX = uploadFloats(gpu, hcX), gW = uploadFloats(gpu, hcW), gGate = uploadFloats(gpu, hcGate);
        auto gXn = *gpu.allocate(hcX.size() * sizeof(float));
        auto gLo = uploadFloats(gpu, hcLo), gMix = *gpu.allocate(hidden * sizeof(float));
        auto gRes = uploadFloats(gpu, hcX), gBlk = uploadFloats(gpu, blockOut);

        expect(cpu.groupedRmsNorm(cXn, cX, cW, hcCount, hidden, true, 1e-6F).has_value()
                && gpu.groupedRmsNorm(gXn, gX, gW, hcCount, hidden, true, 1e-6F).has_value(),
            "groupedRmsNorm ok");
        checkParity(downloadFloats(gpu, gXn, hcX.size()), downloadFloats(cpu, cXn, hcX.size()), "groupedRmsNorm parity");

        expect(cpu.hcActivateLo(cLo, loDim, hcCount).has_value()
                && gpu.hcActivateLo(gLo, loDim, hcCount).has_value(),
            "hcActivateLo ok");
        checkParity(downloadFloats(gpu, gLo, hcLo.size()), downloadFloats(cpu, cLo, hcLo.size()), "hcActivateLo parity");

        expect(cpu.hcCombineStreams(cMix, cXn, cGate, hcCount, hidden).has_value()
                && gpu.hcCombineStreams(gMix, gXn, gGate, hcCount, hidden).has_value(),
            "hcCombineStreams ok");
        checkParity(downloadFloats(gpu, gMix, hidden), downloadFloats(cpu, cMix, hidden), "hcCombineStreams parity");

        expect(cpu.hcResidualInject(cRes, cBlk, cLo, loDim, hcCount, hidden).has_value()
                && gpu.hcResidualInject(gRes, gBlk, gLo, loDim, hcCount, hidden).has_value(),
            "hcResidualInject ok");
        checkParity(downloadFloats(gpu, gRes, hcX.size()), downloadFloats(cpu, cRes, hcX.size()), "hcResidualInject parity");

        for (auto id : { cX, cW, cGate, cXn, cLo, cMix, cRes, cBlk })
            (void)cpu.free(id);
        for (auto id : { gX, gW, gGate, gXn, gLo, gMix, gRes, gBlk })
            (void)gpu.free(id);

        // Sparse MoE router + weighted combine + matvec across all 6 weight types.
        constexpr std::size_t numExperts = 8;
        constexpr std::size_t topK = 3;
        constexpr std::size_t moeRows = 16;
        constexpr std::size_t moeCols = 256;
        std::vector<float> routerLogits(numExperts);
        for (std::size_t i = 0; i < numExperts; ++i)
            routerLogits[i] = 0.5F * std::sin(static_cast<float>(i) * 1.13F + 0.2F) + 0.05F * static_cast<float>(i);

        auto cLogits = uploadFloats(cpu, routerLogits), gLogits = uploadFloats(gpu, routerLogits);
        auto cIds = *cpu.allocate(topK * sizeof(std::uint32_t)), gIds = *gpu.allocate(topK * sizeof(std::uint32_t));
        auto cWts = *cpu.allocate(topK * sizeof(float)), gWts = *gpu.allocate(topK * sizeof(float));

        expect(cpu.moeTopKRouter(cIds, cWts, cLogits, numExperts, topK).has_value()
                && gpu.moeTopKRouter(gIds, gWts, gLogits, numExperts, topK).has_value(),
            "moeTopKRouter ok");
        std::vector<std::uint32_t> cpuIds(topK, 0U), gpuIds(topK, 0U);
        expect(cpu.download(cIds, std::as_writable_bytes(std::span(cpuIds))).has_value()
                && gpu.download(gIds, std::as_writable_bytes(std::span(gpuIds))).has_value(),
            "download router ids");
        for (std::size_t k = 0; k < topK; ++k)
            expect(gpuIds[k] == cpuIds[k], "moeTopKRouter id parity");
        checkParity(downloadFloats(gpu, gWts, topK), downloadFloats(cpu, cWts, topK), "moeTopKRouter weight parity");

        std::vector<float> moeX(moeCols);
        std::vector<float> moeXStrided(topK * moeCols);
        for (std::size_t i = 0; i < moeCols; ++i)
            moeX[i] = 0.1F * std::cos(static_cast<float>(i) * 0.09F);
        for (std::size_t i = 0; i < moeXStrided.size(); ++i)
            moeXStrided[i] = 0.1F * std::sin(static_cast<float>(i) * 0.05F);
        auto cMx = uploadFloats(cpu, moeX), gMx = uploadFloats(gpu, moeX);
        auto cMxs = uploadFloats(cpu, moeXStrided), gMxs = uploadFloats(gpu, moeXStrided);
        auto cMout = *cpu.allocate(topK * moeRows * sizeof(float)), gMout = *gpu.allocate(topK * moeRows * sizeof(float));

        auto testMoeType = [&](Gguf::TensorType type, std::span<const std::byte> bytes, bool strided, std::string_view label) {
            auto cw = *cpu.allocate(bytes.size()), gw = *gpu.allocate(bytes.size());
            expect(cpu.upload(cw, bytes).has_value() && gpu.upload(gw, bytes).has_value(), label);
            expect(cpu.moeMatVec(cMout, cw, type, strided ? cMxs : cMx, cIds, moeRows, moeCols, topK, strided).has_value()
                    && gpu.moeMatVec(gMout, gw, type, strided ? gMxs : gMx, gIds, moeRows, moeCols, topK, strided).has_value(),
                label);
            const auto got = downloadFloats(gpu, gMout, topK * moeRows);
            const auto ref = downloadFloats(cpu, cMout, topK * moeRows);
            for (std::size_t i = 0; i < got.size(); ++i) {
                const float tol = std::max(1e-3F, 1e-4F * std::abs(ref[i]));
                if (std::abs(got[i] - ref[i]) > tol) {
                    std::cerr << label << " idx=" << i << " got=" << got[i] << " ref=" << ref[i]
                              << " diff=" << std::abs(got[i] - ref[i]) << " tol=" << tol << '\n';
                    expect(false, label);
                }
            }
            (void)cpu.free(cw);
            (void)gpu.free(gw);
        };

        std::vector<float> mf32(numExperts * moeRows * moeCols);
        for (std::size_t i = 0; i < mf32.size(); ++i)
            mf32[i] = 0.05F * std::sin(static_cast<float>(i) * 0.031F);
        testMoeType(Gguf::TensorType::F32, std::as_bytes(std::span(mf32)), false, "moeMatVec F32 parity");

        constexpr std::size_t qkBlocks = numExperts * moeRows * (moeCols / 256);
        constexpr std::size_t q8Blocks = numExperts * moeRows * (moeCols / 32);
        std::vector<Gguf::BlockQ4K> mq4(qkBlocks);
        std::vector<Gguf::BlockQ5K> mq5(qkBlocks);
        std::vector<Gguf::BlockQ6K> mq6(qkBlocks);
        std::vector<Gguf::BlockIQ4XS> miq4(qkBlocks);
        std::vector<Gguf::BlockQ80> mq8(q8Blocks);
        for (std::size_t b = 0; b < qkBlocks; ++b) {
            mq4[b].d = 0x3800U;
            mq4[b].dmin = 0x3400U;
            mq5[b].d = 0x3800U;
            mq5[b].dmin = 0x3400U;
            mq6[b].d = 0x3000U;
            miq4[b].d = 0x3000U;
            miq4[b].scalesH = static_cast<std::uint16_t>(b & 0xFFFFU);
            for (std::size_t s = 0; s < 4; ++s)
                miq4[b].scalesL[s] = static_cast<std::uint8_t>(((b + s * 3U) & 0xFFU));
            for (std::size_t s = 0; s < 12; ++s) {
                mq4[b].scales[s] = static_cast<std::uint8_t>(((b + s) & 7U) + 1U);
                mq5[b].scales[s] = static_cast<std::uint8_t>(((b + s) & 7U) + 1U);
            }
            for (std::size_t s = 0; s < 16; ++s)
                mq6[b].scales[s] = static_cast<std::int8_t>(static_cast<int>((b + s) % 9U) - 4);
            for (std::size_t q = 0; q < 32; ++q)
                mq5[b].qh[q] = static_cast<std::uint8_t>((b * 7U + q * 11U) & 0xFFU);
            for (std::size_t q = 0; q < 64; ++q)
                mq6[b].qh[q] = static_cast<std::uint8_t>((b * 11U + q * 9U) & 0xFFU);
            for (std::size_t q = 0; q < 128; ++q) {
                mq4[b].qs[q] = static_cast<std::uint8_t>((b * 3U + q * 5U) & 0xFFU);
                mq5[b].qs[q] = static_cast<std::uint8_t>((b * 13U + q * 3U) & 0xFFU);
                mq6[b].ql[q] = static_cast<std::uint8_t>((b * 5U + q * 7U) & 0xFFU);
                miq4[b].qs[q] = static_cast<std::uint8_t>((b * 9U + q * 11U) & 0xFFU);
            }
        }
        for (std::size_t b = 0; b < q8Blocks; ++b) {
            mq8[b].d = 0x3000U;
            for (std::size_t q = 0; q < 32; ++q)
                mq8[b].qs[q] = static_cast<std::int8_t>(static_cast<int>((b * 5U + q * 3U) % 17U) - 8);
        }
        testMoeType(Gguf::TensorType::Q4_K, std::as_bytes(std::span(mq4)), false, "moeMatVec Q4_K parity");
        testMoeType(Gguf::TensorType::Q5_K, std::as_bytes(std::span(mq5)), false, "moeMatVec Q5_K parity");
        testMoeType(Gguf::TensorType::Q6_K, std::as_bytes(std::span(mq6)), true, "moeMatVec Q6_K strided parity");
        testMoeType(Gguf::TensorType::Q8_0, std::as_bytes(std::span(mq8)), false, "moeMatVec Q8_0 parity");
        testMoeType(Gguf::TensorType::IQ4_XS, std::as_bytes(std::span(miq4)), true, "moeMatVec IQ4_XS strided parity");

        std::vector<float> sharedOut(moeRows);
        for (std::size_t i = 0; i < moeRows; ++i)
            sharedOut[i] = 0.2F * std::cos(static_cast<float>(i) * 0.37F);
        std::vector<float> sharedGate { 0.35F };
        auto cShared = uploadFloats(cpu, sharedOut), gShared = uploadFloats(gpu, sharedOut);
        auto cSGate = uploadFloats(cpu, sharedGate), gSGate = uploadFloats(gpu, sharedGate);
        auto cComb = *cpu.allocate(moeRows * sizeof(float)), gComb = *gpu.allocate(moeRows * sizeof(float));

        expect(cpu.moeWeightedCombine(cComb, cMout, cWts, cShared, cSGate, moeRows, topK).has_value()
                && gpu.moeWeightedCombine(gComb, gMout, gWts, gShared, gSGate, moeRows, topK).has_value(),
            "moeWeightedCombine ok");
        checkParity(downloadFloats(gpu, gComb, moeRows), downloadFloats(cpu, cComb, moeRows), "moeWeightedCombine parity");

        auto testMoeFused = [&](Gguf::TensorType type, std::span<const std::byte> bytes, std::string_view label) {
            auto cg = *cpu.allocate(bytes.size()), cu = *cpu.allocate(bytes.size());
            auto gg = *gpu.allocate(bytes.size()), gu = *gpu.allocate(bytes.size());
            expect(cpu.upload(cg, bytes).has_value() && cpu.upload(cu, bytes).has_value()
                    && gpu.upload(gg, bytes).has_value() && gpu.upload(gu, bytes).has_value(),
                label);
            expect(cpu.moeFusedSwiGlu(cMout, cg, cu, type, cMx, cIds, moeRows, moeCols, topK).has_value()
                    && gpu.moeFusedSwiGlu(gMout, gg, gu, type, gMx, gIds, moeRows, moeCols, topK).has_value(),
                label);
            const auto got = downloadFloats(gpu, gMout, topK * moeRows);
            const auto ref = downloadFloats(cpu, cMout, topK * moeRows);
            for (std::size_t i = 0; i < got.size(); ++i) {
                const float tol = std::max(1e-3F, 1e-4F * std::abs(ref[i]));
                if (std::abs(got[i] - ref[i]) > tol) {
                    std::cerr << label << " idx=" << i << " got=" << got[i] << " ref=" << ref[i]
                              << " diff=" << std::abs(got[i] - ref[i]) << " tol=" << tol << '\n';
                    expect(false, label);
                }
            }
            (void)cpu.free(cg);
            (void)cpu.free(cu);
            (void)gpu.free(gg);
            (void)gpu.free(gu);
        };
        testMoeFused(Gguf::TensorType::Q4_K, std::as_bytes(std::span(mq4)), "moeFusedSwiGlu Q4_K parity");
        testMoeFused(Gguf::TensorType::Q5_K, std::as_bytes(std::span(mq5)), "moeFusedSwiGlu Q5_K parity");
        testMoeFused(Gguf::TensorType::IQ4_XS, std::as_bytes(std::span(miq4)), "moeFusedSwiGlu IQ4_XS parity");

        // Grouped MoE CSR schedule + RDNA 4 WMMA multi-tile parity (batch=48, topK=4, numExperts=8).
        // Distribution: expert 0=0, 1=5 (<=16), 2=19 (17..32), 3=40 (>32 multi-tile), 4..7=remainder.
        {
            constexpr std::size_t gBatch = 48;
            constexpr std::size_t gTopK = 4;
            constexpr std::size_t gActive = gBatch * gTopK;
            constexpr std::size_t gExp = 8;
            constexpr std::size_t gRows = 128;
            constexpr std::size_t gCols = 256;

            std::vector<std::uint32_t> gIdsVec(gActive, 4U);
            std::size_t cursor = 0;
            auto assign = [&](std::uint32_t e, std::size_t count) {
                for (std::size_t n = 0; n < count && cursor < gActive; ++n)
                    gIdsVec[cursor++] = e;
            };
            assign(1U, 5);
            assign(2U, 19);
            assign(3U, 40);
            assign(4U, 32);
            assign(5U, 16);
            assign(6U, 33);
            while (cursor < gActive)
                gIdsVec[cursor++] = 7U;
            // Interleave deterministically so slot scatter is non-contiguous.
            for (std::size_t i = 0; i + 7 < gActive; i += 3)
                std::swap(gIdsVec[i], gIdsVec[(i * 11 + 5) % gActive]);

            std::vector<float> gxVec(gBatch * gCols);
            for (std::size_t i = 0; i < gxVec.size(); ++i)
                gxVec[i] = 0.04F * std::sin(static_cast<float>(i) * 0.071F);
            std::vector<float> gxStridedVec(gActive * gCols);
            for (std::size_t i = 0; i < gxStridedVec.size(); ++i)
                gxStridedVec[i] = 0.04F * std::cos(static_cast<float>(i) * 0.053F);

            auto cGI = *cpu.allocate(gActive * sizeof(std::uint32_t));
            auto cGO = *cpu.allocate((gExp + 1) * sizeof(std::uint32_t));
            auto cGS = *cpu.allocate(gActive * sizeof(std::uint32_t));
            auto cGX = uploadFloats(cpu, gxVec);
            auto cGXs = uploadFloats(cpu, gxStridedVec);
            auto cGOut = *cpu.allocate(gActive * gRows * sizeof(float));

            auto gGI = *gpu.allocate(gActive * sizeof(std::uint32_t));
            auto gGO = *gpu.allocate((gExp + 1) * sizeof(std::uint32_t));
            auto gGS = *gpu.allocate(gActive * sizeof(std::uint32_t));
            auto gGX = uploadFloats(gpu, gxVec);
            auto gGXs = uploadFloats(gpu, gxStridedVec);
            auto gGOut = *gpu.allocate(gActive * gRows * sizeof(float));

            expect(cpu.upload(cGI, std::as_bytes(std::span(gIdsVec))).has_value()
                    && gpu.upload(gGI, std::as_bytes(std::span(gIdsVec))).has_value(),
                "upload grouped expert ids");
            expect(cpu.moeBuildExpertSchedule(cGO, cGS, cGI, gActive, gExp).has_value()
                    && gpu.moeBuildExpertSchedule(gGO, gGS, gGI, gActive, gExp).has_value(),
                "moeBuildExpertSchedule ok");
            std::vector<std::uint32_t> cOffs(gExp + 1, 0U), gOffs(gExp + 1, 0U);
            expect(cpu.download(cGO, std::as_writable_bytes(std::span(cOffs))).has_value()
                    && gpu.download(gGO, std::as_writable_bytes(std::span(gOffs))).has_value(),
                "download grouped offsets");
            for (std::size_t e = 0; e <= gExp; ++e)
                expect(gOffs[e] == cOffs[e], "moeBuildExpertSchedule offset parity");

            constexpr std::size_t gQkBlocks = gExp * gRows * (gCols / 256);
            std::vector<Gguf::BlockQ4K> gq4(gQkBlocks);
            std::vector<Gguf::BlockQ5K> gq5(gQkBlocks);
            std::vector<Gguf::BlockQ6K> gq6(gQkBlocks);
            std::vector<Gguf::BlockIQ4XS> giq4(gQkBlocks);
            for (std::size_t b = 0; b < gQkBlocks; ++b) {
                gq4[b].d = 0x3800U;
                gq4[b].dmin = 0x3400U;
                gq5[b].d = 0x3800U;
                gq5[b].dmin = 0x3400U;
                gq6[b].d = 0x3000U;
                giq4[b].d = 0x3000U;
                giq4[b].scalesH = static_cast<std::uint16_t>(b & 0xFFFFU);
                for (std::size_t s = 0; s < 4; ++s)
                    giq4[b].scalesL[s] = static_cast<std::uint8_t>((b + s * 3U) & 0xFFU);
                for (std::size_t s = 0; s < 12; ++s) {
                    gq4[b].scales[s] = static_cast<std::uint8_t>(((b + s) & 7U) + 1U);
                    gq5[b].scales[s] = static_cast<std::uint8_t>(((b + s) & 7U) + 1U);
                }
                for (std::size_t s = 0; s < 16; ++s)
                    gq6[b].scales[s] = static_cast<std::int8_t>(static_cast<int>((b + s) % 9U) - 4);
                for (std::size_t q = 0; q < 32; ++q)
                    gq5[b].qh[q] = static_cast<std::uint8_t>((b * 7U + q * 11U) & 0xFFU);
                for (std::size_t q = 0; q < 64; ++q)
                    gq6[b].qh[q] = static_cast<std::uint8_t>((b * 11U + q * 9U) & 0xFFU);
                for (std::size_t q = 0; q < 128; ++q) {
                    gq4[b].qs[q] = static_cast<std::uint8_t>((b * 3U + q * 5U) & 0xFFU);
                    gq5[b].qs[q] = static_cast<std::uint8_t>((b * 13U + q * 3U) & 0xFFU);
                    gq6[b].ql[q] = static_cast<std::uint8_t>((b * 5U + q * 7U) & 0xFFU);
                    giq4[b].qs[q] = static_cast<std::uint8_t>((b * 9U + q * 11U) & 0xFFU);
                }
            }

            auto checkWmmaParity = [&](const std::vector<float>& got, const std::vector<float>& ref, std::string_view label) {
                float maxRef = 1.0F;
                for (float v : ref)
                    maxRef = std::max(maxRef, std::abs(v));
                const float tol = std::max(2e-2F, 5e-3F * maxRef);
                for (std::size_t i = 0; i < got.size(); ++i) {
                    if (std::abs(got[i] - ref[i]) > tol) {
                        std::cerr << label << " idx=" << i << " got=" << got[i] << " ref=" << ref[i]
                                  << " diff=" << std::abs(got[i] - ref[i]) << " tol=" << tol << '\n';
                        expect(false, label);
                    }
                }
            };

            auto testGroupedSwiGlu = [&](Gguf::TensorType type, std::span<const std::byte> bytes, std::string_view label) {
                auto cw = *cpu.allocate(bytes.size()), gw = *gpu.allocate(bytes.size());
                expect(cpu.upload(cw, bytes).has_value() && gpu.upload(gw, bytes).has_value(), label);
                expect(cpu.moeGroupedFusedSwiGlu(cGOut, cw, cw, type, cGX, cGI, cGO, cGS, gRows, gCols, gExp, gActive, gTopK).has_value()
                        && gpu.moeGroupedFusedSwiGlu(gGOut, gw, gw, type, gGX, gGI, gGO, gGS, gRows, gCols, gExp, gActive, gTopK).has_value(),
                    label);
                checkWmmaParity(downloadFloats(gpu, gGOut, gActive * gRows), downloadFloats(cpu, cGOut, gActive * gRows), label);
                (void)cpu.free(cw);
                (void)gpu.free(gw);
            };
            auto testGroupedMatMul = [&](Gguf::TensorType type, std::span<const std::byte> bytes, bool strided, std::string_view label) {
                auto cw = *cpu.allocate(bytes.size()), gw = *gpu.allocate(bytes.size());
                expect(cpu.upload(cw, bytes).has_value() && gpu.upload(gw, bytes).has_value(), label);
                const std::size_t gs = strided ? 1 : gTopK;
                expect(cpu.moeGroupedMatMul(cGOut, cw, type, strided ? cGXs : cGX, cGI, cGO, cGS, gRows, gCols, gExp, gActive, gs).has_value()
                        && gpu.moeGroupedMatMul(gGOut, gw, type, strided ? gGXs : gGX, gGI, gGO, gGS, gRows, gCols, gExp, gActive, gs).has_value(),
                    label);
                checkWmmaParity(downloadFloats(gpu, gGOut, gActive * gRows), downloadFloats(cpu, cGOut, gActive * gRows), label);
                (void)cpu.free(cw);
                (void)gpu.free(gw);
            };

            testGroupedSwiGlu(Gguf::TensorType::Q4_K, std::as_bytes(std::span(gq4)), "moeGroupedFusedSwiGlu Q4_K parity");
            testGroupedSwiGlu(Gguf::TensorType::Q5_K, std::as_bytes(std::span(gq5)), "moeGroupedFusedSwiGlu Q5_K parity");
            testGroupedSwiGlu(Gguf::TensorType::IQ4_XS, std::as_bytes(std::span(giq4)), "moeGroupedFusedSwiGlu IQ4_XS parity");
            testGroupedMatMul(Gguf::TensorType::Q4_K, std::as_bytes(std::span(gq4)), false, "moeGroupedMatMul Q4_K parity");
            testGroupedMatMul(Gguf::TensorType::Q5_K, std::as_bytes(std::span(gq5)), false, "moeGroupedMatMul Q5_K parity");
            testGroupedMatMul(Gguf::TensorType::Q6_K, std::as_bytes(std::span(gq6)), true, "moeGroupedMatMul Q6_K strided parity");
            testGroupedMatMul(Gguf::TensorType::IQ4_XS, std::as_bytes(std::span(giq4)), true, "moeGroupedMatMul IQ4_XS strided parity");

            for (auto id : { cGI, cGO, cGS, cGX, cGXs, cGOut })
                (void)cpu.free(id);
            for (auto id : { gGI, gGO, gGS, gGX, gGXs, gGOut })
                (void)gpu.free(id);
        }

        // Production-dimension router parity (256 experts, top-8, batch=4).
        {
            constexpr std::size_t prodExp = 256;
            constexpr std::size_t prodTopK = 8;
            constexpr std::size_t prodBatch = 4;
            std::vector<float> pLogits(prodBatch * prodExp);
            for (std::size_t i = 0; i < pLogits.size(); ++i)
                pLogits[i] = 1.5F * std::sin(static_cast<float>(i) * 0.73F) + 0.002F * static_cast<float>(i % prodExp);
            auto cPL = uploadFloats(cpu, pLogits), gPL = uploadFloats(gpu, pLogits);
            auto cPI = *cpu.allocate(prodBatch * prodTopK * sizeof(std::uint32_t)), gPI = *gpu.allocate(prodBatch * prodTopK * sizeof(std::uint32_t));
            auto cPW = *cpu.allocate(prodBatch * prodTopK * sizeof(float)), gPW = *gpu.allocate(prodBatch * prodTopK * sizeof(float));
            expect(cpu.moeTopKRouter(cPI, cPW, cPL, prodExp, prodTopK, prodBatch).has_value()
                    && gpu.moeTopKRouter(gPI, gPW, gPL, prodExp, prodTopK, prodBatch).has_value(),
                "prod moeTopKRouter 256/8 batch=4 ok");
            std::vector<std::uint32_t> cpIds(prodBatch * prodTopK, 0U), gpIds(prodBatch * prodTopK, 0U);
            expect(cpu.download(cPI, std::as_writable_bytes(std::span(cpIds))).has_value()
                    && gpu.download(gPI, std::as_writable_bytes(std::span(gpIds))).has_value(),
                "download prod router ids");
            for (std::size_t k = 0; k < cpIds.size(); ++k)
                expect(gpIds[k] == cpIds[k], "prod moeTopKRouter 256/8 batch=4 id parity");
            checkParity(downloadFloats(gpu, gPW, prodBatch * prodTopK), downloadFloats(cpu, cPW, prodBatch * prodTopK), "prod moeTopKRouter 256/8 batch=4 weight parity");
            for (auto id : { cPL, cPI, cPW })
                (void)cpu.free(id);
            for (auto id : { gPL, gPI, gPW })
                (void)gpu.free(id);
        }

        // Batched copyFloatSliceBatch & batched HC parity (batch=4).
        {
            constexpr std::size_t bN = 4;
            constexpr std::size_t bStride = 16;
            constexpr std::size_t bOff = 5;
            constexpr std::size_t bLen = 7;
            std::vector<float> sData(bN * bStride);
            for (std::size_t i = 0; i < sData.size(); ++i)
                sData[i] = static_cast<float>(i) * 0.25F - 3.0F;
            auto cSrc = uploadFloats(cpu, sData), gSrc = uploadFloats(gpu, sData);
            auto cSl = *cpu.allocate(bN * bLen * sizeof(float)), gSl = *gpu.allocate(bN * bLen * sizeof(float));
            expect(cpu.copyFloatSliceBatch(cSl, cSrc, bStride, bOff, bLen, bN).has_value()
                    && gpu.copyFloatSliceBatch(gSl, gSrc, bStride, bOff, bLen, bN).has_value(),
                "copyFloatSliceBatch ok");
            checkParity(downloadFloats(gpu, gSl, bN * bLen), downloadFloats(cpu, cSl, bN * bLen), "copyFloatSliceBatch parity");
            (void)cpu.free(cSrc);
            (void)cpu.free(cSl);
            (void)gpu.free(gSrc);
            (void)gpu.free(gSl);

            std::vector<float> bHcX(bN * hcCount * hidden), bHcW(hcCount * hidden), bHcGate(bN * hcCount * hidden);
            std::vector<float> bHcLo(bN * (loDim + hcCount)), bBlkOut(bN * hidden);
            for (std::size_t i = 0; i < bHcX.size(); ++i) {
                bHcX[i] = 0.25F * std::sin(static_cast<float>(i) * 0.17F);
                bHcGate[i] = 0.3F * std::cos(static_cast<float>(i) * 0.09F);
            }
            for (std::size_t i = 0; i < bHcW.size(); ++i)
                bHcW[i] = 0.7F + 0.15F * std::sin(static_cast<float>(i) * 0.21F);
            for (std::size_t i = 0; i < bHcLo.size(); ++i)
                bHcLo[i] = 0.5F * std::sin(static_cast<float>(i) * 0.29F) - 0.1F;
            for (std::size_t i = 0; i < bBlkOut.size(); ++i)
                bBlkOut[i] = 0.2F * std::cos(static_cast<float>(i) * 0.13F);
            auto cBX = uploadFloats(cpu, bHcX), cBW = uploadFloats(cpu, bHcW), cBG = uploadFloats(cpu, bHcGate);
            auto cBXn = *cpu.allocate(bHcX.size() * sizeof(float)), cBL = uploadFloats(cpu, bHcLo);
            auto cBM = *cpu.allocate(bN * hidden * sizeof(float)), cBR = uploadFloats(cpu, bHcX), cBB = uploadFloats(cpu, bBlkOut);
            auto gBX = uploadFloats(gpu, bHcX), gBW = uploadFloats(gpu, bHcW), gBG = uploadFloats(gpu, bHcGate);
            auto gBXn = *gpu.allocate(bHcX.size() * sizeof(float)), gBL = uploadFloats(gpu, bHcLo);
            auto gBM = *gpu.allocate(bN * hidden * sizeof(float)), gBR = uploadFloats(gpu, bHcX), gBB = uploadFloats(gpu, bBlkOut);
            expect(cpu.groupedRmsNorm(cBXn, cBX, cBW, bN * hcCount, hidden, false, 1e-6F, hcCount).has_value()
                    && gpu.groupedRmsNorm(gBXn, gBX, gBW, bN * hcCount, hidden, false, 1e-6F, hcCount).has_value(),
                "batched groupedRmsNorm ok");
            checkParity(downloadFloats(gpu, gBXn, bHcX.size()), downloadFloats(cpu, cBXn, bHcX.size()), "batched groupedRmsNorm parity");
            expect(cpu.hcActivateLo(cBL, loDim, hcCount, bN).has_value() && gpu.hcActivateLo(gBL, loDim, hcCount, bN).has_value(),
                "batched hcActivateLo ok");
            checkParity(downloadFloats(gpu, gBL, bHcLo.size()), downloadFloats(cpu, cBL, bHcLo.size()), "batched hcActivateLo parity");
            {
                auto cBL2 = uploadFloats(cpu, bHcLo), cBLo = *cpu.allocate(bN * loDim * sizeof(float));
                auto gBL2 = uploadFloats(gpu, bHcLo), gBLo = *gpu.allocate(bN * loDim * sizeof(float));
                expect(cpu.hcActivateLo(cBL2, loDim, hcCount, bN, cBLo).has_value()
                        && gpu.hcActivateLo(gBL2, loDim, hcCount, bN, gBLo).has_value(),
                    "batched hcActivateLo loOnlyDst ok");
                checkParity(downloadFloats(gpu, gBLo, bN * loDim), downloadFloats(cpu, cBLo, bN * loDim), "batched hcActivateLo loOnlyDst parity");
                (void)cpu.free(cBL2);
                (void)cpu.free(cBLo);
                (void)gpu.free(gBL2);
                (void)gpu.free(gBLo);
            }
            expect(cpu.hcCombineStreams(cBM, cBXn, cBG, hcCount, hidden, bN).has_value()
                    && gpu.hcCombineStreams(gBM, gBXn, gBG, hcCount, hidden, bN).has_value(),
                "batched hcCombineStreams ok");
            checkParity(downloadFloats(gpu, gBM, bN * hidden), downloadFloats(cpu, cBM, bN * hidden), "batched hcCombineStreams parity");
            expect(cpu.hcResidualInject(cBR, cBB, cBL, loDim, hcCount, hidden, bN).has_value()
                    && gpu.hcResidualInject(gBR, gBB, gBL, loDim, hcCount, hidden, bN).has_value(),
                "batched hcResidualInject ok");
            checkParity(downloadFloats(gpu, gBR, bHcX.size()), downloadFloats(cpu, cBR, bHcX.size()), "batched hcResidualInject parity");
            for (const bool broadcast : { false, true }) {
                std::vector<float> bWUse = broadcast ? std::vector<float>(bHcW.begin(), bHcW.begin() + static_cast<std::ptrdiff_t>(hidden)) : bHcW;
                auto cBRf = uploadFloats(cpu, bHcX), cBNf = *cpu.allocate(bHcX.size() * sizeof(float)), cBWf = uploadFloats(cpu, bWUse);
                auto gBRf = uploadFloats(gpu, bHcX), gBNf = *gpu.allocate(bHcX.size() * sizeof(float)), gBWf = uploadFloats(gpu, bWUse);
                expect(cpu.hcResidualInjectAndNorm(cBRf, cBNf, cBB, cBL, cBWf, loDim, hcCount, hidden, broadcast, 1e-6F, hcCount, bN).has_value()
                        && gpu.hcResidualInjectAndNorm(gBRf, gBNf, gBB, gBL, gBWf, loDim, hcCount, hidden, broadcast, 1e-6F, hcCount, bN).has_value(),
                    "batched hcResidualInjectAndNorm ok");
                checkParity(downloadFloats(gpu, gBRf, bHcX.size()), downloadFloats(cpu, cBRf, bHcX.size()),
                    broadcast ? "batched hcResidualInjectAndNorm bcast res" : "batched hcResidualInjectAndNorm res");
                checkParity(downloadFloats(gpu, gBNf, bHcX.size()), downloadFloats(cpu, cBNf, bHcX.size()),
                    broadcast ? "batched hcResidualInjectAndNorm bcast norm" : "batched hcResidualInjectAndNorm norm");
                for (auto id : { cBRf, cBNf, cBWf })
                    (void)cpu.free(id);
                for (auto id : { gBRf, gBNf, gBWf })
                    (void)gpu.free(id);
            }
            {
                expect(gpu.flush().has_value(), "gpu flush ok");
                const std::vector<float> fpSrc { 0.0F, 1.0F, -2.5F, 0.125F, 42.0F, -0.0625F, 3.25F, -7.5F };
                auto cS = uploadFloats(cpu, fpSrc), cH = *cpu.allocate(fpSrc.size() * sizeof(std::uint16_t)), cO = *cpu.allocate(fpSrc.size() * sizeof(float));
                auto gS = uploadFloats(gpu, fpSrc), gH = *gpu.allocate(fpSrc.size() * sizeof(std::uint16_t)), gO = *gpu.allocate(fpSrc.size() * sizeof(float));
                expect(cpu.f32ToF16(cH, cS, fpSrc.size()).has_value()
                        && cpu.f16ToF32(cO, cH, fpSrc.size()).has_value()
                        && gpu.f32ToF16(gH, gS, fpSrc.size()).has_value()
                        && gpu.f16ToF32(gO, gH, fpSrc.size()).has_value(),
                    "gpu f32ToF16/f16ToF32 ok");
                checkParity(downloadFloats(gpu, gO, fpSrc.size()), downloadFloats(cpu, cO, fpSrc.size()), "f32/f16 round-trip parity");
                for (auto id : { cS, cH, cO })
                    (void)cpu.free(id);
                for (auto id : { gS, gH, gO })
                    (void)gpu.free(id);
            }
            for (auto id : { cBX, cBW, cBG, cBXn, cBL, cBM, cBR, cBB })
                (void)cpu.free(id);
            for (auto id : { gBX, gBW, gBG, gBXn, gBL, gBM, gBR, gBB })
                (void)gpu.free(id);
        }

        for (auto id : { cLogits, cIds, cWts, cMx, cMxs, cMout, cShared, cSGate, cComb })
            (void)cpu.free(id);
        for (auto id : { gLogits, gIds, gWts, gMx, gMxs, gMout, gShared, gSGate, gComb })
            (void)gpu.free(id);
    }

    // On-device applyTokenPenalties() and 2-stage bitonic topKSelect() parity vs CPU (REQ-009, REQ-019, OCL-002).
    {
        // 1. applyTokenPenalties parity with non-zero tokenOffset.
        constexpr std::size_t shardN = 1024;
        constexpr std::size_t tokOffset = 500;
        std::vector<float> initLogits(shardN);
        for (std::size_t i = 0; i < shardN; ++i)
            initLogits[i] = std::sin(static_cast<float>(i) * 0.07F) * 6.0F;
        const std::vector<std::uint32_t> seenIds { 12U, 500U, 513U, 777U, 1523U, 1524U, 9999U };

        auto cLogits = uploadFloats(cpu, initLogits);
        auto gLogits = uploadFloats(gpu, initLogits);
        auto cSeen = *cpu.allocate(seenIds.size() * sizeof(std::uint32_t));
        auto gSeen = *gpu.allocate(seenIds.size() * sizeof(std::uint32_t));
        expect(cpu.upload(cSeen, std::as_bytes(std::span(seenIds))).has_value()
                && gpu.upload(gSeen, std::as_bytes(std::span(seenIds))).has_value(),
            "seenIds upload");
        expect(cpu.applyTokenPenalties(cLogits, shardN, cSeen, seenIds.size(), 1.15F, 0.35F, tokOffset).has_value()
                && gpu.applyTokenPenalties(gLogits, shardN, gSeen, seenIds.size(), 1.15F, 0.35F, tokOffset).has_value(),
            "applyTokenPenalties parity exec");
        const auto cPen = downloadFloats(cpu, cLogits, shardN);
        const auto gPen = downloadFloats(gpu, gLogits, shardN);
        for (std::size_t i = 0; i < shardN; ++i)
            expect(approx(gPen[i], cPen[i], 1e-5F), "applyTokenPenalties GPU-vs-CPU parity");

        // 2. Single-group topKSelect (count=32, tie-break + NaN).
        std::vector<float> smallX(32);
        for (std::size_t i = 0; i < 32; ++i)
            smallX[i] = static_cast<float>(i % 7) - 3.0F;
        smallX[11] = std::numeric_limits<float>::quiet_NaN();
        auto cSmall = uploadFloats(cpu, smallX);
        auto gSmall = uploadFloats(gpu, smallX);
        auto cTv = *cpu.allocate(256 * sizeof(float));
        auto cTi = *cpu.allocate(256 * sizeof(std::uint32_t));
        auto gTv = *gpu.allocate(256 * sizeof(float));
        auto gTi = *gpu.allocate(256 * sizeof(std::uint32_t));
        expect(cpu.topKSelect(cTv, cTi, cSmall, 32, 32).has_value()
                && gpu.topKSelect(gTv, gTi, gSmall, 32, 32).has_value(),
            "topKSelect single-group exec");
        const auto cSmallV = downloadFloats(cpu, cTv, 32);
        const auto gSmallV = downloadFloats(gpu, gTv, 32);
        std::vector<std::uint32_t> cSmallI(32), gSmallI(32);
        expect(cpu.download(cTi, std::as_writable_bytes(std::span(cSmallI))).has_value()
                && gpu.download(gTi, std::as_writable_bytes(std::span(gSmallI))).has_value(),
            "topKSelect single-group id download");
        for (std::size_t i = 0; i < 32; ++i) {
            expect(gSmallI[i] == cSmallI[i], "topKSelect single-group exact id parity");
            if (std::isnan(cSmallV[i]))
                expect(std::isnan(gSmallV[i]), "topKSelect single-group NaN parity");
            else
                expect(approx(gSmallV[i], cSmallV[i], 0.0F), "topKSelect single-group exact val parity");
        }

        // 3. Multi-group 2-stage topKSelect (count=4096, k in {20, 64, 256}).
        constexpr std::size_t bigN = 4096;
        std::vector<float> bigX(bigN);
        for (std::size_t i = 0; i < bigN; ++i)
            bigX[i] = std::sin(static_cast<float>(i) * 0.13F) * 4.0F + std::cos(static_cast<float>(i) * 0.031F) * 3.0F;
        bigX[123] = 9.5F;
        bigX[2345] = 9.5F;
        bigX[4095] = std::numeric_limits<float>::quiet_NaN();
        auto cBig = uploadFloats(cpu, bigX);
        auto gBig = uploadFloats(gpu, bigX);
        for (const std::size_t k : { std::size_t { 20 }, std::size_t { 64 }, std::size_t { 256 } }) {
            expect(cpu.topKSelect(cTv, cTi, cBig, bigN, k).has_value()
                    && gpu.topKSelect(gTv, gTi, gBig, bigN, k).has_value(),
                "topKSelect 2-stage exec");
            const auto cv = downloadFloats(cpu, cTv, k);
            const auto gv = downloadFloats(gpu, gTv, k);
            std::vector<std::uint32_t> ci(k), gi(k);
            expect(cpu.download(cTi, std::as_writable_bytes(std::span(ci))).has_value()
                    && gpu.download(gTi, std::as_writable_bytes(std::span(gi))).has_value(),
                "topKSelect 2-stage id download");
            for (std::size_t i = 0; i < k; ++i) {
                expect(gi[i] == ci[i] && approx(gv[i], cv[i], 0.0F), "topKSelect 2-stage exact parity");
            }
        }

        for (auto id : { cLogits, cSeen, cSmall, cBig, cTv, cTi })
            (void)cpu.free(id);
        for (auto id : { gLogits, gSeen, gSmall, gBig, gTv, gTi })
            (void)gpu.free(id);
    }

    // Stage 1: fused headRmsNormRope, kNormRopeKvStore (all 4 KV types), small-K Q5_K MoE, and CSR dedup MoE (REQ-008, REQ-019).
    {
        constexpr std::size_t fBatch = 3;
        constexpr std::size_t fQH = 4;
        constexpr std::size_t fKVH = 2;
        constexpr std::size_t fHD = 256;
        constexpr std::size_t fRope = 64;
        constexpr std::size_t fPos = 11;
        constexpr float fFreq = 10000000.0F;
        constexpr float fEps = 1e-6F;
        std::vector<float> qIn(fBatch * fQH * fHD), kIn(fBatch * fKVH * fHD), vIn(fBatch * fKVH * fHD), nw(fHD);
        for (std::size_t i = 0; i < qIn.size(); ++i)
            qIn[i] = 0.25F * std::sin(static_cast<float>(i) * 0.037F + 0.1F);
        for (std::size_t i = 0; i < kIn.size(); ++i) {
            kIn[i] = 0.25F * std::cos(static_cast<float>(i) * 0.043F - 0.2F);
            vIn[i] = 0.30F * std::sin(static_cast<float>(i) * 0.029F + 0.5F);
        }
        for (std::size_t i = 0; i < fHD; ++i)
            nw[i] = 0.8F + 0.3F * std::sin(static_cast<float>(i) * 0.11F);

        auto cQ = uploadFloats(cpu, qIn), cK = uploadFloats(cpu, kIn), cV = uploadFloats(cpu, vIn), cNW = uploadFloats(cpu, nw);
        auto cQOut = *cpu.allocate(qIn.size() * sizeof(float));
        auto gQ = uploadFloats(gpu, qIn), gK = uploadFloats(gpu, kIn), gV = uploadFloats(gpu, vIn), gNW = uploadFloats(gpu, nw);
        auto gQOut = *gpu.allocate(qIn.size() * sizeof(float));

        expect(cpu.headRmsNormRope(cQOut, cQ, cNW, fQH, fHD, fPos, fFreq, fRope, fBatch, fEps).has_value()
                && gpu.headRmsNormRope(gQOut, gQ, gNW, fQH, fHD, fPos, fFreq, fRope, fBatch, fEps).has_value(),
            "headRmsNormRope ok");
        checkParity(downloadFloats(gpu, gQOut, qIn.size()), downloadFloats(cpu, cQOut, qIn.size()), "headRmsNormRope parity");

        for (const auto kvType : { Compute::KvCacheType::F32, Compute::KvCacheType::F16, Compute::KvCacheType::Q8_0, Compute::KvCacheType::Q4_0 }) {
            const std::size_t rowBytes = Compute::kvCacheRowBytes(kvType, fKVH * fHD);
            const std::size_t cacheBytes = (fPos + fBatch) * rowBytes;
            std::vector<std::byte> zeros(cacheBytes, std::byte { 0 });
            auto cKC = *cpu.allocate(cacheBytes), cVC = *cpu.allocate(cacheBytes);
            auto gKC = *gpu.allocate(cacheBytes), gVC = *gpu.allocate(cacheBytes);
            expect(cpu.upload(cKC, zeros).has_value() && cpu.upload(cVC, zeros).has_value()
                    && gpu.upload(gKC, zeros).has_value() && gpu.upload(gVC, zeros).has_value(),
                "init kNormRopeKvStore caches");
            expect(cpu.kNormRopeKvStore(cKC, cVC, cK, cV, cNW, fKVH, fHD, fPos, fFreq, fRope, fBatch, fEps, kvType).has_value()
                    && gpu.kNormRopeKvStore(gKC, gVC, gK, gV, gNW, fKVH, fHD, fPos, fFreq, fRope, fBatch, fEps, kvType).has_value(),
                "kNormRopeKvStore ok");
            // Verify via attention readback across the stored rows (handles rounding parity cleanly).
            auto cAtt = *cpu.allocate(fBatch * fQH * fHD * sizeof(float));
            auto gAtt = *gpu.allocate(fBatch * fQH * fHD * sizeof(float));
            expect(cpu.gqaAttentionBatch(cAtt, cQOut, cKC, cVC, fQH, fKVH, fHD, fPos, fBatch, 1.0F / std::sqrt(static_cast<float>(fHD)), kvType).has_value()
                    && gpu.gqaAttentionBatch(gAtt, gQOut, gKC, gVC, fQH, fKVH, fHD, fPos, fBatch, 1.0F / std::sqrt(static_cast<float>(fHD)), kvType).has_value(),
                "kNormRopeKvStore attention readback ok");
            checkParity(downloadFloats(gpu, gAtt, fBatch * fQH * fHD), downloadFloats(cpu, cAtt, fBatch * fQH * fHD), "kNormRopeKvStore attn parity", kvType == Compute::KvCacheType::Q4_0 ? 5e-2F : 5e-3F);
            for (auto id : { cKC, cVC, cAtt })
                (void)cpu.free(id);
            for (auto id : { gKC, gVC, gAtt })
                (void)gpu.free(id);
        }
        for (auto id : { cQ, cK, cV, cNW, cQOut })
            (void)cpu.free(id);
        for (auto id : { gQ, gK, gV, gNW, gQOut })
            (void)gpu.free(id);

        // Small-K Q5_K half-warp (cols = 512, even rows) + CSR dedup small-batch MoE covering all 7 kernels
        // across cnt = 0, 1, 2, 3, 4, and 5 (multi-tile p += 4 wraparound) plus non-multiple-of-4 rows (67)
        // and multi-row-per-wave tiling (numExperts = 64, rows = 260, active = 16).
        constexpr std::size_t mRows = 64;
        constexpr std::size_t mCols = 512;
        constexpr std::size_t mExp = 4;
        constexpr std::size_t mBatch = 3;
        constexpr std::size_t mTopK = 4;
        constexpr std::size_t mActive = mBatch * mTopK;
        const std::vector<std::uint32_t> mIds { 0, 2, 1, 0, 2, 0, 1, 3, 2, 1, 0, 2 };
        std::vector<float> mX(mBatch * mCols);
        for (std::size_t i = 0; i < mX.size(); ++i)
            mX[i] = 0.15F * std::sin(static_cast<float>(i) * 0.031F + 0.2F);

        std::vector<Gguf::BlockQ5K> wQ5(mExp * mRows * (mCols / 256));
        for (std::size_t i = 0; i < wQ5.size(); ++i) {
            wQ5[i].d = 0x2E00U;
            wQ5[i].dmin = 0x2400U;
            for (std::size_t j = 0; j < 12; ++j)
                wQ5[i].scales[j] = static_cast<std::uint8_t>((i + j) % 15U + 1U);
            for (std::size_t j = 0; j < 32; ++j)
                wQ5[i].qh[j] = static_cast<std::uint8_t>((i * 5U + j) & 0xFFU);
            for (std::size_t j = 0; j < 128; ++j)
                wQ5[i].qs[j] = static_cast<std::uint8_t>((i * 11U + j * 3U) & 0xFFU);
        }
        auto cX = uploadFloats(cpu, mX), gX = uploadFloats(gpu, mX);
        auto cIds = *cpu.allocate(mActive * sizeof(std::uint32_t)), gIds = *gpu.allocate(mActive * sizeof(std::uint32_t));
        auto cOff = *cpu.allocate((mExp + 1) * sizeof(std::uint32_t)), gOff = *gpu.allocate((mExp + 1) * sizeof(std::uint32_t));
        auto cSlot = *cpu.allocate(mActive * sizeof(std::uint32_t)), gSlot = *gpu.allocate(mActive * sizeof(std::uint32_t));
        auto cW5 = *cpu.allocate(wQ5.size() * sizeof(Gguf::BlockQ5K)), gW5 = *gpu.allocate(wQ5.size() * sizeof(Gguf::BlockQ5K));
        auto cOut = *cpu.allocate(mActive * mRows * sizeof(float)), gOut = *gpu.allocate(mActive * mRows * sizeof(float));
        expect(cpu.upload(cIds, std::as_bytes(std::span(mIds))).has_value()
                && gpu.upload(gIds, std::as_bytes(std::span(mIds))).has_value()
                && cpu.upload(cW5, std::as_bytes(std::span(wQ5))).has_value()
                && gpu.upload(gW5, std::as_bytes(std::span(wQ5))).has_value(),
            "upload small-K Q5_K MoE buffers");
        expect(cpu.moeMatVec(cOut, cW5, Gguf::TensorType::Q5_K, cX, cIds, mRows, mCols, mActive, false, mTopK).has_value()
                && gpu.moeMatVec(gOut, gW5, Gguf::TensorType::Q5_K, gX, gIds, mRows, mCols, mActive, false, mTopK).has_value(),
            "small-K Q5_K moeMatVec ok");
        checkParity(downloadFloats(gpu, gOut, mActive * mRows), downloadFloats(cpu, cOut, mActive * mRows), "small-K Q5_K moeMatVec parity", 5e-3F);

        expect(cpu.moeBuildExpertSchedule(cOff, cSlot, cIds, mActive, mExp).has_value()
                && gpu.moeBuildExpertSchedule(gOff, gSlot, gIds, mActive, mExp).has_value(),
            "CSR dedup schedule ok");
        expect(cpu.moeGroupedMatMul(cOut, cW5, Gguf::TensorType::Q5_K, cX, cIds, cOff, cSlot, mRows, mCols, mExp, mActive, mTopK).has_value()
                && gpu.moeGroupedMatMul(gOut, gW5, Gguf::TensorType::Q5_K, gX, gIds, gOff, gSlot, mRows, mCols, mExp, mActive, mTopK).has_value(),
            "CSR dedup Q5_K matvec ok");
        checkParity(downloadFloats(gpu, gOut, mActive * mRows), downloadFloats(cpu, cOut, mActive * mRows), "CSR dedup Q5_K matvec parity", 5e-3F);
        expect(cpu.moeGroupedFusedSwiGlu(cOut, cW5, cW5, Gguf::TensorType::Q5_K, cX, cIds, cOff, cSlot, mRows, mCols, mExp, mActive, mTopK).has_value()
                && gpu.moeGroupedFusedSwiGlu(gOut, gW5, gW5, Gguf::TensorType::Q5_K, gX, gIds, gOff, gSlot, mRows, mCols, mExp, mActive, mTopK).has_value(),
            "CSR dedup Q5_K fused SwiGLU ok");
        checkParity(downloadFloats(gpu, gOut, mActive * mRows), downloadFloats(cpu, cOut, mActive * mRows), "CSR dedup Q5_K fused SwiGLU parity", 6e-2F);

        for (auto id : { cX, cIds, cOff, cSlot, cW5, cOut })
            (void)cpu.free(id);
        for (auto id : { gX, gIds, gOff, gSlot, gW5, gOut })
            (void)gpu.free(id);

        // Full 7-kernel CSR dedup parity: cnt = {0, 1, 2, 3, 4, 5}, odd rows = 67, and 64-expert rowsPerWg = 16 path.
        auto runDedupParityCase = [&](std::size_t dRows, std::size_t dCols, std::size_t dExp, const std::vector<std::uint32_t>& dIds, std::size_t dTopK, std::string_view tag) {
            const std::size_t dActive = dIds.size();
            const std::size_t dBatch = (dActive + dTopK - 1) / dTopK;
            const std::size_t dBlocks = dExp * dRows * (dCols / 256);
            std::vector<float> dX(dBatch * dCols);
            for (std::size_t i = 0; i < dX.size(); ++i)
                dX[i] = 0.08F * std::sin(static_cast<float>(i) * 0.037F + 0.1F);
            std::vector<float> dXs(dActive * dCols);
            for (std::size_t i = 0; i < dXs.size(); ++i)
                dXs[i] = 0.08F * std::cos(static_cast<float>(i) * 0.029F - 0.2F);

            std::vector<Gguf::BlockQ4K> dq4(dBlocks);
            std::vector<Gguf::BlockQ5K> dq5(dBlocks);
            std::vector<Gguf::BlockQ6K> dq6(dBlocks);
            std::vector<Gguf::BlockIQ4XS> diq4(dBlocks);
            for (std::size_t b = 0; b < dBlocks; ++b) {
                dq4[b].d = 0x2E00U;
                dq4[b].dmin = 0x2400U;
                dq5[b].d = 0x2E00U;
                dq5[b].dmin = 0x2400U;
                dq6[b].d = 0x2C00U;
                diq4[b].d = 0x2C00U;
                diq4[b].scalesH = static_cast<std::uint16_t>((b * 3U) & 0xFFFFU);
                for (std::size_t s = 0; s < 4; ++s)
                    diq4[b].scalesL[s] = static_cast<std::uint8_t>((b + s * 5U) & 0xFFU);
                for (std::size_t s = 0; s < 12; ++s) {
                    dq4[b].scales[s] = static_cast<std::uint8_t>((b + s) % 15U + 1U);
                    dq5[b].scales[s] = static_cast<std::uint8_t>((b + s * 2U) % 15U + 1U);
                }
                for (std::size_t s = 0; s < 16; ++s)
                    dq6[b].scales[s] = static_cast<std::int8_t>(static_cast<int>((b + s) % 9U) - 4);
                for (std::size_t q = 0; q < 32; ++q)
                    dq5[b].qh[q] = static_cast<std::uint8_t>((b * 7U + q * 3U) & 0xFFU);
                for (std::size_t q = 0; q < 64; ++q)
                    dq6[b].qh[q] = static_cast<std::uint8_t>((b * 11U + q * 5U) & 0xFFU);
                for (std::size_t q = 0; q < 128; ++q) {
                    dq4[b].qs[q] = static_cast<std::uint8_t>((b * 5U + q * 7U) & 0xFFU);
                    dq5[b].qs[q] = static_cast<std::uint8_t>((b * 9U + q * 3U) & 0xFFU);
                    dq6[b].ql[q] = static_cast<std::uint8_t>((b * 3U + q * 11U) & 0xFFU);
                    diq4[b].qs[q] = static_cast<std::uint8_t>((b * 13U + q * 5U) & 0xFFU);
                }
            }

            auto cdX = uploadFloats(cpu, dX), gdX = uploadFloats(gpu, dX);
            auto cdXs = uploadFloats(cpu, dXs), gdXs = uploadFloats(gpu, dXs);
            auto cdIds = *cpu.allocate(dActive * sizeof(std::uint32_t)), gdIds = *gpu.allocate(dActive * sizeof(std::uint32_t));
            auto cdOff = *cpu.allocate((dExp + 1) * sizeof(std::uint32_t)), gdOff = *gpu.allocate((dExp + 1) * sizeof(std::uint32_t));
            auto cdSlot = *cpu.allocate(dActive * sizeof(std::uint32_t)), gdSlot = *gpu.allocate(dActive * sizeof(std::uint32_t));
            auto cdOut = *cpu.allocate(dActive * dRows * sizeof(float)), gdOut = *gpu.allocate(dActive * dRows * sizeof(float));
            expect(cpu.upload(cdIds, std::as_bytes(std::span(dIds))).has_value()
                    && gpu.upload(gdIds, std::as_bytes(std::span(dIds))).has_value()
                    && cpu.moeBuildExpertSchedule(cdOff, cdSlot, cdIds, dActive, dExp).has_value()
                    && gpu.moeBuildExpertSchedule(gdOff, gdSlot, gdIds, dActive, dExp).has_value(),
                tag);

            auto checkMatVec = [&](Gguf::TensorType ty, std::span<const std::byte> bytes, std::size_t gs, std::string_view label) {
                auto cw = *cpu.allocate(bytes.size()), gw = *gpu.allocate(bytes.size());
                expect(cpu.upload(cw, bytes).has_value() && gpu.upload(gw, bytes).has_value(), label);
                expect(cpu.moeGroupedMatMul(cdOut, cw, ty, (gs == 1) ? cdXs : cdX, cdIds, cdOff, cdSlot, dRows, dCols, dExp, dActive, gs).has_value()
                        && gpu.moeGroupedMatMul(gdOut, gw, ty, (gs == 1) ? gdXs : gdX, gdIds, gdOff, gdSlot, dRows, dCols, dExp, dActive, gs).has_value(),
                    label);
                checkParity(downloadFloats(gpu, gdOut, dActive * dRows), downloadFloats(cpu, cdOut, dActive * dRows), label, 5e-3F);
                (void)cpu.free(cw);
                (void)gpu.free(gw);
            };
            auto checkSwiGlu = [&](Gguf::TensorType ty, std::span<const std::byte> bytes, std::string_view label) {
                auto cw = *cpu.allocate(bytes.size()), gw = *gpu.allocate(bytes.size());
                expect(cpu.upload(cw, bytes).has_value() && gpu.upload(gw, bytes).has_value(), label);
                expect(cpu.moeGroupedFusedSwiGlu(cdOut, cw, cw, ty, cdX, cdIds, cdOff, cdSlot, dRows, dCols, dExp, dActive, dTopK).has_value()
                        && gpu.moeGroupedFusedSwiGlu(gdOut, gw, gw, ty, gdX, gdIds, gdOff, gdSlot, dRows, dCols, dExp, dActive, dTopK).has_value(),
                    label);
                const auto got = downloadFloats(gpu, gdOut, dActive * dRows);
                const auto ref = downloadFloats(cpu, cdOut, dActive * dRows);
                float maxRef = 1.0F;
                for (float v : ref)
                    maxRef = std::max(maxRef, std::abs(v));
                checkParity(got, ref, label, std::max(6e-2F, 1e-4F * maxRef));
                (void)cpu.free(cw);
                (void)gpu.free(gw);
            };

            const std::string pfx(tag);
            checkMatVec(Gguf::TensorType::Q4_K, std::as_bytes(std::span(dq4)), 1, pfx + " dedup Q4_K matvec");
            checkMatVec(Gguf::TensorType::Q5_K, std::as_bytes(std::span(dq5)), dTopK, pfx + " dedup Q5_K matvec");
            checkMatVec(Gguf::TensorType::Q6_K, std::as_bytes(std::span(dq6)), 1, pfx + " dedup Q6_K matvec");
            checkMatVec(Gguf::TensorType::IQ4_XS, std::as_bytes(std::span(diq4)), 1, pfx + " dedup IQ4_XS matvec");
            checkSwiGlu(Gguf::TensorType::Q4_K, std::as_bytes(std::span(dq4)), pfx + " dedup Q4_K swiglu");
            checkSwiGlu(Gguf::TensorType::Q5_K, std::as_bytes(std::span(dq5)), pfx + " dedup Q5_K swiglu");
            checkSwiGlu(Gguf::TensorType::IQ4_XS, std::as_bytes(std::span(diq4)), pfx + " dedup IQ4_XS swiglu");

            for (auto id : { cdX, cdXs, cdIds, cdOff, cdSlot, cdOut })
                (void)cpu.free(id);
            for (auto id : { gdX, gdXs, gdIds, gdOff, gdSlot, gdOut })
                (void)gpu.free(id);
        };

        // Counts per expert: e0=0, e1=1, e2=2, e3=3, e4=4, e5=5 (15 active slots, odd rows=67).
        runDedupParityCase(67, 256, 6, { 1, 2, 3, 4, 5, 2, 3, 4, 5, 3, 4, 5, 4, 5, 5 }, 3, "odd67");
        // Multi-row-per-wave tiling path (numExperts=64, rows=260, active=16 -> rowsPerWg=16).
        runDedupParityCase(260, 256, 64, { 0, 1, 5, 5, 9, 9, 9, 17, 17, 17, 17, 42, 42, 42, 42, 42 }, 4, "exp64r260");

        // Stage 2: mtpConcatHc parity (batch = 1 and batch = 4, hcCount = 4, hiddenDim = 64) (REQ-008, REQ-019).
        for (const std::size_t mB : { std::size_t { 1 }, std::size_t { 4 } }) {
            constexpr std::size_t mHc = 4;
            constexpr std::size_t mH = 64;
            std::vector<float> eIn(mB * mH);
            std::vector<float> hIn(mB * mHc * mH);
            for (std::size_t i = 0; i < eIn.size(); ++i)
                eIn[i] = 0.25F * std::cos(static_cast<float>(i) * 0.13F);
            for (std::size_t i = 0; i < hIn.size(); ++i)
                hIn[i] = 0.5F * std::sin(static_cast<float>(i) * 0.07F + 0.3F);
            auto ce = uploadFloats(cpu, eIn), ch = uploadFloats(cpu, hIn);
            auto cd = *cpu.allocate(mB * mHc * 2 * mH * sizeof(float));
            auto ge = uploadFloats(gpu, eIn), gh = uploadFloats(gpu, hIn);
            auto gd = *gpu.allocate(mB * mHc * 2 * mH * sizeof(float));
            expect(cpu.mtpConcatHc(cd, ce, ch, mHc, mH, mB).has_value()
                    && gpu.mtpConcatHc(gd, ge, gh, mHc, mH, mB).has_value(),
                "mtpConcatHc ok");
            checkParity(downloadFloats(gpu, gd, mB * mHc * 2 * mH), downloadFloats(cpu, cd, mB * mHc * 2 * mH), "mtpConcatHc parity", 1e-6F);
            for (auto id : { ce, ch, cd })
                (void)cpu.free(id);
            for (auto id : { ge, gh, gd })
                (void)gpu.free(id);
        }

        // Stage 3: QSA pooling, exact radix top-K selection, and sparse GQA decode/batch parity (all 4 KV types, REQ-008, REQ-019).
        {
            constexpr std::size_t qIdxDim = 128;
            constexpr std::size_t qIdxHeads = 4;
            constexpr std::size_t qCr = 4;
            constexpr std::size_t qTopK = 16; // 4 pools
            constexpr std::size_t qTopPools = qTopK / qCr;
            constexpr std::size_t qMaxSel = qTopPools * qCr + (qCr - 1);
            constexpr std::size_t qSeq1 = 22; // 5 pools + 2 tail (multi-chunk across boundary!)
            constexpr std::size_t qBatch2 = 10; // total 32 -> 8 pools + 0 tail
            constexpr std::size_t qMaxPools = (qSeq1 + qBatch2) / qCr;
            constexpr std::size_t qQHeads = 8;
            constexpr std::size_t qKVHeads = 2;
            constexpr std::size_t qHD = 256;
            constexpr float qEps = 1e-6F;
            constexpr float qFreq = 10000000.0F;
            constexpr std::size_t qRope = 64;

            std::vector<float> kRaw1(qSeq1 * qIdxDim), kRaw2(qBatch2 * qIdxDim), kNorm(qIdxDim);
            for (std::size_t i = 0; i < kRaw1.size(); ++i)
                kRaw1[i] = 0.25F * std::sin(static_cast<float>(i) * 0.041F + 0.1F);
            for (std::size_t i = 0; i < kRaw2.size(); ++i)
                kRaw2[i] = 0.25F * std::cos(static_cast<float>(i) * 0.053F + 0.2F);
            for (std::size_t i = 0; i < kNorm.size(); ++i)
                kNorm[i] = 0.8F + 0.01F * static_cast<float>(i % 17);

            auto cPool = *cpu.allocate(qMaxPools * qIdxDim * sizeof(std::uint16_t));
            auto gPool = *gpu.allocate(qMaxPools * qIdxDim * sizeof(std::uint16_t));
            auto cRing = *cpu.allocate(16 * qIdxDim * sizeof(float));
            auto gRing = *gpu.allocate(16 * qIdxDim * sizeof(float));
            auto cK1 = uploadFloats(cpu, kRaw1), gK1 = uploadFloats(gpu, kRaw1);
            auto cK2 = uploadFloats(cpu, kRaw2), gK2 = uploadFloats(gpu, kRaw2);
            auto cKN = uploadFloats(cpu, kNorm), gKN = uploadFloats(gpu, kNorm);
            expect(cpu.qsaAppendAndPoolKeys(cPool, cRing, cK1, cKN, 0, qSeq1, qIdxDim, qCr, 0, qFreq, qRope, qEps).has_value()
                    && gpu.qsaAppendAndPoolKeys(gPool, gRing, gK1, gKN, 0, qSeq1, qIdxDim, qCr, 0, qFreq, qRope, qEps).has_value()
                    && cpu.qsaAppendAndPoolKeys(cPool, cRing, cK2, cKN, qSeq1, qBatch2, qIdxDim, qCr, 0, qFreq, qRope, qEps).has_value()
                    && gpu.qsaAppendAndPoolKeys(gPool, gRing, gK2, gKN, qSeq1, qBatch2, qIdxDim, qCr, 0, qFreq, qRope, qEps).has_value(),
                "qsaAppendAndPoolKeys multi-chunk ok");

            std::vector<std::uint16_t> cPoolH(qMaxPools * qIdxDim), gPoolH(qMaxPools * qIdxDim);
            expect(cpu.download(cPool, std::as_writable_bytes(std::span(cPoolH))).has_value()
                    && gpu.download(gPool, std::as_writable_bytes(std::span(gPoolH))).has_value(),
                "download QSA pooled cache");
            std::vector<float> cPoolF(cPoolH.size()), gPoolF(gPoolH.size());
            for (std::size_t i = 0; i < cPoolH.size(); ++i) {
                cPoolF[i] = Gguf::fp16ToFloat32(cPoolH[i]);
                gPoolF[i] = Gguf::fp16ToFloat32(gPoolH[i]);
            }
            checkParity(gPoolF, cPoolF, "qsaAppendAndPoolKeys pool F16 parity", 5e-3F);

            constexpr std::size_t selBatch = 8;
            const std::size_t selPosStart = 24;
            std::vector<float> idxQ(selBatch * qIdxHeads * qIdxDim);
            for (std::size_t i = 0; i < idxQ.size(); ++i)
                idxQ[i] = 0.2F * std::sin(static_cast<float>(i) * 0.029F - 0.1F);
            auto cIQ = uploadFloats(cpu, idxQ), gIQ = uploadFloats(gpu, idxQ);
            auto cSelIdx = *cpu.allocate(selBatch * qMaxSel * sizeof(std::uint32_t));
            auto gSelIdx = *gpu.allocate(selBatch * qMaxSel * sizeof(std::uint32_t));
            auto cSelCnt = *cpu.allocate(selBatch * sizeof(std::uint32_t));
            auto gSelCnt = *gpu.allocate(selBatch * sizeof(std::uint32_t));
            expect(cpu.qsaScoreAndSelectTopK(cSelIdx, cSelCnt, cIQ, cPool, selPosStart, selBatch, qIdxHeads, qIdxDim, qCr, qTopK).has_value()
                    && gpu.qsaScoreAndSelectTopK(gSelIdx, gSelCnt, gIQ, gPool, selPosStart, selBatch, qIdxHeads, qIdxDim, qCr, qTopK).has_value(),
                "qsaScoreAndSelectTopK ok");
            std::vector<std::uint32_t> cCnt(selBatch), gCnt(selBatch), cIdx(selBatch * qMaxSel), gIdx(selBatch * qMaxSel);
            expect(cpu.download(cSelCnt, std::as_writable_bytes(std::span(cCnt))).has_value()
                    && gpu.download(gSelCnt, std::as_writable_bytes(std::span(gCnt))).has_value()
                    && cpu.download(cSelIdx, std::as_writable_bytes(std::span(cIdx))).has_value()
                    && gpu.download(gSelIdx, std::as_writable_bytes(std::span(gIdx))).has_value(),
                "download QSA top-K selection");
            for (std::size_t t = 0; t < selBatch; ++t) {
                expect(cCnt[t] == gCnt[t], "QSA selected count parity");
                for (std::size_t i = 0; i < cCnt[t]; ++i)
                    expect(cIdx[t * qMaxSel + i] == gIdx[t * qMaxSel + i], "QSA selected index bit-for-bit parity");
            }

            std::vector<float> qAttIn(selBatch * qQHeads * qHD);
            std::vector<float> kAttIn((qSeq1 + qBatch2) * qKVHeads * qHD);
            std::vector<float> vAttIn((qSeq1 + qBatch2) * qKVHeads * qHD);
            for (std::size_t i = 0; i < qAttIn.size(); ++i)
                qAttIn[i] = 0.1F * std::sin(static_cast<float>(i) * 0.017F);
            for (std::size_t i = 0; i < kAttIn.size(); ++i) {
                kAttIn[i] = 0.15F * std::cos(static_cast<float>(i) * 0.019F);
                vAttIn[i] = 0.15F * std::sin(static_cast<float>(i) * 0.023F + 0.4F);
            }
            auto cQA = uploadFloats(cpu, qAttIn), gQA = uploadFloats(gpu, qAttIn);
            auto cKA = uploadFloats(cpu, kAttIn), gKA = uploadFloats(gpu, kAttIn);
            auto cVA = uploadFloats(cpu, vAttIn), gVA = uploadFloats(gpu, vAttIn);
            const float attScale = 1.0F / std::sqrt(static_cast<float>(qHD));
            for (const auto kvType : { Compute::KvCacheType::F32, Compute::KvCacheType::F16, Compute::KvCacheType::Q8_0, Compute::KvCacheType::Q4_0 }) {
                const std::size_t rowBytes = Compute::kvCacheRowBytes(kvType, qKVHeads * qHD);
                auto cKC = *cpu.allocate((qSeq1 + qBatch2) * rowBytes), cVC = *cpu.allocate((qSeq1 + qBatch2) * rowBytes);
                auto gKC = *gpu.allocate((qSeq1 + qBatch2) * rowBytes), gVC = *gpu.allocate((qSeq1 + qBatch2) * rowBytes);
                auto cOB = *cpu.allocate(selBatch * qQHeads * qHD * sizeof(float)), gOB = *gpu.allocate(selBatch * qQHeads * qHD * sizeof(float));
                auto cOS = *cpu.allocate(qQHeads * qHD * sizeof(float)), gOS = *gpu.allocate(qQHeads * qHD * sizeof(float));
                expect(cpu.kvCacheAppendBatch(cKC, cVC, cKA, cVA, 0, qKVHeads * qHD, qSeq1 + qBatch2, kvType).has_value()
                        && gpu.kvCacheAppendBatch(gKC, gVC, gKA, gVA, 0, qKVHeads * qHD, qSeq1 + qBatch2, kvType).has_value(),
                    "QSA init KV caches");
                expect(cpu.gqaAttentionBatchSparse(cOB, cQA, cKC, cVC, cSelIdx, cSelCnt, qMaxSel, qQHeads, qKVHeads, qHD, selBatch, attScale, kvType).has_value()
                        && gpu.gqaAttentionBatchSparse(gOB, gQA, gKC, gVC, gSelIdx, gSelCnt, qMaxSel, qQHeads, qKVHeads, qHD, selBatch, attScale, kvType).has_value(),
                    "gqaAttentionBatchSparse ok");
                checkParity(downloadFloats(gpu, gOB, selBatch * qQHeads * qHD), downloadFloats(cpu, cOB, selBatch * qQHeads * qHD), "gqaAttentionBatchSparse parity", kvType == Compute::KvCacheType::Q4_0 ? 5e-2F : 5e-3F);
                expect(cpu.gqaAttentionSparse(cOS, cQA, cKC, cVC, cSelIdx, cSelCnt, qQHeads, qKVHeads, qHD, qMaxSel, attScale, kvType).has_value()
                        && gpu.gqaAttentionSparse(gOS, gQA, gKC, gVC, gSelIdx, gSelCnt, qQHeads, qKVHeads, qHD, qMaxSel, attScale, kvType).has_value(),
                    "gqaAttentionSparse ok");
                checkParity(downloadFloats(gpu, gOS, qQHeads * qHD), downloadFloats(cpu, cOS, qQHeads * qHD), "gqaAttentionSparse parity", kvType == Compute::KvCacheType::Q4_0 ? 5e-2F : 5e-3F);
                for (auto id : { cKC, cVC, cOB, cOS })
                    (void)cpu.free(id);
                for (auto id : { gKC, gVC, gOB, gOS })
                    (void)gpu.free(id);
            }
            for (auto id : { cPool, cRing, cK1, cK2, cKN, cIQ, cSelIdx, cSelCnt, cQA, cKA, cVA })
                (void)cpu.free(id);
            for (auto id : { gPool, gRing, gK1, gK2, gKN, gIQ, gSelIdx, gSelCnt, gQA, gKA, gVA })
                (void)gpu.free(id);
        }

        // Optimization B: QSA Wave32 decode (batch=1), multi-tile WMMA prefill (batch=40, maxPools=72,
        // causal skip), and groupSize=8 (n_waves=8) shared-LDS gqaAttentionBatchSparse parity.
        {
            constexpr std::size_t bIdxDim = 128;
            constexpr std::size_t bIdxHeads = 4;
            constexpr std::size_t bCr = 4;
            constexpr std::size_t bTopK = 32;
            constexpr std::size_t bTopPools = bTopK / bCr;
            constexpr std::size_t bMaxSel = bTopPools * bCr + (bCr - 1);
            constexpr std::size_t bSeq = 288; // 72 pools
            constexpr std::size_t bMaxPools = bSeq / bCr;
            constexpr std::size_t bQHeads = 8;
            constexpr std::size_t bKVHeads = 1;
            constexpr std::size_t bHD = 256;

            std::vector<float> bPoolF(bMaxPools * bIdxDim);
            std::vector<std::uint16_t> bPoolH(bPoolF.size());
            for (std::size_t i = 0; i < bPoolF.size(); ++i) {
                bPoolF[i] = 0.2F * std::sin(static_cast<float>(i) * 0.031F + 0.13F);
                bPoolH[i] = Gguf::float32ToFp16(bPoolF[i]);
            }
            auto cBPool = *cpu.allocate(bPoolH.size() * sizeof(std::uint16_t));
            auto gBPool = *gpu.allocate(bPoolH.size() * sizeof(std::uint16_t));
            expect(cpu.upload(cBPool, std::as_bytes(std::span(bPoolH))).has_value()
                    && gpu.upload(gBPool, std::as_bytes(std::span(bPoolH))).has_value(),
                "upload QSA Opt-B pooled cache");

            // 1) batch = 1 (exercises herald_amd_gfx1200_qsa_score_pools_wave32)
            std::vector<float> bQ1(bIdxHeads * bIdxDim);
            for (std::size_t i = 0; i < bQ1.size(); ++i)
                bQ1[i] = 0.25F * std::cos(static_cast<float>(i) * 0.047F - 0.2F);
            auto cBQ1 = uploadFloats(cpu, bQ1), gBQ1 = uploadFloats(gpu, bQ1);
            auto cBI1 = *cpu.allocate(bMaxSel * sizeof(std::uint32_t)), gBI1 = *gpu.allocate(bMaxSel * sizeof(std::uint32_t));
            auto cBC1 = *cpu.allocate(sizeof(std::uint32_t)), gBC1 = *gpu.allocate(sizeof(std::uint32_t));
            expect(cpu.qsaScoreAndSelectTopK(cBI1, cBC1, cBQ1, cBPool, 127, 1, bIdxHeads, bIdxDim, bCr, bTopK).has_value()
                    && gpu.qsaScoreAndSelectTopK(gBI1, gBC1, gBQ1, gBPool, 127, 1, bIdxHeads, bIdxDim, bCr, bTopK).has_value(),
                "QSA Wave32 batch=1 ok");
            std::vector<std::uint32_t> cC1(1), gC1(1), cI1(bMaxSel), gI1(bMaxSel);
            expect(cpu.download(cBC1, std::as_writable_bytes(std::span(cC1))).has_value()
                    && gpu.download(gBC1, std::as_writable_bytes(std::span(gC1))).has_value()
                    && cpu.download(cBI1, std::as_writable_bytes(std::span(cI1))).has_value()
                    && gpu.download(gBI1, std::as_writable_bytes(std::span(gI1))).has_value(),
                "download QSA Wave32 batch=1");
            expect(cC1[0] == gC1[0], "QSA Wave32 batch=1 count parity");
            for (std::size_t i = 0; i < cC1[0]; ++i)
                expect(cI1[i] == gI1[i], "QSA Wave32 batch=1 index parity");

            // 2) batch = 40, posStart = 248 (maxPools = 72, multi-tile BT=32+8, BP=64+8, causal skip)
            constexpr std::size_t bBatch = 40;
            constexpr std::size_t bPosStart = 248;
            std::vector<float> bQ40(bBatch * bIdxHeads * bIdxDim);
            for (std::size_t i = 0; i < bQ40.size(); ++i)
                bQ40[i] = 0.22F * std::sin(static_cast<float>(i) * 0.019F + 0.37F);
            auto cBQ40 = uploadFloats(cpu, bQ40), gBQ40 = uploadFloats(gpu, bQ40);
            auto cBI40 = *cpu.allocate(bBatch * bMaxSel * sizeof(std::uint32_t)), gBI40 = *gpu.allocate(bBatch * bMaxSel * sizeof(std::uint32_t));
            auto cBC40 = *cpu.allocate(bBatch * sizeof(std::uint32_t)), gBC40 = *gpu.allocate(bBatch * sizeof(std::uint32_t));
            expect(cpu.qsaScoreAndSelectTopK(cBI40, cBC40, cBQ40, cBPool, bPosStart, bBatch, bIdxHeads, bIdxDim, bCr, bTopK).has_value()
                    && gpu.qsaScoreAndSelectTopK(gBI40, gBC40, gBQ40, gBPool, bPosStart, bBatch, bIdxHeads, bIdxDim, bCr, bTopK).has_value(),
                "QSA WMMA batch=40 ok");
            std::vector<std::uint32_t> cC40(bBatch), gC40(bBatch), cI40(bBatch * bMaxSel), gI40(bBatch * bMaxSel);
            expect(cpu.download(cBC40, std::as_writable_bytes(std::span(cC40))).has_value()
                    && gpu.download(gBC40, std::as_writable_bytes(std::span(gC40))).has_value()
                    && cpu.download(cBI40, std::as_writable_bytes(std::span(cI40))).has_value()
                    && gpu.download(gBI40, std::as_writable_bytes(std::span(gI40))).has_value(),
                "download QSA WMMA batch=40");
            for (std::size_t t = 0; t < bBatch; ++t) {
                expect(cC40[t] == gC40[t], "QSA WMMA batch=40 count parity");
                for (std::size_t i = 0; i < cC40[t]; ++i)
                    expect(cI40[t * bMaxSel + i] == gI40[t * bMaxSel + i], "QSA WMMA batch=40 index parity");
            }

            // 3) groupSize = 8 (n_waves = 8 shared-LDS path in gqaAttentionBatchSparse) on F32 and Q4_0
            constexpr std::size_t bABatch = 4;
            std::vector<float> bQA(bABatch * bQHeads * bHD);
            std::vector<float> bKA(bSeq * bKVHeads * bHD);
            std::vector<float> bVA(bSeq * bKVHeads * bHD);
            for (std::size_t i = 0; i < bQA.size(); ++i)
                bQA[i] = 0.1F * std::sin(static_cast<float>(i) * 0.013F);
            for (std::size_t i = 0; i < bKA.size(); ++i) {
                bKA[i] = 0.15F * std::cos(static_cast<float>(i) * 0.017F);
                bVA[i] = 0.15F * std::sin(static_cast<float>(i) * 0.021F + 0.3F);
            }
            auto cBQA = uploadFloats(cpu, bQA), gBQA = uploadFloats(gpu, bQA);
            auto cBKA = uploadFloats(cpu, bKA), gBKA = uploadFloats(gpu, bKA);
            auto cBVA = uploadFloats(cpu, bVA), gBVA = uploadFloats(gpu, bVA);
            const float bScale = 1.0F / std::sqrt(static_cast<float>(bHD));
            for (const auto kvType : { Compute::KvCacheType::F32, Compute::KvCacheType::Q4_0 }) {
                const std::size_t rb = Compute::kvCacheRowBytes(kvType, bKVHeads * bHD);
                auto cKC = *cpu.allocate(bSeq * rb), cVC = *cpu.allocate(bSeq * rb);
                auto gKC = *gpu.allocate(bSeq * rb), gVC = *gpu.allocate(bSeq * rb);
                auto cOB = *cpu.allocate(bABatch * bQHeads * bHD * sizeof(float)), gOB = *gpu.allocate(bABatch * bQHeads * bHD * sizeof(float));
                expect(cpu.kvCacheAppendBatch(cKC, cVC, cBKA, cBVA, 0, bKVHeads * bHD, bSeq, kvType).has_value()
                        && gpu.kvCacheAppendBatch(gKC, gVC, gBKA, gBVA, 0, bKVHeads * bHD, bSeq, kvType).has_value()
                        && cpu.gqaAttentionBatchSparse(cOB, cBQA, cKC, cVC, cBI40, cBC40, bMaxSel, bQHeads, bKVHeads, bHD, bABatch, bScale, kvType).has_value()
                        && gpu.gqaAttentionBatchSparse(gOB, gBQA, gKC, gVC, gBI40, gBC40, bMaxSel, bQHeads, bKVHeads, bHD, bABatch, bScale, kvType).has_value(),
                    "QSA groupSize=8 gqaAttentionBatchSparse ok");
                checkParity(downloadFloats(gpu, gOB, bABatch * bQHeads * bHD), downloadFloats(cpu, cOB, bABatch * bQHeads * bHD), "QSA groupSize=8 gqaAttentionBatchSparse parity", kvType == Compute::KvCacheType::Q4_0 ? 5e-2F : 5e-3F);
                for (auto id : { cKC, cVC, cOB })
                    (void)cpu.free(id);
                for (auto id : { gKC, gVC, gOB })
                    (void)gpu.free(id);
            }

            for (auto id : { cBPool, cBQ1, cBI1, cBC1, cBQ40, cBI40, cBC40, cBQA, cBKA, cBVA })
                (void)cpu.free(id);
            for (auto id : { gBPool, gBQ1, gBI1, gBC1, gBQ40, gBI40, gBC40, gBQA, gBKA, gBVA })
                (void)gpu.free(id);
        }

        // Optimization C: matMatQ80 small-batch RDNA 4 override (B = 2, 4, 8, 12) + pinned upload/download round-trip.
        {
            constexpr std::size_t qRows = 67;
            constexpr std::size_t qCols = 256;
            constexpr std::size_t qMaxB = 12;
            const std::size_t qBlocks = qRows * (qCols / 32);
            std::vector<Gguf::BlockQ80> qW(qBlocks);
            for (std::size_t b = 0; b < qBlocks; ++b) {
                qW[b].d = 0x2C00U;
                for (std::size_t j = 0; j < 32; ++j)
                    qW[b].qs[j] = static_cast<std::int8_t>(static_cast<int>((b * 7U + j * 13U) % 63U) - 31);
            }
            std::vector<float> qX(qMaxB * qCols);
            for (std::size_t i = 0; i < qX.size(); ++i)
                qX[i] = 0.05F * std::sin(static_cast<float>(i) * 0.023F + 0.17F);
            auto cQW = *cpu.allocate(qW.size() * sizeof(Gguf::BlockQ80));
            auto gQW = *gpu.allocate(qW.size() * sizeof(Gguf::BlockQ80));
            auto cQX = uploadFloats(cpu, qX), gQX = uploadFloats(gpu, qX);
            auto cQO = *cpu.allocate(qMaxB * qRows * sizeof(float));
            auto gQO = *gpu.allocate(qMaxB * qRows * sizeof(float));
            expect(cpu.upload(cQW, std::as_bytes(std::span(qW))).has_value()
                    && gpu.upload(gQW, std::as_bytes(std::span(qW))).has_value(),
                "upload Opt-C Q8_0 weights");
            for (const std::size_t qb : { std::size_t { 2 }, std::size_t { 4 }, std::size_t { 8 }, std::size_t { 12 } }) {
                expect(cpu.matMatQ80(cQO, cQW, cQX, qRows, qCols, qb).has_value()
                        && gpu.matMatQ80(gQO, gQW, gQX, qRows, qCols, qb).has_value(),
                    "Opt-C matMatQ80 ok");
                checkParity(downloadFloats(gpu, gQO, qb * qRows), downloadFloats(cpu, cQO, qb * qRows), "Opt-C matMatQ80 parity", 5e-3F);
            }
            for (auto id : { cQW, cQX, cQO })
                (void)cpu.free(id);
            for (auto id : { gQW, gQX, gQO })
                (void)gpu.free(id);

            // Pinned staging round-trip (64 B, 8 KiB, 4 MiB) + non-zero offset check.
            for (const std::size_t nBytes : { std::size_t { 64 }, std::size_t { 8192 }, std::size_t { 4ULL * 1024ULL * 1024ULL } }) {
                std::vector<std::byte> srcBytes(nBytes), dstBytes(nBytes, std::byte { 0 });
                for (std::size_t i = 0; i < nBytes; ++i)
                    srcBytes[i] = static_cast<std::byte>((i * 37U + 13U) & 0xFFU);
                auto devBuf = *gpu.allocate(nBytes + 64);
                expect(gpu.upload(devBuf, srcBytes, 64).has_value()
                        && gpu.download(devBuf, dstBytes, 64).has_value(),
                    "pinned staging upload/download ok");
                expect(dstBytes == srcBytes, "pinned staging byte-for-byte parity");
                (void)gpu.free(devBuf);
            }
        }
    }

    expect(gpu.liveBufferCount() == 0, "no leaked OpenCL buffers");
}

/// @brief Verifies simultaneous dual-GPU initialization and basic compute parity when >= 2 GPUs exist (`REQ-008`, `OCL-001`, `OCL-003`).
/// @throws None (aborts via `expect` on assertion failure).
void testMultiDeviceIfAvailable()
{
    const std::size_t count = OpenCL::OpenCLBackend::enumerateDeviceCount();
    if (count < 2)
        return;

    auto dev0Res = OpenCL::OpenCLBackend::create(OpenCL::DeviceSelection { .deviceIndex = 0 });
    auto dev1Res = OpenCL::OpenCLBackend::create(OpenCL::DeviceSelection { .deviceIndex = 1 });
    expect(dev0Res.has_value() && dev1Res.has_value(), "open two concurrent OpenCL devices");
    auto& dev0 = **dev0Res;
    auto& dev1 = **dev1Res;

    const std::vector<float> a { 1.0F, 2.0F, 3.0F, 4.0F };
    const std::vector<float> b { 10.0F, 20.0F, 30.0F, 40.0F };
    auto ga = uploadFloats(dev1, a);
    auto gb = uploadFloats(dev1, b);
    auto gd = *dev1.allocate(a.size() * sizeof(float));
    expect(dev1.add(gd, ga, gb, a.size()).has_value(), "device 1 add ok");
    const auto got = downloadFloats(dev1, gd, a.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        expect(approx(got[i], a[i] + b[i]), "device 1 add parity");
    (void)dev1.free(ga);
    (void)dev1.free(gb);
    (void)dev1.free(gd);
    expect(dev0.liveBufferCount() == 0 && dev1.liveBufferCount() == 0, "no leaked buffers across dual OpenCL devices");
}

} // namespace

/// @brief Entry point for standalone `lib/opencl` tests (`REQ-007`..`REQ-011`).
/// @return `EXIT_SUCCESS` when all assertions pass.
/// @throws None (aborts via `expect` on assertion failure).
int main()
{
    testOfflineLoaderAndKernelSource();
    testLiveOracleParityIfAvailable(Compute::KernelProfile::Generic);
    testLiveOracleParityIfAvailable(Compute::KernelProfile::Auto);
    testMultiDeviceIfAvailable();
    std::cout << "opencl_tests PASSED\n";
    return EXIT_SUCCESS;
}
