// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-003, COMP-005.
#include "x86_64/generic/qwen/qwen35/X8664Qwen35Kernels.hpp"

#include "generic/qwen/qwen35/Qwen35Kernels.hpp"

#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h> // System V AMD64 ABI mandatory SSE2 baseline.
#define HERALD_HAVE_X86_64_SSE2 1
#else
#define HERALD_HAVE_X86_64_SSE2 0
#endif

namespace Compute::Kernels::X8664::Qwen35 {

#if HERALD_HAVE_X86_64_SSE2

namespace {

    /// @brief Context passed to per-head Gated DeltaNet worker slices.
    struct DeltaNetCtx {
        float* out; ///< Output batch buffer.
        float* state; ///< Recurrent state buffer.
        float* snap0; ///< Optional snapshot after token 0.
        float* snap1; ///< Optional snapshot after token 1.
        float* snap2; ///< Optional snapshot after token 2.
        const float* q; ///< Query buffer.
        const float* k; ///< Key buffer.
        const float* v; ///< Value buffer.
        const float* decay; ///< Decay buffer.
        const float* beta; ///< Beta buffer.
        std::size_t numHeads; ///< Head count.
        std::size_t headDim; ///< Per-head state dimension.
        std::size_t batch; ///< Token batch size.
    };

    /// @brief Updates one recurrent head for one token step using SSE2 (column-vectorized over `j`).
    /// @details Matches the exact `s[i * d + j]` layout of `Compute::CpuBackend` / OpenCL Gated DeltaNet.
    /// @param[in,out] hs Head state matrix `[d, d]` indexed as `hs[i * d + j]`.
    /// @param[out] oh Head output vector `[d]`.
    /// @param[in] qh Head query vector `[d]`.
    /// @param[in] kh Head key vector `[d]`.
    /// @param[in] vh Head value vector `[d]`.
    /// @param[in] g Decay factor.
    /// @param[in] b Learning rate beta.
    /// @param[in] d State dimension.
    /// @throws None (noexcept).
    void runHeadStepSse2(float* hs, float* oh, const float* qh, const float* kh, const float* vh, float g, float b, std::size_t d) noexcept
    {
        const __m128 gV = _mm_set1_ps(g);
        const __m128 bV = _mm_set1_ps(b);
        std::size_t j = 0;
        for (; j + 4 <= d; j += 4) {
            __m128 predV = _mm_setzero_ps();
            for (std::size_t i = 0; i < d; ++i) {
                const __m128 kgV = _mm_set1_ps(kh[i] * g);
                const __m128 sV = _mm_loadu_ps(hs + i * d + j);
                predV = _mm_add_ps(predV, _mm_mul_ps(sV, kgV));
            }
            const __m128 vV = _mm_loadu_ps(vh + j);
            const __m128 bErrV = _mm_mul_ps(bV, _mm_sub_ps(vV, predV));
            __m128 outV = _mm_setzero_ps();
            for (std::size_t i = 0; i < d; ++i) {
                float* sPtr = hs + i * d + j;
                const __m128 kV = _mm_set1_ps(kh[i]);
                const __m128 qV = _mm_set1_ps(qh[i]);
                const __m128 sNew = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(sPtr), gV), _mm_mul_ps(bErrV, kV));
                _mm_storeu_ps(sPtr, sNew);
                outV = _mm_add_ps(outV, _mm_mul_ps(sNew, qV));
            }
            _mm_storeu_ps(oh + j, outV);
        }
        for (; j < d; ++j) {
            float pred = 0.0F;
            for (std::size_t i = 0; i < d; ++i)
                pred += (hs[i * d + j] * g) * kh[i];
            const float bErr = b * (vh[j] - pred);
            float acc = 0.0F;
            for (std::size_t i = 0; i < d; ++i) {
                const std::size_t idx = i * d + j;
                const float sNew = hs[idx] * g + bErr * kh[i];
                hs[idx] = sNew;
                acc += sNew * qh[i];
            }
            oh[j] = acc;
        }
    }

} // namespace

void gatedDeltaNetStep(ThreadPool& pool, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim) noexcept
{
    DeltaNetCtx ctx {
        .out = reinterpret_cast<float*>(out.data()),
        .state = reinterpret_cast<float*>(stateBuf.data()),
        .snap0 = nullptr,
        .snap1 = nullptr,
        .snap2 = nullptr,
        .q = reinterpret_cast<const float*>(q.data()),
        .k = reinterpret_cast<const float*>(k.data()),
        .v = reinterpret_cast<const float*>(v.data()),
        .decay = reinterpret_cast<const float*>(decay.data()),
        .beta = reinterpret_cast<const float*>(beta.data()),
        .numHeads = numHeads,
        .headDim = headDim,
        .batch = 1
    };
    pool.parallelFor(
        numHeads,
        2,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<DeltaNetCtx*>(raw);
            const std::size_t stateElems = c->headDim * c->headDim;
            for (std::size_t h = begin; h < end; ++h) {
                runHeadStepSse2(
                    c->state + h * stateElems,
                    c->out + h * c->headDim,
                    c->q + h * c->headDim,
                    c->k + h * c->headDim,
                    c->v + h * c->headDim,
                    c->decay[h],
                    c->beta[h],
                    c->headDim);
            }
        },
        &ctx);
}

void gatedDeltaNetBatch(ThreadPool& pool, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept
{
    DeltaNetCtx ctx {
        .out = reinterpret_cast<float*>(out.data()),
        .state = reinterpret_cast<float*>(stateBuf.data()),
        .snap0 = nullptr,
        .snap1 = nullptr,
        .snap2 = nullptr,
        .q = reinterpret_cast<const float*>(q.data()),
        .k = reinterpret_cast<const float*>(k.data()),
        .v = reinterpret_cast<const float*>(v.data()),
        .decay = reinterpret_cast<const float*>(decay.data()),
        .beta = reinterpret_cast<const float*>(beta.data()),
        .numHeads = numHeads,
        .headDim = headDim,
        .batch = batch
    };
    pool.parallelFor(
        numHeads,
        2,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<DeltaNetCtx*>(raw);
            const std::size_t hidden = c->numHeads * c->headDim;
            const std::size_t stateElems = c->headDim * c->headDim;
            for (std::size_t h = begin; h < end; ++h) {
                float* hs = c->state + h * stateElems;
                for (std::size_t t = 0; t < c->batch; ++t) {
                    runHeadStepSse2(
                        hs,
                        c->out + t * hidden + h * c->headDim,
                        c->q + t * hidden + h * c->headDim,
                        c->k + t * hidden + h * c->headDim,
                        c->v + t * hidden + h * c->headDim,
                        c->decay[t * c->numHeads + h],
                        c->beta[t * c->numHeads + h],
                        c->headDim);
                }
            }
        },
        &ctx);
}

void gatedDeltaNetBatchSnap(ThreadPool& pool, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, std::vector<std::byte>& snap0, std::vector<std::byte>* snap1, std::vector<std::byte>* snap2, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept
{
    DeltaNetCtx ctx {
        .out = reinterpret_cast<float*>(out.data()),
        .state = reinterpret_cast<float*>(stateBuf.data()),
        .snap0 = reinterpret_cast<float*>(snap0.data()),
        .snap1 = snap1 ? reinterpret_cast<float*>(snap1->data()) : nullptr,
        .snap2 = snap2 ? reinterpret_cast<float*>(snap2->data()) : nullptr,
        .q = reinterpret_cast<const float*>(q.data()),
        .k = reinterpret_cast<const float*>(k.data()),
        .v = reinterpret_cast<const float*>(v.data()),
        .decay = reinterpret_cast<const float*>(decay.data()),
        .beta = reinterpret_cast<const float*>(beta.data()),
        .numHeads = numHeads,
        .headDim = headDim,
        .batch = batch
    };
    pool.parallelFor(
        numHeads,
        2,
        [](std::size_t begin, std::size_t end, void* raw) noexcept {
            auto* c = static_cast<DeltaNetCtx*>(raw);
            const std::size_t hidden = c->numHeads * c->headDim;
            const std::size_t stateElems = c->headDim * c->headDim;
            const std::size_t stateBytes = stateElems * sizeof(float);
            for (std::size_t h = begin; h < end; ++h) {
                float* hs = c->state + h * stateElems;
                for (std::size_t t = 0; t < c->batch; ++t) {
                    runHeadStepSse2(
                        hs,
                        c->out + t * hidden + h * c->headDim,
                        c->q + t * hidden + h * c->headDim,
                        c->k + t * hidden + h * c->headDim,
                        c->v + t * hidden + h * c->headDim,
                        c->decay[t * c->numHeads + h],
                        c->beta[t * c->numHeads + h],
                        c->headDim);
                    if (t == 0 && c->snap0)
                        std::memcpy(c->snap0 + h * stateElems, hs, stateBytes);
                    else if (t == 1 && c->snap1)
                        std::memcpy(c->snap1 + h * stateElems, hs, stateBytes);
                    else if (t == 2 && c->snap2)
                        std::memcpy(c->snap2 + h * stateElems, hs, stateBytes);
                }
            }
        },
        &ctx);
}

#else

void gatedDeltaNetStep(ThreadPool&, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim) noexcept
{
    Generic::Qwen35::gatedDeltaNetStep(out, stateBuf, q, k, v, decay, beta, numHeads, headDim);
}
void gatedDeltaNetBatch(ThreadPool&, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept
{
    Generic::Qwen35::gatedDeltaNetBatch(out, stateBuf, q, k, v, decay, beta, numHeads, headDim, batch);
}
void gatedDeltaNetBatchSnap(ThreadPool&, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, std::vector<std::byte>& snap0, std::vector<std::byte>* snap1, std::vector<std::byte>* snap2, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept
{
    Generic::Qwen35::gatedDeltaNetBatchSnap(out, stateBuf, snap0, snap1, snap2, q, k, v, decay, beta, numHeads, headDim, batch);
}

#endif

} // namespace Compute::Kernels::X8664::Qwen35
