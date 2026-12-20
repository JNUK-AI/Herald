// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / COMP-003, COMP-005.
#include "amd/zen3/qwen/qwen35/Zen3Qwen35Kernels.hpp"

#include "x86_64/generic/qwen/qwen35/X8664Qwen35Kernels.hpp"

#include <cstring>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define HERALD_HAVE_AMD_ZEN3_AVX2 1
#else
#define HERALD_HAVE_AMD_ZEN3_AVX2 0
#endif

namespace Compute::Kernels::Amd::Zen3::Qwen35 {

#if HERALD_HAVE_AMD_ZEN3_AVX2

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

    /// @brief Updates one recurrent head for one token step using 8-wide AVX2+FMA3 (`s[i * d + j]`).
    /// @param[in,out] hs Head state matrix `[d, d]` indexed as `hs[i * d + j]`.
    /// @param[out] oh Head output vector `[d]`.
    /// @param[in] qh Head query vector `[d]`.
    /// @param[in] kh Head key vector `[d]`.
    /// @param[in] vh Head value vector `[d]`.
    /// @param[in] g Decay factor.
    /// @param[in] b Learning rate beta.
    /// @param[in] d State dimension.
    /// @throws None (noexcept).
    void runHeadStepAvx2(float* hs, float* oh, const float* qh, const float* kh, const float* vh, float g, float b, std::size_t d) noexcept
    {
        const __m256 gV = _mm256_set1_ps(g);
        const __m256 bV = _mm256_set1_ps(b);
        std::size_t j = 0;
        for (; j + 8 <= d; j += 8) {
            __m256 predV = _mm256_setzero_ps();
            for (std::size_t i = 0; i < d; ++i) {
                const __m256 kgV = _mm256_set1_ps(kh[i] * g);
                predV = _mm256_fmadd_ps(_mm256_loadu_ps(hs + i * d + j), kgV, predV);
            }
            const __m256 vV = _mm256_loadu_ps(vh + j);
            const __m256 bErrV = _mm256_mul_ps(bV, _mm256_sub_ps(vV, predV));
            __m256 outV = _mm256_setzero_ps();
            for (std::size_t i = 0; i < d; ++i) {
                float* sPtr = hs + i * d + j;
                const __m256 kV = _mm256_set1_ps(kh[i]);
                const __m256 qV = _mm256_set1_ps(qh[i]);
                const __m256 sNew = _mm256_fmadd_ps(bErrV, kV, _mm256_mul_ps(_mm256_loadu_ps(sPtr), gV));
                _mm256_storeu_ps(sPtr, sNew);
                outV = _mm256_fmadd_ps(sNew, qV, outV);
            }
            _mm256_storeu_ps(oh + j, outV);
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

void gatedDeltaNetStep(X8664::ThreadPool& pool, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim) noexcept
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
                runHeadStepAvx2(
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

void gatedDeltaNetBatch(X8664::ThreadPool& pool, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept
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
                    runHeadStepAvx2(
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

void gatedDeltaNetBatchSnap(X8664::ThreadPool& pool, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, std::vector<std::byte>& snap0, std::vector<std::byte>* snap1, std::vector<std::byte>* snap2, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept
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
                    runHeadStepAvx2(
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

void gatedDeltaNetStep(X8664::ThreadPool& pool, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim) noexcept
{
    X8664::Qwen35::gatedDeltaNetStep(pool, out, stateBuf, q, k, v, decay, beta, numHeads, headDim);
}
void gatedDeltaNetBatch(X8664::ThreadPool& pool, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept
{
    X8664::Qwen35::gatedDeltaNetBatch(pool, out, stateBuf, q, k, v, decay, beta, numHeads, headDim, batch);
}
void gatedDeltaNetBatchSnap(X8664::ThreadPool& pool, std::vector<std::byte>& out, std::vector<std::byte>& stateBuf, std::vector<std::byte>& snap0, std::vector<std::byte>* snap1, std::vector<std::byte>* snap2, const std::vector<std::byte>& q, const std::vector<std::byte>& k, const std::vector<std::byte>& v, const std::vector<std::byte>& decay, const std::vector<std::byte>& beta, std::size_t numHeads, std::size_t headDim, std::size_t batch) noexcept
{
    X8664::Qwen35::gatedDeltaNetBatchSnap(pool, out, stateBuf, snap0, snap1, snap2, q, k, v, decay, beta, numHeads, headDim, batch);
}

#endif

} // namespace Compute::Kernels::Amd::Zen3::Qwen35
