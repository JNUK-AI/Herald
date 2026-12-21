/// @file
/// @brief AMD RDNA 4 (`gfx1200`) Wave32- and WMMA-optimized OpenCL kernel overrides (`REQ-007`, `REQ-008`, `REQ-009`, `REQ-010`, `REQ-011`, `OCL-002`, `OCL-005`).
/// @details Loaded in addition to `generic/` when `CL_DEVICE_VENDOR` / `CL_DEVICE_NAME` identifies AMD `gfx1200`.
///          Uses distinct `herald_amd_gfx1200_*` entry points for Wave32 quantized GEMV, spill-free small-batch
///          MTP verification GEMMs, Split-K FlashDecoding, register-resident batched Gated DeltaNet prefill, and
///          native RDNA 4 `v_wmma_f32_16x16x16_f16` batched prefill GEMMs (`AMD RDNA4 ISA`, `cl_khr_fp16`).

/// @brief Register-only Wave32 butterfly sum reduction via `ds_bpermute` (`AMD RDNA4 ISA`, `OCL-005`).
/// @details Reduces `v` across all 32 lanes of an RDNA 4 Wave32 using five XOR-butterfly
///          `__builtin_amdgcn_ds_bpermute` instructions with zero LDS allocation and zero
///          `barrier(CLK_LOCAL_MEM_FENCE)` synchronization. Every lane receives the full sum.
/// @param[in] v Per-lane partial accumulator.
/// @return Wave32 sum broadcast to all 32 lanes.
static inline float herald_amd_gfx1200_wave32_sum(float v)
{
    uint lane = (uint)get_local_id(0) & 31u;
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 16u) << 2), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 8u) << 2), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 4u) << 2), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 2u) << 2), as_int(v)));
    v += as_float(__builtin_amdgcn_ds_bpermute((int)((lane ^ 1u) << 2), as_int(v)));
    return v;
}

/// @brief Branchless inline helper unpacking two `(scale, min)` pairs for a `Q4_K`/`Q5_K` chunk (`AMD RDNA4 ISA`, `REQ-019`).
/// @details Avoids `if (chunk < 2u)` EXEC-mask divergence across Wave32 lanes (`chunk in [0, 3]`),
///          eliminating a 3.7x slowdown on `2048x2048` `Q4_K`/`Q5_K` GEMVs on RDNA 4 (`gfx1200`).
/// @param[in] blk_scales Pointer to the 12-byte packed scale block (`blk + 4u`).
/// @param[in] chunk Chunk index in `[0, 3]`.
/// @param[out] sc0 Low sub-block 6-bit scale.
/// @param[out] m0 Low sub-block 6-bit min.
/// @param[out] sc1 High sub-block 6-bit scale.
/// @param[out] m1 High sub-block 6-bit min.
static inline void herald_amd_gfx1200_unpack_k4_chunk(
    __global const uchar* blk_scales,
    uint chunk,
    uint* sc0,
    uint* m0,
    uint* sc1,
    uint* m1)
{
    __global const uint* sc_u = (__global const uint*)blk_scales;
    uint s0 = sc_u[0];
    uint s1 = sc_u[1];
    uint s2 = sc_u[2];
    // Branchless selection avoids Wave32 EXEC-mask splitting inside the inner block loop.
    uint is_hi = chunk >> 1;
    uint sh_lo = (chunk & 1u) * 16u;
    uint s0_lo = s0 >> sh_lo;
    uint s1_lo = s1 >> sh_lo;
    uint s2_hi = s2 >> sh_lo;
    uint sc0_a = s0_lo & 63u;
    uint m0_a = s1_lo & 63u;
    uint sc1_a = (s0_lo >> 8) & 63u;
    uint m1_a = (s1_lo >> 8) & 63u;
    uint sc0_b = (s2_hi & 0x0Fu) | (((s0_lo >> 6) & 3u) << 4);
    uint m0_b = ((s2_hi >> 4) & 0x0Fu) | (((s1_lo >> 6) & 3u) << 4);
    uint sc1_b = ((s2_hi >> 8) & 0x0Fu) | (((s0_lo >> 14) & 3u) << 4);
    uint m1_b = ((s2_hi >> 12) & 0x0Fu) | (((s1_lo >> 14) & 3u) << 4);
    *sc0 = is_hi ? sc0_b : sc0_a;
    *m0 = is_hi ? m0_b : m0_a;
    *sc1 = is_hi ? sc1_b : sc1_a;
    *m1 = is_hi ? m1_b : m1_a;
}

/// @brief Computes dequantized `Q4_K` matrix-vector product `dst = weights * vec` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details One 32-lane Wave32 workgroup processes one output row (`global = rows * 32, local = 32`).
///          Each `GGUF v3` `Q4_K` super-block is `144` bytes covering `256` elements (`d` fp16 @ 0,
///          `dmin` fp16 @ 2, 12 B packed scales @ 4, 128 B 4-bit nibbles @ 16). Lane `l` loads one
///          32-bit `uint` word (`q4w`) from `blk + 16`, so all 32 lanes coalesce into a single 128-byte
///          cache-line read. Scales/mins are decoded via `herald_amd_gfx1200_unpack_k4_chunk` and
///          reduced via register-only `ds_bpermute` (`herald_amd_gfx1200_wave32_sum`) with zero LDS.
/// @param[out] dst Output vector of length `rows` floats.
/// @param[in] weights Row-major `Q4_K` weight tensor (`rows * (cols / 256) * 144` bytes).
/// @param[in] vec Input FP32 activation vector of length `cols` floats (`cols` multiple of `256`).
/// @param[in] rows Number of output rows.
/// @param[in] cols Inner dimension (must be a multiple of `256`).
__kernel void herald_amd_gfx1200_matvec_q4_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* vec,
    uint rows,
    uint cols)
{
    uint r = (uint)get_group_id(0);
    if (r >= rows) {
        return;
    }
    uint l = (uint)get_local_id(0);
    // 32 lanes split into 4 chunks of 8 lanes; each lane handles 4 low-nibble + 4 high-nibble weights.
    uint chunk = l >> 3;
    uint sub = (l & 7u) * 4u;
    uint blocks_per_row = cols / 256u;
    float acc = 0.0f;
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 144u);

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 144u;
        // OpenCL C 1.2 §6.12.7: vload_half decodes IEEE fp16 without requiring cl_khr_fp16.
        float d = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, chunk, &sc0, &m0, &sc1, &m1);

        // Single coalesced 128-byte load across the 32-lane wave.
        uint q4w = ((__global const uint*)(blk + 16u))[l];
        uint v_off = b * 256u + chunk * 64u + sub;
        float4 vlo = vload4(0, vec + v_off);
        float4 vhi = vload4(0, vec + v_off + 32u);
        float4 wlo = (float4)((float)(q4w & 0x0Fu),
            (float)((q4w >> 8) & 0x0Fu),
            (float)((q4w >> 16) & 0x0Fu),
            (float)((q4w >> 24) & 0x0Fu));
        float4 whi = (float4)((float)((q4w >> 4) & 0x0Fu),
            (float)((q4w >> 12) & 0x0Fu),
            (float)((q4w >> 20) & 0x0Fu),
            (float)((q4w >> 28) & 0x0Fu));

        // Factor out dmin * m * sum(v) per 4-element group to halve scalar multiplies.
        float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
        float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
        acc = fma(d * (float)sc0, dot(wlo, vlo), fma(-(dmin * (float)m0), sum_lo, acc));
        acc = fma(d * (float)sc1, dot(whi, vhi), fma(-(dmin * (float)m1), sum_hi, acc));
    }
    acc = herald_amd_gfx1200_wave32_sum(acc);
    if (l == 0u) {
        dst[r] = acc;
    }
}

/// @brief Computes dequantized `Q5_K` matrix-vector product `dst = weights * vec` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details One 32-lane workgroup computes one output row (`global = rows * 32, local = 32`).
///          Uses inline 32-bit scale decoding (`herald_amd_gfx1200_unpack_k4_chunk`), coalesced
///          `uint` loads for `qh` (`blk + 16u`) and `ql` (`blk + 48u`), `vload4` activations, factored
///          `dmin * m * sum(v)`, and register-only `ds_bpermute` Wave32 reduction with zero LDS.
/// @param[out] dst Output vector of length `rows` floats.
/// @param[in] weights Row-major `Q5_K` weight tensor (`rows * (cols / 256) * 176` bytes).
/// @param[in] vec Input FP32 activation vector of length `cols` floats (`cols` multiple of `256`).
/// @param[in] rows Number of output rows.
/// @param[in] cols Inner dimension (must be a multiple of `256`).
__kernel void herald_amd_gfx1200_matvec_q5_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* vec,
    uint rows,
    uint cols)
{
    uint r = (uint)get_group_id(0);
    if (r >= rows) {
        return;
    }
    uint l = (uint)get_local_id(0);
    uint chunk = l >> 3;
    uint l8 = l & 7u;
    uint sub = l8 * 4u;
    uint sh0 = chunk * 2u;
    uint sh1 = sh0 + 1u;
    uint blocks_per_row = cols / 256u;
    float acc = 0.0f;
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 176u);
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 176u;
        float d = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, chunk, &sc0, &m0, &sc1, &m1);
        uint qhw = ((__global const uint*)(blk + 16u))[l8];
        uint qlw = ((__global const uint*)(blk + 48u))[l];
        uint v_off = b * 256u + chunk * 64u + sub;
        float4 vlo = vload4(0, vec + v_off);
        float4 vhi = vload4(0, vec + v_off + 32u);
        float4 wlo = (float4)((float)((qlw & 0x0Fu) | (((qhw >> sh0) & 1u) << 4)),
            (float)(((qlw >> 8) & 0x0Fu) | (((qhw >> (8u + sh0)) & 1u) << 4)),
            (float)(((qlw >> 16) & 0x0Fu) | (((qhw >> (16u + sh0)) & 1u) << 4)),
            (float)(((qlw >> 24) & 0x0Fu) | (((qhw >> (24u + sh0)) & 1u) << 4)));
        float4 whi = (float4)((float)(((qlw >> 4) & 0x0Fu) | (((qhw >> sh1) & 1u) << 4)),
            (float)(((qlw >> 12) & 0x0Fu) | (((qhw >> (8u + sh1)) & 1u) << 4)),
            (float)(((qlw >> 20) & 0x0Fu) | (((qhw >> (16u + sh1)) & 1u) << 4)),
            (float)(((qlw >> 28) & 0x0Fu) | (((qhw >> (24u + sh1)) & 1u) << 4)));
        float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
        float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
        acc = fma(d * (float)sc0, dot(wlo, vlo), fma(-(dmin * (float)m0), sum_lo, acc));
        acc = fma(d * (float)sc1, dot(whi, vhi), fma(-(dmin * (float)m1), sum_hi, acc));
    }
    acc = herald_amd_gfx1200_wave32_sum(acc);
    if (l == 0u) {
        dst[r] = acc;
    }
}

/// @brief Computes dequantized `Q6_K` matrix-vector product `dst = weights * vec` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details One 32-lane workgroup computes one output row (`global = rows * 32, local = 32`).
///          Uses 4-element-per-lane coalesced `vload4` on `uchar` `ql`/`qh` (1-byte alignment safe
///          for 210-byte `Q6_K` blocks per OpenCL C 1.2 §6.12.7), `vload4` FP32 activations, `dot()`,
///          and register-only `ds_bpermute` Wave32 reduction with zero LDS.
/// @param[out] dst Output vector of length `rows` floats.
/// @param[in] weights Row-major `Q6_K` weight tensor (`rows * (cols / 256) * 210` bytes).
/// @param[in] vec Input FP32 activation vector of length `cols` floats (`cols` multiple of `256`).
/// @param[in] rows Number of output rows.
/// @param[in] cols Inner dimension (must be a multiple of `256`).
__kernel void herald_amd_gfx1200_matvec_q6_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* vec,
    uint rows,
    uint cols)
{
    uint r = (uint)get_group_id(0);
    if (r >= rows) {
        return;
    }
    uint l = (uint)get_local_id(0);
    uint n = l >> 4;
    uint pair = (l >> 3) & 1u;
    uint l8 = l & 7u;
    uint sub = l8 * 4u;
    uint is = l8 >> 2;
    uint sh_lo = pair * 2u;
    uint sh_hi = sh_lo + 4u;
    uint sc_base = n * 8u + is + pair * 2u;
    uint blocks_per_row = cols / 256u;
    float acc = 0.0f;
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 210u);
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 210u;
        __global const char* sc = (__global const char*)(blk + 192u);
        // Byte offset 208 corresponds to half-element index 104 (OpenCL C 1.2 §6.12.7).
        float d = vload_half(104, (__global const half*)blk);
        float d_lo = d * (float)sc[sc_base];
        float d_hi = d * (float)sc[sc_base + 4u];
        uchar4 ql4 = vload4(0, blk + n * 64u + pair * 32u + sub);
        uchar4 qh4 = vload4(0, blk + 128u + n * 32u + sub);
        float4 wlo = (float4)((float)((int)((ql4.x & 0x0Fu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32),
            (float)((int)((ql4.y & 0x0Fu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32),
            (float)((int)((ql4.z & 0x0Fu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32),
            (float)((int)((ql4.w & 0x0Fu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32));
        float4 whi = (float4)((float)((int)((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32),
            (float)((int)((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32),
            (float)((int)((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32),
            (float)((int)((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32));
        uint v_off = b * 256u + n * 128u + pair * 32u + sub;
        float4 vlo = vload4(0, vec + v_off);
        float4 vhi = vload4(0, vec + v_off + 64u);
        acc = fma(d_lo, dot(wlo, vlo), fma(d_hi, dot(whi, vhi), acc));
    }
    acc = herald_amd_gfx1200_wave32_sum(acc);
    if (l == 0u) {
        dst[r] = acc;
    }
}

/// @brief Computes dequantized `Q8_0` matrix-vector product `dst = weights * vec` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details One 32-lane workgroup computes one output row (`global = rows * 32, local = 32`).
///          Each `GGUF v3` `Q8_0` block is `34` bytes covering `32` elements (`d` fp16 @ 0,
///          `qs[32]` signed `char` @ 2). Because blocks are 2-byte aligned (not 4-byte aligned),
///          `d` is loaded via `vload_half` (`OpenCL C 1.2 §6.12.7`) and weights via byte loads.
/// @param[out] dst Output vector of length `rows` floats.
/// @param[in] weights Row-major `Q8_0` weight tensor (`rows * (cols / 32) * 34` bytes).
/// @param[in] vec Input FP32 activation vector of length `cols` floats (`cols` multiple of `32`).
/// @param[in] rows Number of output rows.
/// @param[in] cols Inner dimension (must be a multiple of `32`).
__kernel void herald_amd_gfx1200_matvec_q8_0(
    __global float* dst,
    __global const uchar* weights,
    __global const float* vec,
    uint rows,
    uint cols)
{
    uint r = (uint)get_group_id(0);
    if (r >= rows) {
        return;
    }
    uint l = (uint)get_local_id(0);
    uint blk_lane = l >> 3;
    uint sub = (l & 7u) * 4u;
    uint blocks_per_row = cols / 32u;
    float acc = 0.0f;
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 34u);

    // Process 4 Q8_0 blocks per Wave32 iteration using vectorized vload4 reads (REQ-008, REQ-019).
    for (uint b = blk_lane; b < blocks_per_row; b += 4u) {
        __global const uchar* blk = row_ptr + (size_t)b * 34u;
        // 34-byte Q8_0 stride is only 2-byte aligned; avoid 4-byte integer casts.
        float d = vload_half(0, (__global const half*)blk);
        char4 q4 = vload4(0, (__global const char*)(blk + 2u) + sub);
        float4 w4 = (float4)((float)q4.x, (float)q4.y, (float)q4.z, (float)q4.w);
        float4 v4 = vload4(0, vec + b * 32u + sub);
        acc = fma(d, dot(w4, v4), acc);
    }
    acc = herald_amd_gfx1200_wave32_sum(acc);
    if (l == 0u) {
        dst[r] = acc;
    }
}

/// @brief Computes fused `Q4_K` SwiGLU MLP projection `dst = silu(gate * vec) * (up * vec)` (`REQ-009`, `OCL-002`).
/// @details Processes both `gate_weights` and `up_weights` in a single 32-lane workgroup per row
///          (`global = rows * 32, local = 32`), reusing the `vload4` activation reads across both
///          matrices and avoiding global materialization of the intermediate `gate`/`up` vectors.
/// @param[out] dst Output hidden vector of length `rows` floats.
/// @param[in] gate_weights Row-major `Q4_K` gate projection (`rows * (cols / 256) * 144` bytes).
/// @param[in] up_weights Row-major `Q4_K` up projection (`rows * (cols / 256) * 144` bytes).
/// @param[in] vec Input FP32 activation vector of length `cols` floats (`cols` multiple of `256`).
/// @param[in] rows Number of intermediate MLP rows.
/// @param[in] cols Inner hidden dimension (must be a multiple of `256`).
__kernel void herald_amd_gfx1200_fused_swiglu_q4_k(
    __global float* dst,
    __global const uchar* gate_weights,
    __global const uchar* up_weights,
    __global const float* vec,
    uint rows,
    uint cols)
{
    uint r = (uint)get_group_id(0);
    if (r >= rows) {
        return;
    }
    uint l = (uint)get_local_id(0);
    uint chunk = l >> 3;
    uint sub = (l & 7u) * 4u;
    uint blocks_per_row = cols / 256u;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    __global const uchar* gp = gate_weights + ((size_t)r * (size_t)blocks_per_row * 144u);
    __global const uchar* up = up_weights + ((size_t)r * (size_t)blocks_per_row * 144u);
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* gb = gp + (size_t)b * 144u;
        __global const uchar* ub = up + (size_t)b * 144u;
        // Load activations once and share across both gate and up super-block dot products.
        uint v_off = b * 256u + chunk * 64u + sub;
        float4 vlo = vload4(0, vec + v_off);
        float4 vhi = vload4(0, vec + v_off + 32u);
        float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
        float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;

        {
            float d = vload_half(0, (__global const half*)gb);
            float dmin = vload_half(1, (__global const half*)gb);
            uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
            herald_amd_gfx1200_unpack_k4_chunk(gb + 4u, chunk, &sc0, &m0, &sc1, &m1);
            uint q4w = ((__global const uint*)(gb + 16u))[l];
            float4 wlo = (float4)((float)(q4w & 0x0Fu), (float)((q4w >> 8) & 0x0Fu), (float)((q4w >> 16) & 0x0Fu), (float)((q4w >> 24) & 0x0Fu));
            float4 whi = (float4)((float)((q4w >> 4) & 0x0Fu), (float)((q4w >> 12) & 0x0Fu), (float)((q4w >> 20) & 0x0Fu), (float)((q4w >> 28) & 0x0Fu));
            acc_g = fma(d * (float)sc0, dot(wlo, vlo), fma(-(dmin * (float)m0), sum_lo, acc_g));
            acc_g = fma(d * (float)sc1, dot(whi, vhi), fma(-(dmin * (float)m1), sum_hi, acc_g));
        }

        {
            float d = vload_half(0, (__global const half*)ub);
            float dmin = vload_half(1, (__global const half*)ub);
            uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
            herald_amd_gfx1200_unpack_k4_chunk(ub + 4u, chunk, &sc0, &m0, &sc1, &m1);
            uint q4w = ((__global const uint*)(ub + 16u))[l];
            float4 wlo = (float4)((float)(q4w & 0x0Fu), (float)((q4w >> 8) & 0x0Fu), (float)((q4w >> 16) & 0x0Fu), (float)((q4w >> 24) & 0x0Fu));
            float4 whi = (float4)((float)((q4w >> 4) & 0x0Fu), (float)((q4w >> 12) & 0x0Fu), (float)((q4w >> 20) & 0x0Fu), (float)((q4w >> 28) & 0x0Fu));
            acc_u = fma(d * (float)sc0, dot(wlo, vlo), fma(-(dmin * (float)m0), sum_lo, acc_u));
            acc_u = fma(d * (float)sc1, dot(whi, vhi), fma(-(dmin * (float)m1), sum_hi, acc_u));
        }
    }
    acc_g = herald_amd_gfx1200_wave32_sum(acc_g);
    acc_u = herald_amd_gfx1200_wave32_sum(acc_u);
    if (l == 0u) {
        dst[r] = (acc_g / (1.0f + exp(-acc_g))) * acc_u;
    }
}

// ============================================================================
// Section 3: Single-Token Embedding Lookup Kernels

/// @brief Wave32 tiny-batch (`batch <= 4`) `Q4_K` matrix multiply sharing weight reads (`REQ-009`, `OCL-002`).
/// @details Designed for MTP speculative verification (`batch = 2..4`): reads each 144-byte `Q4_K`
///          super-block once via the same coalesced 32-lane `uint` load as `herald_matvec_q4_k` and
///          accumulates up to 4 token outputs in registers. Must be launched as `global = rows * 32, local = 32`.
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major `Q4_K` weight tensor (`rows * (cols / 256) * 144` bytes).
/// @param[in] mat Token-major FP32 input matrix `[batch, cols]` floats.
/// @param[in] rows Number of output rows.
/// @param[in] cols Inner dimension (must be a multiple of `256`).
/// @param[in] batch Number of tokens (`1 <= batch <= 4`).
__kernel void herald_amd_gfx1200_matmat_small_q4_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint r = (uint)get_group_id(0);
    if (r >= rows) {
        return;
    }
    uint l = (uint)get_local_id(0);
    uint chunk = l >> 3;
    uint sub = (l & 7u) * 4u;
    uint blocks_per_row = cols / 256u;
    // Scalar VGPR accumulators with ds_bpermute butterfly reduction eliminate LDS and scratch spilling.
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 144u);

    if (batch == 2u) {
        __global const float* m0 = mat;
        __global const float* m1 = mat + (size_t)cols;
        for (uint b = 0u; b < blocks_per_row; ++b) {
            __global const uchar* blk = row_ptr + (size_t)b * 144u;
            float d = vload_half(0, (__global const half*)blk);
            float dmin = vload_half(1, (__global const half*)blk);
            uint sc0 = 0u, mn0_u = 0u, sc1 = 0u, mn1_u = 0u;
            herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, chunk, &sc0, &mn0_u, &sc1, &mn1_u);
            uint q4w = ((__global const uint*)(blk + 16u))[l];
            float4 wlo = (float4)((float)(q4w & 0x0Fu),
                (float)((q4w >> 8) & 0x0Fu),
                (float)((q4w >> 16) & 0x0Fu),
                (float)((q4w >> 24) & 0x0Fu));
            float4 whi = (float4)((float)((q4w >> 4) & 0x0Fu),
                (float)((q4w >> 12) & 0x0Fu),
                (float)((q4w >> 20) & 0x0Fu),
                (float)((q4w >> 28) & 0x0Fu));
            float d0 = d * (float)sc0;
            float mn0 = -(dmin * (float)mn0_u);
            float d1 = d * (float)sc1;
            float mn1 = -(dmin * (float)mn1_u);
            uint v_off = b * 256u + chunk * 64u + sub;

            float4 v0lo = vload4(0, m0 + v_off);
            float4 v0hi = vload4(0, m0 + v_off + 32u);
            a0 = fma(d0, dot(wlo, v0lo), fma(mn0, v0lo.x + v0lo.y + v0lo.z + v0lo.w, a0));
            a0 = fma(d1, dot(whi, v0hi), fma(mn1, v0hi.x + v0hi.y + v0hi.z + v0hi.w, a0));

            float4 v1lo = vload4(0, m1 + v_off);
            float4 v1hi = vload4(0, m1 + v_off + 32u);
            a1 = fma(d0, dot(wlo, v1lo), fma(mn0, v1lo.x + v1lo.y + v1lo.z + v1lo.w, a1));
            a1 = fma(d1, dot(whi, v1hi), fma(mn1, v1hi.x + v1hi.y + v1hi.z + v1hi.w, a1));
        }
        a0 = herald_amd_gfx1200_wave32_sum(a0);
        a1 = herald_amd_gfx1200_wave32_sum(a1);
        if (l == 0u) {
            dst[r] = a0;
            dst[(size_t)rows + (size_t)r] = a1;
        }
        return;
    }

    __global const float* m0 = mat;
    __global const float* m1 = (batch > 1u) ? (mat + (size_t)cols) : mat;
    __global const float* m2 = (batch > 2u) ? (mat + (size_t)cols * 2u) : mat;
    __global const float* m3 = (batch > 3u) ? (mat + (size_t)cols * 3u) : mat;
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 144u;
        float d = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        uint sc0 = 0u, mn0_u = 0u, sc1 = 0u, mn1_u = 0u;
        herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, chunk, &sc0, &mn0_u, &sc1, &mn1_u);
        uint q4w = ((__global const uint*)(blk + 16u))[l];
        float4 wlo = (float4)((float)(q4w & 0x0Fu),
            (float)((q4w >> 8) & 0x0Fu),
            (float)((q4w >> 16) & 0x0Fu),
            (float)((q4w >> 24) & 0x0Fu));
        float4 whi = (float4)((float)((q4w >> 4) & 0x0Fu),
            (float)((q4w >> 12) & 0x0Fu),
            (float)((q4w >> 20) & 0x0Fu),
            (float)((q4w >> 28) & 0x0Fu));
        float d0 = d * (float)sc0;
        float mn0 = -(dmin * (float)mn0_u);
        float d1 = d * (float)sc1;
        float mn1 = -(dmin * (float)mn1_u);
        uint v_off = b * 256u + chunk * 64u + sub;

        float4 v0lo = vload4(0, m0 + v_off);
        float4 v0hi = vload4(0, m0 + v_off + 32u);
        a0 = fma(d0, dot(wlo, v0lo), fma(mn0, v0lo.x + v0lo.y + v0lo.z + v0lo.w, a0));
        a0 = fma(d1, dot(whi, v0hi), fma(mn1, v0hi.x + v0hi.y + v0hi.z + v0hi.w, a0));
        if (batch > 1u) {
            float4 v1lo = vload4(0, m1 + v_off);
            float4 v1hi = vload4(0, m1 + v_off + 32u);
            a1 = fma(d0, dot(wlo, v1lo), fma(mn0, v1lo.x + v1lo.y + v1lo.z + v1lo.w, a1));
            a1 = fma(d1, dot(whi, v1hi), fma(mn1, v1hi.x + v1hi.y + v1hi.z + v1hi.w, a1));
        }
        if (batch > 2u) {
            float4 v2lo = vload4(0, m2 + v_off);
            float4 v2hi = vload4(0, m2 + v_off + 32u);
            a2 = fma(d0, dot(wlo, v2lo), fma(mn0, v2lo.x + v2lo.y + v2lo.z + v2lo.w, a2));
            a2 = fma(d1, dot(whi, v2hi), fma(mn1, v2hi.x + v2hi.y + v2hi.z + v2hi.w, a2));
        }
        if (batch > 3u) {
            float4 v3lo = vload4(0, m3 + v_off);
            float4 v3hi = vload4(0, m3 + v_off + 32u);
            a3 = fma(d0, dot(wlo, v3lo), fma(mn0, v3lo.x + v3lo.y + v3lo.z + v3lo.w, a3));
            a3 = fma(d1, dot(whi, v3hi), fma(mn1, v3hi.x + v3hi.y + v3hi.z + v3hi.w, a3));
        }
    }
    a0 = herald_amd_gfx1200_wave32_sum(a0);
    if (batch > 1u) {
        a1 = herald_amd_gfx1200_wave32_sum(a1);
    }
    if (batch > 2u) {
        a2 = herald_amd_gfx1200_wave32_sum(a2);
    }
    if (batch > 3u) {
        a3 = herald_amd_gfx1200_wave32_sum(a3);
    }
    if (l == 0u) {
        dst[r] = a0;
        if (batch > 1u) {
            dst[(size_t)rows + (size_t)r] = a1;
        }
        if (batch > 2u) {
            dst[(size_t)rows * 2u + (size_t)r] = a2;
        }
        if (batch > 3u) {
            dst[(size_t)rows * 3u + (size_t)r] = a3;
        }
    }
}

/// @brief Wave32 tiny-batch (`batch <= 4`) `Q5_K` matrix multiply sharing weight reads (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = rows * 32, local = 32`. Uses coalesced `uint` `qh`/`ql` loads,
///          `vload4` activations, factored `dmin * m * sum(v)`, and register-only `ds_bpermute` reduction.
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major `Q5_K` weight tensor (`rows * (cols / 256) * 176` bytes).
/// @param[in] mat Token-major FP32 input matrix `[batch, cols]` floats.
/// @param[in] rows Number of output rows.
/// @param[in] cols Inner dimension (must be a multiple of `256`).
/// @param[in] batch Number of tokens (`1 <= batch <= 4`).
__kernel void herald_amd_gfx1200_matmat_small_q5_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint r = (uint)get_group_id(0);
    if (r >= rows) {
        return;
    }
    uint l = (uint)get_local_id(0);
    uint chunk = l >> 3;
    uint l8 = l & 7u;
    uint sub = l8 * 4u;
    uint sh0 = chunk * 2u;
    uint sh1 = sh0 + 1u;
    uint blocks_per_row = cols / 256u;
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 176u);
    __global const float* m0 = mat;
    __global const float* m1 = (batch > 1u) ? (mat + (size_t)cols) : mat;
    __global const float* m2 = (batch > 2u) ? (mat + (size_t)cols * 2u) : mat;
    __global const float* m3 = (batch > 3u) ? (mat + (size_t)cols * 3u) : mat;

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 176u;
        float d = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        uint sc0 = 0u, mn0_u = 0u, sc1 = 0u, mn1_u = 0u;
        herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, chunk, &sc0, &mn0_u, &sc1, &mn1_u);
        uint qhw = ((__global const uint*)(blk + 16u))[l8];
        uint qlw = ((__global const uint*)(blk + 48u))[l];
        float4 wlo = (float4)((float)((qlw & 0x0Fu) | (((qhw >> sh0) & 1u) << 4)),
            (float)(((qlw >> 8) & 0x0Fu) | (((qhw >> (8u + sh0)) & 1u) << 4)),
            (float)(((qlw >> 16) & 0x0Fu) | (((qhw >> (16u + sh0)) & 1u) << 4)),
            (float)(((qlw >> 24) & 0x0Fu) | (((qhw >> (24u + sh0)) & 1u) << 4)));
        float4 whi = (float4)((float)(((qlw >> 4) & 0x0Fu) | (((qhw >> sh1) & 1u) << 4)),
            (float)(((qlw >> 12) & 0x0Fu) | (((qhw >> (8u + sh1)) & 1u) << 4)),
            (float)(((qlw >> 20) & 0x0Fu) | (((qhw >> (16u + sh1)) & 1u) << 4)),
            (float)(((qlw >> 28) & 0x0Fu) | (((qhw >> (24u + sh1)) & 1u) << 4)));
        float d0 = d * (float)sc0;
        float mn0 = -(dmin * (float)mn0_u);
        float d1 = d * (float)sc1;
        float mn1 = -(dmin * (float)mn1_u);
        uint v_off = b * 256u + chunk * 64u + sub;

        float4 v0lo = vload4(0, m0 + v_off);
        float4 v0hi = vload4(0, m0 + v_off + 32u);
        a0 = fma(d0, dot(wlo, v0lo), fma(mn0, v0lo.x + v0lo.y + v0lo.z + v0lo.w, a0));
        a0 = fma(d1, dot(whi, v0hi), fma(mn1, v0hi.x + v0hi.y + v0hi.z + v0hi.w, a0));
        if (batch > 1u) {
            float4 v1lo = vload4(0, m1 + v_off);
            float4 v1hi = vload4(0, m1 + v_off + 32u);
            a1 = fma(d0, dot(wlo, v1lo), fma(mn0, v1lo.x + v1lo.y + v1lo.z + v1lo.w, a1));
            a1 = fma(d1, dot(whi, v1hi), fma(mn1, v1hi.x + v1hi.y + v1hi.z + v1hi.w, a1));
        }
        if (batch > 2u) {
            float4 v2lo = vload4(0, m2 + v_off);
            float4 v2hi = vload4(0, m2 + v_off + 32u);
            a2 = fma(d0, dot(wlo, v2lo), fma(mn0, v2lo.x + v2lo.y + v2lo.z + v2lo.w, a2));
            a2 = fma(d1, dot(whi, v2hi), fma(mn1, v2hi.x + v2hi.y + v2hi.z + v2hi.w, a2));
        }
        if (batch > 3u) {
            float4 v3lo = vload4(0, m3 + v_off);
            float4 v3hi = vload4(0, m3 + v_off + 32u);
            a3 = fma(d0, dot(wlo, v3lo), fma(mn0, v3lo.x + v3lo.y + v3lo.z + v3lo.w, a3));
            a3 = fma(d1, dot(whi, v3hi), fma(mn1, v3hi.x + v3hi.y + v3hi.z + v3hi.w, a3));
        }
    }

    a0 = herald_amd_gfx1200_wave32_sum(a0);
    if (batch > 1u) {
        a1 = herald_amd_gfx1200_wave32_sum(a1);
    }
    if (batch > 2u) {
        a2 = herald_amd_gfx1200_wave32_sum(a2);
    }
    if (batch > 3u) {
        a3 = herald_amd_gfx1200_wave32_sum(a3);
    }
    if (l == 0u) {
        dst[r] = a0;
        if (batch > 1u) {
            dst[(size_t)rows + (size_t)r] = a1;
        }
        if (batch > 2u) {
            dst[(size_t)rows * 2u + (size_t)r] = a2;
        }
        if (batch > 3u) {
            dst[(size_t)rows * 3u + (size_t)r] = a3;
        }
    }
}

/// @brief Wave32 tiny-batch (`batch <= 4`) `Q6_K` matrix multiply sharing weight reads (`REQ-009`, `OCL-002`).
/// @details Covers `ffn_down`, `attn_v`, and tied `m_lmHead` during MTP speculative verification.
///          Uses 4-element-per-lane coalesced `vload4` on `uchar` `ql`/`qh`, `vload4` activations,
///          and register-only `ds_bpermute` Wave32 reduction. Must be launched as `global = rows * 32, local = 32`.
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major `Q6_K` weight tensor (`rows * (cols / 256) * 210` bytes).
/// @param[in] mat Token-major FP32 input matrix `[batch, cols]` floats.
/// @param[in] rows Number of output rows.
/// @param[in] cols Inner dimension (must be a multiple of `256`).
/// @param[in] batch Number of tokens (`1 <= batch <= 4`).
__kernel void herald_amd_gfx1200_matmat_small_q6_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint r = (uint)get_group_id(0);
    if (r >= rows) {
        return;
    }
    uint l = (uint)get_local_id(0);
    uint n = l >> 4;
    uint pair = (l >> 3) & 1u;
    uint l8 = l & 7u;
    uint sub = l8 * 4u;
    uint is = l8 >> 2;
    uint sh_lo = pair * 2u;
    uint sh_hi = sh_lo + 4u;
    uint sc_base = n * 8u + is + pair * 2u;
    uint blocks_per_row = cols / 256u;
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 210u);
    __global const float* m0 = mat;
    __global const float* m1 = (batch > 1u) ? (mat + (size_t)cols) : mat;
    __global const float* m2 = (batch > 2u) ? (mat + (size_t)cols * 2u) : mat;
    __global const float* m3 = (batch > 3u) ? (mat + (size_t)cols * 3u) : mat;

    if (batch == 2u) {
        for (uint b = 0u; b < blocks_per_row; ++b) {
            __global const uchar* blk = row_ptr + (size_t)b * 210u;
            __global const char* sc = (__global const char*)(blk + 192u);
            float d = vload_half(104, (__global const half*)blk);
            float d_lo = d * (float)sc[sc_base];
            float d_hi = d * (float)sc[sc_base + 4u];
            uchar4 ql4 = vload4(0, blk + n * 64u + pair * 32u + sub);
            uchar4 qh4 = vload4(0, blk + 128u + n * 32u + sub);
            float4 wlo = (float4)((float)((int)((ql4.x & 0x0Fu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32),
                (float)((int)((ql4.y & 0x0Fu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32),
                (float)((int)((ql4.z & 0x0Fu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32),
                (float)((int)((ql4.w & 0x0Fu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32));
            float4 whi = (float4)((float)((int)((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32),
                (float)((int)((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32),
                (float)((int)((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32),
                (float)((int)((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32));
            uint v_off = b * 256u + n * 128u + pair * 32u + sub;
            float4 v0lo = vload4(0, m0 + v_off);
            float4 v0hi = vload4(0, m0 + v_off + 64u);
            float4 v1lo = vload4(0, m1 + v_off);
            float4 v1hi = vload4(0, m1 + v_off + 64u);
            a0 = fma(d_lo, dot(wlo, v0lo), fma(d_hi, dot(whi, v0hi), a0));
            a1 = fma(d_lo, dot(wlo, v1lo), fma(d_hi, dot(whi, v1hi), a1));
        }
        a0 = herald_amd_gfx1200_wave32_sum(a0);
        a1 = herald_amd_gfx1200_wave32_sum(a1);
        if (l == 0u) {
            dst[r] = a0;
            dst[(size_t)rows + (size_t)r] = a1;
        }
        return;
    }

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 210u;
        __global const char* sc = (__global const char*)(blk + 192u);
        float d = vload_half(104, (__global const half*)blk);
        float d_lo = d * (float)sc[sc_base];
        float d_hi = d * (float)sc[sc_base + 4u];
        uchar4 ql4 = vload4(0, blk + n * 64u + pair * 32u + sub);
        uchar4 qh4 = vload4(0, blk + 128u + n * 32u + sub);
        float4 wlo = (float4)((float)((int)((ql4.x & 0x0Fu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32),
            (float)((int)((ql4.y & 0x0Fu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32),
            (float)((int)((ql4.z & 0x0Fu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32),
            (float)((int)((ql4.w & 0x0Fu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32));
        float4 whi = (float4)((float)((int)((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32),
            (float)((int)((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32),
            (float)((int)((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32),
            (float)((int)((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32));
        uint v_off = b * 256u + n * 128u + pair * 32u + sub;
        float4 v0lo = vload4(0, m0 + v_off);
        float4 v0hi = vload4(0, m0 + v_off + 64u);
        a0 = fma(d_lo, dot(wlo, v0lo), fma(d_hi, dot(whi, v0hi), a0));
        if (batch > 1u) {
            float4 v1lo = vload4(0, m1 + v_off);
            float4 v1hi = vload4(0, m1 + v_off + 64u);
            a1 = fma(d_lo, dot(wlo, v1lo), fma(d_hi, dot(whi, v1hi), a1));
        }
        if (batch > 2u) {
            float4 v2lo = vload4(0, m2 + v_off);
            float4 v2hi = vload4(0, m2 + v_off + 64u);
            a2 = fma(d_lo, dot(wlo, v2lo), fma(d_hi, dot(whi, v2hi), a2));
        }
        if (batch > 3u) {
            float4 v3lo = vload4(0, m3 + v_off);
            float4 v3hi = vload4(0, m3 + v_off + 64u);
            a3 = fma(d_lo, dot(wlo, v3lo), fma(d_hi, dot(whi, v3hi), a3));
        }
    }

    a0 = herald_amd_gfx1200_wave32_sum(a0);
    if (batch > 1u) {
        a1 = herald_amd_gfx1200_wave32_sum(a1);
    }
    if (batch > 2u) {
        a2 = herald_amd_gfx1200_wave32_sum(a2);
    }
    if (batch > 3u) {
        a3 = herald_amd_gfx1200_wave32_sum(a3);
    }
    if (l == 0u) {
        dst[r] = a0;
        if (batch > 1u) {
            dst[(size_t)rows + (size_t)r] = a1;
        }
        if (batch > 2u) {
            dst[(size_t)rows * 2u + (size_t)r] = a2;
        }
        if (batch > 3u) {
            dst[(size_t)rows * 3u + (size_t)r] = a3;
        }
    }
}

/// @brief Wave32 register-tiled small-batch `Q8_0` matrix multiplication (`B <= 15`, `REQ-008`, `REQ-019`, `OCL-005`).
/// @details Processes 4 `Q8_0` blocks per Wave32 iteration (`34` B / `32` elems, 2-byte aligned `vload_half`
///          + `vload4` on `char` weights with no 4-byte integer casts) and tiles up to 8 output tokens
///          per pass using scalar accumulators (`a0..a7`, zero LDS, zero barriers, zero scratch spills).
///          Reads the entire weight matrix once for `batch <= 8`.
///          Must be launched as `global = rows * 32, local = 32` with `(cols % 32) == 0`.
/// @param[out] dst Output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major `Q8_0` weight tensor (`rows * (cols / 32) * 34` bytes).
/// @param[in] mat Input activation matrix `[batch, cols]` floats.
/// @param[in] rows Number of output rows.
/// @param[in] cols Inner dimension (multiple of `32`).
/// @param[in] batch Number of input tokens (`>= 1`).
__kernel void herald_amd_gfx1200_matmat_small_q8_0(
    __global float* dst,
    __global const uchar* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint r = (uint)get_group_id(0);
    if (r >= rows) {
        return;
    }
    uint l = (uint)get_local_id(0);
    uint blk_lane = l >> 3;
    uint sub = (l & 7u) * 4u;
    uint blocks_per_row = cols / 32u;
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 34u);

    for (uint t0 = 0u; t0 < batch; t0 += 8u) {
        uint cnt = min(8u, batch - t0);
        __global const float* x0 = mat + (size_t)(t0 + 0u) * (size_t)cols;
        __global const float* x1 = (cnt >= 2u) ? (mat + (size_t)(t0 + 1u) * (size_t)cols) : x0;
        __global const float* x2 = (cnt >= 3u) ? (mat + (size_t)(t0 + 2u) * (size_t)cols) : x0;
        __global const float* x3 = (cnt >= 4u) ? (mat + (size_t)(t0 + 3u) * (size_t)cols) : x0;
        __global const float* x4 = (cnt >= 5u) ? (mat + (size_t)(t0 + 4u) * (size_t)cols) : x0;
        __global const float* x5 = (cnt >= 6u) ? (mat + (size_t)(t0 + 5u) * (size_t)cols) : x0;
        __global const float* x6 = (cnt >= 7u) ? (mat + (size_t)(t0 + 6u) * (size_t)cols) : x0;
        __global const float* x7 = (cnt == 8u) ? (mat + (size_t)(t0 + 7u) * (size_t)cols) : x0;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (uint b = blk_lane; b < blocks_per_row; b += 4u) {
            __global const uchar* blk = row_ptr + (size_t)b * 34u;
            float d = vload_half(0, (__global const half*)blk);
            char4 q4 = vload4(0, (__global const char*)(blk + 2u) + sub);
            float4 w4 = (float4)((float)q4.x, (float)q4.y, (float)q4.z, (float)q4.w) * d;
            uint v_off = b * 32u + sub;

            a0 += dot(w4, vload4(0, x0 + v_off));
            if (cnt >= 2u) {
                a1 += dot(w4, vload4(0, x1 + v_off));
            }
            if (cnt >= 3u) {
                a2 += dot(w4, vload4(0, x2 + v_off));
            }
            if (cnt >= 4u) {
                a3 += dot(w4, vload4(0, x3 + v_off));
            }
            if (cnt >= 5u) {
                a4 += dot(w4, vload4(0, x4 + v_off));
            }
            if (cnt >= 6u) {
                a5 += dot(w4, vload4(0, x5 + v_off));
            }
            if (cnt >= 7u) {
                a6 += dot(w4, vload4(0, x6 + v_off));
            }
            if (cnt == 8u) {
                a7 += dot(w4, vload4(0, x7 + v_off));
            }
        }

        a0 = herald_amd_gfx1200_wave32_sum(a0);
        if (l == 0u) {
            dst[(size_t)(t0 + 0u) * (size_t)rows + (size_t)r] = a0;
        }
        if (cnt >= 2u) {
            a1 = herald_amd_gfx1200_wave32_sum(a1);
            if (l == 0u) {
                dst[(size_t)(t0 + 1u) * (size_t)rows + (size_t)r] = a1;
            }
        }
        if (cnt >= 3u) {
            a2 = herald_amd_gfx1200_wave32_sum(a2);
            if (l == 0u) {
                dst[(size_t)(t0 + 2u) * (size_t)rows + (size_t)r] = a2;
            }
        }
        if (cnt >= 4u) {
            a3 = herald_amd_gfx1200_wave32_sum(a3);
            if (l == 0u) {
                dst[(size_t)(t0 + 3u) * (size_t)rows + (size_t)r] = a3;
            }
        }
        if (cnt >= 5u) {
            a4 = herald_amd_gfx1200_wave32_sum(a4);
            if (l == 0u) {
                dst[(size_t)(t0 + 4u) * (size_t)rows + (size_t)r] = a4;
            }
        }
        if (cnt >= 6u) {
            a5 = herald_amd_gfx1200_wave32_sum(a5);
            if (l == 0u) {
                dst[(size_t)(t0 + 5u) * (size_t)rows + (size_t)r] = a5;
            }
        }
        if (cnt >= 7u) {
            a6 = herald_amd_gfx1200_wave32_sum(a6);
            if (l == 0u) {
                dst[(size_t)(t0 + 6u) * (size_t)rows + (size_t)r] = a6;
            }
        }
        if (cnt == 8u) {
            a7 = herald_amd_gfx1200_wave32_sum(a7);
            if (l == 0u) {
                dst[(size_t)(t0 + 7u) * (size_t)rows + (size_t)r] = a7;
            }
        }
    }
}

/// @brief Stage 1 of Split-K FlashDecoding GQA attention for `head_dim == 256` (`REQ-009`, `OCL-002`).
/// @brief Stage 1 of Wave32 `ds_bpermute` GQA-grouped Split-K FlashDecoding (`REQ-009`, `REQ-019`, `OCL-005`).
/// @details Partitions `[0, seq_len)` across `split_k` workgroups per query head using zero LDS and
///          zero barriers per KV token via `__builtin_amdgcn_ds_bpermute`. Each Wave32 holds all 256
///          elements of one query head (`8` floats/lane). Grouping `waves_per_wg` query heads that
///          share the same KV head inside one workgroup lets them share L1 KV cache reads automatically.
///          Must be launched as `global = (num_q_heads * 32, split_k), local = (waves_per_wg * 32, 1)`.
/// @param[out] partial_out Unnormalized numerator buffer `[num_q_heads, split_k, 256]`.
/// @param[out] partial_max Per-split running max buffer `[num_q_heads, split_k]`.
/// @param[out] partial_denom Per-split running denominator buffer `[num_q_heads, split_k]`.
/// @param[in] q Query tensor of shape `[num_q_heads, 256]` floats.
/// @param[in] k_cache Byte-addressed token-major key cache `[max_seq, num_kv_heads, 256]`.
/// @param[in] v_cache Byte-addressed token-major value cache `[max_seq, num_kv_heads, 256]`.
/// @param[in] num_q_heads Number of query heads.
/// @param[in] num_kv_heads Number of key/value heads (divides `num_q_heads`).
/// @param[in] seq_len Total cached sequence length (`>= 1`).
/// @param[in] split_k Number of sequence-axis partitions per head.
/// @param[in] scale Attention scaling factor (`1 / sqrt(256)`).
/// @param[in] kv_type Active KV cache storage format (`0 = F32, 1 = F16, 2 = Q8_0, 3 = Q4_0`).
__kernel void herald_amd_gfx1200_gqa_splitk_stage1(
    __global float* partial_out,
    __global float* partial_max,
    __global float* partial_denom,
    __global const float* q,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    uint num_q_heads,
    uint num_kv_heads,
    uint seq_len,
    uint split_k,
    float scale,
    uint kv_type)
{
    uint lid = (uint)get_local_id(0);
    uint lane = lid & 31u;
    uint wave = lid >> 5;
    uint waves_per_wg = (uint)get_local_size(0) >> 5;
    uint qh = (uint)get_group_id(0) * waves_per_wg + wave;
    if (qh >= num_q_heads) {
        return;
    }
    uint s = (uint)get_group_id(1);
    uint group_size = num_q_heads / num_kv_heads;
    uint kvh = qh / group_size;
    uint chunk = (seq_len + split_k - 1u) / split_k;
    uint t_start = s * chunk;
    uint t_end = min(seq_len, t_start + chunk);
    size_t meta_idx = (size_t)qh * (size_t)split_k + (size_t)s;

    if (t_start >= t_end) {
        // Mark empty tail splits with denom = 0 so stage 2 skips them without producing NaN.
        __global float4* p4 = (__global float4*)partial_out;
        p4[meta_idx * 64u + lane] = (float4)(0.0f);
        p4[meta_idx * 64u + 32u + lane] = (float4)(0.0f);
        if (lane == 0u) {
            partial_max[meta_idx] = -FLT_MAX;
            partial_denom[meta_idx] = 0.0f;
        }
        return;
    }

    __global const float4* q4 = (__global const float4*)q;
    size_t q4_base = (size_t)qh * 64u;
    size_t row_bytes = herald_kv_bytes(kv_type, (size_t)num_kv_heads * 256u);
    size_t head_bytes = herald_kv_bytes(kv_type, 256u);
    size_t kvh_byte_off = (size_t)kvh * head_bytes;

    float4 q_lo = q4[q4_base + lane];
    float4 q_hi = q4[q4_base + 32u + lane];
    float4 acc_lo = (float4)(0.0f);
    float4 acc_hi = (float4)(0.0f);
    float running_max = -FLT_MAX;
    float running_denom = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        size_t head_off = (size_t)t * row_bytes + kvh_byte_off;
        float4 k_lo = herald_kv_load4_256(k_cache, head_off, lane, kv_type);
        float4 k_hi = herald_kv_load4_256(k_cache, head_off, lane + 32u, kv_type);
        float score = herald_amd_gfx1200_wave32_sum(dot(q_lo, k_lo) + dot(q_hi, k_hi)) * scale;
        float new_max = (t == t_start) ? score : fmax(running_max, score);
        float rescale = (t == t_start) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_denom = fma(running_denom, rescale, w);
        running_max = new_max;
        float4 v_lo = herald_kv_load4_256(v_cache, head_off, lane, kv_type);
        float4 v_hi = herald_kv_load4_256(v_cache, head_off, lane + 32u, kv_type);
        acc_lo = fma(acc_lo, (float4)(rescale), (float4)(w)*v_lo);
        acc_hi = fma(acc_hi, (float4)(rescale), (float4)(w)*v_hi);
    }

    __global float4* p4 = (__global float4*)partial_out;
    p4[meta_idx * 64u + lane] = acc_lo;
    p4[meta_idx * 64u + 32u + lane] = acc_hi;
    if (lane == 0u) {
        partial_max[meta_idx] = running_max;
        partial_denom[meta_idx] = running_denom;
    }
}

/// @brief Stage 2 of Wave32 Split-K FlashDecoding combining per-split log-sum-exp accumulators (`REQ-009`, `OCL-005`).
/// @details Must be launched as `global = num_q_heads * 32, local = 32` for `head_dim == 256`.
///          Finds the global max across non-empty splits (`partial_denom > 0.0f`), rescales each split's
///          numerator and denominator by `exp(split_max - global_max)`, and normalizes the final output.
/// @param[out] out Final attention output tensor `[num_q_heads, 256]`.
/// @param[in] partial_out Unnormalized numerator buffer from stage 1 `[num_q_heads, split_k, 256]`.
/// @param[in] partial_max Per-split running max buffer `[num_q_heads, split_k]`.
/// @param[in] partial_denom Per-split running denominator buffer `[num_q_heads, split_k]`.
/// @param[in] num_q_heads Number of query heads.
/// @param[in] split_k Number of sequence-axis partitions per head.
__kernel void herald_amd_gfx1200_gqa_splitk_combine(
    __global float* out,
    __global const float* partial_out,
    __global const float* partial_max,
    __global const float* partial_denom,
    uint num_q_heads,
    uint split_k)
{
    uint qh = (uint)get_group_id(0);
    if (qh >= num_q_heads) {
        return;
    }
    uint lane = (uint)get_local_id(0) & 31u;
    size_t meta_base = (size_t)qh * (size_t)split_k;

    float global_max = -FLT_MAX;
    for (uint s = 0u; s < split_k; ++s) {
        if (partial_denom[meta_base + s] > 0.0f) {
            global_max = fmax(global_max, partial_max[meta_base + s]);
        }
    }

    __global const float4* p4 = (__global const float4*)partial_out;
    float4 num_lo = (float4)(0.0f);
    float4 num_hi = (float4)(0.0f);
    float den = 0.0f;
    for (uint s = 0u; s < split_k; ++s) {
        float ds = partial_denom[meta_base + s];
        // Skip empty splits so exp(-FLT_MAX - global_max) cannot underflow or propagate NaN.
        if (ds > 0.0f) {
            float sc = exp(partial_max[meta_base + s] - global_max);
            num_lo = fma(p4[(meta_base + s) * 64u + lane], (float4)(sc), num_lo);
            num_hi = fma(p4[(meta_base + s) * 64u + 32u + lane], (float4)(sc), num_hi);
            den = fma(ds, sc, den);
        }
    }
    float inv_den = 1.0f / den;
    __global float4* out4 = (__global float4*)out;
    out4[(size_t)qh * 64u + lane] = num_lo * inv_den;
    out4[(size_t)qh * 64u + 32u + lane] = num_hi * inv_den;
}

// ============================================================================
// Section 6: RDNA 4 Register-Resident Batched Gated DeltaNet Prefill

/// @brief Register-resident batched Gated DeltaNet step for `head_dim == 128` on AMD `gfx1200` (`REQ-008`, `REQ-009`, `OCL-005`).
/// @details Keeps each head's `128x128` recurrent state matrix partitioned across 256 lanes (`float s[64]`
///          per lane) across the entire `t = 0..batch-1` loop, loading and storing global `state` once
///          per kernel launch instead of `2 * batch` times. Must be launched as
///          `global = num_heads * 256, local = 256` with `head_dim == 128`.
/// @param[out] out Output tensor `[batch, num_heads, 128]` floats.
/// @param[in,out] state Recurrent state tensor `[num_heads, 128, 128]` floats.
/// @param[in] q Query tensor `[batch, num_heads, 128]` floats.
/// @param[in] k Key tensor `[batch, num_heads, 128]` floats.
/// @param[in] v Value tensor `[batch, num_heads, 128]` floats.
/// @param[in] decay Decay scalars `[batch, num_heads]` floats.
/// @param[in] beta Beta scalars `[batch, num_heads]` floats.
/// @param[in] num_heads Number of value/state heads.
/// @param[in] head_dim Square state matrix dimension per head (must be `128`).
/// @param[in] batch Number of tokens to process sequentially.
__kernel void herald_amd_gfx1200_gated_deltanet_batch(
    __global float* out,
    __global float* state,
    __global const float* q,
    __global const float* k,
    __global const float* v,
    __global const float* decay,
    __global const float* beta,
    uint num_heads,
    uint head_dim,
    uint batch)
{
    uint h = (uint)get_group_id(0);
    if (h >= num_heads || head_dim != 128u) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint j = lid & 127u;
    uint half_r = lid >> 7;
    uint r_base = half_r * 64u;
    uint vec_total = num_heads * 128u;
    size_t s_base = (size_t)h * (size_t)(128u * 128u);

    __local float k_loc[128];
    __local float q_loc[128];
    __local float half_pred[128];
    __local float half_acc[128];

    // Load the entire 128x128 state tile into per-lane registers once for the whole prefill chunk.
    float s[64];
#pragma unroll
    for (uint i = 0u; i < 64u; ++i) {
        s[i] = state[s_base + (size_t)(r_base + i) * 128u + (size_t)j];
    }

    for (uint t = 0u; t < batch; ++t) {
        size_t vec_base = (size_t)t * (size_t)vec_total + (size_t)(h * 128u);
        size_t h_idx = (size_t)t * (size_t)num_heads + (size_t)h;
        float g = decay[h_idx];
        float b = beta[h_idx];
        if (half_r == 0u) {
            k_loc[j] = k[vec_base + j];
        } else {
            q_loc[j] = q[vec_base + j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float pred_part = 0.0f;
#pragma unroll
        for (uint i = 0u; i < 64u; ++i) {
            pred_part = fma(s[i] * g, k_loc[r_base + i], pred_part);
        }
        if (half_r == 1u) {
            half_pred[j] = pred_part;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (half_r == 0u) {
            half_pred[j] = b * (v[vec_base + j] - (pred_part + half_pred[j]));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float b_err = half_pred[j];
        float acc_part = 0.0f;
#pragma unroll
        for (uint i = 0u; i < 64u; ++i) {
            s[i] = fma(s[i], g, b_err * k_loc[r_base + i]);
            acc_part = fma(s[i], q_loc[r_base + i], acc_part);
        }
        if (half_r == 1u) {
            half_acc[j] = acc_part;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (half_r == 0u) {
            out[vec_base + j] = acc_part + half_acc[j];
        }
    }

    // Flush the updated state back to global memory once at the end of the chunk.
#pragma unroll
    for (uint i = 0u; i < 64u; ++i) {
        state[s_base + (size_t)(r_base + i) * 128u + (size_t)j] = s[i];
    }
}

// ============================================================================
// Section 7: Native RDNA 4 (gfx1200) 16x16x16 WMMA Batched Prefill GEMM Kernels
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

/// @brief Stores a `16x16` Wave32 WMMA output fragment to row-major `[batch, rows]` (`REQ-008`, `OCL-005`).
/// @details Per empirically verified `AMD RDNA4 ISA` (`gfx1200`) Wave32 fragment mapping,
///          lane `(hgrp * 16 + lane16)` holds `c.s[i] = C[m = hgrp * 8 + i, n = lane16]`.
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] acc Eight FP32 accumulator lanes for the calling thread.
/// @param[in] t_base Base token index (`m` row) for `acc.s0`.
/// @param[in] r Weight row index (`n` column) for this lane.
/// @param[in] rows Number of output columns (weight rows).
/// @param[in] batch Number of tokens in the batch.
static inline void herald_amd_gfx1200_store_wmma_tile(
    __global float* dst,
    float8 acc,
    uint t_base,
    uint r,
    uint rows,
    uint batch)
{
    if (r >= rows) {
        return;
    }
    if (t_base + 0u < batch) {
        dst[(size_t)(t_base + 0u) * (size_t)rows + (size_t)r] = acc.s0;
    }
    if (t_base + 1u < batch) {
        dst[(size_t)(t_base + 1u) * (size_t)rows + (size_t)r] = acc.s1;
    }
    if (t_base + 2u < batch) {
        dst[(size_t)(t_base + 2u) * (size_t)rows + (size_t)r] = acc.s2;
    }
    if (t_base + 3u < batch) {
        dst[(size_t)(t_base + 3u) * (size_t)rows + (size_t)r] = acc.s3;
    }
    if (t_base + 4u < batch) {
        dst[(size_t)(t_base + 4u) * (size_t)rows + (size_t)r] = acc.s4;
    }
    if (t_base + 5u < batch) {
        dst[(size_t)(t_base + 5u) * (size_t)rows + (size_t)r] = acc.s5;
    }
    if (t_base + 6u < batch) {
        dst[(size_t)(t_base + 6u) * (size_t)rows + (size_t)r] = acc.s6;
    }
    if (t_base + 7u < batch) {
        dst[(size_t)(t_base + 7u) * (size_t)rows + (size_t)r] = acc.s7;
    }
}

/// @brief Native RDNA 4 `v_wmma_f32_16x16x16_f16` batched `Q4_K` GEMM `dst = mat * weights^T` (`REQ-008`, `REQ-009`, `OCL-005`).
/// @details Uses a `64x64x64` workgroup tile across 4 Wave32s (`global = (ceil(rows/64)*128, ceil(batch/64)), local = (128, 1)`).
///          Each super-block is processed in 4 `BK=64` stages (8 barriers/super-block vs 16 in `generic/Quant.cl`).
///          Dequantizes `Q4_K` into `half` LDS (`Bs[64][72]`, bank-conflict-free `vload8`) using 32-bit `uint4` loads.
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major `Q4_K` weight tensor (`rows * (cols / 256) * 144` bytes).
/// @param[in] mat Token-major FP32 input matrix `[batch, cols]` floats.
/// @param[in] rows Number of output columns (weight rows).
/// @param[in] cols Inner dimension (must be a multiple of `256`).
/// @param[in] batch Number of prompt tokens in the batch.
__kernel void herald_amd_gfx1200_matmat_wmma_q4_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint wg_t = (uint)get_group_id(1) * 64u;
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint wt = wid >> 1;
    uint wr = wid & 1u;

    // Stride 72 halfs (144 bytes) keeps every row 16-byte aligned and avoids LDS bank conflicts on vload8.
    __local half As[64][72];
    __local half Bs[64][72];

    float8 acc00 = (float8)(0.0f);
    float8 acc01 = (float8)(0.0f);
    float8 acc10 = (float8)(0.0f);
    float8 acc11 = (float8)(0.0f);

    uint bpr = cols / 256u;
    uint lr = lid >> 1;
    uint bk_half = (lid & 1u) * 16u;
    uint gr = wg_r + lr;
    uint at = lid >> 1;
    uint ak = (lid & 1u) * 32u;
    uint gt = wg_t + at;

    for (uint b = 0u; b < bpr; ++b) {
        __global const uchar* blk = (gr < rows) ? (weights + ((size_t)gr * (size_t)bpr + (size_t)b) * 144u) : weights;
        float d = (gr < rows) ? vload_half(0, (__global const half*)blk) : 0.0f;
        float dmin = (gr < rows) ? vload_half(1, (__global const half*)blk) : 0.0f;
        __global const uint* sc_u = (__global const uint*)(blk + 4u);
        uint s0 = (gr < rows) ? sc_u[0] : 0u;
        uint s1 = (gr < rows) ? sc_u[1] : 0u;
        uint s2 = (gr < rows) ? sc_u[2] : 0u;

        float ds[8];
        float dm[8];
#pragma unroll
        for (uint sb = 0u; sb < 8u; ++sb) {
            uint sc = 0u;
            uint mn = 0u;
            if (sb < 4u) {
                uint sh = sb * 8u;
                sc = (s0 >> sh) & 63u;
                mn = (s1 >> sh) & 63u;
            } else {
                uint j = sb - 4u;
                uint b2 = (s2 >> (j * 8u)) & 0xFFu;
                sc = (b2 & 0x0Fu) | (((s0 >> (j * 8u + 6u)) & 3u) << 4);
                mn = (b2 >> 4) | (((s1 >> (j * 8u + 6u)) & 3u) << 4);
            }
            ds[sb] = d * (float)sc;
            dm[sb] = -(dmin * (float)mn);
        }

        for (uint ch = 0u; ch < 4u; ++ch) {
            uint k_base = b * 256u + ch * 64u;
            if (gt < batch) {
                __global const float* mp = mat + (size_t)gt * (size_t)cols + k_base + ak;
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    float4 v = vload4(i, mp);
                    vstore4(convert_half4(v), 0, &As[at][ak + i * 4u]);
                }
            } else {
                half4 z = (half4)(0.0h);
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    vstore4(z, 0, &As[at][ak + i * 4u]);
                }
            }

            if (gr < rows) {
                // Q4_K block size (144) is 4-byte aligned, so uint4 loads are always safe.
                uint4 qv = vload4(0, (__global const uint*)(blk + 16u + ch * 32u + bk_half));
                float d0 = ds[ch * 2u];
                float m0 = dm[ch * 2u];
                float d1 = ds[ch * 2u + 1u];
                float m1 = dm[ch * 2u + 1u];
                uint words[4] = { qv.x, qv.y, qv.z, qv.w };
#pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    uint wd = words[w];
                    half4 lo = (half4)((half)fma(d0, (float)(wd & 0x0Fu), m0),
                        (half)fma(d0, (float)((wd >> 8) & 0x0Fu), m0),
                        (half)fma(d0, (float)((wd >> 16) & 0x0Fu), m0),
                        (half)fma(d0, (float)((wd >> 24) & 0x0Fu), m0));
                    half4 hi = (half4)((half)fma(d1, (float)((wd >> 4) & 0x0Fu), m1),
                        (half)fma(d1, (float)((wd >> 12) & 0x0Fu), m1),
                        (half)fma(d1, (float)((wd >> 20) & 0x0Fu), m1),
                        (half)fma(d1, (float)((wd >> 28) & 0x0Fu), m1));
                    vstore4(lo, 0, &Bs[lr][bk_half + w * 4u]);
                    vstore4(hi, 0, &Bs[lr][32u + bk_half + w * 4u]);
                }
            } else {
                half4 z = (half4)(0.0h);
#pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    vstore4(z, 0, &Bs[lr][bk_half + w * 4u]);
                    vstore4(z, 0, &Bs[lr][32u + bk_half + w * 4u]);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 16u) {
                uint k_off = kk + hgrp * 8u;
                half8 a0 = vload8(0, &As[wt * 32u + lane16][k_off]);
                half8 a1 = vload8(0, &As[wt * 32u + 16u + lane16][k_off]);
                half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc00);
                acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc01);
                acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc10);
                acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc11);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    uint t0 = wg_t + wt * 32u + hgrp * 8u;
    uint r0 = wg_r + wr * 32u + lane16;
    herald_amd_gfx1200_store_wmma_tile(dst, acc00, t0, r0, rows, batch);
    herald_amd_gfx1200_store_wmma_tile(dst, acc01, t0, r0 + 16u, rows, batch);
    herald_amd_gfx1200_store_wmma_tile(dst, acc10, t0 + 16u, r0, rows, batch);
    herald_amd_gfx1200_store_wmma_tile(dst, acc11, t0 + 16u, r0 + 16u, rows, batch);
}

/// @brief Native RDNA 4 `v_wmma_f32_16x16x16_f16` batched `Q5_K` GEMM `dst = mat * weights^T` (`REQ-008`, `REQ-009`, `OCL-005`).
/// @details Uses the same `64x64x64` Wave32 WMMA tile layout as `herald_amd_gfx1200_matmat_wmma_q4_k`.
///          Loads the `32`-byte `qh` high-bit plane once per 176-byte super-block via `uint4`.
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major `Q5_K` weight tensor (`rows * (cols / 256) * 176` bytes).
/// @param[in] mat Token-major FP32 input matrix `[batch, cols]` floats.
/// @param[in] rows Number of output columns (weight rows).
/// @param[in] cols Inner dimension (must be a multiple of `256`).
/// @param[in] batch Number of prompt tokens in the batch.
__kernel void herald_amd_gfx1200_matmat_wmma_q5_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint wg_t = (uint)get_group_id(1) * 64u;
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint wt = wid >> 1;
    uint wr = wid & 1u;

    __local half As[64][72];
    __local half Bs[64][72];

    float8 acc00 = (float8)(0.0f);
    float8 acc01 = (float8)(0.0f);
    float8 acc10 = (float8)(0.0f);
    float8 acc11 = (float8)(0.0f);

    uint bpr = cols / 256u;
    uint lr = lid >> 1;
    uint bk_half = (lid & 1u) * 16u;
    uint gr = wg_r + lr;
    uint at = lid >> 1;
    uint ak = (lid & 1u) * 32u;
    uint gt = wg_t + at;

    for (uint b = 0u; b < bpr; ++b) {
        __global const uchar* blk = (gr < rows) ? (weights + ((size_t)gr * (size_t)bpr + (size_t)b) * 176u) : weights;
        float d = (gr < rows) ? vload_half(0, (__global const half*)blk) : 0.0f;
        float dmin = (gr < rows) ? vload_half(1, (__global const half*)blk) : 0.0f;
        __global const uint* sc_u = (__global const uint*)(blk + 4u);
        uint s0 = (gr < rows) ? sc_u[0] : 0u;
        uint s1 = (gr < rows) ? sc_u[1] : 0u;
        uint s2 = (gr < rows) ? sc_u[2] : 0u;
        uint4 qh4 = (gr < rows) ? vload4(0, (__global const uint*)(blk + 16u + bk_half)) : (uint4)(0u);
        uint qh_words[4] = { qh4.x, qh4.y, qh4.z, qh4.w };

        float ds[8];
        float dm[8];
#pragma unroll
        for (uint sb = 0u; sb < 8u; ++sb) {
            uint sc = 0u;
            uint mn = 0u;
            if (sb < 4u) {
                uint sh = sb * 8u;
                sc = (s0 >> sh) & 63u;
                mn = (s1 >> sh) & 63u;
            } else {
                uint j = sb - 4u;
                uint b2 = (s2 >> (j * 8u)) & 0xFFu;
                sc = (b2 & 0x0Fu) | (((s0 >> (j * 8u + 6u)) & 3u) << 4);
                mn = (b2 >> 4) | (((s1 >> (j * 8u + 6u)) & 3u) << 4);
            }
            ds[sb] = d * (float)sc;
            dm[sb] = -(dmin * (float)mn);
        }

        for (uint ch = 0u; ch < 4u; ++ch) {
            uint k_base = b * 256u + ch * 64u;
            if (gt < batch) {
                __global const float* mp = mat + (size_t)gt * (size_t)cols + k_base + ak;
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    float4 v = vload4(i, mp);
                    vstore4(convert_half4(v), 0, &As[at][ak + i * 4u]);
                }
            } else {
                half4 z = (half4)(0.0h);
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    vstore4(z, 0, &As[at][ak + i * 4u]);
                }
            }

            if (gr < rows) {
                uint4 ql4 = vload4(0, (__global const uint*)(blk + 48u + ch * 32u + bk_half));
                uint ql_words[4] = { ql4.x, ql4.y, ql4.z, ql4.w };
                uint bit0 = ch * 2u;
                uint bit1 = bit0 + 1u;
                float d0 = ds[bit0];
                float m0 = dm[bit0];
                float d1 = ds[bit1];
                float m1 = dm[bit1];
#pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    uint wd = ql_words[w];
                    uint hd = qh_words[w];
                    uint q0_0 = (wd & 0x0Fu) | ((((hd >> 0) >> bit0) & 1u) << 4);
                    uint q0_1 = ((wd >> 8) & 0x0Fu) | ((((hd >> 8) >> bit0) & 1u) << 4);
                    uint q0_2 = ((wd >> 16) & 0x0Fu) | ((((hd >> 16) >> bit0) & 1u) << 4);
                    uint q0_3 = ((wd >> 24) & 0x0Fu) | ((((hd >> 24) >> bit0) & 1u) << 4);
                    uint q1_0 = ((wd >> 4) & 0x0Fu) | ((((hd >> 0) >> bit1) & 1u) << 4);
                    uint q1_1 = ((wd >> 12) & 0x0Fu) | ((((hd >> 8) >> bit1) & 1u) << 4);
                    uint q1_2 = ((wd >> 20) & 0x0Fu) | ((((hd >> 16) >> bit1) & 1u) << 4);
                    uint q1_3 = ((wd >> 28) & 0x0Fu) | ((((hd >> 24) >> bit1) & 1u) << 4);
                    vstore4((half4)((half)fma(d0, (float)q0_0, m0),
                                (half)fma(d0, (float)q0_1, m0),
                                (half)fma(d0, (float)q0_2, m0),
                                (half)fma(d0, (float)q0_3, m0)),
                        0, &Bs[lr][bk_half + w * 4u]);
                    vstore4((half4)((half)fma(d1, (float)q1_0, m1),
                                (half)fma(d1, (float)q1_1, m1),
                                (half)fma(d1, (float)q1_2, m1),
                                (half)fma(d1, (float)q1_3, m1)),
                        0, &Bs[lr][32u + bk_half + w * 4u]);
                }
            } else {
                half4 z = (half4)(0.0h);
#pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    vstore4(z, 0, &Bs[lr][bk_half + w * 4u]);
                    vstore4(z, 0, &Bs[lr][32u + bk_half + w * 4u]);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 16u) {
                uint k_off = kk + hgrp * 8u;
                half8 a0 = vload8(0, &As[wt * 32u + lane16][k_off]);
                half8 a1 = vload8(0, &As[wt * 32u + 16u + lane16][k_off]);
                half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc00);
                acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc01);
                acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc10);
                acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc11);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    uint t0 = wg_t + wt * 32u + hgrp * 8u;
    uint r0 = wg_r + wr * 32u + lane16;
    herald_amd_gfx1200_store_wmma_tile(dst, acc00, t0, r0, rows, batch);
    herald_amd_gfx1200_store_wmma_tile(dst, acc01, t0, r0 + 16u, rows, batch);
    herald_amd_gfx1200_store_wmma_tile(dst, acc10, t0 + 16u, r0, rows, batch);
    herald_amd_gfx1200_store_wmma_tile(dst, acc11, t0 + 16u, r0 + 16u, rows, batch);
}

/// @brief Native RDNA 4 `v_wmma_f32_16x16x16_f16` batched `Q6_K` GEMM `dst = mat * weights^T` (`REQ-008`, `REQ-009`, `OCL-005`).
/// @details Uses the same `64x64x64` Wave32 WMMA tile layout as `herald_amd_gfx1200_matmat_wmma_q4_k`.
///          Uses byte (`uchar`) loads for `ql`/`qh` because `Q6_K` super-blocks are `210` bytes (2-byte aligned).
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major `Q6_K` weight tensor (`rows * (cols / 256) * 210` bytes).
/// @param[in] mat Token-major FP32 input matrix `[batch, cols]` floats.
/// @param[in] rows Number of output columns (weight rows).
/// @param[in] cols Inner dimension (must be a multiple of `256`).
/// @param[in] batch Number of prompt tokens in the batch.
__kernel void herald_amd_gfx1200_matmat_wmma_q6_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint wg_t = (uint)get_group_id(1) * 64u;
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint wt = wid >> 1;
    uint wr = wid & 1u;

    __local half As[64][72];
    __local half Bs[64][72];

    float8 acc00 = (float8)(0.0f);
    float8 acc01 = (float8)(0.0f);
    float8 acc10 = (float8)(0.0f);
    float8 acc11 = (float8)(0.0f);

    uint bpr = cols / 256u;
    uint lr = lid >> 1;
    uint sc_sub = lid & 1u;
    uint bk_half = sc_sub * 16u;
    uint gr = wg_r + lr;
    uint at = lid >> 1;
    uint ak = (lid & 1u) * 32u;
    uint gt = wg_t + at;

    for (uint b = 0u; b < bpr; ++b) {
        __global const uchar* blk = (gr < rows) ? (weights + ((size_t)gr * (size_t)bpr + (size_t)b) * 210u) : weights;
        float d = (gr < rows) ? vload_half(104, (__global const half*)blk) : 0.0f;
        __global const uchar* ql = blk;
        __global const uchar* qh = blk + 128u;
        __global const char* sc = (__global const char*)(blk + 192u);

        for (uint ch = 0u; ch < 4u; ++ch) {
            uint k_base = b * 256u + ch * 64u;
            if (gt < batch) {
                __global const float* mp = mat + (size_t)gt * (size_t)cols + k_base + ak;
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    float4 v = vload4(i, mp);
                    vstore4(convert_half4(v), 0, &As[at][ak + i * 4u]);
                }
            } else {
                half4 z = (half4)(0.0h);
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    vstore4(z, 0, &As[at][ak + i * 4u]);
                }
            }

            if (gr < rows) {
                uint n = ch >> 1;
                uint use_hi = ch & 1u;
                uint q_part0 = use_hi * 2u;
                uint q_part1 = q_part0 + 1u;
                uint qh_sh0 = q_part0 * 2u;
                uint qh_sh1 = q_part1 * 2u;
                float d0 = d * (float)sc[n * 8u + q_part0 * 2u + sc_sub];
                float d1 = d * (float)sc[n * 8u + q_part1 * 2u + sc_sub];
#pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    // Q6_K super-blocks are 210 bytes (2-byte aligned); use byte loads.
                    uchar ql0 = ql[n * 64u + bk_half + i];
                    uchar ql1 = ql[n * 64u + 32u + bk_half + i];
                    uchar qhv = qh[n * 32u + bk_half + i];
                    uint lo0 = use_hi ? (ql0 >> 4) : (ql0 & 0x0Fu);
                    uint lo1 = use_hi ? (ql1 >> 4) : (ql1 & 0x0Fu);
                    int q6_0 = (int)(lo0 | (((qhv >> qh_sh0) & 3u) << 4)) - 32;
                    int q6_1 = (int)(lo1 | (((qhv >> qh_sh1) & 3u) << 4)) - 32;
                    Bs[lr][bk_half + i] = (half)(d0 * (float)q6_0);
                    Bs[lr][32u + bk_half + i] = (half)(d1 * (float)q6_1);
                }
            } else {
                half4 z = (half4)(0.0h);
#pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    vstore4(z, 0, &Bs[lr][bk_half + w * 4u]);
                    vstore4(z, 0, &Bs[lr][32u + bk_half + w * 4u]);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
            for (uint kk = 0u; kk < 64u; kk += 16u) {
                uint k_off = kk + hgrp * 8u;
                half8 a0 = vload8(0, &As[wt * 32u + lane16][k_off]);
                half8 a1 = vload8(0, &As[wt * 32u + 16u + lane16][k_off]);
                half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc00);
                acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc01);
                acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc10);
                acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc11);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    uint t0 = wg_t + wt * 32u + hgrp * 8u;
    uint r0 = wg_r + wr * 32u + lane16;
    herald_amd_gfx1200_store_wmma_tile(dst, acc00, t0, r0, rows, batch);
    herald_amd_gfx1200_store_wmma_tile(dst, acc01, t0, r0 + 16u, rows, batch);
    herald_amd_gfx1200_store_wmma_tile(dst, acc10, t0 + 16u, r0, rows, batch);
    herald_amd_gfx1200_store_wmma_tile(dst, acc11, t0 + 16u, r0 + 16u, rows, batch);
}

/// @brief Native RDNA 4 `v_wmma_f32_16x16x16_f16` batched `Q8_0` matrix multiplication (`REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Computes `dst = mat * weights^T` using a `64x64` output tile (`128` work-items = `4` Wave32s)
///          and `K = 64` (2 `Q8_0` blocks) per iteration. Each work-item loads 32 FP32 activations into
///          `As[64][64]` (`half`) and dequantizes 32 `Q8_0` weights (`8 x vload4(char)`) into `Bs[64][64]` (`half`).
///          Must be launched as `global = (ceil(rows/64)*128, ceil(batch/64)), local = (128, 1)` with `cols % 64 == 0`.
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major `Q8_0` weight tensor (`rows * (cols / 32) * 34` bytes).
/// @param[in] mat Token-major FP32 input matrix `[batch, cols]` floats.
/// @param[in] rows Number of output rows.
/// @param[in] cols Inner dimension (must be a multiple of `64`).
/// @param[in] batch Number of tokens in the batch.
__kernel void herald_amd_gfx1200_matmat_wmma_q8_0(
    __global float* dst,
    __global const uchar* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint wg_t = (uint)get_group_id(1) * 64u;
    uint lid = (uint)get_local_id(0);
    uint wave = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint wt = wave >> 1;
    uint wr = wave & 1u;

    __local half As[64][64];
    __local half Bs[64][64];

    float8 acc00 = (float8)(0.0f);
    float8 acc01 = (float8)(0.0f);
    float8 acc10 = (float8)(0.0f);
    float8 acc11 = (float8)(0.0f);

    uint at = lid >> 1;
    uint ak = (lid & 1u) * 32u;
    uint gt = wg_t + at;
    uint lr = lid >> 1;
    uint bk = (lid & 1u) * 32u;
    uint gr = wg_r + lr;
    uint blocks_per_row = cols / 32u;

    for (uint k_base = 0u; k_base < cols; k_base += 64u) {
        if (gt < batch) {
            __global const float* mp = mat + (size_t)gt * (size_t)cols + k_base + ak;
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                float4 v = vload4(i, mp);
                vstore4(convert_half4(v), 0, &As[at][ak + i * 4u]);
            }
        } else {
            half4 z = (half4)(0.0h);
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                vstore4(z, 0, &As[at][ak + i * 4u]);
            }
        }

        if (gr < rows) {
            uint b = (k_base + bk) / 32u;
            __global const uchar* blk = weights + (((size_t)gr * (size_t)blocks_per_row + (size_t)b) * 34u);
            half d = (half)vload_half(0, (__global const half*)blk);
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                char4 q4 = vload4(i, (__global const char*)(blk + 2u));
                half4 h4 = (half4)((half)q4.x, (half)q4.y, (half)q4.z, (half)q4.w) * d;
                vstore4(h4, 0, &Bs[lr][bk + i * 4u]);
            }
        } else {
            half4 z = (half4)(0.0h);
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                vstore4(z, 0, &Bs[lr][bk + i * 4u]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
        for (uint kk = 0u; kk < 64u; kk += 16u) {
            uint k_off = kk + hgrp * 8u;
            half8 a0 = vload8(0, &As[wt * 32u + lane16][k_off]);
            half8 a1 = vload8(0, &As[wt * 32u + 16u + lane16][k_off]);
            half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
            half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
            acc00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc00);
            acc01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc01);
            acc10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc10);
            acc11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc11);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    uint t0 = wg_t + wt * 32u + hgrp * 8u;
    uint r0 = wg_r + wr * 32u + lane16;
    herald_amd_gfx1200_store_wmma_tile(dst, acc00, t0, r0, rows, batch);
    herald_amd_gfx1200_store_wmma_tile(dst, acc01, t0, r0 + 16u, rows, batch);
    herald_amd_gfx1200_store_wmma_tile(dst, acc10, t0 + 16u, r0, rows, batch);
    herald_amd_gfx1200_store_wmma_tile(dst, acc11, t0 + 16u, r0 + 16u, rows, batch);
}

// ============================================================================
// RDNA 4 Wave32 Sparse MoE Kernels (REQ-008, REQ-019, OCL-002, OCL-005)
// ============================================================================

/// @brief Wave32 expert-indexed `Q4_K` matrix-vector product (`REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Uses inline 32-bit scale decoding, coalesced 128-byte nibble loads, `vload4` activations,
///          factored `dmin * m * sum(v)`, and register-only `ds_bpermute` Wave32 reduction (zero LDS).
///          Must be launched as `global = (rows * 32, active), local = (32, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] weights Contiguous 3D `Q4_K` expert weight tensor bytes.
/// @param[in] x Input activation buffer (`[active, cols]` indexed by `k / x_group_size`, else `[cols]`).
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] x_group_size Number of consecutive expert slots sharing one input slice.
__kernel void herald_amd_gfx1200_moe_matvec_q4_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_ids,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint r = (uint)get_group_id(0);
    uint k = (uint)get_group_id(1);
    uint l = (uint)get_local_id(0);
    uint e = expert_ids[k];
    uint chunk = l >> 3;
    uint sub = (l & 7u) * 4u;
    uint blocks_per_row = cols / 256u;
    __global const uchar* row_ptr = weights + (((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 144u);
    __global const float* v = x + (size_t)(k / x_group_size) * (size_t)cols;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 144u;
        float d = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, chunk, &sc0, &m0, &sc1, &m1);
        uint q4w = ((__global const uint*)(blk + 16u))[l];
        uint v_off = b * 256u + chunk * 64u + sub;
        float4 vlo = vload4(0, v + v_off);
        float4 vhi = vload4(0, v + v_off + 32u);
        float4 wlo = (float4)((float)(q4w & 0x0Fu), (float)((q4w >> 8) & 0x0Fu),
            (float)((q4w >> 16) & 0x0Fu), (float)((q4w >> 24) & 0x0Fu));
        float4 whi = (float4)((float)((q4w >> 4) & 0x0Fu), (float)((q4w >> 12) & 0x0Fu),
            (float)((q4w >> 20) & 0x0Fu), (float)((q4w >> 28) & 0x0Fu));
        float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
        float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
        acc = fma(d * (float)sc0, dot(wlo, vlo), fma(-(dmin * (float)m0), sum_lo, acc));
        acc = fma(d * (float)sc1, dot(whi, vhi), fma(-(dmin * (float)m1), sum_hi, acc));
    }
    acc = herald_amd_gfx1200_wave32_sum(acc);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = acc;
    }
}

/// @brief Wave32 expert-indexed `Q5_K` matrix-vector product (`REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Uses inline 32-bit scale decoding, coalesced `qhw` (`blk + 16u`) and `qlw` (`blk + 48u`)
///          loads, `vload4` activations, factored `dmin * m * sum(v)`, and register-only `ds_bpermute` reduction.
///          Must be launched as `global = (rows * 32, active), local = (32, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] weights Contiguous 3D `Q5_K` expert weight tensor bytes.
/// @param[in] x Input activation buffer (`[active, cols]` indexed by `k / x_group_size`, else `[cols]`).
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] x_group_size Number of consecutive expert slots sharing one input slice.
__kernel void herald_amd_gfx1200_moe_matvec_q5_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_ids,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint r = (uint)get_group_id(0);
    uint k = (uint)get_group_id(1);
    uint l = (uint)get_local_id(0);
    uint e = expert_ids[k];
    uint chunk = l >> 3;
    uint l8 = l & 7u;
    uint sub = l8 * 4u;
    uint sh0 = chunk * 2u;
    uint sh1 = sh0 + 1u;
    uint blocks_per_row = cols / 256u;
    __global const uchar* row_ptr = weights + (((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 176u);
    __global const float* v = x + (size_t)(k / x_group_size) * (size_t)cols;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 176u;
        float d = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, chunk, &sc0, &m0, &sc1, &m1);
        uint qhw = ((__global const uint*)(blk + 16u))[l8];
        uint qlw = ((__global const uint*)(blk + 48u))[l];
        uint v_off = b * 256u + chunk * 64u + sub;
        float4 vlo = vload4(0, v + v_off);
        float4 vhi = vload4(0, v + v_off + 32u);
        float4 wlo = (float4)((float)((qlw & 0x0Fu) | (((qhw >> sh0) & 1u) << 4)),
            (float)(((qlw >> 8) & 0x0Fu) | (((qhw >> (8u + sh0)) & 1u) << 4)),
            (float)(((qlw >> 16) & 0x0Fu) | (((qhw >> (16u + sh0)) & 1u) << 4)),
            (float)(((qlw >> 24) & 0x0Fu) | (((qhw >> (24u + sh0)) & 1u) << 4)));
        float4 whi = (float4)((float)(((qlw >> 4) & 0x0Fu) | (((qhw >> sh1) & 1u) << 4)),
            (float)(((qlw >> 12) & 0x0Fu) | (((qhw >> (8u + sh1)) & 1u) << 4)),
            (float)(((qlw >> 20) & 0x0Fu) | (((qhw >> (16u + sh1)) & 1u) << 4)),
            (float)(((qlw >> 28) & 0x0Fu) | (((qhw >> (24u + sh1)) & 1u) << 4)));
        float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
        float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
        acc = fma(d * (float)sc0, dot(wlo, vlo), fma(-(dmin * (float)m0), sum_lo, acc));
        acc = fma(d * (float)sc1, dot(whi, vhi), fma(-(dmin * (float)m1), sum_hi, acc));
    }
    acc = herald_amd_gfx1200_wave32_sum(acc);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = acc;
    }
}

/// @brief Wave32 expert-indexed `Q6_K` matrix-vector product (`REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Uses 4-element-per-lane coalesced `vload4` on `uchar` `ql`/`qh` (1-byte alignment safe
///          for 210-byte `Q6_K` blocks per OpenCL C 1.2 §6.12.7), `vload4` FP32 activations, `dot()`,
///          and register-only `ds_bpermute` Wave32 reduction with zero LDS.
///          Must be launched as `global = (rows * 32, active), local = (32, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] weights Contiguous 3D `Q6_K` expert weight tensor bytes (`210` B / `256` elems).
/// @param[in] x Input activation buffer (`[active, cols]` indexed by `k / x_group_size`, else `[cols]`).
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] x_group_size Number of consecutive expert slots sharing one input slice.
__kernel void herald_amd_gfx1200_moe_matvec_q6_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_ids,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint r = (uint)get_group_id(0);
    uint k = (uint)get_group_id(1);
    uint l = (uint)get_local_id(0);
    uint e = expert_ids[k];
    uint n = l >> 4;
    uint pair = (l >> 3) & 1u;
    uint l8 = l & 7u;
    uint sub = l8 * 4u;
    uint is = l8 >> 2;
    uint sh_lo = pair * 2u;
    uint sh_hi = sh_lo + 4u;
    uint sc_base = n * 8u + is + pair * 2u;
    uint blocks_per_row = cols / 256u;
    __global const uchar* row_ptr = weights + (((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 210u);
    __global const float* v = x + (size_t)(k / x_group_size) * (size_t)cols;
    float acc = 0.0f;

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 210u;
        __global const char* sc = (__global const char*)(blk + 192u);
        float d = vload_half(104, (__global const half*)blk);
        float d_lo = d * (float)sc[sc_base];
        float d_hi = d * (float)sc[sc_base + 4u];
        uchar4 ql4 = vload4(0, blk + n * 64u + pair * 32u + sub);
        uchar4 qh4 = vload4(0, blk + 128u + n * 32u + sub);
        float4 wlo = (float4)((float)((int)((ql4.x & 0x0Fu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32),
            (float)((int)((ql4.y & 0x0Fu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32),
            (float)((int)((ql4.z & 0x0Fu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32),
            (float)((int)((ql4.w & 0x0Fu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32));
        float4 whi = (float4)((float)((int)((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32),
            (float)((int)((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32),
            (float)((int)((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32),
            (float)((int)((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32));
        uint v_off = b * 256u + n * 128u + pair * 32u + sub;
        float4 vlo = vload4(0, v + v_off);
        float4 vhi = vload4(0, v + v_off + 64u);
        acc = fma(d_lo, dot(wlo, vlo), fma(d_hi, dot(whi, vhi), acc));
    }
    acc = herald_amd_gfx1200_wave32_sum(acc);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = acc;
    }
}

/// @brief Wave32 expert-indexed `Q8_0` matrix-vector product (4 blocks/wave, `REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Uses vectorized `vload4` reads and register-only `ds_bpermute` Wave32 reduction (zero LDS).
///          Must be launched as `global = (rows * 32, active), local = (32, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] weights Contiguous 3D `Q8_0` expert weight tensor bytes (`34` B / `32` elems).
/// @param[in] x Input activation buffer (`[active, cols]` indexed by `k / x_group_size`, else `[cols]`).
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `32`).
/// @param[in] x_group_size Number of consecutive expert slots sharing one input slice.
__kernel void herald_amd_gfx1200_moe_matvec_q8_0(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_ids,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint r = (uint)get_group_id(0);
    uint k = (uint)get_group_id(1);
    uint l = (uint)get_local_id(0);
    uint e = expert_ids[k];
    uint blk_lane = l >> 3;
    uint sub = (l & 7u) * 4u;
    uint blocks_per_row = cols / 32u;
    __global const uchar* row_ptr = weights + (((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 34u);
    __global const float* v = x + (size_t)(k / x_group_size) * (size_t)cols;
    float acc = 0.0f;

    for (uint b = blk_lane; b < blocks_per_row; b += 4u) {
        __global const uchar* blk = row_ptr + (size_t)b * 34u;
        float d = vload_half(0, (__global const half*)blk);
        char4 q4 = vload4(0, (__global const char*)(blk + 2u) + sub);
        float4 w4 = (float4)((float)q4.x, (float)q4.y, (float)q4.z, (float)q4.w);
        float4 v4 = vload4(0, v + b * 32u + sub);
        acc = fma(d, dot(w4, v4), acc);
    }
    acc = herald_amd_gfx1200_wave32_sum(acc);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = acc;
    }
}

/// @brief Wave32 expert-indexed `IQ4_XS` matrix-vector product (`REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Maps 8 sub-blocks across 32 lanes (4 lanes per sub-block), caches the 16-entry LUT in LDS,
///          performs coalesced 128-byte nibble loads and `vload4` activation reads, and reduces with
///          register-only `ds_bpermute` Wave32 reduction (no reduction barriers).
///          Must be launched as `global = (rows * 32, active), local = (32, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] weights Contiguous 3D `IQ4_XS` expert weight tensor bytes (`136` B / `256` elems).
/// @param[in] x Input activation buffer (`[active, cols]` indexed by `k / x_group_size`, else `[cols]`).
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] x_group_size Number of consecutive expert slots sharing one input slice.
__kernel void herald_amd_gfx1200_moe_matvec_iq4_xs(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_ids,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint r = (uint)get_group_id(0);
    uint k = (uint)get_group_id(1);
    uint l = (uint)get_local_id(0);
    uint e = expert_ids[k];
    uint ib = l >> 2;
    uint sub = (l & 3u) * 4u;
    uint blocks_per_row = cols / 256u;
    __global const uchar* row_ptr = weights + (((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 136u);
    __global const float* v = x + (size_t)(k / x_group_size) * (size_t)cols;
    __local float lut[16];
    if (l < 16u) {
        lut[l] = (float)k_iq4_nl_lut[l];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc = 0.0f;
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 136u;
        float d = vload_half(0, (__global const half*)blk);
        uint sh = (uint)blk[2u] | ((uint)blk[3u] << 8);
        uint sl4 = ((__global const uint*)(blk + 4u))[0];
        uint sl_byte = (sl4 >> ((ib >> 1) * 8u)) & 0xFFu;
        int ls = (int)(((sl_byte >> (4u * (ib & 1u))) & 0x0Fu) | (((sh >> (2u * ib)) & 3u) << 4));
        float dl = d * (float)(ls - 32);
        uint q4w = ((__global const uint*)(blk + 8u))[l];
        uint v_off = b * 256u + ib * 32u + sub;
        float4 vlo = vload4(0, v + v_off);
        float4 vhi = vload4(0, v + v_off + 16u);
        float4 wlo = (float4)(lut[q4w & 0x0Fu], lut[(q4w >> 8) & 0x0Fu],
            lut[(q4w >> 16) & 0x0Fu], lut[(q4w >> 24) & 0x0Fu]);
        float4 whi = (float4)(lut[(q4w >> 4) & 0x0Fu], lut[(q4w >> 12) & 0x0Fu],
            lut[(q4w >> 20) & 0x0Fu], lut[(q4w >> 28) & 0x0Fu]);
        acc = fma(dl, dot(wlo, vlo) + dot(whi, vhi), acc);
    }
    acc = herald_amd_gfx1200_wave32_sum(acc);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = acc;
    }
}

/// @brief Wave32 fused expert-indexed `Q4_K` SwiGLU projection (`REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Reads `vlo`/`vhi` once per super-block and accumulates both gate and up rows before applying
///          `silu(g) * u` on lane 0, eliminating one dispatch and global gate/up materialization.
///          Must be launched as `global = (rows * 32, active), local = (32, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] gate_weights Contiguous 3D `Q4_K` expert gate weights.
/// @param[in] up_weights Contiguous 3D `Q4_K` expert up weights.
/// @param[in] x Shared input activation vector `[cols]` floats.
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] top_k Active experts per token.
__kernel void herald_amd_gfx1200_moe_fused_swiglu_q4_k(
    __global float* dst,
    __global const uchar* gate_weights,
    __global const uchar* up_weights,
    __global const float* x,
    __global const uint* expert_ids,
    uint rows,
    uint cols,
    uint top_k)
{
    uint r = (uint)get_group_id(0);
    uint k = (uint)get_group_id(1);
    uint l = (uint)get_local_id(0);
    uint e = expert_ids[k];
    uint chunk = l >> 3;
    uint sub = (l & 7u) * 4u;
    uint blocks_per_row = cols / 256u;
    size_t row_off = ((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 144u;
    __global const uchar* g_ptr = gate_weights + row_off;
    __global const uchar* u_ptr = up_weights + row_off;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* gblk = g_ptr + (size_t)b * 144u;
        __global const uchar* ublk = u_ptr + (size_t)b * 144u;
        float gd = vload_half(0, (__global const half*)gblk);
        float gm = vload_half(1, (__global const half*)gblk);
        float ud = vload_half(0, (__global const half*)ublk);
        float um = vload_half(1, (__global const half*)ublk);
        uint gsc0 = 0u, gm0 = 0u, gsc1 = 0u, gm1 = 0u;
        uint usc0 = 0u, um0 = 0u, usc1 = 0u, um1 = 0u;
        herald_amd_gfx1200_unpack_k4_chunk(gblk + 4u, chunk, &gsc0, &gm0, &gsc1, &gm1);
        herald_amd_gfx1200_unpack_k4_chunk(ublk + 4u, chunk, &usc0, &um0, &usc1, &um1);
        uint gq4 = ((__global const uint*)(gblk + 16u))[l];
        uint uq4 = ((__global const uint*)(ublk + 16u))[l];
        uint v_off = b * 256u + chunk * 64u + sub;
        __global const float* x_tok = x + (size_t)(k / top_k) * (size_t)cols;
        float4 vlo = vload4(0, x_tok + v_off);
        float4 vhi = vload4(0, x_tok + v_off + 32u);
        float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
        float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
        float4 gwlo = (float4)((float)(gq4 & 0x0Fu), (float)((gq4 >> 8) & 0x0Fu),
            (float)((gq4 >> 16) & 0x0Fu), (float)((gq4 >> 24) & 0x0Fu));
        float4 gwhi = (float4)((float)((gq4 >> 4) & 0x0Fu), (float)((gq4 >> 12) & 0x0Fu),
            (float)((gq4 >> 20) & 0x0Fu), (float)((gq4 >> 28) & 0x0Fu));
        float4 uwlo = (float4)((float)(uq4 & 0x0Fu), (float)((uq4 >> 8) & 0x0Fu),
            (float)((uq4 >> 16) & 0x0Fu), (float)((uq4 >> 24) & 0x0Fu));
        float4 uwhi = (float4)((float)((uq4 >> 4) & 0x0Fu), (float)((uq4 >> 12) & 0x0Fu),
            (float)((uq4 >> 20) & 0x0Fu), (float)((uq4 >> 28) & 0x0Fu));
        acc_g = fma(gd * (float)gsc0, dot(gwlo, vlo), fma(-(gm * (float)gm0), sum_lo, acc_g));
        acc_g = fma(gd * (float)gsc1, dot(gwhi, vhi), fma(-(gm * (float)gm1), sum_hi, acc_g));
        acc_u = fma(ud * (float)usc0, dot(uwlo, vlo), fma(-(um * (float)um0), sum_lo, acc_u));
        acc_u = fma(ud * (float)usc1, dot(uwhi, vhi), fma(-(um * (float)um1), sum_hi, acc_u));
    }
    acc_g = herald_amd_gfx1200_wave32_sum(acc_g);
    acc_u = herald_amd_gfx1200_wave32_sum(acc_u);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = (acc_g / (1.0f + exp(-acc_g))) * acc_u;
    }
}

/// @brief Wave32 fused expert-indexed `Q5_K` SwiGLU projection (`REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Must be launched as `global = (rows * 32, active), local = (32, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] gate_weights Contiguous 3D `Q5_K` expert gate weights.
/// @param[in] up_weights Contiguous 3D `Q5_K` expert up weights.
/// @param[in] x Shared input activation vector `[cols]` floats.
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] top_k Active experts per token.
__kernel void herald_amd_gfx1200_moe_fused_swiglu_q5_k(
    __global float* dst,
    __global const uchar* gate_weights,
    __global const uchar* up_weights,
    __global const float* x,
    __global const uint* expert_ids,
    uint rows,
    uint cols,
    uint top_k)
{
    uint r = (uint)get_group_id(0);
    uint k = (uint)get_group_id(1);
    uint l = (uint)get_local_id(0);
    uint e = expert_ids[k];
    uint chunk = l >> 3;
    uint l8 = l & 7u;
    uint sub = l8 * 4u;
    uint sh0 = chunk * 2u;
    uint sh1 = sh0 + 1u;
    uint blocks_per_row = cols / 256u;
    size_t row_off = ((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 176u;
    __global const uchar* g_ptr = gate_weights + row_off;
    __global const uchar* u_ptr = up_weights + row_off;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* gblk = g_ptr + (size_t)b * 176u;
        __global const uchar* ublk = u_ptr + (size_t)b * 176u;
        float gd = vload_half(0, (__global const half*)gblk);
        float gm = vload_half(1, (__global const half*)gblk);
        float ud = vload_half(0, (__global const half*)ublk);
        float um = vload_half(1, (__global const half*)ublk);
        uint gsc0 = 0u, gm0 = 0u, gsc1 = 0u, gm1 = 0u;
        uint usc0 = 0u, um0 = 0u, usc1 = 0u, um1 = 0u;
        herald_amd_gfx1200_unpack_k4_chunk(gblk + 4u, chunk, &gsc0, &gm0, &gsc1, &gm1);
        herald_amd_gfx1200_unpack_k4_chunk(ublk + 4u, chunk, &usc0, &um0, &usc1, &um1);
        uint gqhw = ((__global const uint*)(gblk + 16u))[l8];
        uint gqlw = ((__global const uint*)(gblk + 48u))[l];
        uint uqhw = ((__global const uint*)(ublk + 16u))[l8];
        uint uqlw = ((__global const uint*)(ublk + 48u))[l];
        uint v_off = b * 256u + chunk * 64u + sub;
        __global const float* x_tok = x + (size_t)(k / top_k) * (size_t)cols;
        float4 vlo = vload4(0, x_tok + v_off);
        float4 vhi = vload4(0, x_tok + v_off + 32u);
        float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
        float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
        float4 gwlo = (float4)((float)((gqlw & 0x0Fu) | (((gqhw >> sh0) & 1u) << 4)),
            (float)(((gqlw >> 8) & 0x0Fu) | (((gqhw >> (8u + sh0)) & 1u) << 4)),
            (float)(((gqlw >> 16) & 0x0Fu) | (((gqhw >> (16u + sh0)) & 1u) << 4)),
            (float)(((gqlw >> 24) & 0x0Fu) | (((gqhw >> (24u + sh0)) & 1u) << 4)));
        float4 gwhi = (float4)((float)(((gqlw >> 4) & 0x0Fu) | (((gqhw >> sh1) & 1u) << 4)),
            (float)(((gqlw >> 12) & 0x0Fu) | (((gqhw >> (8u + sh1)) & 1u) << 4)),
            (float)(((gqlw >> 20) & 0x0Fu) | (((gqhw >> (16u + sh1)) & 1u) << 4)),
            (float)(((gqlw >> 28) & 0x0Fu) | (((gqhw >> (24u + sh1)) & 1u) << 4)));
        float4 uwlo = (float4)((float)((uqlw & 0x0Fu) | (((uqhw >> sh0) & 1u) << 4)),
            (float)(((uqlw >> 8) & 0x0Fu) | (((uqhw >> (8u + sh0)) & 1u) << 4)),
            (float)(((uqlw >> 16) & 0x0Fu) | (((uqhw >> (16u + sh0)) & 1u) << 4)),
            (float)(((uqlw >> 24) & 0x0Fu) | (((uqhw >> (24u + sh0)) & 1u) << 4)));
        float4 uwhi = (float4)((float)(((uqlw >> 4) & 0x0Fu) | (((uqhw >> sh1) & 1u) << 4)),
            (float)(((uqlw >> 12) & 0x0Fu) | (((uqhw >> (8u + sh1)) & 1u) << 4)),
            (float)(((uqlw >> 20) & 0x0Fu) | (((uqhw >> (16u + sh1)) & 1u) << 4)),
            (float)(((uqlw >> 28) & 0x0Fu) | (((uqhw >> (24u + sh1)) & 1u) << 4)));
        acc_g = fma(gd * (float)gsc0, dot(gwlo, vlo), fma(-(gm * (float)gm0), sum_lo, acc_g));
        acc_g = fma(gd * (float)gsc1, dot(gwhi, vhi), fma(-(gm * (float)gm1), sum_hi, acc_g));
        acc_u = fma(ud * (float)usc0, dot(uwlo, vlo), fma(-(um * (float)um0), sum_lo, acc_u));
        acc_u = fma(ud * (float)usc1, dot(uwhi, vhi), fma(-(um * (float)um1), sum_hi, acc_u));
    }
    acc_g = herald_amd_gfx1200_wave32_sum(acc_g);
    acc_u = herald_amd_gfx1200_wave32_sum(acc_u);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = (acc_g / (1.0f + exp(-acc_g))) * acc_u;
    }
}

/// @brief Wave32 fused expert-indexed `IQ4_XS` SwiGLU projection (`REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Must be launched as `global = (rows * 32, active), local = (32, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] gate_weights Contiguous 3D `IQ4_XS` expert gate weights (`136` B / `256` elems).
/// @param[in] up_weights Contiguous 3D `IQ4_XS` expert up weights (`136` B / `256` elems).
/// @param[in] x Shared input activation vector `[cols]` floats.
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] top_k Active experts per token.
__kernel void herald_amd_gfx1200_moe_fused_swiglu_iq4_xs(
    __global float* dst,
    __global const uchar* gate_weights,
    __global const uchar* up_weights,
    __global const float* x,
    __global const uint* expert_ids,
    uint rows,
    uint cols,
    uint top_k)
{
    uint r = (uint)get_group_id(0);
    uint k = (uint)get_group_id(1);
    uint l = (uint)get_local_id(0);
    uint e = expert_ids[k];
    uint ib = l >> 2;
    uint sub = (l & 3u) * 4u;
    uint blocks_per_row = cols / 256u;
    size_t row_off = ((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 136u;
    __global const uchar* g_ptr = gate_weights + row_off;
    __global const uchar* u_ptr = up_weights + row_off;
    __local float lut[16];
    if (l < 16u) {
        lut[l] = (float)k_iq4_nl_lut[l];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* gblk = g_ptr + (size_t)b * 136u;
        __global const uchar* ublk = u_ptr + (size_t)b * 136u;
        float gd = vload_half(0, (__global const half*)gblk);
        uint gsh = (uint)gblk[2u] | ((uint)gblk[3u] << 8);
        uint gsl4 = ((__global const uint*)(gblk + 4u))[0];
        uint gsl_b = (gsl4 >> ((ib >> 1) * 8u)) & 0xFFu;
        int gls = (int)(((gsl_b >> (4u * (ib & 1u))) & 0x0Fu) | (((gsh >> (2u * ib)) & 3u) << 4));
        float gdl = gd * (float)(gls - 32);
        uint gq4 = ((__global const uint*)(gblk + 8u))[l];

        float ud = vload_half(0, (__global const half*)ublk);
        uint ush = (uint)ublk[2u] | ((uint)ublk[3u] << 8);
        uint usl4 = ((__global const uint*)(ublk + 4u))[0];
        uint usl_b = (usl4 >> ((ib >> 1) * 8u)) & 0xFFu;
        int uls = (int)(((usl_b >> (4u * (ib & 1u))) & 0x0Fu) | (((ush >> (2u * ib)) & 3u) << 4));
        float udl = ud * (float)(uls - 32);
        uint uq4 = ((__global const uint*)(ublk + 8u))[l];

        uint v_off = b * 256u + ib * 32u + sub;
        __global const float* x_tok = x + (size_t)(k / top_k) * (size_t)cols;
        float4 vlo = vload4(0, x_tok + v_off);
        float4 vhi = vload4(0, x_tok + v_off + 16u);
        float4 gwlo = (float4)(lut[gq4 & 0x0Fu], lut[(gq4 >> 8) & 0x0Fu],
            lut[(gq4 >> 16) & 0x0Fu], lut[(gq4 >> 24) & 0x0Fu]);
        float4 gwhi = (float4)(lut[(gq4 >> 4) & 0x0Fu], lut[(gq4 >> 12) & 0x0Fu],
            lut[(gq4 >> 20) & 0x0Fu], lut[(gq4 >> 28) & 0x0Fu]);
        float4 uwlo = (float4)(lut[uq4 & 0x0Fu], lut[(uq4 >> 8) & 0x0Fu],
            lut[(uq4 >> 16) & 0x0Fu], lut[(uq4 >> 24) & 0x0Fu]);
        float4 uwhi = (float4)(lut[(uq4 >> 4) & 0x0Fu], lut[(uq4 >> 12) & 0x0Fu],
            lut[(uq4 >> 20) & 0x0Fu], lut[(uq4 >> 28) & 0x0Fu]);
        acc_g = fma(gdl, dot(gwlo, vlo) + dot(gwhi, vhi), acc_g);
        acc_u = fma(udl, dot(uwlo, vlo) + dot(uwhi, vhi), acc_u);
    }
    acc_g = herald_amd_gfx1200_wave32_sum(acc_g);
    acc_u = herald_amd_gfx1200_wave32_sum(acc_u);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = (acc_g / (1.0f + exp(-acc_g))) * acc_u;
    }
}

// ============================================================================
// Section 8: RDNA 4 Expert-Grouped MoE 16x16x16 WMMA Prefill GEMM Kernels
// (REQ-008, REQ-019, OCL-002, OCL-005, AMD RDNA4 ISA)

/// @brief Scatters a `16x16` Wave32 WMMA output fragment into canonical MoE slot order (`REQ-008`, `REQ-019`).
/// @param[out] dst Output buffer `[active_count, rows]` floats.
/// @param[in] acc Eight FP32 accumulator lanes for the calling thread.
/// @param[in] slot_ids LDS array mapping tile row `[0, m_count)` to canonical active slot index.
/// @param[in] m_base First tile row index (`0` or `16`).
/// @param[in] m_count Valid token count in the current `M_TILE=32` tile.
/// @param[in] r Weight row index (`n` column) for this lane.
/// @param[in] rows Output row count per expert.
static inline void herald_amd_gfx1200_scatter_wmma_tile(
    __global float* dst,
    float8 acc,
    __local const uint* slot_ids,
    uint m_base,
    uint m_count,
    uint r,
    uint rows)
{
    if (r >= rows) {
        return;
    }
    if (m_base + 0u < m_count) {
        dst[(size_t)slot_ids[m_base + 0u] * (size_t)rows + (size_t)r] = acc.s0;
    }
    if (m_base + 1u < m_count) {
        dst[(size_t)slot_ids[m_base + 1u] * (size_t)rows + (size_t)r] = acc.s1;
    }
    if (m_base + 2u < m_count) {
        dst[(size_t)slot_ids[m_base + 2u] * (size_t)rows + (size_t)r] = acc.s2;
    }
    if (m_base + 3u < m_count) {
        dst[(size_t)slot_ids[m_base + 3u] * (size_t)rows + (size_t)r] = acc.s3;
    }
    if (m_base + 4u < m_count) {
        dst[(size_t)slot_ids[m_base + 4u] * (size_t)rows + (size_t)r] = acc.s4;
    }
    if (m_base + 5u < m_count) {
        dst[(size_t)slot_ids[m_base + 5u] * (size_t)rows + (size_t)r] = acc.s5;
    }
    if (m_base + 6u < m_count) {
        dst[(size_t)slot_ids[m_base + 6u] * (size_t)rows + (size_t)r] = acc.s6;
    }
    if (m_base + 7u < m_count) {
        dst[(size_t)slot_ids[m_base + 7u] * (size_t)rows + (size_t)r] = acc.s7;
    }
}

/// @brief Applies `silu(g) * u` in registers and scatters a `16x16` Wave32 WMMA tile (`REQ-008`, `REQ-019`).
/// @param[out] dst Output buffer `[active_count, rows]` floats.
/// @param[in] g Gate accumulator lanes.
/// @param[in] u Up accumulator lanes.
/// @param[in] slot_ids LDS array mapping tile row `[0, m_count)` to canonical active slot index.
/// @param[in] m_base First tile row index (`0` or `16`).
/// @param[in] m_count Valid token count in the current `M_TILE=32` tile.
/// @param[in] r Weight row index (`n` column) for this lane.
/// @param[in] rows Output row count per expert.
static inline void herald_amd_gfx1200_scatter_wmma_swiglu_tile(
    __global float* dst,
    float8 g,
    float8 u,
    __local const uint* slot_ids,
    uint m_base,
    uint m_count,
    uint r,
    uint rows)
{
    if (r >= rows) {
        return;
    }
    if (m_base + 0u < m_count) {
        dst[(size_t)slot_ids[m_base + 0u] * (size_t)rows + (size_t)r] = (g.s0 / (1.0f + exp(-g.s0))) * u.s0;
    }
    if (m_base + 1u < m_count) {
        dst[(size_t)slot_ids[m_base + 1u] * (size_t)rows + (size_t)r] = (g.s1 / (1.0f + exp(-g.s1))) * u.s1;
    }
    if (m_base + 2u < m_count) {
        dst[(size_t)slot_ids[m_base + 2u] * (size_t)rows + (size_t)r] = (g.s2 / (1.0f + exp(-g.s2))) * u.s2;
    }
    if (m_base + 3u < m_count) {
        dst[(size_t)slot_ids[m_base + 3u] * (size_t)rows + (size_t)r] = (g.s3 / (1.0f + exp(-g.s3))) * u.s3;
    }
    if (m_base + 4u < m_count) {
        dst[(size_t)slot_ids[m_base + 4u] * (size_t)rows + (size_t)r] = (g.s4 / (1.0f + exp(-g.s4))) * u.s4;
    }
    if (m_base + 5u < m_count) {
        dst[(size_t)slot_ids[m_base + 5u] * (size_t)rows + (size_t)r] = (g.s5 / (1.0f + exp(-g.s5))) * u.s5;
    }
    if (m_base + 6u < m_count) {
        dst[(size_t)slot_ids[m_base + 6u] * (size_t)rows + (size_t)r] = (g.s6 / (1.0f + exp(-g.s6))) * u.s6;
    }
    if (m_base + 7u < m_count) {
        dst[(size_t)slot_ids[m_base + 7u] * (size_t)rows + (size_t)r] = (g.s7 / (1.0f + exp(-g.s7))) * u.s7;
    }
}

/// @brief Gathers a `32x64` FP32 activation tile into `half` LDS `As[32][72]` (`REQ-008`, `REQ-019`).
/// @details Uses 128 threads (`32` tokens x `4` threads/token x `4 x vload4` = 16 floats/thread).
/// @param[out] As LDS activation tile (`stride = 72` halfs for conflict-free `vload8`).
/// @param[in] x Input activation matrix floats.
/// @param[in] x_tok_ids LDS array mapping tile row to input slice index (`slot / group_size`).
/// @param[in] lid Workgroup local ID in `[0, 128)`.
/// @param[in] m_count Valid tokens in this `M_TILE=32` tile.
/// @param[in] cols Inner dimension.
/// @param[in] k_base Starting `K` column for this `BK=64` stage.
static inline void herald_amd_gfx1200_load_grouped_x_tile(
    __local half As[32][72],
    __global const float* x,
    __local const uint* x_tok_ids,
    uint lid,
    uint m_count,
    uint cols,
    uint k_base)
{
    uint at = lid >> 2;
    uint ak = (lid & 3u) * 16u;
    if (at < m_count) {
        __global const float* mp = x + (size_t)x_tok_ids[at] * (size_t)cols + k_base + ak;
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            vstore4(convert_half4(vload4(i, mp)), 0, &As[at][ak + i * 4u]);
        }
    } else {
        half4 z = (half4)(0.0h);
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            vstore4(z, 0, &As[at][ak + i * 4u]);
        }
    }
}

/// @brief Dequantizes one `64x64` `Q4_K` weight stage into `half` LDS `Bs[64][72]` (`REQ-008`, `REQ-019`).
/// @param[out] Bs LDS weight tile (`stride = 72`).
/// @param[in] e_base Base pointer for the active expert's weight matrix.
/// @param[in] wg_r First output row of this workgroup tile.
/// @param[in] rows Output rows per expert.
/// @param[in] bpr Super-blocks per row (`cols / 256`).
/// @param[in] b Super-block index.
/// @param[in] ch Sub-stage index in `[0, 4)` (`BK=64` each).
/// @param[in] lid Workgroup local ID in `[0, 128)`.
static inline void herald_amd_gfx1200_dequant_tile_q4_k(
    __local half Bs[64][72],
    __global const uchar* e_base,
    uint wg_r,
    uint rows,
    uint bpr,
    uint b,
    uint ch,
    uint lid)
{
    uint lr = lid >> 1;
    uint bk_half = (lid & 1u) * 16u;
    uint gr = wg_r + lr;
    if (gr >= rows) {
        half4 z = (half4)(0.0h);
#pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            vstore4(z, 0, &Bs[lr][bk_half + w * 4u]);
            vstore4(z, 0, &Bs[lr][32u + bk_half + w * 4u]);
        }
        return;
    }
    __global const uchar* blk = e_base + ((size_t)gr * (size_t)bpr + (size_t)b) * 144u;
    float d = vload_half(0, (__global const half*)blk);
    float dmin = vload_half(1, (__global const half*)blk);
    uint sc0 = 0u, m0_u = 0u, sc1 = 0u, m1_u = 0u;
    herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, ch, &sc0, &m0_u, &sc1, &m1_u);
    float d0 = d * (float)sc0;
    float m0 = -(dmin * (float)m0_u);
    float d1 = d * (float)sc1;
    float m1 = -(dmin * (float)m1_u);
    uint4 qv = vload4(0, (__global const uint*)(blk + 16u + ch * 32u + bk_half));
    uint words[4] = { qv.x, qv.y, qv.z, qv.w };
#pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        uint wd = words[w];
        vstore4((half4)((half)fma(d0, (float)(wd & 0x0Fu), m0),
                    (half)fma(d0, (float)((wd >> 8) & 0x0Fu), m0),
                    (half)fma(d0, (float)((wd >> 16) & 0x0Fu), m0),
                    (half)fma(d0, (float)((wd >> 24) & 0x0Fu), m0)),
            0, &Bs[lr][bk_half + w * 4u]);
        vstore4((half4)((half)fma(d1, (float)((wd >> 4) & 0x0Fu), m1),
                    (half)fma(d1, (float)((wd >> 12) & 0x0Fu), m1),
                    (half)fma(d1, (float)((wd >> 20) & 0x0Fu), m1),
                    (half)fma(d1, (float)((wd >> 28) & 0x0Fu), m1)),
            0, &Bs[lr][32u + bk_half + w * 4u]);
    }
}

/// @brief Dequantizes one `64x64` `Q5_K` weight stage into `half` LDS `Bs[64][72]` (`REQ-008`, `REQ-019`).
/// @param[out] Bs LDS weight tile (`stride = 72`).
/// @param[in] e_base Base pointer for the active expert's weight matrix.
/// @param[in] wg_r First output row of this workgroup tile.
/// @param[in] rows Output rows per expert.
/// @param[in] bpr Super-blocks per row (`cols / 256`).
/// @param[in] b Super-block index.
/// @param[in] ch Sub-stage index in `[0, 4)` (`BK=64` each).
/// @param[in] lid Workgroup local ID in `[0, 128)`.
static inline void herald_amd_gfx1200_dequant_tile_q5_k(
    __local half Bs[64][72],
    __global const uchar* e_base,
    uint wg_r,
    uint rows,
    uint bpr,
    uint b,
    uint ch,
    uint lid)
{
    uint lr = lid >> 1;
    uint bk_half = (lid & 1u) * 16u;
    uint gr = wg_r + lr;
    if (gr >= rows) {
        half4 z = (half4)(0.0h);
#pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            vstore4(z, 0, &Bs[lr][bk_half + w * 4u]);
            vstore4(z, 0, &Bs[lr][32u + bk_half + w * 4u]);
        }
        return;
    }
    __global const uchar* blk = e_base + ((size_t)gr * (size_t)bpr + (size_t)b) * 176u;
    float d = vload_half(0, (__global const half*)blk);
    float dmin = vload_half(1, (__global const half*)blk);
    uint sc0 = 0u, m0_u = 0u, sc1 = 0u, m1_u = 0u;
    herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, ch, &sc0, &m0_u, &sc1, &m1_u);
    float d0 = d * (float)sc0;
    float m0 = -(dmin * (float)m0_u);
    float d1 = d * (float)sc1;
    float m1 = -(dmin * (float)m1_u);
    uint4 qh4 = vload4(0, (__global const uint*)(blk + 16u + bk_half));
    uint4 ql4 = vload4(0, (__global const uint*)(blk + 48u + ch * 32u + bk_half));
    uint qh_words[4] = { qh4.x, qh4.y, qh4.z, qh4.w };
    uint ql_words[4] = { ql4.x, ql4.y, ql4.z, ql4.w };
    uint bit0 = ch * 2u;
    uint bit1 = bit0 + 1u;
#pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        uint wd = ql_words[w];
        uint hd = qh_words[w];
        vstore4((half4)((half)fma(d0, (float)((wd & 0x0Fu) | ((((hd >> 0) >> bit0) & 1u) << 4)), m0),
                    (half)fma(d0, (float)(((wd >> 8) & 0x0Fu) | ((((hd >> 8) >> bit0) & 1u) << 4)), m0),
                    (half)fma(d0, (float)(((wd >> 16) & 0x0Fu) | ((((hd >> 16) >> bit0) & 1u) << 4)), m0),
                    (half)fma(d0, (float)(((wd >> 24) & 0x0Fu) | ((((hd >> 24) >> bit0) & 1u) << 4)), m0)),
            0, &Bs[lr][bk_half + w * 4u]);
        vstore4((half4)((half)fma(d1, (float)(((wd >> 4) & 0x0Fu) | ((((hd >> 0) >> bit1) & 1u) << 4)), m1),
                    (half)fma(d1, (float)(((wd >> 12) & 0x0Fu) | ((((hd >> 8) >> bit1) & 1u) << 4)), m1),
                    (half)fma(d1, (float)(((wd >> 20) & 0x0Fu) | ((((hd >> 16) >> bit1) & 1u) << 4)), m1),
                    (half)fma(d1, (float)(((wd >> 28) & 0x0Fu) | ((((hd >> 24) >> bit1) & 1u) << 4)), m1)),
            0, &Bs[lr][32u + bk_half + w * 4u]);
    }
}

/// @brief Dequantizes one `64x64` `Q6_K` weight stage into `half` LDS `Bs[64][72]` (`REQ-008`, `REQ-019`).
/// @details Uses byte loads for `ql`/`qh` because `Q6_K` super-blocks are 210 bytes (2-byte aligned).
/// @param[out] Bs LDS weight tile (`stride = 72`).
/// @param[in] e_base Base pointer for the active expert's weight matrix.
/// @param[in] wg_r First output row of this workgroup tile.
/// @param[in] rows Output rows per expert.
/// @param[in] bpr Super-blocks per row (`cols / 256`).
/// @param[in] b Super-block index.
/// @param[in] ch Sub-stage index in `[0, 4)` (`BK=64` each).
/// @param[in] lid Workgroup local ID in `[0, 128)`.
static inline void herald_amd_gfx1200_dequant_tile_q6_k(
    __local half Bs[64][72],
    __global const uchar* e_base,
    uint wg_r,
    uint rows,
    uint bpr,
    uint b,
    uint ch,
    uint lid)
{
    uint lr = lid >> 1;
    uint sc_sub = lid & 1u;
    uint bk_half = sc_sub * 16u;
    uint gr = wg_r + lr;
    if (gr >= rows) {
        half4 z = (half4)(0.0h);
#pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            vstore4(z, 0, &Bs[lr][bk_half + w * 4u]);
            vstore4(z, 0, &Bs[lr][32u + bk_half + w * 4u]);
        }
        return;
    }
    __global const uchar* blk = e_base + ((size_t)gr * (size_t)bpr + (size_t)b) * 210u;
    float d = vload_half(104, (__global const half*)blk);
    __global const uchar* ql = blk;
    __global const uchar* qh = blk + 128u;
    __global const char* sc = (__global const char*)(blk + 192u);
    uint n = ch >> 1;
    uint use_hi = ch & 1u;
    uint q_part0 = use_hi * 2u;
    uint q_part1 = q_part0 + 1u;
    uint qh_sh0 = q_part0 * 2u;
    uint qh_sh1 = q_part1 * 2u;
    float d0 = d * (float)sc[n * 8u + q_part0 * 2u + sc_sub];
    float d1 = d * (float)sc[n * 8u + q_part1 * 2u + sc_sub];
#pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        uchar ql0 = ql[n * 64u + bk_half + i];
        uchar ql1 = ql[n * 64u + 32u + bk_half + i];
        uchar qhv = qh[n * 32u + bk_half + i];
        uint lo0 = use_hi ? (ql0 >> 4) : (ql0 & 0x0Fu);
        uint lo1 = use_hi ? (ql1 >> 4) : (ql1 & 0x0Fu);
        int q6_0 = (int)(lo0 | (((qhv >> qh_sh0) & 3u) << 4)) - 32;
        int q6_1 = (int)(lo1 | (((qhv >> qh_sh1) & 3u) << 4)) - 32;
        Bs[lr][bk_half + i] = (half)(d0 * (float)q6_0);
        Bs[lr][32u + bk_half + i] = (half)(d1 * (float)q6_1);
    }
}

/// @brief Dequantizes one `64x64` `IQ4_XS` weight stage into `half` LDS `Bs[64][72]` (`REQ-008`, `REQ-019`).
/// @param[out] Bs LDS weight tile (`stride = 72`).
/// @param[in] lut LDS 16-entry `IQ4_NL` lookup table.
/// @param[in] e_base Base pointer for the active expert's weight matrix.
/// @param[in] wg_r First output row of this workgroup tile.
/// @param[in] rows Output rows per expert.
/// @param[in] bpr Super-blocks per row (`cols / 256`).
/// @param[in] b Super-block index.
/// @param[in] ch Sub-stage index in `[0, 4)` (`BK=64` = 2 `IQ4_XS` sub-blocks).
/// @param[in] lid Workgroup local ID in `[0, 128)`.
static inline void herald_amd_gfx1200_dequant_tile_iq4_xs(
    __local half Bs[64][72],
    __local const float* lut,
    __global const uchar* e_base,
    uint wg_r,
    uint rows,
    uint bpr,
    uint b,
    uint ch,
    uint lid)
{
    uint lr = lid >> 1;
    uint half_id = lid & 1u;
    uint gr = wg_r + lr;
    uint out_base = half_id * 32u;
    if (gr >= rows) {
        half4 z = (half4)(0.0h);
#pragma unroll
        for (uint w = 0u; w < 4u; ++w) {
            vstore4(z, 0, &Bs[lr][out_base + w * 4u]);
            vstore4(z, 0, &Bs[lr][out_base + 16u + w * 4u]);
        }
        return;
    }
    // IQ4_XS block size (136 B) is 4-byte aligned.
    __global const uchar* blk = e_base + ((size_t)gr * (size_t)bpr + (size_t)b) * 136u;
    float d = vload_half(0, (__global const half*)blk);
    uint sh = (uint)blk[2u] | ((uint)blk[3u] << 8);
    uint sl4 = ((__global const uint*)(blk + 4u))[0];
    uint ib = ch * 2u + half_id;
    uint sl_byte = (sl4 >> ((ib >> 1) * 8u)) & 0xFFu;
    int ls = (int)(((sl_byte >> (4u * (ib & 1u))) & 0x0Fu) | (((sh >> (2u * ib)) & 3u) << 4));
    float dl = d * (float)(ls - 32);
    uint4 qv = vload4(0, (__global const uint*)(blk + 8u + ib * 16u));
    uint words[4] = { qv.x, qv.y, qv.z, qv.w };
#pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        uint wd = words[w];
        vstore4((half4)((half)(dl * lut[wd & 0x0Fu]),
                    (half)(dl * lut[(wd >> 8) & 0x0Fu]),
                    (half)(dl * lut[(wd >> 16) & 0x0Fu]),
                    (half)(dl * lut[(wd >> 24) & 0x0Fu])),
            0, &Bs[lr][out_base + w * 4u]);
        vstore4((half4)((half)(dl * lut[(wd >> 4) & 0x0Fu]),
                    (half)(dl * lut[(wd >> 12) & 0x0Fu]),
                    (half)(dl * lut[(wd >> 20) & 0x0Fu]),
                    (half)(dl * lut[(wd >> 28) & 0x0Fu])),
            0, &Bs[lr][out_base + 16u + w * 4u]);
    }
}

/// @brief Expert-grouped RDNA 4 WMMA fused `Q4_K` SwiGLU GEMM (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Launch `global = (ceil(rows/64)*128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active_count, rows]` floats.
/// @param[in] gate_weights Contiguous 3D `Q4_K` expert gate weights.
/// @param[in] up_weights Contiguous 3D `Q4_K` expert up weights.
/// @param[in] x Input activation matrix `[batch, cols]` floats.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uint.
/// @param[in] sorted_slots CSR active slot indices `[active_count]` uint.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension (multiple of `256`).
/// @param[in] top_k Experts per token.
__kernel void herald_amd_gfx1200_moe_wmma_swiglu_q4_k(
    __global float* dst,
    __global const uchar* gate_weights,
    __global const uchar* up_weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint top_k)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    uint cnt = end - start;
    if (cnt == 0u) {
        return;
    }
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint wt = wid >> 1;
    uint wr = wid & 1u;
    uint bpr = cols / 256u;
    size_t e_off = (size_t)e * (size_t)rows * (size_t)bpr * 144u;
    __global const uchar* g_base = gate_weights + e_off;
    __global const uchar* u_base = up_weights + e_off;

    __local half As[32][72];
    __local half Bs[64][72];
    __local uint slot_ids[32];
    __local uint x_tok_ids[32];

    for (uint t_tile = 0u; t_tile < cnt; t_tile += 32u) {
        uint m_count = min(32u, cnt - t_tile);
        if (lid < m_count) {
            uint slot = sorted_slots[start + t_tile + lid];
            slot_ids[lid] = slot;
            x_tok_ids[lid] = slot / top_k;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 g0 = (float8)(0.0f);
        float8 g1 = (float8)(0.0f);
        float8 u0 = (float8)(0.0f);
        float8 u1 = (float8)(0.0f);
        bool active_wt = (wt == 0u) || (m_count > 16u);

        for (uint b = 0u; b < bpr; ++b) {
            for (uint ch = 0u; ch < 4u; ++ch) {
                herald_amd_gfx1200_load_grouped_x_tile(As, x, x_tok_ids, lid, m_count, cols, b * 256u + ch * 64u);
                herald_amd_gfx1200_dequant_tile_q4_k(Bs, g_base, wg_r, rows, bpr, b, ch, lid);
                barrier(CLK_LOCAL_MEM_FENCE);
                if (active_wt) {
#pragma unroll
                    for (uint kk = 0u; kk < 64u; kk += 16u) {
                        uint k_off = kk + hgrp * 8u;
                        half8 a = vload8(0, &As[wt * 16u + lane16][k_off]);
                        half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                        half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                        g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, g0);
                        g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, g1);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                herald_amd_gfx1200_dequant_tile_q4_k(Bs, u_base, wg_r, rows, bpr, b, ch, lid);
                barrier(CLK_LOCAL_MEM_FENCE);
                if (active_wt) {
#pragma unroll
                    for (uint kk = 0u; kk < 64u; kk += 16u) {
                        uint k_off = kk + hgrp * 8u;
                        half8 a = vload8(0, &As[wt * 16u + lane16][k_off]);
                        half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                        half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                        u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, u0);
                        u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, u1);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        if (active_wt) {
            uint m_base = wt * 16u + hgrp * 8u;
            uint r0 = wg_r + wr * 32u + lane16;
            herald_amd_gfx1200_scatter_wmma_swiglu_tile(dst, g0, u0, slot_ids, m_base, m_count, r0, rows);
            herald_amd_gfx1200_scatter_wmma_swiglu_tile(dst, g1, u1, slot_ids, m_base, m_count, r0 + 16u, rows);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

/// @brief Expert-grouped RDNA 4 WMMA fused `Q5_K` SwiGLU GEMM (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Launch `global = (ceil(rows/64)*128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active_count, rows]` floats.
/// @param[in] gate_weights Contiguous 3D `Q5_K` expert gate weights.
/// @param[in] up_weights Contiguous 3D `Q5_K` expert up weights.
/// @param[in] x Input activation matrix `[batch, cols]` floats.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uint.
/// @param[in] sorted_slots CSR active slot indices `[active_count]` uint.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension (multiple of `256`).
/// @param[in] top_k Experts per token.
__kernel void herald_amd_gfx1200_moe_wmma_swiglu_q5_k(
    __global float* dst,
    __global const uchar* gate_weights,
    __global const uchar* up_weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint top_k)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    uint cnt = end - start;
    if (cnt == 0u) {
        return;
    }
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint wt = wid >> 1;
    uint wr = wid & 1u;
    uint bpr = cols / 256u;
    size_t e_off = (size_t)e * (size_t)rows * (size_t)bpr * 176u;
    __global const uchar* g_base = gate_weights + e_off;
    __global const uchar* u_base = up_weights + e_off;

    __local half As[32][72];
    __local half Bs[64][72];
    __local uint slot_ids[32];
    __local uint x_tok_ids[32];

    for (uint t_tile = 0u; t_tile < cnt; t_tile += 32u) {
        uint m_count = min(32u, cnt - t_tile);
        if (lid < m_count) {
            uint slot = sorted_slots[start + t_tile + lid];
            slot_ids[lid] = slot;
            x_tok_ids[lid] = slot / top_k;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 g0 = (float8)(0.0f);
        float8 g1 = (float8)(0.0f);
        float8 u0 = (float8)(0.0f);
        float8 u1 = (float8)(0.0f);
        bool active_wt = (wt == 0u) || (m_count > 16u);

        for (uint b = 0u; b < bpr; ++b) {
            for (uint ch = 0u; ch < 4u; ++ch) {
                herald_amd_gfx1200_load_grouped_x_tile(As, x, x_tok_ids, lid, m_count, cols, b * 256u + ch * 64u);
                herald_amd_gfx1200_dequant_tile_q5_k(Bs, g_base, wg_r, rows, bpr, b, ch, lid);
                barrier(CLK_LOCAL_MEM_FENCE);
                if (active_wt) {
#pragma unroll
                    for (uint kk = 0u; kk < 64u; kk += 16u) {
                        uint k_off = kk + hgrp * 8u;
                        half8 a = vload8(0, &As[wt * 16u + lane16][k_off]);
                        half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                        half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                        g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, g0);
                        g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, g1);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                herald_amd_gfx1200_dequant_tile_q5_k(Bs, u_base, wg_r, rows, bpr, b, ch, lid);
                barrier(CLK_LOCAL_MEM_FENCE);
                if (active_wt) {
#pragma unroll
                    for (uint kk = 0u; kk < 64u; kk += 16u) {
                        uint k_off = kk + hgrp * 8u;
                        half8 a = vload8(0, &As[wt * 16u + lane16][k_off]);
                        half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                        half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                        u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, u0);
                        u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, u1);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        if (active_wt) {
            uint m_base = wt * 16u + hgrp * 8u;
            uint r0 = wg_r + wr * 32u + lane16;
            herald_amd_gfx1200_scatter_wmma_swiglu_tile(dst, g0, u0, slot_ids, m_base, m_count, r0, rows);
            herald_amd_gfx1200_scatter_wmma_swiglu_tile(dst, g1, u1, slot_ids, m_base, m_count, r0 + 16u, rows);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

/// @brief Expert-grouped RDNA 4 WMMA fused `IQ4_XS` SwiGLU GEMM (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Launch `global = (ceil(rows/64)*128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active_count, rows]` floats.
/// @param[in] gate_weights Contiguous 3D `IQ4_XS` expert gate weights.
/// @param[in] up_weights Contiguous 3D `IQ4_XS` expert up weights.
/// @param[in] x Input activation matrix `[batch, cols]` floats.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uint.
/// @param[in] sorted_slots CSR active slot indices `[active_count]` uint.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension (multiple of `256`).
/// @param[in] top_k Experts per token.
__kernel void herald_amd_gfx1200_moe_wmma_swiglu_iq4_xs(
    __global float* dst,
    __global const uchar* gate_weights,
    __global const uchar* up_weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint top_k)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    uint cnt = end - start;
    if (cnt == 0u) {
        return;
    }
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint wt = wid >> 1;
    uint wr = wid & 1u;
    uint bpr = cols / 256u;
    size_t e_off = (size_t)e * (size_t)rows * (size_t)bpr * 136u;
    __global const uchar* g_base = gate_weights + e_off;
    __global const uchar* u_base = up_weights + e_off;

    __local half As[32][72];
    __local half Bs[64][72];
    __local float lut[16];
    __local uint slot_ids[32];
    __local uint x_tok_ids[32];
    if (lid < 16u) {
        lut[lid] = (float)k_iq4_nl_lut[lid];
    }

    for (uint t_tile = 0u; t_tile < cnt; t_tile += 32u) {
        uint m_count = min(32u, cnt - t_tile);
        if (lid < m_count) {
            uint slot = sorted_slots[start + t_tile + lid];
            slot_ids[lid] = slot;
            x_tok_ids[lid] = slot / top_k;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 g0 = (float8)(0.0f);
        float8 g1 = (float8)(0.0f);
        float8 u0 = (float8)(0.0f);
        float8 u1 = (float8)(0.0f);
        bool active_wt = (wt == 0u) || (m_count > 16u);

        for (uint b = 0u; b < bpr; ++b) {
            for (uint ch = 0u; ch < 4u; ++ch) {
                herald_amd_gfx1200_load_grouped_x_tile(As, x, x_tok_ids, lid, m_count, cols, b * 256u + ch * 64u);
                herald_amd_gfx1200_dequant_tile_iq4_xs(Bs, lut, g_base, wg_r, rows, bpr, b, ch, lid);
                barrier(CLK_LOCAL_MEM_FENCE);
                if (active_wt) {
#pragma unroll
                    for (uint kk = 0u; kk < 64u; kk += 16u) {
                        uint k_off = kk + hgrp * 8u;
                        half8 a = vload8(0, &As[wt * 16u + lane16][k_off]);
                        half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                        half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                        g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, g0);
                        g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, g1);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                herald_amd_gfx1200_dequant_tile_iq4_xs(Bs, lut, u_base, wg_r, rows, bpr, b, ch, lid);
                barrier(CLK_LOCAL_MEM_FENCE);
                if (active_wt) {
#pragma unroll
                    for (uint kk = 0u; kk < 64u; kk += 16u) {
                        uint k_off = kk + hgrp * 8u;
                        half8 a = vload8(0, &As[wt * 16u + lane16][k_off]);
                        half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                        half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                        u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, u0);
                        u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, u1);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        if (active_wt) {
            uint m_base = wt * 16u + hgrp * 8u;
            uint r0 = wg_r + wr * 32u + lane16;
            herald_amd_gfx1200_scatter_wmma_swiglu_tile(dst, g0, u0, slot_ids, m_base, m_count, r0, rows);
            herald_amd_gfx1200_scatter_wmma_swiglu_tile(dst, g1, u1, slot_ids, m_base, m_count, r0 + 16u, rows);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

/// @brief Expert-grouped RDNA 4 WMMA `Q4_K` matrix multiply (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Launch `global = (ceil(rows/64)*128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active_count, rows]` floats.
/// @param[in] weights Contiguous 3D `Q4_K` expert weights.
/// @param[in] x Input activation matrix floats.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uint.
/// @param[in] sorted_slots CSR active slot indices `[active_count]` uint.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension (multiple of `256`).
/// @param[in] x_group_size Slots sharing one input row (`1` for `ffn_down`).
__kernel void herald_amd_gfx1200_moe_wmma_q4_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    uint cnt = end - start;
    if (cnt == 0u) {
        return;
    }
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint wt = wid >> 1;
    uint wr = wid & 1u;
    uint bpr = cols / 256u;
    __global const uchar* e_base = weights + (size_t)e * (size_t)rows * (size_t)bpr * 144u;

    __local half As[32][72];
    __local half Bs[64][72];
    __local uint slot_ids[32];
    __local uint x_tok_ids[32];

    for (uint t_tile = 0u; t_tile < cnt; t_tile += 32u) {
        uint m_count = min(32u, cnt - t_tile);
        if (lid < m_count) {
            uint slot = sorted_slots[start + t_tile + lid];
            slot_ids[lid] = slot;
            x_tok_ids[lid] = slot / x_group_size;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 acc0 = (float8)(0.0f);
        float8 acc1 = (float8)(0.0f);
        bool active_wt = (wt == 0u) || (m_count > 16u);

        for (uint b = 0u; b < bpr; ++b) {
            for (uint ch = 0u; ch < 4u; ++ch) {
                herald_amd_gfx1200_load_grouped_x_tile(As, x, x_tok_ids, lid, m_count, cols, b * 256u + ch * 64u);
                herald_amd_gfx1200_dequant_tile_q4_k(Bs, e_base, wg_r, rows, bpr, b, ch, lid);
                barrier(CLK_LOCAL_MEM_FENCE);
                if (active_wt) {
#pragma unroll
                    for (uint kk = 0u; kk < 64u; kk += 16u) {
                        uint k_off = kk + hgrp * 8u;
                        half8 a = vload8(0, &As[wt * 16u + lane16][k_off]);
                        half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                        half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, acc0);
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, acc1);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        if (active_wt) {
            uint m_base = wt * 16u + hgrp * 8u;
            uint r0 = wg_r + wr * 32u + lane16;
            herald_amd_gfx1200_scatter_wmma_tile(dst, acc0, slot_ids, m_base, m_count, r0, rows);
            herald_amd_gfx1200_scatter_wmma_tile(dst, acc1, slot_ids, m_base, m_count, r0 + 16u, rows);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

/// @brief Expert-grouped RDNA 4 WMMA `Q5_K` matrix multiply (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Launch `global = (ceil(rows/64)*128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active_count, rows]` floats.
/// @param[in] weights Contiguous 3D `Q5_K` expert weights.
/// @param[in] x Input activation matrix floats.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uint.
/// @param[in] sorted_slots CSR active slot indices `[active_count]` uint.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension (multiple of `256`).
/// @param[in] x_group_size Slots sharing one input row (`1` for `ffn_down`).
__kernel void herald_amd_gfx1200_moe_wmma_q5_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    uint cnt = end - start;
    if (cnt == 0u) {
        return;
    }
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint wt = wid >> 1;
    uint wr = wid & 1u;
    uint bpr = cols / 256u;
    __global const uchar* e_base = weights + (size_t)e * (size_t)rows * (size_t)bpr * 176u;

    __local half As[32][72];
    __local half Bs[64][72];
    __local uint slot_ids[32];
    __local uint x_tok_ids[32];

    for (uint t_tile = 0u; t_tile < cnt; t_tile += 32u) {
        uint m_count = min(32u, cnt - t_tile);
        if (lid < m_count) {
            uint slot = sorted_slots[start + t_tile + lid];
            slot_ids[lid] = slot;
            x_tok_ids[lid] = slot / x_group_size;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 acc0 = (float8)(0.0f);
        float8 acc1 = (float8)(0.0f);
        bool active_wt = (wt == 0u) || (m_count > 16u);

        for (uint b = 0u; b < bpr; ++b) {
            for (uint ch = 0u; ch < 4u; ++ch) {
                herald_amd_gfx1200_load_grouped_x_tile(As, x, x_tok_ids, lid, m_count, cols, b * 256u + ch * 64u);
                herald_amd_gfx1200_dequant_tile_q5_k(Bs, e_base, wg_r, rows, bpr, b, ch, lid);
                barrier(CLK_LOCAL_MEM_FENCE);
                if (active_wt) {
#pragma unroll
                    for (uint kk = 0u; kk < 64u; kk += 16u) {
                        uint k_off = kk + hgrp * 8u;
                        half8 a = vload8(0, &As[wt * 16u + lane16][k_off]);
                        half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                        half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, acc0);
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, acc1);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        if (active_wt) {
            uint m_base = wt * 16u + hgrp * 8u;
            uint r0 = wg_r + wr * 32u + lane16;
            herald_amd_gfx1200_scatter_wmma_tile(dst, acc0, slot_ids, m_base, m_count, r0, rows);
            herald_amd_gfx1200_scatter_wmma_tile(dst, acc1, slot_ids, m_base, m_count, r0 + 16u, rows);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

/// @brief Expert-grouped RDNA 4 WMMA `Q6_K` matrix multiply (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Launch `global = (ceil(rows/64)*128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active_count, rows]` floats.
/// @param[in] weights Contiguous 3D `Q6_K` expert weights.
/// @param[in] x Input activation matrix floats.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uint.
/// @param[in] sorted_slots CSR active slot indices `[active_count]` uint.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension (multiple of `256`).
/// @param[in] x_group_size Slots sharing one input row (`1` for `ffn_down`).
__kernel void herald_amd_gfx1200_moe_wmma_q6_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    uint cnt = end - start;
    if (cnt == 0u) {
        return;
    }
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint wt = wid >> 1;
    uint wr = wid & 1u;
    uint bpr = cols / 256u;
    __global const uchar* e_base = weights + (size_t)e * (size_t)rows * (size_t)bpr * 210u;

    __local half As[32][72];
    __local half Bs[64][72];
    __local uint slot_ids[32];
    __local uint x_tok_ids[32];

    for (uint t_tile = 0u; t_tile < cnt; t_tile += 32u) {
        uint m_count = min(32u, cnt - t_tile);
        if (lid < m_count) {
            uint slot = sorted_slots[start + t_tile + lid];
            slot_ids[lid] = slot;
            x_tok_ids[lid] = slot / x_group_size;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 acc0 = (float8)(0.0f);
        float8 acc1 = (float8)(0.0f);
        bool active_wt = (wt == 0u) || (m_count > 16u);

        for (uint b = 0u; b < bpr; ++b) {
            for (uint ch = 0u; ch < 4u; ++ch) {
                herald_amd_gfx1200_load_grouped_x_tile(As, x, x_tok_ids, lid, m_count, cols, b * 256u + ch * 64u);
                herald_amd_gfx1200_dequant_tile_q6_k(Bs, e_base, wg_r, rows, bpr, b, ch, lid);
                barrier(CLK_LOCAL_MEM_FENCE);
                if (active_wt) {
#pragma unroll
                    for (uint kk = 0u; kk < 64u; kk += 16u) {
                        uint k_off = kk + hgrp * 8u;
                        half8 a = vload8(0, &As[wt * 16u + lane16][k_off]);
                        half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                        half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, acc0);
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, acc1);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        if (active_wt) {
            uint m_base = wt * 16u + hgrp * 8u;
            uint r0 = wg_r + wr * 32u + lane16;
            herald_amd_gfx1200_scatter_wmma_tile(dst, acc0, slot_ids, m_base, m_count, r0, rows);
            herald_amd_gfx1200_scatter_wmma_tile(dst, acc1, slot_ids, m_base, m_count, r0 + 16u, rows);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

/// @brief Expert-grouped RDNA 4 WMMA `IQ4_XS` matrix multiply (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Launch `global = (ceil(rows/64)*128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active_count, rows]` floats.
/// @param[in] weights Contiguous 3D `IQ4_XS` expert weights.
/// @param[in] x Input activation matrix floats.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uint.
/// @param[in] sorted_slots CSR active slot indices `[active_count]` uint.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension (multiple of `256`).
/// @param[in] x_group_size Slots sharing one input row (`1` for `ffn_down`).
__kernel void herald_amd_gfx1200_moe_wmma_iq4_xs(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    uint cnt = end - start;
    if (cnt == 0u) {
        return;
    }
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint wt = wid >> 1;
    uint wr = wid & 1u;
    uint bpr = cols / 256u;
    __global const uchar* e_base = weights + (size_t)e * (size_t)rows * (size_t)bpr * 136u;

    __local half As[32][72];
    __local half Bs[64][72];
    __local float lut[16];
    __local uint slot_ids[32];
    __local uint x_tok_ids[32];
    if (lid < 16u) {
        lut[lid] = (float)k_iq4_nl_lut[lid];
    }

    for (uint t_tile = 0u; t_tile < cnt; t_tile += 32u) {
        uint m_count = min(32u, cnt - t_tile);
        if (lid < m_count) {
            uint slot = sorted_slots[start + t_tile + lid];
            slot_ids[lid] = slot;
            x_tok_ids[lid] = slot / x_group_size;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float8 acc0 = (float8)(0.0f);
        float8 acc1 = (float8)(0.0f);
        bool active_wt = (wt == 0u) || (m_count > 16u);

        for (uint b = 0u; b < bpr; ++b) {
            for (uint ch = 0u; ch < 4u; ++ch) {
                herald_amd_gfx1200_load_grouped_x_tile(As, x, x_tok_ids, lid, m_count, cols, b * 256u + ch * 64u);
                herald_amd_gfx1200_dequant_tile_iq4_xs(Bs, lut, e_base, wg_r, rows, bpr, b, ch, lid);
                barrier(CLK_LOCAL_MEM_FENCE);
                if (active_wt) {
#pragma unroll
                    for (uint kk = 0u; kk < 64u; kk += 16u) {
                        uint k_off = kk + hgrp * 8u;
                        half8 a = vload8(0, &As[wt * 16u + lane16][k_off]);
                        half8 b0 = vload8(0, &Bs[wr * 32u + lane16][k_off]);
                        half8 b1 = vload8(0, &Bs[wr * 32u + 16u + lane16][k_off]);
                        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b0, acc0);
                        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b1, acc1);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        if (active_wt) {
            uint m_base = wt * 16u + hgrp * 8u;
            uint r0 = wg_r + wr * 32u + lane16;
            herald_amd_gfx1200_scatter_wmma_tile(dst, acc0, slot_ids, m_base, m_count, r0, rows);
            herald_amd_gfx1200_scatter_wmma_tile(dst, acc1, slot_ids, m_base, m_count, r0 + 16u, rows);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ============================================================================
// Section 9: Chunkwise WY Gated DeltaNet (BC=16) & Tiled FlashAttention-2 (headDim=256) WMMA Kernels

/// @brief Chunkwise parallel WY Gated DeltaNet prefill (`BC = 16`) using RDNA 4 WMMA (`REQ-008`, `REQ-009`, `REQ-019`, `OCL-005`).
/// @details Ported from `mqServe`'s `lin_delta_chunk16` using multiplicative decay prefix products
///          (zero `log`/`exp`, exact for `decay == 0`) and AMD RDNA 4 `v_wmma_f32_16x16x16_f16`.
///          Two workgroups cooperate independently per value head, each owning 64 columns of the
///          `128x128` recurrent state matrix resident in per-wave FP32 registers (`float8 S_reg[8]`).
///          Must be launched as `global = num_heads * 2 * 128, local = 128` with `head_dim == 128`.
/// @param[out] out Output tensor `[batch, num_heads, 128]` floats.
/// @param[in,out] state Recurrent state tensor `[num_heads, 128, 128]` floats.
/// @param[in] q Query tensor `[batch, num_heads, 128]` floats.
/// @param[in] k Key tensor `[batch, num_heads, 128]` floats.
/// @param[in] v Value tensor `[batch, num_heads, 128]` floats.
/// @param[in] decay Multiplicative decay scalars `[batch, num_heads]` floats.
/// @param[in] beta Delta-rule step scalars `[batch, num_heads]` floats.
/// @param[in] num_heads Number of value/state heads.
/// @param[in] head_dim Square state dimension per head (must be `128`).
/// @param[in] batch Number of prompt tokens (`>= 1`).
__kernel void herald_amd_gfx1200_gated_deltanet_wy_chunk16(
    __global float* out,
    __global float* state,
    __global const float* q,
    __global const float* k,
    __global const float* v,
    __global const float* decay,
    __global const float* beta,
    uint num_heads,
    uint head_dim,
    uint batch)
{
    uint gid = (uint)get_group_id(0);
    uint h = gid >> 1;
    if (h >= num_heads || head_dim != 128u) {
        return;
    }
    uint vt = gid & 1u;
    uint v0 = vt * 64u;
    uint lid = (uint)get_local_id(0);
    uint w = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint vec_total = num_heads * 128u;
    size_t s_base = (size_t)h * (size_t)(128u * 128u);

    __local half K_s[16][128];
    __local half Kt_s[128][16];
    __local half WQ_s[16][128];
    __local half Vt_s[64][16];
    __local float T_f[16][16];
    __local float ratio[16][16];
    __local half T_h[16][16];
    __local half TW_h[16][16];
    __local float g_s[16];
    __local float beta_s[16];
    __local float p_pref[16];
    __local float p_suff[16];

    // Load this workgroup's [128 k][64 v] state slice once into wave-local FP32 registers.
    uint v_col = v0 + w * 16u + lane16;
    float8 S_reg[8];
#pragma unroll
    for (uint kb = 0u; kb < 8u; ++kb) {
        uint r_base = kb * 16u + hgrp * 8u;
        S_reg[kb] = (float8)(state[s_base + (size_t)(r_base + 0u) * 128u + v_col],
            state[s_base + (size_t)(r_base + 1u) * 128u + v_col],
            state[s_base + (size_t)(r_base + 2u) * 128u + v_col],
            state[s_base + (size_t)(r_base + 3u) * 128u + v_col],
            state[s_base + (size_t)(r_base + 4u) * 128u + v_col],
            state[s_base + (size_t)(r_base + 5u) * 128u + v_col],
            state[s_base + (size_t)(r_base + 6u) * 128u + v_col],
            state[s_base + (size_t)(r_base + 7u) * 128u + v_col]);
    }

    for (uint c0 = 0u; c0 < batch; c0 += 16u) {
        uint rem = min(16u, batch - c0);

        // 0. Load decay/beta, K into K_s and Kt_s, and V transposed into Vt_s.
        if (lid < 16u) {
            if (lid < rem) {
                size_t h_idx = (size_t)(c0 + lid) * (size_t)num_heads + (size_t)h;
                g_s[lid] = decay[h_idx];
                beta_s[lid] = beta[h_idx];
            } else {
                g_s[lid] = 1.0f;
                beta_s[lid] = 0.0f;
            }
        }
#pragma unroll
        for (uint idx = lid; idx < 16u * 128u; idx += 128u) {
            uint t = idx >> 7;
            uint d = idx & 127u;
            half kh = 0.0h;
            if (t < rem) {
                size_t vb = (size_t)(c0 + t) * (size_t)vec_total + (size_t)(h * 128u);
                kh = (half)k[vb + d];
            }
            K_s[t][d] = kh;
            Kt_s[d][t] = kh;
        }
#pragma unroll
        for (uint idx = lid; idx < 16u * 64u; idx += 128u) {
            uint t = idx >> 6;
            uint col = idx & 63u;
            half vh = 0.0h;
            if (t < rem) {
                size_t vb = (size_t)(c0 + t) * (size_t)vec_total + (size_t)(h * 128u) + v0;
                vh = (half)v[vb + col];
            }
            Vt_s[col][t] = vh;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Multiplicative decay prefix/suffix products and strictly causal ratio table (safe for g == 0).
        if (lid < 16u) {
            uint r = lid;
            float pf = 1.0f;
            for (uint j = 0u; j <= r; ++j) {
                pf *= g_s[j];
            }
            p_pref[r] = pf;
            float ps = 1.0f;
            for (uint j = r + 1u; j < 16u; ++j) {
                ps *= g_s[j];
            }
            p_suff[r] = ps;
            for (uint c = 0u; c < 16u; ++c) {
                float rt = 0.0f;
                if (c == r) {
                    rt = 1.0f;
                } else if (c < r) {
                    rt = 1.0f;
                    for (uint j = c + 1u; j <= r; ++j) {
                        rt *= g_s[j];
                    }
                }
                ratio[r][c] = rt;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 1. Wave 0 computes A_raw = K * K^T (16x16) via 8 RDNA 4 WMMA steps.
        if (w == 0u) {
            float8 a_acc = (float8)(0.0f);
#pragma unroll
            for (uint kb = 0u; kb < 8u; ++kb) {
                uint k_off = kb * 16u + hgrp * 8u;
                half8 ka = vload8(0, &K_s[lane16][k_off]);
                half8 kb_v = vload8(0, &K_s[lane16][k_off]);
                a_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ka, kb_v, a_acc);
            }
            uint r_base = hgrp * 8u;
            T_f[r_base + 0u][lane16] = a_acc.s0;
            T_f[r_base + 1u][lane16] = a_acc.s1;
            T_f[r_base + 2u][lane16] = a_acc.s2;
            T_f[r_base + 3u][lane16] = a_acc.s3;
            T_f[r_base + 4u][lane16] = a_acc.s4;
            T_f[r_base + 5u][lane16] = a_acc.s5;
            T_f[r_base + 6u][lane16] = a_acc.s6;
            T_f[r_base + 7u][lane16] = a_acc.s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint idx = lid + pass * 128u;
            uint r = idx >> 4;
            uint c = idx & 15u;
            T_f[r][c] = (c < r) ? (beta_s[r] * ratio[r][c] * T_f[r][c]) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. Forward-substitute T = (I + A)^{-1}, emitting T_U = T diag(beta) and -T_W = -T diag(beta * p_pref).
        if (lid < 16u) {
            uint c = lid;
            float tcol[16];
#pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                tcol[r] = 0.0f;
            }
            tcol[c] = 1.0f;
            for (uint r = c + 1u; r < 16u; ++r) {
                float sum = 0.0f;
                for (uint u = c; u < r; ++u) {
                    sum = fma(T_f[r][u], tcol[u], sum);
                }
                tcol[r] = -sum;
            }
            float bc = beta_s[c];
            float wc = -bc * p_pref[c];
#pragma unroll
            for (uint r = 0u; r < 16u; ++r) {
                T_h[r][c] = (half)(tcol[r] * bc);
                TW_h[r][c] = (half)(tcol[r] * wc);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. U = T_U * V directly into per-wave FP32 accumulator d_acc.
        float8 d_acc = (float8)(0.0f);
        {
            uint c_off = hgrp * 8u;
            half8 ta = vload8(0, &T_h[lane16][c_off]);
            half8 vb = vload8(0, &Vt_s[w * 16u + lane16][c_off]);
            d_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ta, vb, d_acc);
        }

        // 4. W_neg = (-T_W) * K (16x128) into WQ_s: 4 waves split 128 cols (2 tiles each).
        {
            uint c_off = hgrp * 8u;
            half8 twa = vload8(0, &TW_h[lane16][c_off]);
#pragma unroll
            for (uint jb = 0u; jb < 2u; ++jb) {
                uint kb = w * 2u + jb;
                half8 kb_v = vload8(0, &Kt_s[kb * 16u + lane16][c_off]);
                float8 w_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(twa, kb_v, (float8)(0.0f));
                uint d_col = kb * 16u + lane16;
                uint r_base = hgrp * 8u;
                WQ_s[r_base + 0u][d_col] = (half)w_acc.s0;
                WQ_s[r_base + 1u][d_col] = (half)w_acc.s1;
                WQ_s[r_base + 2u][d_col] = (half)w_acc.s2;
                WQ_s[r_base + 3u][d_col] = (half)w_acc.s3;
                WQ_s[r_base + 4u][d_col] = (half)w_acc.s4;
                WQ_s[r_base + 5u][d_col] = (half)w_acc.s5;
                WQ_s[r_base + 6u][d_col] = (half)w_acc.s6;
                WQ_s[r_base + 7u][d_col] = (half)w_acc.s7;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 5. D = U + W_neg * S (in-register across kb = 0..7).
#pragma unroll
        for (uint kb = 0u; kb < 8u; ++kb) {
            uint k_off = kb * 16u + hgrp * 8u;
            half8 wa = vload8(0, &WQ_s[lane16][k_off]);
            d_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wa, convert_half8(S_reg[kb]), d_acc);
        }
        // Reuse Vt_s to stage D^T [64 v][16 t] for Steps 8 and 9.
        {
            uint col = w * 16u + lane16;
            uint r_base = hgrp * 8u;
            Vt_s[col][r_base + 0u] = (half)d_acc.s0;
            Vt_s[col][r_base + 1u] = (half)d_acc.s1;
            Vt_s[col][r_base + 2u] = (half)d_acc.s2;
            Vt_s[col][r_base + 3u] = (half)d_acc.s3;
            Vt_s[col][r_base + 4u] = (half)d_acc.s4;
            Vt_s[col][r_base + 5u] = (half)d_acc.s5;
            Vt_s[col][r_base + 6u] = (half)d_acc.s6;
            Vt_s[col][r_base + 7u] = (half)d_acc.s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 6. Load Q[16][128] into WQ_s.
#pragma unroll
        for (uint idx = lid; idx < 16u * 128u; idx += 128u) {
            uint t = idx >> 7;
            uint d = idx & 127u;
            half qh = 0.0h;
            if (t < rem) {
                size_t vb = (size_t)(c0 + t) * (size_t)vec_total + (size_t)(h * 128u);
                qh = (half)q[vb + d];
            }
            WQ_s[t][d] = qh;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 7. Wave 0 computes M_raw = Q * K^T (16x16).
        if (w == 0u) {
            float8 m_acc = (float8)(0.0f);
#pragma unroll
            for (uint kb = 0u; kb < 8u; ++kb) {
                uint k_off = kb * 16u + hgrp * 8u;
                half8 qa = vload8(0, &WQ_s[lane16][k_off]);
                half8 kb_v = vload8(0, &K_s[lane16][k_off]);
                m_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa, kb_v, m_acc);
            }
            uint r_base = hgrp * 8u;
            T_f[r_base + 0u][lane16] = m_acc.s0;
            T_f[r_base + 1u][lane16] = m_acc.s1;
            T_f[r_base + 2u][lane16] = m_acc.s2;
            T_f[r_base + 3u][lane16] = m_acc.s3;
            T_f[r_base + 4u][lane16] = m_acc.s4;
            T_f[r_base + 5u][lane16] = m_acc.s5;
            T_f[r_base + 6u][lane16] = m_acc.s6;
            T_f[r_base + 7u][lane16] = m_acc.s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint idx = lid + pass * 128u;
            uint r = idx >> 4;
            uint c = idx & 15u;
            T_h[r][c] = (c <= r) ? (half)(ratio[r][c] * T_f[r][c]) : 0.0h;
        }
#pragma unroll
        for (uint idx = lid; idx < 16u * 128u; idx += 128u) {
            uint t = idx >> 7;
            uint d = idx & 127u;
            WQ_s[t][d] = (half)((float)WQ_s[t][d] * p_pref[t]);
            Kt_s[d][t] = (half)((float)Kt_s[d][t] * p_suff[t]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 8. O = M * D + (diag(p_pref) Q) * S -> direct global store.
        float8 o_acc = (float8)(0.0f);
        {
            uint c_off = hgrp * 8u;
            half8 ma = vload8(0, &T_h[lane16][c_off]);
            half8 db = vload8(0, &Vt_s[w * 16u + lane16][c_off]);
            o_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ma, db, o_acc);
        }
#pragma unroll
        for (uint kb = 0u; kb < 8u; ++kb) {
            uint k_off = kb * 16u + hgrp * 8u;
            half8 qa = vload8(0, &WQ_s[lane16][k_off]);
            o_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa, convert_half8(S_reg[kb]), o_acc);
        }
        {
            uint t_base = c0 + hgrp * 8u;
            if (t_base + 0u < batch) {
                out[(size_t)(t_base + 0u) * (size_t)vec_total + (size_t)(h * 128u) + v_col] = o_acc.s0;
            }
            if (t_base + 1u < batch) {
                out[(size_t)(t_base + 1u) * (size_t)vec_total + (size_t)(h * 128u) + v_col] = o_acc.s1;
            }
            if (t_base + 2u < batch) {
                out[(size_t)(t_base + 2u) * (size_t)vec_total + (size_t)(h * 128u) + v_col] = o_acc.s2;
            }
            if (t_base + 3u < batch) {
                out[(size_t)(t_base + 3u) * (size_t)vec_total + (size_t)(h * 128u) + v_col] = o_acc.s3;
            }
            if (t_base + 4u < batch) {
                out[(size_t)(t_base + 4u) * (size_t)vec_total + (size_t)(h * 128u) + v_col] = o_acc.s4;
            }
            if (t_base + 5u < batch) {
                out[(size_t)(t_base + 5u) * (size_t)vec_total + (size_t)(h * 128u) + v_col] = o_acc.s5;
            }
            if (t_base + 6u < batch) {
                out[(size_t)(t_base + 6u) * (size_t)vec_total + (size_t)(h * 128u) + v_col] = o_acc.s6;
            }
            if (t_base + 7u < batch) {
                out[(size_t)(t_base + 7u) * (size_t)vec_total + (size_t)(h * 128u) + v_col] = o_acc.s7;
            }
        }

        // 9. Update state in registers: S <- p_pref[15] * S + K_tilde^T * D.
        float8 p_end = (float8)(p_pref[15]);
        half8 db_u = vload8(0, &Vt_s[w * 16u + lane16][hgrp * 8u]);
#pragma unroll
        for (uint kb = 0u; kb < 8u; ++kb) {
            half8 kt = vload8(0, &Kt_s[kb * 16u + lane16][hgrp * 8u]);
            S_reg[kb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kt, db_u, S_reg[kb] * p_end);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Store final state slice back once.
#pragma unroll
    for (uint kb = 0u; kb < 8u; ++kb) {
        uint r_base = kb * 16u + hgrp * 8u;
        state[s_base + (size_t)(r_base + 0u) * 128u + v_col] = S_reg[kb].s0;
        state[s_base + (size_t)(r_base + 1u) * 128u + v_col] = S_reg[kb].s1;
        state[s_base + (size_t)(r_base + 2u) * 128u + v_col] = S_reg[kb].s2;
        state[s_base + (size_t)(r_base + 3u) * 128u + v_col] = S_reg[kb].s3;
        state[s_base + (size_t)(r_base + 4u) * 128u + v_col] = S_reg[kb].s4;
        state[s_base + (size_t)(r_base + 5u) * 128u + v_col] = S_reg[kb].s5;
        state[s_base + (size_t)(r_base + 6u) * 128u + v_col] = S_reg[kb].s6;
        state[s_base + (size_t)(r_base + 7u) * 128u + v_col] = S_reg[kb].s7;
    }
}

/// @brief Tiled FlashAttention-2 prefill (`BQ = 32, BK = 16`, `head_dim = 256`) using RDNA 4 WMMA (`REQ-008`, `REQ-009`, `REQ-019`, `OCL-005`).
/// @details Must be launched as 2D NDRange `global = (num_q_heads * 128, (batch + 31) / 32), local = (128, 1)`
///          with `head_dim == 256`. Four Wave32s share one `BQ = 32` query tile and split the `256` head
///          dimensions (`64` each). Supports `F32`, `F16`, `Q8_0`, and `Q4_0` KV caches.
/// @param[out] out Output tensor `[batch, num_q_heads, 256]` floats.
/// @param[in] q Query tensor `[batch, num_q_heads, 256]` floats.
/// @param[in] k_cache Byte-addressed key cache `[max_seq, num_kv_heads, 256]`.
/// @param[in] v_cache Byte-addressed value cache `[max_seq, num_kv_heads, 256]`.
/// @param[in] num_q_heads Number of query heads.
/// @param[in] num_kv_heads Number of key/value heads (divides `num_q_heads`).
/// @param[in] head_dim Head width (must be `256`).
/// @param[in] pos_start Starting sequence position for batch token `0`.
/// @param[in] scale Attention scaling factor (`1 / sqrt(256)`).
/// @param[in] kv_type Active KV cache storage format (`0 = F32, 1 = F16, 2 = Q8_0, 3 = Q4_0`).
/// @param[in] batch Total query token count in the prefill chunk.
__kernel void herald_amd_gfx1200_gqa_flash_wmma_256(
    __global float* out,
    __global const float* q,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    uint pos_start,
    float scale,
    uint kv_type,
    uint batch)
{
    uint qh = (uint)get_group_id(0);
    uint q_tile = (uint)get_group_id(1);
    uint q_base_tok = q_tile * 32u;
    if (qh >= num_q_heads || q_base_tok >= batch || head_dim != 256u) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint w = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint group_size = num_q_heads / num_kv_heads;
    uint kvh = qh / group_size;
    size_t row_bytes = herald_kv_bytes(kv_type, (size_t)num_kv_heads * 256u);
    size_t head_bytes = herald_kv_bytes(kv_type, 256u);
    size_t kvh_byte_off = (size_t)kvh * head_bytes;
    uint q_rows = min(32u, batch - q_base_tok);
    uint kv_limit = pos_start + q_base_tok + q_rows;

    __local half Q_s[32][256];
    __local half KV_s[4096];
    __local float S_part[4][32][16];
    __local half P_s[32][16];
    __local float row_m[32];
    __local float row_l[32];
    __local float row_rescale[32];

    if (lid < 32u) {
        row_m[lid] = -FLT_MAX;
        row_l[lid] = 0.0f;
        row_rescale[lid] = 1.0f;
    }

    // Load BQ=32 query tile [32][256] once as FP16.
    __global const float4* q4 = (__global const float4*)q;
#pragma unroll
    for (uint idx = lid; idx < 32u * 64u; idx += 128u) {
        uint r = idx >> 6;
        uint d4 = idx & 63u;
        half4 qh4 = (half4)(0.0h);
        if (r < q_rows) {
            size_t q4_off = ((size_t)(q_base_tok + r) * (size_t)num_q_heads + (size_t)qh) * 64u + d4;
            qh4 = convert_half4(q4[q4_off]);
        }
        vstore4(qh4, 0, &Q_s[r][d4 * 4u]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float8 o_acc[2][4];
#pragma unroll
    for (uint qb = 0u; qb < 2u; ++qb) {
#pragma unroll
        for (uint dt = 0u; dt < 4u; ++dt) {
            o_acc[qb][dt] = (float8)(0.0f);
        }
    }

    for (uint t_base = 0u; t_base < kv_limit; t_base += 16u) {
        uint k_count = min(16u, kv_limit - t_base);

        // 1. Cooperative dequant load of K[t_base..+16] into KV_s[16][256].
#pragma unroll
        for (uint idx = lid; idx < 16u * 64u; idx += 128u) {
            uint t_loc = idx >> 6;
            uint d4 = idx & 63u;
            half4 kh4 = (half4)(0.0h);
            if (t_loc < k_count) {
                size_t head_off = (size_t)(t_base + t_loc) * row_bytes + kvh_byte_off;
                kh4 = convert_half4(herald_kv_load4_256(k_cache, head_off, d4, kv_type));
            }
            vstore4(kh4, 0, &KV_s[t_loc * 256u + d4 * 4u]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2. Each wave computes its 64-dim partial contribution to S = Q * K^T [32][16].
#pragma unroll
        for (uint qb = 0u; qb < 2u; ++qb) {
            float8 s_acc = (float8)(0.0f);
#pragma unroll
            for (uint dt = 0u; dt < 4u; ++dt) {
                uint d_off = w * 64u + dt * 16u + hgrp * 8u;
                half8 qa = vload8(0, &Q_s[qb * 16u + lane16][d_off]);
                half8 kb_v = vload8(0, &KV_s[lane16 * 256u + d_off]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qa, kb_v, s_acc);
            }
            uint r_base = qb * 16u + hgrp * 8u;
            S_part[w][r_base + 0u][lane16] = s_acc.s0;
            S_part[w][r_base + 1u][lane16] = s_acc.s1;
            S_part[w][r_base + 2u][lane16] = s_acc.s2;
            S_part[w][r_base + 3u][lane16] = s_acc.s3;
            S_part[w][r_base + 4u][lane16] = s_acc.s4;
            S_part[w][r_base + 5u][lane16] = s_acc.s5;
            S_part[w][r_base + 6u][lane16] = s_acc.s6;
            S_part[w][r_base + 7u][lane16] = s_acc.s7;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 3. Reduce S_part[0..3], apply causal mask & online softmax, and load V transposed into KV_s[256][16].
        if (lid < 32u) {
            uint r = lid;
            uint q_abs = pos_start + q_base_tok + r;
            float sc[16];
            float tile_max = -FLT_MAX;
#pragma unroll
            for (uint c = 0u; c < 16u; ++c) {
                uint k_abs = t_base + c;
                if (r < q_rows && c < k_count && k_abs <= q_abs) {
                    float s_sum = (S_part[0][r][c] + S_part[1][r][c]) + (S_part[2][r][c] + S_part[3][r][c]);
                    float v = s_sum * scale;
                    sc[c] = v;
                    tile_max = fmax(tile_max, v);
                } else {
                    sc[c] = -FLT_MAX;
                }
            }
            float m_old = row_m[r];
            float m_new = fmax(m_old, tile_max);
            float alpha = (m_old > -FLT_MAX * 0.5f && m_new > -FLT_MAX * 0.5f) ? exp(m_old - m_new) : 0.0f;
            float l_sum = 0.0f;
#pragma unroll
            for (uint c = 0u; c < 16u; ++c) {
                float p = (sc[c] > -FLT_MAX * 0.5f) ? exp(sc[c] - m_new) : 0.0f;
                P_s[r][c] = (half)p;
                l_sum += p;
            }
            row_rescale[r] = alpha;
            row_m[r] = m_new;
            row_l[r] = fma(row_l[r], alpha, l_sum);
        }
#pragma unroll
        for (uint idx = lid; idx < 16u * 64u; idx += 128u) {
            uint t_loc = idx >> 6;
            uint d4 = idx & 63u;
            half4 vh4 = (half4)(0.0h);
            if (t_loc < k_count) {
                size_t head_off = (size_t)(t_base + t_loc) * row_bytes + kvh_byte_off;
                vh4 = convert_half4(herald_kv_load4_256(v_cache, head_off, d4, kv_type));
            }
            uint d_base = d4 * 4u;
            KV_s[(d_base + 0u) * 16u + t_loc] = vh4.x;
            KV_s[(d_base + 1u) * 16u + t_loc] = vh4.y;
            KV_s[(d_base + 2u) * 16u + t_loc] = vh4.z;
            KV_s[(d_base + 3u) * 16u + t_loc] = vh4.w;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 4. Rescale running O accumulators and accumulate P_s * V [32][64] per wave.
#pragma unroll
        for (uint qb = 0u; qb < 2u; ++qb) {
            uint r_base = qb * 16u + hgrp * 8u;
            float8 alpha_v = (float8)(row_rescale[r_base + 0u],
                row_rescale[r_base + 1u],
                row_rescale[r_base + 2u],
                row_rescale[r_base + 3u],
                row_rescale[r_base + 4u],
                row_rescale[r_base + 5u],
                row_rescale[r_base + 6u],
                row_rescale[r_base + 7u]);
            half8 pa = vload8(0, &P_s[qb * 16u + lane16][hgrp * 8u]);
#pragma unroll
            for (uint dt = 0u; dt < 4u; ++dt) {
                uint d_col = w * 64u + dt * 16u + lane16;
                half8 vb = vload8(0, &KV_s[d_col * 16u + hgrp * 8u]);
                o_acc[qb][dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pa, vb, o_acc[qb][dt] * alpha_v);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Epilogue: normalize by row_l and write directly to global out.
#pragma unroll
    for (uint qb = 0u; qb < 2u; ++qb) {
        uint r_base = qb * 16u + hgrp * 8u;
        float8 inv_l = (float8)((row_l[r_base + 0u] > 0.0f) ? (1.0f / row_l[r_base + 0u]) : 0.0f,
            (row_l[r_base + 1u] > 0.0f) ? (1.0f / row_l[r_base + 1u]) : 0.0f,
            (row_l[r_base + 2u] > 0.0f) ? (1.0f / row_l[r_base + 2u]) : 0.0f,
            (row_l[r_base + 3u] > 0.0f) ? (1.0f / row_l[r_base + 3u]) : 0.0f,
            (row_l[r_base + 4u] > 0.0f) ? (1.0f / row_l[r_base + 4u]) : 0.0f,
            (row_l[r_base + 5u] > 0.0f) ? (1.0f / row_l[r_base + 5u]) : 0.0f,
            (row_l[r_base + 6u] > 0.0f) ? (1.0f / row_l[r_base + 6u]) : 0.0f,
            (row_l[r_base + 7u] > 0.0f) ? (1.0f / row_l[r_base + 7u]) : 0.0f);
#pragma unroll
        for (uint dt = 0u; dt < 4u; ++dt) {
            float8 ov = o_acc[qb][dt] * inv_l;
            uint d_col = w * 64u + dt * 16u + lane16;
            if (r_base + 0u < q_rows) {
                out[((size_t)(q_base_tok + r_base + 0u) * (size_t)num_q_heads + (size_t)qh) * 256u + d_col] = ov.s0;
            }
            if (r_base + 1u < q_rows) {
                out[((size_t)(q_base_tok + r_base + 1u) * (size_t)num_q_heads + (size_t)qh) * 256u + d_col] = ov.s1;
            }
            if (r_base + 2u < q_rows) {
                out[((size_t)(q_base_tok + r_base + 2u) * (size_t)num_q_heads + (size_t)qh) * 256u + d_col] = ov.s2;
            }
            if (r_base + 3u < q_rows) {
                out[((size_t)(q_base_tok + r_base + 3u) * (size_t)num_q_heads + (size_t)qh) * 256u + d_col] = ov.s3;
            }
            if (r_base + 4u < q_rows) {
                out[((size_t)(q_base_tok + r_base + 4u) * (size_t)num_q_heads + (size_t)qh) * 256u + d_col] = ov.s4;
            }
            if (r_base + 5u < q_rows) {
                out[((size_t)(q_base_tok + r_base + 5u) * (size_t)num_q_heads + (size_t)qh) * 256u + d_col] = ov.s5;
            }
            if (r_base + 6u < q_rows) {
                out[((size_t)(q_base_tok + r_base + 6u) * (size_t)num_q_heads + (size_t)qh) * 256u + d_col] = ov.s6;
            }
            if (r_base + 7u < q_rows) {
                out[((size_t)(q_base_tok + r_base + 7u) * (size_t)num_q_heads + (size_t)qh) * 256u + d_col] = ov.s7;
            }
        }
    }
}

/// @brief Half-wave (16-lane) Wave32 butterfly sum with zero LDS (`REQ-008`, `REQ-019`, `OCL-005`).
/// @param[in] v Per-lane partial value inside one 16-lane half-wave.
/// @return Sum across all 16 lanes in the calling half-wave.
static inline float herald_amd_gfx1200_halfwave16_sum(float v)
{
    uint lid = (uint)get_local_id(0);
    uint hw = lid & 16u;
    uint l16 = lid & 15u;
    uint p8 = (hw | (l16 ^ 8u)) << 2;
    v += as_float(__builtin_amdgcn_ds_bpermute((int)p8, as_int(v)));
    uint p4 = (hw | (l16 ^ 4u)) << 2;
    v += as_float(__builtin_amdgcn_ds_bpermute((int)p4, as_int(v)));
    uint p2 = (hw | (l16 ^ 2u)) << 2;
    v += as_float(__builtin_amdgcn_ds_bpermute((int)p2, as_int(v)));
    uint p1 = (hw | (l16 ^ 1u)) << 2;
    v += as_float(__builtin_amdgcn_ds_bpermute((int)p1, as_int(v)));
    return v;
}

/// @brief Half-warp (2 rows/Wave32) small-K `Q5_K` MoE GEMV specialized for `cols == 512` (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Matches `Qwen4-35B-A3B` `ffn_down_exps` (`K = 512`, 2 super-blocks). Each 16-lane half-wave
///          processes one complete row (32 elements/lane across the 2 super-blocks) and reduces in 4
///          `ds_bpermute` steps with zero LDS, halving workgroup count versus 1-row/Wave32.
///          Must be launched as `global = ((rows / 2) * 32, active), local = (32, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] weights Contiguous 3D `Q5_K` expert weight tensor bytes (`176` B / `256` elems).
/// @param[in] x Input activation buffer (`[active, 512]` indexed by `k / x_group_size`).
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert (even).
/// @param[in] cols Inner dimension per expert (must be `512`).
/// @param[in] x_group_size Number of consecutive expert slots sharing one input slice.
__kernel void herald_amd_gfx1200_moe_matvec_q5_k_smallk(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_ids,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint l = (uint)get_local_id(0);
    uint hw = l >> 4;
    uint l16 = l & 15u;
    uint r = (uint)get_group_id(0) * 2u + hw;
    uint k = (uint)get_group_id(1);
    if (r >= rows) {
        return;
    }
    uint e = expert_ids[k];
    uint chunk = l16 >> 2;
    uint l4 = l16 & 3u;
    uint sub = l4 * 8u;
    uint sh0 = chunk * 2u;
    uint sh1 = sh0 + 1u;
    __global const uchar* row_ptr = weights + (((size_t)e * (size_t)rows + (size_t)r) * 2u * 176u);
    __global const float* v = x + (size_t)(k / x_group_size) * (size_t)cols;
    float acc = 0.0f;

#pragma unroll
    for (uint b = 0u; b < 2u; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 176u;
        float d = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, chunk, &sc0, &m0, &sc1, &m1);
#pragma unroll
        for (uint half_q = 0u; half_q < 2u; ++half_q) {
            uint q_idx = l4 * 2u + half_q;
            uint qhw = ((__global const uint*)(blk + 16u))[q_idx];
            uint qlw = ((__global const uint*)(blk + 48u))[chunk * 8u + q_idx];
            uint v_off = b * 256u + chunk * 64u + sub + half_q * 4u;
            float4 vlo = vload4(0, v + v_off);
            float4 vhi = vload4(0, v + v_off + 32u);
            float4 wlo = (float4)((float)((qlw & 0x0Fu) | (((qhw >> sh0) & 1u) << 4)),
                (float)(((qlw >> 8) & 0x0Fu) | (((qhw >> (8u + sh0)) & 1u) << 4)),
                (float)(((qlw >> 16) & 0x0Fu) | (((qhw >> (16u + sh0)) & 1u) << 4)),
                (float)(((qlw >> 24) & 0x0Fu) | (((qhw >> (24u + sh0)) & 1u) << 4)));
            float4 whi = (float4)((float)(((qlw >> 4) & 0x0Fu) | (((qhw >> sh1) & 1u) << 4)),
                (float)(((qlw >> 12) & 0x0Fu) | (((qhw >> (8u + sh1)) & 1u) << 4)),
                (float)(((qlw >> 20) & 0x0Fu) | (((qhw >> (16u + sh1)) & 1u) << 4)),
                (float)(((qlw >> 28) & 0x0Fu) | (((qhw >> (24u + sh1)) & 1u) << 4)));
            float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
            float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
            acc = fma(d * (float)sc0, dot(wlo, vlo), fma(-(dmin * (float)m0), sum_lo, acc));
            acc = fma(d * (float)sc1, dot(whi, vhi), fma(-(dmin * (float)m1), sum_hi, acc));
        }
    }
    acc = herald_amd_gfx1200_halfwave16_sum(acc);
    if (l16 == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = acc;
    }
}

/// @brief 4-wave CSR expert-deduplicated small-batch `Q4_K` SwiGLU projection (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Uses multi-row 4-wave workgroups to amortize empty-expert scheduling and keep `x` L1-resident
///          across rows, with a minimal-VGPR `cnt == 1` fast path and scalar register accumulators.
///          Must be launched as `global = (row_groups * 128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats in canonical slot order.
/// @param[in] gate_weights Contiguous 3D `Q4_K` expert gate weights.
/// @param[in] up_weights Contiguous 3D `Q4_K` expert up weights.
/// @param[in] x Input activation matrix `[batch, cols]` floats.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uints.
/// @param[in] sorted_slots CSR active slot indices `[active]` uints.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] top_k Active experts per token.
__kernel void herald_amd_gfx1200_moe_dedup_swiglu_q4_k(
    __global float* dst,
    __global const uchar* gate_weights,
    __global const uchar* up_weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint top_k)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    if (start == end) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint l = lid & 31u;
    uint num_r_groups = (uint)get_num_groups(0);
    uint r_per_wg = ((rows + num_r_groups - 1u) / num_r_groups + 3u) & ~3u;
    uint r_start = (uint)get_group_id(0) * r_per_wg;
    uint r_end = min(rows, r_start + r_per_wg);
    uint chunk = l >> 3;
    uint sub = (l & 7u) * 4u;
    uint blocks_per_row = cols / 256u;
    size_t row_stride = (size_t)blocks_per_row * 144u;
    size_t exp_off = (size_t)e * (size_t)rows * row_stride;
    __global const uchar* g_exp = gate_weights + exp_off;
    __global const uchar* u_exp = up_weights + exp_off;

    for (uint p = start; p < end; p += 4u) {
        uint cnt = min(4u, end - p);
        uint s0 = sorted_slots[p];
        __global const float* x0 = x + (size_t)(s0 / top_k) * (size_t)cols;
        if (cnt == 1u) {
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* g_ptr = g_exp + (size_t)r * row_stride;
                __global const uchar* u_ptr = u_exp + (size_t)r * row_stride;
                float ag0 = 0.0f;
                float au0 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* gblk = g_ptr + (size_t)b * 144u;
                    __global const uchar* ublk = u_ptr + (size_t)b * 144u;
                    float gd = vload_half(0, (__global const half*)gblk);
                    float gm = vload_half(1, (__global const half*)gblk);
                    float ud = vload_half(0, (__global const half*)ublk);
                    float um = vload_half(1, (__global const half*)ublk);
                    uint gsc0 = 0u, gm0 = 0u, gsc1 = 0u, gm1 = 0u;
                    uint usc0 = 0u, um0 = 0u, usc1 = 0u, um1 = 0u;
                    herald_amd_gfx1200_unpack_k4_chunk(gblk + 4u, chunk, &gsc0, &gm0, &gsc1, &gm1);
                    herald_amd_gfx1200_unpack_k4_chunk(ublk + 4u, chunk, &usc0, &um0, &usc1, &um1);
                    uint gq4 = ((__global const uint*)(gblk + 16u))[l];
                    uint uq4 = ((__global const uint*)(ublk + 16u))[l];
                    float4 gwlo = (float4)((float)(gq4 & 0x0Fu), (float)((gq4 >> 8) & 0x0Fu), (float)((gq4 >> 16) & 0x0Fu), (float)((gq4 >> 24) & 0x0Fu));
                    float4 gwhi = (float4)((float)((gq4 >> 4) & 0x0Fu), (float)((gq4 >> 12) & 0x0Fu), (float)((gq4 >> 20) & 0x0Fu), (float)((gq4 >> 28) & 0x0Fu));
                    float4 uwlo = (float4)((float)(uq4 & 0x0Fu), (float)((uq4 >> 8) & 0x0Fu), (float)((uq4 >> 16) & 0x0Fu), (float)((uq4 >> 24) & 0x0Fu));
                    float4 uwhi = (float4)((float)((uq4 >> 4) & 0x0Fu), (float)((uq4 >> 12) & 0x0Fu), (float)((uq4 >> 20) & 0x0Fu), (float)((uq4 >> 28) & 0x0Fu));
                    uint v_off = b * 256u + chunk * 64u + sub;
                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 32u);
                    float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
                    float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
                    ag0 = fma(gd * (float)gsc0, dot(gwlo, vlo), fma(-(gm * (float)gm0), sum_lo, ag0));
                    ag0 = fma(gd * (float)gsc1, dot(gwhi, vhi), fma(-(gm * (float)gm1), sum_hi, ag0));
                    au0 = fma(ud * (float)usc0, dot(uwlo, vlo), fma(-(um * (float)um0), sum_lo, au0));
                    au0 = fma(ud * (float)usc1, dot(uwhi, vhi), fma(-(um * (float)um1), sum_hi, au0));
                }
                float g = herald_amd_gfx1200_wave32_sum(ag0);
                float u = herald_amd_gfx1200_wave32_sum(au0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                }
            }
        } else {
            uint s1 = sorted_slots[p + 1u];
            uint s2 = (cnt >= 3u) ? sorted_slots[p + 2u] : 0u;
            uint s3 = (cnt == 4u) ? sorted_slots[p + 3u] : 0u;
            __global const float* x1 = x + (size_t)(s1 / top_k) * (size_t)cols;
            __global const float* x2 = (cnt >= 3u) ? (x + (size_t)(s2 / top_k) * (size_t)cols) : x0;
            __global const float* x3 = (cnt == 4u) ? (x + (size_t)(s3 / top_k) * (size_t)cols) : x0;
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* g_ptr = g_exp + (size_t)r * row_stride;
                __global const uchar* u_ptr = u_exp + (size_t)r * row_stride;
                float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
                float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* gblk = g_ptr + (size_t)b * 144u;
                    __global const uchar* ublk = u_ptr + (size_t)b * 144u;
                    float gd = vload_half(0, (__global const half*)gblk);
                    float gm = vload_half(1, (__global const half*)gblk);
                    float ud = vload_half(0, (__global const half*)ublk);
                    float um = vload_half(1, (__global const half*)ublk);
                    uint gsc0 = 0u, gm0 = 0u, gsc1 = 0u, gm1 = 0u;
                    uint usc0 = 0u, um0 = 0u, usc1 = 0u, um1 = 0u;
                    herald_amd_gfx1200_unpack_k4_chunk(gblk + 4u, chunk, &gsc0, &gm0, &gsc1, &gm1);
                    herald_amd_gfx1200_unpack_k4_chunk(ublk + 4u, chunk, &usc0, &um0, &usc1, &um1);
                    uint gq4 = ((__global const uint*)(gblk + 16u))[l];
                    uint uq4 = ((__global const uint*)(ublk + 16u))[l];
                    float4 gwlo = (float4)((float)(gq4 & 0x0Fu), (float)((gq4 >> 8) & 0x0Fu), (float)((gq4 >> 16) & 0x0Fu), (float)((gq4 >> 24) & 0x0Fu));
                    float4 gwhi = (float4)((float)((gq4 >> 4) & 0x0Fu), (float)((gq4 >> 12) & 0x0Fu), (float)((gq4 >> 20) & 0x0Fu), (float)((gq4 >> 28) & 0x0Fu));
                    float4 uwlo = (float4)((float)(uq4 & 0x0Fu), (float)((uq4 >> 8) & 0x0Fu), (float)((uq4 >> 16) & 0x0Fu), (float)((uq4 >> 24) & 0x0Fu));
                    float4 uwhi = (float4)((float)((uq4 >> 4) & 0x0Fu), (float)((uq4 >> 12) & 0x0Fu), (float)((uq4 >> 20) & 0x0Fu), (float)((uq4 >> 28) & 0x0Fu));
                    float gd0 = gd * (float)gsc0, gm0f = -(gm * (float)gm0);
                    float gd1 = gd * (float)gsc1, gm1f = -(gm * (float)gm1);
                    float ud0 = ud * (float)usc0, um0f = -(um * (float)um0);
                    float ud1 = ud * (float)usc1, um1f = -(um * (float)um1);
                    uint v_off = b * 256u + chunk * 64u + sub;

                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 32u);
                    float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
                    float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
                    ag0 = fma(gd0, dot(gwlo, vlo), fma(gm0f, sum_lo, ag0));
                    ag0 = fma(gd1, dot(gwhi, vhi), fma(gm1f, sum_hi, ag0));
                    au0 = fma(ud0, dot(uwlo, vlo), fma(um0f, sum_lo, au0));
                    au0 = fma(ud1, dot(uwhi, vhi), fma(um1f, sum_hi, au0));

                    vlo = vload4(0, x1 + v_off);
                    vhi = vload4(0, x1 + v_off + 32u);
                    sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
                    sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
                    ag1 = fma(gd0, dot(gwlo, vlo), fma(gm0f, sum_lo, ag1));
                    ag1 = fma(gd1, dot(gwhi, vhi), fma(gm1f, sum_hi, ag1));
                    au1 = fma(ud0, dot(uwlo, vlo), fma(um0f, sum_lo, au1));
                    au1 = fma(ud1, dot(uwhi, vhi), fma(um1f, sum_hi, au1));

                    if (cnt >= 3u) {
                        vlo = vload4(0, x2 + v_off);
                        vhi = vload4(0, x2 + v_off + 32u);
                        sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
                        sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
                        ag2 = fma(gd0, dot(gwlo, vlo), fma(gm0f, sum_lo, ag2));
                        ag2 = fma(gd1, dot(gwhi, vhi), fma(gm1f, sum_hi, ag2));
                        au2 = fma(ud0, dot(uwlo, vlo), fma(um0f, sum_lo, au2));
                        au2 = fma(ud1, dot(uwhi, vhi), fma(um1f, sum_hi, au2));
                    }
                    if (cnt == 4u) {
                        vlo = vload4(0, x3 + v_off);
                        vhi = vload4(0, x3 + v_off + 32u);
                        sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
                        sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
                        ag3 = fma(gd0, dot(gwlo, vlo), fma(gm0f, sum_lo, ag3));
                        ag3 = fma(gd1, dot(gwhi, vhi), fma(gm1f, sum_hi, ag3));
                        au3 = fma(ud0, dot(uwlo, vlo), fma(um0f, sum_lo, au3));
                        au3 = fma(ud1, dot(uwhi, vhi), fma(um1f, sum_hi, au3));
                    }
                }
                float g = herald_amd_gfx1200_wave32_sum(ag0);
                float u = herald_amd_gfx1200_wave32_sum(au0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                }
                g = herald_amd_gfx1200_wave32_sum(ag1);
                u = herald_amd_gfx1200_wave32_sum(au1);
                if (l == 0u) {
                    dst[(size_t)s1 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                }
                if (cnt >= 3u) {
                    g = herald_amd_gfx1200_wave32_sum(ag2);
                    u = herald_amd_gfx1200_wave32_sum(au2);
                    if (l == 0u) {
                        dst[(size_t)s2 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                    }
                }
                if (cnt == 4u) {
                    g = herald_amd_gfx1200_wave32_sum(ag3);
                    u = herald_amd_gfx1200_wave32_sum(au3);
                    if (l == 0u) {
                        dst[(size_t)s3 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                    }
                }
            }
        }
    }
}

/// @brief 4-wave CSR expert-deduplicated small-batch `Q5_K` SwiGLU projection (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Uses multi-row 4-wave workgroups with a minimal-VGPR `cnt == 1` fast path and scalar accumulators.
///          Must be launched as `global = (row_groups * 128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats in canonical slot order.
/// @param[in] gate_weights Contiguous 3D `Q5_K` expert gate weights.
/// @param[in] up_weights Contiguous 3D `Q5_K` expert up weights.
/// @param[in] x Input activation matrix `[batch, cols]` floats.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uints.
/// @param[in] sorted_slots CSR active slot indices `[active]` uints.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] top_k Active experts per token.
__kernel void herald_amd_gfx1200_moe_dedup_swiglu_q5_k(
    __global float* dst,
    __global const uchar* gate_weights,
    __global const uchar* up_weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint top_k)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    if (start == end) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint l = lid & 31u;
    uint num_r_groups = (uint)get_num_groups(0);
    uint r_per_wg = ((rows + num_r_groups - 1u) / num_r_groups + 3u) & ~3u;
    uint r_start = (uint)get_group_id(0) * r_per_wg;
    uint r_end = min(rows, r_start + r_per_wg);
    uint chunk = l >> 3;
    uint l8 = l & 7u;
    uint sub = l8 * 4u;
    uint sh0 = chunk * 2u;
    uint sh1 = sh0 + 1u;
    uint blocks_per_row = cols / 256u;
    size_t row_stride = (size_t)blocks_per_row * 176u;
    size_t exp_off = (size_t)e * (size_t)rows * row_stride;
    __global const uchar* g_exp = gate_weights + exp_off;
    __global const uchar* u_exp = up_weights + exp_off;

    for (uint p = start; p < end; p += 4u) {
        uint cnt = min(4u, end - p);
        uint s0 = sorted_slots[p];
        __global const float* x0 = x + (size_t)(s0 / top_k) * (size_t)cols;
        if (cnt == 1u) {
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* g_ptr = g_exp + (size_t)r * row_stride;
                __global const uchar* u_ptr = u_exp + (size_t)r * row_stride;
                float ag0 = 0.0f;
                float au0 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* gblk = g_ptr + (size_t)b * 176u;
                    __global const uchar* ublk = u_ptr + (size_t)b * 176u;
                    float gd = vload_half(0, (__global const half*)gblk);
                    float gm = vload_half(1, (__global const half*)gblk);
                    float ud = vload_half(0, (__global const half*)ublk);
                    float um = vload_half(1, (__global const half*)ublk);
                    uint gsc0 = 0u, gm0 = 0u, gsc1 = 0u, gm1 = 0u;
                    uint usc0 = 0u, um0 = 0u, usc1 = 0u, um1 = 0u;
                    herald_amd_gfx1200_unpack_k4_chunk(gblk + 4u, chunk, &gsc0, &gm0, &gsc1, &gm1);
                    herald_amd_gfx1200_unpack_k4_chunk(ublk + 4u, chunk, &usc0, &um0, &usc1, &um1);
                    uint gqh = ((__global const uint*)(gblk + 16u))[l8];
                    uint gql = ((__global const uint*)(gblk + 48u))[l];
                    uint uqh = ((__global const uint*)(ublk + 16u))[l8];
                    uint uql = ((__global const uint*)(ublk + 48u))[l];
                    float4 gwlo = (float4)((float)((gql & 0x0Fu) | (((gqh >> sh0) & 1u) << 4)),
                        (float)(((gql >> 8) & 0x0Fu) | (((gqh >> (8u + sh0)) & 1u) << 4)),
                        (float)(((gql >> 16) & 0x0Fu) | (((gqh >> (16u + sh0)) & 1u) << 4)),
                        (float)(((gql >> 24) & 0x0Fu) | (((gqh >> (24u + sh0)) & 1u) << 4)));
                    float4 gwhi = (float4)((float)(((gql >> 4) & 0x0Fu) | (((gqh >> sh1) & 1u) << 4)),
                        (float)(((gql >> 12) & 0x0Fu) | (((gqh >> (8u + sh1)) & 1u) << 4)),
                        (float)(((gql >> 20) & 0x0Fu) | (((gqh >> (16u + sh1)) & 1u) << 4)),
                        (float)(((gql >> 28) & 0x0Fu) | (((gqh >> (24u + sh1)) & 1u) << 4)));
                    float4 uwlo = (float4)((float)((uql & 0x0Fu) | (((uqh >> sh0) & 1u) << 4)),
                        (float)(((uql >> 8) & 0x0Fu) | (((uqh >> (8u + sh0)) & 1u) << 4)),
                        (float)(((uql >> 16) & 0x0Fu) | (((uqh >> (16u + sh0)) & 1u) << 4)),
                        (float)(((uql >> 24) & 0x0Fu) | (((uqh >> (24u + sh0)) & 1u) << 4)));
                    float4 uwhi = (float4)((float)(((uql >> 4) & 0x0Fu) | (((uqh >> sh1) & 1u) << 4)),
                        (float)(((uql >> 12) & 0x0Fu) | (((uqh >> (8u + sh1)) & 1u) << 4)),
                        (float)(((uql >> 20) & 0x0Fu) | (((uqh >> (16u + sh1)) & 1u) << 4)),
                        (float)(((uql >> 28) & 0x0Fu) | (((uqh >> (24u + sh1)) & 1u) << 4)));
                    uint v_off = b * 256u + chunk * 64u + sub;
                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 32u);
                    float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
                    float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
                    ag0 = fma(gd * (float)gsc0, dot(gwlo, vlo), fma(-(gm * (float)gm0), sum_lo, ag0));
                    ag0 = fma(gd * (float)gsc1, dot(gwhi, vhi), fma(-(gm * (float)gm1), sum_hi, ag0));
                    au0 = fma(ud * (float)usc0, dot(uwlo, vlo), fma(-(um * (float)um0), sum_lo, au0));
                    au0 = fma(ud * (float)usc1, dot(uwhi, vhi), fma(-(um * (float)um1), sum_hi, au0));
                }
                float g = herald_amd_gfx1200_wave32_sum(ag0);
                float u = herald_amd_gfx1200_wave32_sum(au0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                }
            }
        } else {
            uint s1 = sorted_slots[p + 1u];
            uint s2 = (cnt >= 3u) ? sorted_slots[p + 2u] : 0u;
            uint s3 = (cnt == 4u) ? sorted_slots[p + 3u] : 0u;
            __global const float* x1 = x + (size_t)(s1 / top_k) * (size_t)cols;
            __global const float* x2 = (cnt >= 3u) ? (x + (size_t)(s2 / top_k) * (size_t)cols) : x0;
            __global const float* x3 = (cnt == 4u) ? (x + (size_t)(s3 / top_k) * (size_t)cols) : x0;
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* g_ptr = g_exp + (size_t)r * row_stride;
                __global const uchar* u_ptr = u_exp + (size_t)r * row_stride;
                float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
                float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* gblk = g_ptr + (size_t)b * 176u;
                    __global const uchar* ublk = u_ptr + (size_t)b * 176u;
                    float gd = vload_half(0, (__global const half*)gblk);
                    float gm = vload_half(1, (__global const half*)gblk);
                    float ud = vload_half(0, (__global const half*)ublk);
                    float um = vload_half(1, (__global const half*)ublk);
                    uint gsc0 = 0u, gm0 = 0u, gsc1 = 0u, gm1 = 0u;
                    uint usc0 = 0u, um0 = 0u, usc1 = 0u, um1 = 0u;
                    herald_amd_gfx1200_unpack_k4_chunk(gblk + 4u, chunk, &gsc0, &gm0, &gsc1, &gm1);
                    herald_amd_gfx1200_unpack_k4_chunk(ublk + 4u, chunk, &usc0, &um0, &usc1, &um1);
                    uint gqh = ((__global const uint*)(gblk + 16u))[l8];
                    uint gql = ((__global const uint*)(gblk + 48u))[l];
                    uint uqh = ((__global const uint*)(ublk + 16u))[l8];
                    uint uql = ((__global const uint*)(ublk + 48u))[l];
                    float4 gwlo = (float4)((float)((gql & 0x0Fu) | (((gqh >> sh0) & 1u) << 4)),
                        (float)(((gql >> 8) & 0x0Fu) | (((gqh >> (8u + sh0)) & 1u) << 4)),
                        (float)(((gql >> 16) & 0x0Fu) | (((gqh >> (16u + sh0)) & 1u) << 4)),
                        (float)(((gql >> 24) & 0x0Fu) | (((gqh >> (24u + sh0)) & 1u) << 4)));
                    float4 gwhi = (float4)((float)(((gql >> 4) & 0x0Fu) | (((gqh >> sh1) & 1u) << 4)),
                        (float)(((gql >> 12) & 0x0Fu) | (((gqh >> (8u + sh1)) & 1u) << 4)),
                        (float)(((gql >> 20) & 0x0Fu) | (((gqh >> (16u + sh1)) & 1u) << 4)),
                        (float)(((gql >> 28) & 0x0Fu) | (((gqh >> (24u + sh1)) & 1u) << 4)));
                    float4 uwlo = (float4)((float)((uql & 0x0Fu) | (((uqh >> sh0) & 1u) << 4)),
                        (float)(((uql >> 8) & 0x0Fu) | (((uqh >> (8u + sh0)) & 1u) << 4)),
                        (float)(((uql >> 16) & 0x0Fu) | (((uqh >> (16u + sh0)) & 1u) << 4)),
                        (float)(((uql >> 24) & 0x0Fu) | (((uqh >> (24u + sh0)) & 1u) << 4)));
                    float4 uwhi = (float4)((float)(((uql >> 4) & 0x0Fu) | (((uqh >> sh1) & 1u) << 4)),
                        (float)(((uql >> 12) & 0x0Fu) | (((uqh >> (8u + sh1)) & 1u) << 4)),
                        (float)(((uql >> 20) & 0x0Fu) | (((uqh >> (16u + sh1)) & 1u) << 4)),
                        (float)(((uql >> 28) & 0x0Fu) | (((uqh >> (24u + sh1)) & 1u) << 4)));
                    float gd0 = gd * (float)gsc0, gm0f = -(gm * (float)gm0);
                    float gd1 = gd * (float)gsc1, gm1f = -(gm * (float)gm1);
                    float ud0 = ud * (float)usc0, um0f = -(um * (float)um0);
                    float ud1 = ud * (float)usc1, um1f = -(um * (float)um1);
                    uint v_off = b * 256u + chunk * 64u + sub;

                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 32u);
                    float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
                    float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
                    ag0 = fma(gd0, dot(gwlo, vlo), fma(gm0f, sum_lo, ag0));
                    ag0 = fma(gd1, dot(gwhi, vhi), fma(gm1f, sum_hi, ag0));
                    au0 = fma(ud0, dot(uwlo, vlo), fma(um0f, sum_lo, au0));
                    au0 = fma(ud1, dot(uwhi, vhi), fma(um1f, sum_hi, au0));

                    vlo = vload4(0, x1 + v_off);
                    vhi = vload4(0, x1 + v_off + 32u);
                    sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
                    sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
                    ag1 = fma(gd0, dot(gwlo, vlo), fma(gm0f, sum_lo, ag1));
                    ag1 = fma(gd1, dot(gwhi, vhi), fma(gm1f, sum_hi, ag1));
                    au1 = fma(ud0, dot(uwlo, vlo), fma(um0f, sum_lo, au1));
                    au1 = fma(ud1, dot(uwhi, vhi), fma(um1f, sum_hi, au1));

                    if (cnt >= 3u) {
                        vlo = vload4(0, x2 + v_off);
                        vhi = vload4(0, x2 + v_off + 32u);
                        sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
                        sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
                        ag2 = fma(gd0, dot(gwlo, vlo), fma(gm0f, sum_lo, ag2));
                        ag2 = fma(gd1, dot(gwhi, vhi), fma(gm1f, sum_hi, ag2));
                        au2 = fma(ud0, dot(uwlo, vlo), fma(um0f, sum_lo, au2));
                        au2 = fma(ud1, dot(uwhi, vhi), fma(um1f, sum_hi, au2));
                    }
                    if (cnt == 4u) {
                        vlo = vload4(0, x3 + v_off);
                        vhi = vload4(0, x3 + v_off + 32u);
                        sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
                        sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
                        ag3 = fma(gd0, dot(gwlo, vlo), fma(gm0f, sum_lo, ag3));
                        ag3 = fma(gd1, dot(gwhi, vhi), fma(gm1f, sum_hi, ag3));
                        au3 = fma(ud0, dot(uwlo, vlo), fma(um0f, sum_lo, au3));
                        au3 = fma(ud1, dot(uwhi, vhi), fma(um1f, sum_hi, au3));
                    }
                }
                float g = herald_amd_gfx1200_wave32_sum(ag0);
                float u = herald_amd_gfx1200_wave32_sum(au0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                }
                g = herald_amd_gfx1200_wave32_sum(ag1);
                u = herald_amd_gfx1200_wave32_sum(au1);
                if (l == 0u) {
                    dst[(size_t)s1 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                }
                if (cnt >= 3u) {
                    g = herald_amd_gfx1200_wave32_sum(ag2);
                    u = herald_amd_gfx1200_wave32_sum(au2);
                    if (l == 0u) {
                        dst[(size_t)s2 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                    }
                }
                if (cnt == 4u) {
                    g = herald_amd_gfx1200_wave32_sum(ag3);
                    u = herald_amd_gfx1200_wave32_sum(au3);
                    if (l == 0u) {
                        dst[(size_t)s3 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                    }
                }
            }
        }
    }
}

/// @brief 4-wave CSR expert-deduplicated small-batch `IQ4_XS` SwiGLU projection (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Uses multi-row 4-wave workgroups with a minimal-VGPR `cnt == 1` fast path and scalar accumulators.
///          Must be launched as `global = (row_groups * 128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats in canonical slot order.
/// @param[in] gate_weights Contiguous 3D `IQ4_XS` expert gate weights.
/// @param[in] up_weights Contiguous 3D `IQ4_XS` expert up weights.
/// @param[in] x Input activation matrix `[batch, cols]` floats.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uints.
/// @param[in] sorted_slots CSR active slot indices `[active]` uints.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] top_k Active experts per token.
__kernel void herald_amd_gfx1200_moe_dedup_swiglu_iq4_xs(
    __global float* dst,
    __global const uchar* gate_weights,
    __global const uchar* up_weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint top_k)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    if (start == end) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    __local float lut[16];
    if (lid < 16u) {
        lut[lid] = (float)k_iq4_nl_lut[lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint wid = lid >> 5;
    uint l = lid & 31u;
    uint num_r_groups = (uint)get_num_groups(0);
    uint r_per_wg = ((rows + num_r_groups - 1u) / num_r_groups + 3u) & ~3u;
    uint r_start = (uint)get_group_id(0) * r_per_wg;
    uint r_end = min(rows, r_start + r_per_wg);
    uint ib = l >> 2;
    uint sub = (l & 3u) * 4u;
    uint blocks_per_row = cols / 256u;
    size_t row_stride = (size_t)blocks_per_row * 136u;
    size_t exp_off = (size_t)e * (size_t)rows * row_stride;
    __global const uchar* g_exp = gate_weights + exp_off;
    __global const uchar* u_exp = up_weights + exp_off;

    for (uint p = start; p < end; p += 4u) {
        uint cnt = min(4u, end - p);
        uint s0 = sorted_slots[p];
        __global const float* x0 = x + (size_t)(s0 / top_k) * (size_t)cols;
        if (cnt == 1u) {
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* g_ptr = g_exp + (size_t)r * row_stride;
                __global const uchar* u_ptr = u_exp + (size_t)r * row_stride;
                float ag0 = 0.0f;
                float au0 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* gblk = g_ptr + (size_t)b * 136u;
                    __global const uchar* ublk = u_ptr + (size_t)b * 136u;
                    float gd = vload_half(0, (__global const half*)gblk);
                    float ud = vload_half(0, (__global const half*)ublk);
                    uint gsh = (uint)gblk[2u] | ((uint)gblk[3u] << 8);
                    uint ush = (uint)ublk[2u] | ((uint)ublk[3u] << 8);
                    uint gsl4 = ((__global const uint*)(gblk + 4u))[0];
                    uint usl4 = ((__global const uint*)(ublk + 4u))[0];
                    uint gsl_b = (gsl4 >> ((ib >> 1) * 8u)) & 0xFFu;
                    uint usl_b = (usl4 >> ((ib >> 1) * 8u)) & 0xFFu;
                    float gdl = gd * (float)((int)(((gsl_b >> (4u * (ib & 1u))) & 0x0Fu) | (((gsh >> (2u * ib)) & 3u) << 4)) - 32);
                    float udl = ud * (float)((int)(((usl_b >> (4u * (ib & 1u))) & 0x0Fu) | (((ush >> (2u * ib)) & 3u) << 4)) - 32);
                    uint gq4 = ((__global const uint*)(gblk + 8u))[l];
                    uint uq4 = ((__global const uint*)(ublk + 8u))[l];
                    float4 gwlo = (float4)(lut[gq4 & 0x0Fu], lut[(gq4 >> 8) & 0x0Fu], lut[(gq4 >> 16) & 0x0Fu], lut[(gq4 >> 24) & 0x0Fu]);
                    float4 gwhi = (float4)(lut[(gq4 >> 4) & 0x0Fu], lut[(gq4 >> 12) & 0x0Fu], lut[(gq4 >> 20) & 0x0Fu], lut[(gq4 >> 28) & 0x0Fu]);
                    float4 uwlo = (float4)(lut[uq4 & 0x0Fu], lut[(uq4 >> 8) & 0x0Fu], lut[(uq4 >> 16) & 0x0Fu], lut[(uq4 >> 24) & 0x0Fu]);
                    float4 uwhi = (float4)(lut[(uq4 >> 4) & 0x0Fu], lut[(uq4 >> 12) & 0x0Fu], lut[(uq4 >> 20) & 0x0Fu], lut[(uq4 >> 28) & 0x0Fu]);
                    uint v_off = b * 256u + ib * 32u + sub;
                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 16u);
                    ag0 = fma(gdl, dot(gwlo, vlo) + dot(gwhi, vhi), ag0);
                    au0 = fma(udl, dot(uwlo, vlo) + dot(uwhi, vhi), au0);
                }
                float g = herald_amd_gfx1200_wave32_sum(ag0);
                float u = herald_amd_gfx1200_wave32_sum(au0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                }
            }
        } else {
            uint s1 = sorted_slots[p + 1u];
            uint s2 = (cnt >= 3u) ? sorted_slots[p + 2u] : 0u;
            uint s3 = (cnt == 4u) ? sorted_slots[p + 3u] : 0u;
            __global const float* x1 = x + (size_t)(s1 / top_k) * (size_t)cols;
            __global const float* x2 = (cnt >= 3u) ? (x + (size_t)(s2 / top_k) * (size_t)cols) : x0;
            __global const float* x3 = (cnt == 4u) ? (x + (size_t)(s3 / top_k) * (size_t)cols) : x0;
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* g_ptr = g_exp + (size_t)r * row_stride;
                __global const uchar* u_ptr = u_exp + (size_t)r * row_stride;
                float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
                float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* gblk = g_ptr + (size_t)b * 136u;
                    __global const uchar* ublk = u_ptr + (size_t)b * 136u;
                    float gd = vload_half(0, (__global const half*)gblk);
                    float ud = vload_half(0, (__global const half*)ublk);
                    uint gsh = (uint)gblk[2u] | ((uint)gblk[3u] << 8);
                    uint ush = (uint)ublk[2u] | ((uint)ublk[3u] << 8);
                    uint gsl4 = ((__global const uint*)(gblk + 4u))[0];
                    uint usl4 = ((__global const uint*)(ublk + 4u))[0];
                    uint gsl_b = (gsl4 >> ((ib >> 1) * 8u)) & 0xFFu;
                    uint usl_b = (usl4 >> ((ib >> 1) * 8u)) & 0xFFu;
                    float gdl = gd * (float)((int)(((gsl_b >> (4u * (ib & 1u))) & 0x0Fu) | (((gsh >> (2u * ib)) & 3u) << 4)) - 32);
                    float udl = ud * (float)((int)(((usl_b >> (4u * (ib & 1u))) & 0x0Fu) | (((ush >> (2u * ib)) & 3u) << 4)) - 32);
                    uint gq4 = ((__global const uint*)(gblk + 8u))[l];
                    uint uq4 = ((__global const uint*)(ublk + 8u))[l];
                    float4 gwlo = (float4)(lut[gq4 & 0x0Fu], lut[(gq4 >> 8) & 0x0Fu], lut[(gq4 >> 16) & 0x0Fu], lut[(gq4 >> 24) & 0x0Fu]);
                    float4 gwhi = (float4)(lut[(gq4 >> 4) & 0x0Fu], lut[(gq4 >> 12) & 0x0Fu], lut[(gq4 >> 20) & 0x0Fu], lut[(gq4 >> 28) & 0x0Fu]);
                    float4 uwlo = (float4)(lut[uq4 & 0x0Fu], lut[(uq4 >> 8) & 0x0Fu], lut[(uq4 >> 16) & 0x0Fu], lut[(uq4 >> 24) & 0x0Fu]);
                    float4 uwhi = (float4)(lut[(uq4 >> 4) & 0x0Fu], lut[(uq4 >> 12) & 0x0Fu], lut[(uq4 >> 20) & 0x0Fu], lut[(uq4 >> 28) & 0x0Fu]);
                    uint v_off = b * 256u + ib * 32u + sub;

                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 16u);
                    ag0 = fma(gdl, dot(gwlo, vlo) + dot(gwhi, vhi), ag0);
                    au0 = fma(udl, dot(uwlo, vlo) + dot(uwhi, vhi), au0);

                    vlo = vload4(0, x1 + v_off);
                    vhi = vload4(0, x1 + v_off + 16u);
                    ag1 = fma(gdl, dot(gwlo, vlo) + dot(gwhi, vhi), ag1);
                    au1 = fma(udl, dot(uwlo, vlo) + dot(uwhi, vhi), au1);

                    if (cnt >= 3u) {
                        vlo = vload4(0, x2 + v_off);
                        vhi = vload4(0, x2 + v_off + 16u);
                        ag2 = fma(gdl, dot(gwlo, vlo) + dot(gwhi, vhi), ag2);
                        au2 = fma(udl, dot(uwlo, vlo) + dot(uwhi, vhi), au2);
                    }
                    if (cnt == 4u) {
                        vlo = vload4(0, x3 + v_off);
                        vhi = vload4(0, x3 + v_off + 16u);
                        ag3 = fma(gdl, dot(gwlo, vlo) + dot(gwhi, vhi), ag3);
                        au3 = fma(udl, dot(uwlo, vlo) + dot(uwhi, vhi), au3);
                    }
                }
                float g = herald_amd_gfx1200_wave32_sum(ag0);
                float u = herald_amd_gfx1200_wave32_sum(au0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                }
                g = herald_amd_gfx1200_wave32_sum(ag1);
                u = herald_amd_gfx1200_wave32_sum(au1);
                if (l == 0u) {
                    dst[(size_t)s1 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                }
                if (cnt >= 3u) {
                    g = herald_amd_gfx1200_wave32_sum(ag2);
                    u = herald_amd_gfx1200_wave32_sum(au2);
                    if (l == 0u) {
                        dst[(size_t)s2 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                    }
                }
                if (cnt == 4u) {
                    g = herald_amd_gfx1200_wave32_sum(ag3);
                    u = herald_amd_gfx1200_wave32_sum(au3);
                    if (l == 0u) {
                        dst[(size_t)s3 * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
                    }
                }
            }
        }
    }
}

/// @brief 4-wave CSR expert-deduplicated small-batch `Q4_K` MoE matvec (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Uses multi-row 4-wave workgroups with a minimal-VGPR `cnt == 1` fast path and scalar accumulators.
///          Must be launched as `global = (row_groups * 128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats in canonical slot order.
/// @param[in] weights Contiguous 3D `Q4_K` expert weights.
/// @param[in] x Input activation buffer.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uints.
/// @param[in] sorted_slots CSR active slot indices `[active]` uints.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] x_group_size Number of consecutive slots sharing one input slice.
__kernel void herald_amd_gfx1200_moe_dedup_matvec_q4_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    if (start == end) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint l = lid & 31u;
    uint num_r_groups = (uint)get_num_groups(0);
    uint r_per_wg = ((rows + num_r_groups - 1u) / num_r_groups + 3u) & ~3u;
    uint r_start = (uint)get_group_id(0) * r_per_wg;
    uint r_end = min(rows, r_start + r_per_wg);
    uint chunk = l >> 3;
    uint sub = (l & 7u) * 4u;
    uint blocks_per_row = cols / 256u;
    size_t row_stride = (size_t)blocks_per_row * 144u;
    __global const uchar* exp_ptr = weights + (size_t)e * (size_t)rows * row_stride;

    for (uint p = start; p < end; p += 4u) {
        uint cnt = min(4u, end - p);
        uint s0 = sorted_slots[p];
        __global const float* x0 = x + (size_t)(s0 / x_group_size) * (size_t)cols;
        if (cnt == 1u) {
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* row_ptr = exp_ptr + (size_t)r * row_stride;
                float a0 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* blk = row_ptr + (size_t)b * 144u;
                    float d = vload_half(0, (__global const half*)blk);
                    float dmin = vload_half(1, (__global const half*)blk);
                    uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
                    herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, chunk, &sc0, &m0, &sc1, &m1);
                    uint q4w = ((__global const uint*)(blk + 16u))[l];
                    float4 wlo = (float4)((float)(q4w & 0x0Fu), (float)((q4w >> 8) & 0x0Fu), (float)((q4w >> 16) & 0x0Fu), (float)((q4w >> 24) & 0x0Fu));
                    float4 whi = (float4)((float)((q4w >> 4) & 0x0Fu), (float)((q4w >> 12) & 0x0Fu), (float)((q4w >> 20) & 0x0Fu), (float)((q4w >> 28) & 0x0Fu));
                    uint v_off = b * 256u + chunk * 64u + sub;
                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 32u);
                    float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
                    float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
                    a0 = fma(d * (float)sc0, dot(wlo, vlo), fma(-(dmin * (float)m0), sum_lo, a0));
                    a0 = fma(d * (float)sc1, dot(whi, vhi), fma(-(dmin * (float)m1), sum_hi, a0));
                }
                float res = herald_amd_gfx1200_wave32_sum(a0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = res;
                }
            }
        } else {
            uint s1 = sorted_slots[p + 1u];
            uint s2 = (cnt >= 3u) ? sorted_slots[p + 2u] : 0u;
            uint s3 = (cnt == 4u) ? sorted_slots[p + 3u] : 0u;
            __global const float* x1 = x + (size_t)(s1 / x_group_size) * (size_t)cols;
            __global const float* x2 = (cnt >= 3u) ? (x + (size_t)(s2 / x_group_size) * (size_t)cols) : x0;
            __global const float* x3 = (cnt == 4u) ? (x + (size_t)(s3 / x_group_size) * (size_t)cols) : x0;
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* row_ptr = exp_ptr + (size_t)r * row_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* blk = row_ptr + (size_t)b * 144u;
                    float d = vload_half(0, (__global const half*)blk);
                    float dmin = vload_half(1, (__global const half*)blk);
                    uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
                    herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, chunk, &sc0, &m0, &sc1, &m1);
                    uint q4w = ((__global const uint*)(blk + 16u))[l];
                    float4 wlo = (float4)((float)(q4w & 0x0Fu), (float)((q4w >> 8) & 0x0Fu), (float)((q4w >> 16) & 0x0Fu), (float)((q4w >> 24) & 0x0Fu));
                    float4 whi = (float4)((float)((q4w >> 4) & 0x0Fu), (float)((q4w >> 12) & 0x0Fu), (float)((q4w >> 20) & 0x0Fu), (float)((q4w >> 28) & 0x0Fu));
                    float d0 = d * (float)sc0, m0f = -(dmin * (float)m0);
                    float d1 = d * (float)sc1, m1f = -(dmin * (float)m1);
                    uint v_off = b * 256u + chunk * 64u + sub;

                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 32u);
                    a0 = fma(d0, dot(wlo, vlo), fma(m0f, vlo.x + vlo.y + vlo.z + vlo.w, a0));
                    a0 = fma(d1, dot(whi, vhi), fma(m1f, vhi.x + vhi.y + vhi.z + vhi.w, a0));

                    vlo = vload4(0, x1 + v_off);
                    vhi = vload4(0, x1 + v_off + 32u);
                    a1 = fma(d0, dot(wlo, vlo), fma(m0f, vlo.x + vlo.y + vlo.z + vlo.w, a1));
                    a1 = fma(d1, dot(whi, vhi), fma(m1f, vhi.x + vhi.y + vhi.z + vhi.w, a1));

                    if (cnt >= 3u) {
                        vlo = vload4(0, x2 + v_off);
                        vhi = vload4(0, x2 + v_off + 32u);
                        a2 = fma(d0, dot(wlo, vlo), fma(m0f, vlo.x + vlo.y + vlo.z + vlo.w, a2));
                        a2 = fma(d1, dot(whi, vhi), fma(m1f, vhi.x + vhi.y + vhi.z + vhi.w, a2));
                    }
                    if (cnt == 4u) {
                        vlo = vload4(0, x3 + v_off);
                        vhi = vload4(0, x3 + v_off + 32u);
                        a3 = fma(d0, dot(wlo, vlo), fma(m0f, vlo.x + vlo.y + vlo.z + vlo.w, a3));
                        a3 = fma(d1, dot(whi, vhi), fma(m1f, vhi.x + vhi.y + vhi.z + vhi.w, a3));
                    }
                }
                float res = herald_amd_gfx1200_wave32_sum(a0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = res;
                }
                res = herald_amd_gfx1200_wave32_sum(a1);
                if (l == 0u) {
                    dst[(size_t)s1 * (size_t)rows + (size_t)r] = res;
                }
                if (cnt >= 3u) {
                    res = herald_amd_gfx1200_wave32_sum(a2);
                    if (l == 0u) {
                        dst[(size_t)s2 * (size_t)rows + (size_t)r] = res;
                    }
                }
                if (cnt == 4u) {
                    res = herald_amd_gfx1200_wave32_sum(a3);
                    if (l == 0u) {
                        dst[(size_t)s3 * (size_t)rows + (size_t)r] = res;
                    }
                }
            }
        }
    }
}

/// @brief 4-wave CSR expert-deduplicated small-batch `Q5_K` MoE matvec (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Uses multi-row 4-wave workgroups with a minimal-VGPR `cnt == 1` fast path and scalar accumulators.
///          Must be launched as `global = (row_groups * 128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats in canonical slot order.
/// @param[in] weights Contiguous 3D `Q5_K` expert weights.
/// @param[in] x Input activation buffer.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uints.
/// @param[in] sorted_slots CSR active slot indices `[active]` uints.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] x_group_size Number of consecutive slots sharing one input slice.
__kernel void herald_amd_gfx1200_moe_dedup_matvec_q5_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    if (start == end) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint l = lid & 31u;
    uint num_r_groups = (uint)get_num_groups(0);
    uint r_per_wg = ((rows + num_r_groups - 1u) / num_r_groups + 3u) & ~3u;
    uint r_start = (uint)get_group_id(0) * r_per_wg;
    uint r_end = min(rows, r_start + r_per_wg);
    uint chunk = l >> 3;
    uint l8 = l & 7u;
    uint sub = l8 * 4u;
    uint sh0 = chunk * 2u;
    uint sh1 = sh0 + 1u;
    uint blocks_per_row = cols / 256u;
    size_t row_stride = (size_t)blocks_per_row * 176u;
    __global const uchar* exp_ptr = weights + (size_t)e * (size_t)rows * row_stride;

    for (uint p = start; p < end; p += 4u) {
        uint cnt = min(4u, end - p);
        uint s0 = sorted_slots[p];
        __global const float* x0 = x + (size_t)(s0 / x_group_size) * (size_t)cols;
        if (cnt == 1u) {
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* row_ptr = exp_ptr + (size_t)r * row_stride;
                float a0 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* blk = row_ptr + (size_t)b * 176u;
                    float d = vload_half(0, (__global const half*)blk);
                    float dmin = vload_half(1, (__global const half*)blk);
                    uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
                    herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, chunk, &sc0, &m0, &sc1, &m1);
                    uint qhw = ((__global const uint*)(blk + 16u))[l8];
                    uint qlw = ((__global const uint*)(blk + 48u))[l];
                    float4 wlo = (float4)((float)((qlw & 0x0Fu) | (((qhw >> sh0) & 1u) << 4)),
                        (float)(((qlw >> 8) & 0x0Fu) | (((qhw >> (8u + sh0)) & 1u) << 4)),
                        (float)(((qlw >> 16) & 0x0Fu) | (((qhw >> (16u + sh0)) & 1u) << 4)),
                        (float)(((qlw >> 24) & 0x0Fu) | (((qhw >> (24u + sh0)) & 1u) << 4)));
                    float4 whi = (float4)((float)(((qlw >> 4) & 0x0Fu) | (((qhw >> sh1) & 1u) << 4)),
                        (float)(((qlw >> 12) & 0x0Fu) | (((qhw >> (8u + sh1)) & 1u) << 4)),
                        (float)(((qlw >> 20) & 0x0Fu) | (((qhw >> (16u + sh1)) & 1u) << 4)),
                        (float)(((qlw >> 28) & 0x0Fu) | (((qhw >> (24u + sh1)) & 1u) << 4)));
                    uint v_off = b * 256u + chunk * 64u + sub;
                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 32u);
                    float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
                    float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
                    a0 = fma(d * (float)sc0, dot(wlo, vlo), fma(-(dmin * (float)m0), sum_lo, a0));
                    a0 = fma(d * (float)sc1, dot(whi, vhi), fma(-(dmin * (float)m1), sum_hi, a0));
                }
                float res = herald_amd_gfx1200_wave32_sum(a0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = res;
                }
            }
        } else {
            uint s1 = sorted_slots[p + 1u];
            uint s2 = (cnt >= 3u) ? sorted_slots[p + 2u] : 0u;
            uint s3 = (cnt == 4u) ? sorted_slots[p + 3u] : 0u;
            __global const float* x1 = x + (size_t)(s1 / x_group_size) * (size_t)cols;
            __global const float* x2 = (cnt >= 3u) ? (x + (size_t)(s2 / x_group_size) * (size_t)cols) : x0;
            __global const float* x3 = (cnt == 4u) ? (x + (size_t)(s3 / x_group_size) * (size_t)cols) : x0;
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* row_ptr = exp_ptr + (size_t)r * row_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* blk = row_ptr + (size_t)b * 176u;
                    float d = vload_half(0, (__global const half*)blk);
                    float dmin = vload_half(1, (__global const half*)blk);
                    uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
                    herald_amd_gfx1200_unpack_k4_chunk(blk + 4u, chunk, &sc0, &m0, &sc1, &m1);
                    uint qhw = ((__global const uint*)(blk + 16u))[l8];
                    uint qlw = ((__global const uint*)(blk + 48u))[l];
                    float4 wlo = (float4)((float)((qlw & 0x0Fu) | (((qhw >> sh0) & 1u) << 4)),
                        (float)(((qlw >> 8) & 0x0Fu) | (((qhw >> (8u + sh0)) & 1u) << 4)),
                        (float)(((qlw >> 16) & 0x0Fu) | (((qhw >> (16u + sh0)) & 1u) << 4)),
                        (float)(((qlw >> 24) & 0x0Fu) | (((qhw >> (24u + sh0)) & 1u) << 4)));
                    float4 whi = (float4)((float)(((qlw >> 4) & 0x0Fu) | (((qhw >> sh1) & 1u) << 4)),
                        (float)(((qlw >> 12) & 0x0Fu) | (((qhw >> (8u + sh1)) & 1u) << 4)),
                        (float)(((qlw >> 20) & 0x0Fu) | (((qhw >> (16u + sh1)) & 1u) << 4)),
                        (float)(((qlw >> 28) & 0x0Fu) | (((qhw >> (24u + sh1)) & 1u) << 4)));
                    float d0 = d * (float)sc0, m0f = -(dmin * (float)m0);
                    float d1 = d * (float)sc1, m1f = -(dmin * (float)m1);
                    uint v_off = b * 256u + chunk * 64u + sub;

                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 32u);
                    a0 = fma(d0, dot(wlo, vlo), fma(m0f, vlo.x + vlo.y + vlo.z + vlo.w, a0));
                    a0 = fma(d1, dot(whi, vhi), fma(m1f, vhi.x + vhi.y + vhi.z + vhi.w, a0));

                    vlo = vload4(0, x1 + v_off);
                    vhi = vload4(0, x1 + v_off + 32u);
                    a1 = fma(d0, dot(wlo, vlo), fma(m0f, vlo.x + vlo.y + vlo.z + vlo.w, a1));
                    a1 = fma(d1, dot(whi, vhi), fma(m1f, vhi.x + vhi.y + vhi.z + vhi.w, a1));

                    if (cnt >= 3u) {
                        vlo = vload4(0, x2 + v_off);
                        vhi = vload4(0, x2 + v_off + 32u);
                        a2 = fma(d0, dot(wlo, vlo), fma(m0f, vlo.x + vlo.y + vlo.z + vlo.w, a2));
                        a2 = fma(d1, dot(whi, vhi), fma(m1f, vhi.x + vhi.y + vhi.z + vhi.w, a2));
                    }
                    if (cnt == 4u) {
                        vlo = vload4(0, x3 + v_off);
                        vhi = vload4(0, x3 + v_off + 32u);
                        a3 = fma(d0, dot(wlo, vlo), fma(m0f, vlo.x + vlo.y + vlo.z + vlo.w, a3));
                        a3 = fma(d1, dot(whi, vhi), fma(m1f, vhi.x + vhi.y + vhi.z + vhi.w, a3));
                    }
                }
                float res = herald_amd_gfx1200_wave32_sum(a0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = res;
                }
                res = herald_amd_gfx1200_wave32_sum(a1);
                if (l == 0u) {
                    dst[(size_t)s1 * (size_t)rows + (size_t)r] = res;
                }
                if (cnt >= 3u) {
                    res = herald_amd_gfx1200_wave32_sum(a2);
                    if (l == 0u) {
                        dst[(size_t)s2 * (size_t)rows + (size_t)r] = res;
                    }
                }
                if (cnt == 4u) {
                    res = herald_amd_gfx1200_wave32_sum(a3);
                    if (l == 0u) {
                        dst[(size_t)s3 * (size_t)rows + (size_t)r] = res;
                    }
                }
            }
        }
    }
}

/// @brief 4-wave CSR expert-deduplicated small-batch `Q6_K` MoE matvec (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Uses byte-safe `vload4` on 210-byte `Q6_K` super-blocks, multi-row 4-wave workgroups,
///          a minimal-VGPR `cnt == 1` fast path, and scalar accumulators.
///          Must be launched as `global = (row_groups * 128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats in canonical slot order.
/// @param[in] weights Contiguous 3D `Q6_K` expert weights (`210` B / `256` elems).
/// @param[in] x Input activation buffer.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uints.
/// @param[in] sorted_slots CSR active slot indices `[active]` uints.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] x_group_size Number of consecutive slots sharing one input slice.
__kernel void herald_amd_gfx1200_moe_dedup_matvec_q6_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    if (start == end) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint l = lid & 31u;
    uint num_r_groups = (uint)get_num_groups(0);
    uint r_per_wg = ((rows + num_r_groups - 1u) / num_r_groups + 3u) & ~3u;
    uint r_start = (uint)get_group_id(0) * r_per_wg;
    uint r_end = min(rows, r_start + r_per_wg);
    uint n = l >> 4;
    uint pair = (l >> 3) & 1u;
    uint l8 = l & 7u;
    uint sub = l8 * 4u;
    uint is = l8 >> 2;
    uint sh_lo = pair * 2u;
    uint sh_hi = sh_lo + 4u;
    uint sc_base = n * 8u + is + pair * 2u;
    uint blocks_per_row = cols / 256u;
    size_t row_stride = (size_t)blocks_per_row * 210u;
    __global const uchar* exp_ptr = weights + (size_t)e * (size_t)rows * row_stride;

    for (uint p = start; p < end; p += 4u) {
        uint cnt = min(4u, end - p);
        uint s0 = sorted_slots[p];
        __global const float* x0 = x + (size_t)(s0 / x_group_size) * (size_t)cols;
        if (cnt == 1u) {
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* row_ptr = exp_ptr + (size_t)r * row_stride;
                float a0 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* blk = row_ptr + (size_t)b * 210u;
                    __global const char* sc = (__global const char*)(blk + 192u);
                    float d = vload_half(104, (__global const half*)blk);
                    float d_lo = d * (float)sc[sc_base];
                    float d_hi = d * (float)sc[sc_base + 4u];
                    uchar4 ql4 = vload4(0, blk + n * 64u + pair * 32u + sub);
                    uchar4 qh4 = vload4(0, blk + 128u + n * 32u + sub);
                    float4 wlo = (float4)((float)((int)((ql4.x & 0x0Fu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32),
                        (float)((int)((ql4.y & 0x0Fu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32),
                        (float)((int)((ql4.z & 0x0Fu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32),
                        (float)((int)((ql4.w & 0x0Fu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32));
                    float4 whi = (float4)((float)((int)((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32),
                        (float)((int)((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32),
                        (float)((int)((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32),
                        (float)((int)((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32));
                    uint v_off = b * 256u + n * 128u + pair * 32u + sub;
                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 64u);
                    a0 = fma(d_lo, dot(wlo, vlo), fma(d_hi, dot(whi, vhi), a0));
                }
                float res = herald_amd_gfx1200_wave32_sum(a0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = res;
                }
            }
        } else {
            uint s1 = sorted_slots[p + 1u];
            uint s2 = (cnt >= 3u) ? sorted_slots[p + 2u] : 0u;
            uint s3 = (cnt == 4u) ? sorted_slots[p + 3u] : 0u;
            __global const float* x1 = x + (size_t)(s1 / x_group_size) * (size_t)cols;
            __global const float* x2 = (cnt >= 3u) ? (x + (size_t)(s2 / x_group_size) * (size_t)cols) : x0;
            __global const float* x3 = (cnt == 4u) ? (x + (size_t)(s3 / x_group_size) * (size_t)cols) : x0;
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* row_ptr = exp_ptr + (size_t)r * row_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* blk = row_ptr + (size_t)b * 210u;
                    __global const char* sc = (__global const char*)(blk + 192u);
                    float d = vload_half(104, (__global const half*)blk);
                    float d_lo = d * (float)sc[sc_base];
                    float d_hi = d * (float)sc[sc_base + 4u];
                    uchar4 ql4 = vload4(0, blk + n * 64u + pair * 32u + sub);
                    uchar4 qh4 = vload4(0, blk + 128u + n * 32u + sub);
                    float4 wlo = (float4)((float)((int)((ql4.x & 0x0Fu) | (((qh4.x >> sh_lo) & 3u) << 4)) - 32),
                        (float)((int)((ql4.y & 0x0Fu) | (((qh4.y >> sh_lo) & 3u) << 4)) - 32),
                        (float)((int)((ql4.z & 0x0Fu) | (((qh4.z >> sh_lo) & 3u) << 4)) - 32),
                        (float)((int)((ql4.w & 0x0Fu) | (((qh4.w >> sh_lo) & 3u) << 4)) - 32));
                    float4 whi = (float4)((float)((int)((ql4.x >> 4) | (((qh4.x >> sh_hi) & 3u) << 4)) - 32),
                        (float)((int)((ql4.y >> 4) | (((qh4.y >> sh_hi) & 3u) << 4)) - 32),
                        (float)((int)((ql4.z >> 4) | (((qh4.z >> sh_hi) & 3u) << 4)) - 32),
                        (float)((int)((ql4.w >> 4) | (((qh4.w >> sh_hi) & 3u) << 4)) - 32));
                    uint v_off = b * 256u + n * 128u + pair * 32u + sub;

                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 64u);
                    a0 = fma(d_lo, dot(wlo, vlo), fma(d_hi, dot(whi, vhi), a0));

                    vlo = vload4(0, x1 + v_off);
                    vhi = vload4(0, x1 + v_off + 64u);
                    a1 = fma(d_lo, dot(wlo, vlo), fma(d_hi, dot(whi, vhi), a1));

                    if (cnt >= 3u) {
                        vlo = vload4(0, x2 + v_off);
                        vhi = vload4(0, x2 + v_off + 64u);
                        a2 = fma(d_lo, dot(wlo, vlo), fma(d_hi, dot(whi, vhi), a2));
                    }
                    if (cnt == 4u) {
                        vlo = vload4(0, x3 + v_off);
                        vhi = vload4(0, x3 + v_off + 64u);
                        a3 = fma(d_lo, dot(wlo, vlo), fma(d_hi, dot(whi, vhi), a3));
                    }
                }
                float res = herald_amd_gfx1200_wave32_sum(a0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = res;
                }
                res = herald_amd_gfx1200_wave32_sum(a1);
                if (l == 0u) {
                    dst[(size_t)s1 * (size_t)rows + (size_t)r] = res;
                }
                if (cnt >= 3u) {
                    res = herald_amd_gfx1200_wave32_sum(a2);
                    if (l == 0u) {
                        dst[(size_t)s2 * (size_t)rows + (size_t)r] = res;
                    }
                }
                if (cnt == 4u) {
                    res = herald_amd_gfx1200_wave32_sum(a3);
                    if (l == 0u) {
                        dst[(size_t)s3 * (size_t)rows + (size_t)r] = res;
                    }
                }
            }
        }
    }
}

/// @brief 4-wave CSR expert-deduplicated small-batch `IQ4_XS` MoE matvec (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Uses multi-row 4-wave workgroups with a minimal-VGPR `cnt == 1` fast path and scalar accumulators.
///          Must be launched as `global = (row_groups * 128, num_experts), local = (128, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats in canonical slot order.
/// @param[in] weights Contiguous 3D `IQ4_XS` expert weights.
/// @param[in] x Input activation buffer.
/// @param[in] expert_offsets CSR offsets `[num_experts + 1]` uints.
/// @param[in] sorted_slots CSR active slot indices `[active]` uints.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] x_group_size Number of consecutive slots sharing one input slice.
__kernel void herald_amd_gfx1200_moe_dedup_matvec_iq4_xs(
    __global float* dst,
    __global const uchar* weights,
    __global const float* x,
    __global const uint* expert_offsets,
    __global const uint* sorted_slots,
    uint rows,
    uint cols,
    uint x_group_size)
{
    uint e = (uint)get_group_id(1);
    uint start = expert_offsets[e];
    uint end = expert_offsets[e + 1u];
    if (start == end) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    __local float lut[16];
    if (lid < 16u) {
        lut[lid] = (float)k_iq4_nl_lut[lid];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint wid = lid >> 5;
    uint l = lid & 31u;
    uint num_r_groups = (uint)get_num_groups(0);
    uint r_per_wg = ((rows + num_r_groups - 1u) / num_r_groups + 3u) & ~3u;
    uint r_start = (uint)get_group_id(0) * r_per_wg;
    uint r_end = min(rows, r_start + r_per_wg);
    uint ib = l >> 2;
    uint sub = (l & 3u) * 4u;
    uint blocks_per_row = cols / 256u;
    size_t row_stride = (size_t)blocks_per_row * 136u;
    __global const uchar* exp_ptr = weights + (size_t)e * (size_t)rows * row_stride;

    for (uint p = start; p < end; p += 4u) {
        uint cnt = min(4u, end - p);
        uint s0 = sorted_slots[p];
        __global const float* x0 = x + (size_t)(s0 / x_group_size) * (size_t)cols;
        if (cnt == 1u) {
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* row_ptr = exp_ptr + (size_t)r * row_stride;
                float a0 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* blk = row_ptr + (size_t)b * 136u;
                    float d = vload_half(0, (__global const half*)blk);
                    uint sh = (uint)blk[2u] | ((uint)blk[3u] << 8);
                    uint sl4 = ((__global const uint*)(blk + 4u))[0];
                    uint sl_byte = (sl4 >> ((ib >> 1) * 8u)) & 0xFFu;
                    float dl = d * (float)((int)(((sl_byte >> (4u * (ib & 1u))) & 0x0Fu) | (((sh >> (2u * ib)) & 3u) << 4)) - 32);
                    uint q4w = ((__global const uint*)(blk + 8u))[l];
                    float4 wlo = (float4)(lut[q4w & 0x0Fu], lut[(q4w >> 8) & 0x0Fu], lut[(q4w >> 16) & 0x0Fu], lut[(q4w >> 24) & 0x0Fu]);
                    float4 whi = (float4)(lut[(q4w >> 4) & 0x0Fu], lut[(q4w >> 12) & 0x0Fu], lut[(q4w >> 20) & 0x0Fu], lut[(q4w >> 28) & 0x0Fu]);
                    uint v_off = b * 256u + ib * 32u + sub;
                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 16u);
                    a0 = fma(dl, dot(wlo, vlo) + dot(whi, vhi), a0);
                }
                float res = herald_amd_gfx1200_wave32_sum(a0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = res;
                }
            }
        } else {
            uint s1 = sorted_slots[p + 1u];
            uint s2 = (cnt >= 3u) ? sorted_slots[p + 2u] : 0u;
            uint s3 = (cnt == 4u) ? sorted_slots[p + 3u] : 0u;
            __global const float* x1 = x + (size_t)(s1 / x_group_size) * (size_t)cols;
            __global const float* x2 = (cnt >= 3u) ? (x + (size_t)(s2 / x_group_size) * (size_t)cols) : x0;
            __global const float* x3 = (cnt == 4u) ? (x + (size_t)(s3 / x_group_size) * (size_t)cols) : x0;
            for (uint r = r_start + wid; r < r_end; r += 4u) {
                __global const uchar* row_ptr = exp_ptr + (size_t)r * row_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint b = 0u; b < blocks_per_row; ++b) {
                    __global const uchar* blk = row_ptr + (size_t)b * 136u;
                    float d = vload_half(0, (__global const half*)blk);
                    uint sh = (uint)blk[2u] | ((uint)blk[3u] << 8);
                    uint sl4 = ((__global const uint*)(blk + 4u))[0];
                    uint sl_byte = (sl4 >> ((ib >> 1) * 8u)) & 0xFFu;
                    float dl = d * (float)((int)(((sl_byte >> (4u * (ib & 1u))) & 0x0Fu) | (((sh >> (2u * ib)) & 3u) << 4)) - 32);
                    uint q4w = ((__global const uint*)(blk + 8u))[l];
                    float4 wlo = (float4)(lut[q4w & 0x0Fu], lut[(q4w >> 8) & 0x0Fu], lut[(q4w >> 16) & 0x0Fu], lut[(q4w >> 24) & 0x0Fu]);
                    float4 whi = (float4)(lut[(q4w >> 4) & 0x0Fu], lut[(q4w >> 12) & 0x0Fu], lut[(q4w >> 20) & 0x0Fu], lut[(q4w >> 28) & 0x0Fu]);
                    uint v_off = b * 256u + ib * 32u + sub;

                    float4 vlo = vload4(0, x0 + v_off);
                    float4 vhi = vload4(0, x0 + v_off + 16u);
                    a0 = fma(dl, dot(wlo, vlo) + dot(whi, vhi), a0);

                    vlo = vload4(0, x1 + v_off);
                    vhi = vload4(0, x1 + v_off + 16u);
                    a1 = fma(dl, dot(wlo, vlo) + dot(whi, vhi), a1);

                    if (cnt >= 3u) {
                        vlo = vload4(0, x2 + v_off);
                        vhi = vload4(0, x2 + v_off + 16u);
                        a2 = fma(dl, dot(wlo, vlo) + dot(whi, vhi), a2);
                    }
                    if (cnt == 4u) {
                        vlo = vload4(0, x3 + v_off);
                        vhi = vload4(0, x3 + v_off + 16u);
                        a3 = fma(dl, dot(wlo, vlo) + dot(whi, vhi), a3);
                    }
                }
                float res = herald_amd_gfx1200_wave32_sum(a0);
                if (l == 0u) {
                    dst[(size_t)s0 * (size_t)rows + (size_t)r] = res;
                }
                res = herald_amd_gfx1200_wave32_sum(a1);
                if (l == 0u) {
                    dst[(size_t)s1 * (size_t)rows + (size_t)r] = res;
                }
                if (cnt >= 3u) {
                    res = herald_amd_gfx1200_wave32_sum(a2);
                    if (l == 0u) {
                        dst[(size_t)s2 * (size_t)rows + (size_t)r] = res;
                    }
                }
                if (cnt == 4u) {
                    res = herald_amd_gfx1200_wave32_sum(a3);
                    if (l == 0u) {
                        dst[(size_t)s3 * (size_t)rows + (size_t)r] = res;
                    }
                }
            }
        }
    }
}

/// @brief Stage 1 of Wave32 Split-K sparse FlashDecoding gathering from `selected_indices` (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Reuses `herald_gqa_splitk_combine` as stage 2. Must be launched with `local = (32 * waves, 1)`
///          and `global = (ceil(num_q_heads / waves) * 32 * waves, split_k)` for `head_dim == 256`.
/// @param[out] partial_out Unnormalized numerator scratch `[num_q_heads, split_k, 256]`.
/// @param[out] partial_max Per-split running max scratch `[num_q_heads, split_k]`.
/// @param[out] partial_denom Per-split running denominator scratch `[num_q_heads, split_k]`.
/// @param[in] q Query tensor `[num_q_heads, 256]`.
/// @param[in] k_cache Byte-addressed token-major key cache `[max_seq, num_kv_heads, 256]`.
/// @param[in] v_cache Byte-addressed token-major value cache `[max_seq, num_kv_heads, 256]`.
/// @param[in] selected_indices Selected KV positions `[max_selected]` (`uint`).
/// @param[in] selected_count Valid selected position count `[1]` (`uint`).
/// @param[in] num_q_heads Number of query heads.
/// @param[in] num_kv_heads Number of key/value heads (divides `num_q_heads`).
/// @param[in] split_k Number of sequence-axis partitions per head.
/// @param[in] scale Attention scaling factor (`1 / sqrt(256)`).
/// @param[in] kv_type Active KV cache storage format (`0 = F32, 1 = F16, 2 = Q8_0, 3 = Q4_0`).
__kernel void herald_amd_gfx1200_gqa_sparse_splitk_stage1(
    __global float* partial_out,
    __global float* partial_max,
    __global float* partial_denom,
    __global const float* q,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global const uint* selected_indices,
    __global const uint* selected_count,
    uint num_q_heads,
    uint num_kv_heads,
    uint split_k,
    float scale,
    uint kv_type)
{
    uint lid = (uint)get_local_id(0);
    uint lane = lid & 31u;
    uint wave = lid >> 5;
    uint waves_per_wg = (uint)get_local_size(0) >> 5;
    uint qh = (uint)get_group_id(0) * waves_per_wg + wave;
    if (qh >= num_q_heads) {
        return;
    }
    uint s = (uint)get_group_id(1);
    uint count = selected_count[0];
    uint group_size = num_q_heads / num_kv_heads;
    uint kvh = qh / group_size;
    uint chunk = (count + split_k - 1u) / split_k;
    uint i_start = s * chunk;
    uint i_end = min(count, i_start + chunk);
    size_t meta_idx = (size_t)qh * (size_t)split_k + (size_t)s;

    if (i_start >= i_end) {
        __global float4* p4 = (__global float4*)partial_out;
        p4[meta_idx * 64u + lane] = (float4)(0.0f);
        p4[meta_idx * 64u + 32u + lane] = (float4)(0.0f);
        if (lane == 0u) {
            partial_max[meta_idx] = -FLT_MAX;
            partial_denom[meta_idx] = 0.0f;
        }
        return;
    }

    __global const float4* q4 = (__global const float4*)q;
    size_t q4_base = (size_t)qh * 64u;
    size_t row_bytes = herald_kv_bytes(kv_type, (size_t)num_kv_heads * 256u);
    size_t head_bytes = herald_kv_bytes(kv_type, 256u);
    size_t kvh_byte_off = (size_t)kvh * head_bytes;

    float4 q_lo = q4[q4_base + lane];
    float4 q_hi = q4[q4_base + 32u + lane];
    float4 acc_lo = (float4)(0.0f);
    float4 acc_hi = (float4)(0.0f);
    float running_max = -FLT_MAX;
    float running_denom = 0.0f;

    for (uint i = i_start; i < i_end; ++i) {
        uint pos = selected_indices[i];
        size_t head_off = (size_t)pos * row_bytes + kvh_byte_off;
        float4 k_lo = herald_kv_load4_256(k_cache, head_off, lane, kv_type);
        float4 k_hi = herald_kv_load4_256(k_cache, head_off, lane + 32u, kv_type);
        float score = herald_amd_gfx1200_wave32_sum(dot(q_lo, k_lo) + dot(q_hi, k_hi)) * scale;
        float new_max = (i == i_start) ? score : fmax(running_max, score);
        float rescale = (i == i_start) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_denom = fma(running_denom, rescale, w);
        running_max = new_max;
        float4 v_lo = herald_kv_load4_256(v_cache, head_off, lane, kv_type);
        float4 v_hi = herald_kv_load4_256(v_cache, head_off, lane + 32u, kv_type);
        acc_lo = fma(acc_lo, (float4)(rescale), (float4)(w)*v_lo);
        acc_hi = fma(acc_hi, (float4)(rescale), (float4)(w)*v_hi);
    }

    __global float4* p4 = (__global float4*)partial_out;
    p4[meta_idx * 64u + lane] = acc_lo;
    p4[meta_idx * 64u + 32u + lane] = acc_hi;
    if (lane == 0u) {
        partial_max[meta_idx] = running_max;
        partial_denom[meta_idx] = running_denom;
    }
}

/// @brief RDNA 4 Wave32 16x16x16 WMMA tiled QSA pooled-key indexer scorer (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details Processes `BT = 32` query tokens by `BP = 64` pooled key blocks per 4-wave workgroup with
///          workgroup-uniform causal tile skip and bank-conflict-free LDS stride `72`.
///          Must be launched as `global = (ceil(max_pools / 64) * 128, ceil(batch / 32)), local = (128, 1)`
///          with `(idx_dim % 16) == 0`.
/// @param[out] scores Output score matrix `[batch, max_pools]` (`float`).
/// @param[in] idx_q Indexer query vectors `[batch, idx_heads, idx_dim]` (`float`).
/// @param[in] idx_k_pool_cache Pooled indexer key cache `[max_pools, idx_dim]` (`half`).
/// @param[in] pos_start Starting sequence position of token `0`.
/// @param[in] max_pools Stride between per-token rows in `scores`.
/// @param[in] idx_heads Number of indexer query heads.
/// @param[in] idx_dim Indexer head dimension (multiple of `16`).
/// @param[in] compress_ratio Cells per pooled block.
/// @param[in] batch Number of query tokens in the batch.
__kernel void herald_amd_gfx1200_qsa_score_pools_wmma(
    __global float* scores,
    __global const float* idx_q,
    __global const half* idx_k_pool_cache,
    uint pos_start,
    uint max_pools,
    uint idx_heads,
    uint idx_dim,
    uint compress_ratio,
    uint batch)
{
    uint b_base = (uint)get_group_id(0) * 64u;
    uint t_base = (uint)get_group_id(1) * 32u;
    uint t_end = min(batch, t_base + 32u);
    uint max_np = (pos_start + t_end) / compress_ratio;
    uint lid = (uint)get_local_id(0);

    // Workgroup-uniform causal tile skip: fill -1.0f for strictly future pool blocks and exit before LDS barriers.
    if (b_base >= max_np) {
        uint b_end = min(max_pools, b_base + 64u);
        uint b_cnt = b_end - b_base;
        uint total = (t_end - t_base) * b_cnt;
        for (uint idx = lid; idx < total; idx += 128u) {
            uint tr = idx / b_cnt;
            uint bc = idx - tr * b_cnt;
            scores[(size_t)(t_base + tr) * (size_t)max_pools + (size_t)(b_base + bc)] = -1.0f;
        }
        return;
    }

    uint wid = lid >> 5;
    uint lane = lid & 31u;
    uint lane16 = lane & 15u;
    uint hgrp = lane >> 4;
    uint wt = wid >> 1;
    uint wb = wid & 1u;

    __local half Q_s[32][72];
    __local half K_s[64][72];

    float8 tot0 = (float8)(0.0f);
    float8 tot1 = (float8)(0.0f);

    for (uint h = 0u; h < idx_heads; ++h) {
        float8 acc0 = (float8)(0.0f);
        float8 acc1 = (float8)(0.0f);
        for (uint d_base = 0u; d_base < idx_dim; d_base += 64u) {
            uint d_cnt = min(64u, idx_dim - d_base);

            // Cooperative coalesced load of Q[t_base..+32, h, d_base..+64] as FP16.
            for (uint idx = lid; idx < 32u * 16u; idx += 128u) {
                uint r = idx >> 4;
                uint d4 = (idx & 15u) * 4u;
                uint t = t_base + r;
                half4 qh = (half4)(0.0h);
                if (t < batch && d4 < d_cnt) {
                    size_t q_off = ((size_t)t * (size_t)idx_heads + (size_t)h) * (size_t)idx_dim + (size_t)(d_base + d4);
                    qh = convert_half4(vload4(0, idx_q + q_off));
                }
                vstore4(qh, 0, &Q_s[r][d4]);
            }

            // Cooperative coalesced load of K_pool[b_base..+64, d_base..+64] (already FP16).
            for (uint idx = lid; idx < 64u * 16u; idx += 128u) {
                uint r = idx >> 4;
                uint d4 = (idx & 15u) * 4u;
                uint b = b_base + r;
                half4 kh = (half4)(0.0h);
                if (b < max_pools && d4 < d_cnt) {
                    size_t k_off = (size_t)b * (size_t)idx_dim + (size_t)(d_base + d4);
                    kh = vload4(0, idx_k_pool_cache + k_off);
                }
                vstore4(kh, 0, &K_s[r][d4]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (t_base + wt * 16u < batch) {
                for (uint kk = 0u; kk < d_cnt; kk += 16u) {
                    uint k_off = kk + hgrp * 8u;
                    half8 a = vload8(0, &Q_s[wt * 16u + lane16][k_off]);
                    half8 kb0 = vload8(0, &K_s[wb * 32u + lane16][k_off]);
                    half8 kb1 = vload8(0, &K_s[wb * 32u + 16u + lane16][k_off]);
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, kb0, acc0);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, kb1, acc1);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        tot0 += fmax(acc0, (float8)(0.0f));
        tot1 += fmax(acc1, (float8)(0.0f));
    }

    float inv_sqrt = rsqrt((float)idx_dim);
    uint t0 = t_base + wt * 16u + hgrp * 8u;
    uint b0 = b_base + wb * 32u + lane16;
    uint b1 = b0 + 16u;
    float v0[8] = { tot0.s0, tot0.s1, tot0.s2, tot0.s3, tot0.s4, tot0.s5, tot0.s6, tot0.s7 };
    float v1[8] = { tot1.s0, tot1.s1, tot1.s2, tot1.s3, tot1.s4, tot1.s5, tot1.s6, tot1.s7 };
    for (uint i = 0u; i < 8u; ++i) {
        uint t = t0 + i;
        if (t < batch) {
            uint np = (pos_start + t + 1u) / compress_ratio;
            size_t row_off = (size_t)t * (size_t)max_pools;
            if (b0 < max_pools) {
                scores[row_off + (size_t)b0] = (b0 < np) ? (v0[i] * inv_sqrt) : -1.0f;
            }
            if (b1 < max_pools) {
                scores[row_off + (size_t)b1] = (b1 < np) ? (v1[i] * inv_sqrt) : -1.0f;
            }
        }
    }
}

/// @brief Wave32 coalesced QSA pooled-key indexer scorer for small batches (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details One Wave32 per pooled block `b` with zero LDS and zero barriers, loading `idx_k_pool_cache`
///          once when `idx_dim == 128`. Must be launched as
///          `global = (ceil(max_pools / 4) * 128, batch), local = (128, 1)` with `(idx_dim % 128) == 0`.
/// @param[out] scores Output score matrix `[batch, max_pools]` (`float`).
/// @param[in] idx_q Indexer query vectors `[batch, idx_heads, idx_dim]` (`float`).
/// @param[in] idx_k_pool_cache Pooled indexer key cache `[max_pools, idx_dim]` (`half`).
/// @param[in] pos_start Starting sequence position of token `0`.
/// @param[in] max_pools Stride between per-token rows in `scores`.
/// @param[in] idx_heads Number of indexer query heads.
/// @param[in] idx_dim Indexer head dimension (multiple of `128`).
/// @param[in] compress_ratio Cells per pooled block.
__kernel void herald_amd_gfx1200_qsa_score_pools_wave32(
    __global float* scores,
    __global const float* idx_q,
    __global const half* idx_k_pool_cache,
    uint pos_start,
    uint max_pools,
    uint idx_heads,
    uint idx_dim,
    uint compress_ratio)
{
    uint lid = (uint)get_local_id(0);
    uint wid = lid >> 5;
    uint lane = lid & 31u;
    uint b = (uint)get_group_id(0) * 4u + wid;
    uint t = (uint)get_group_id(1);
    if (b >= max_pools) {
        return;
    }
    uint num_pools = (pos_start + t + 1u) / compress_ratio;
    if (b >= num_pools) {
        if (lane == 0u) {
            scores[(size_t)t * (size_t)max_pools + (size_t)b] = -1.0f;
        }
        return;
    }

    float inv_sqrt = rsqrt((float)idx_dim);
    size_t k_base = (size_t)b * (size_t)idx_dim;
    size_t q_tok_base = (size_t)t * (size_t)idx_heads * (size_t)idx_dim;
    float total = 0.0f;

    if (idx_dim == 128u) {
        float4 kv = vload_half4(0, idx_k_pool_cache + k_base + (size_t)(lane * 4u));
        for (uint h = 0u; h < idx_heads; ++h) {
            float4 qv = vload4(0, idx_q + q_tok_base + (size_t)h * 128u + (size_t)(lane * 4u));
            float dot_v = herald_amd_gfx1200_wave32_sum(dot(qv, kv));
            if (dot_v > 0.0f) {
                total += dot_v;
            }
        }
    } else {
        for (uint h = 0u; h < idx_heads; ++h) {
            size_t q_base = q_tok_base + (size_t)h * (size_t)idx_dim;
            float acc = 0.0f;
            for (uint d = lane * 4u; d < idx_dim; d += 128u) {
                float4 qv = vload4(0, idx_q + q_base + (size_t)d);
                float4 kv = vload_half4(0, idx_k_pool_cache + k_base + (size_t)d);
                acc = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, fma(qv.w, kv.w, acc))));
            }
            float dot_v = herald_amd_gfx1200_wave32_sum(acc);
            if (dot_v > 0.0f) {
                total += dot_v;
            }
        }
    }

    if (lane == 0u) {
        scores[(size_t)t * (size_t)max_pools + (size_t)b] = total * inv_sqrt;
    }
}

/// @brief Wave32 register-resident batched sparse GQA attention for `head_dim == 256` (`REQ-008`, `REQ-019`, `OCL-005`).
/// @details One Wave32 per `(query_head, token)` pair using `__builtin_amdgcn_ds_bpermute` with zero LDS.
///          Must be launched as `global = (num_q_heads * 32, batch), local = (32, 1)`.
/// @param[out] out Output tensor `[batch, num_q_heads, 256]` (`float`).
/// @param[in] q Query tensor `[batch, num_q_heads, 256]` (`float`).
/// @param[in] k_cache Byte-addressed key cache `[max_seq, num_kv_heads, 256]`.
/// @param[in] v_cache Byte-addressed value cache `[max_seq, num_kv_heads, 256]`.
/// @param[in] selected_indices Selected KV positions `[batch, max_selected]` (`uint`).
/// @param[in] selected_counts Valid selected counts `[batch]` (`uint`).
/// @param[in] max_selected Stride between per-token rows in `selected_indices`.
/// @param[in] num_q_heads Number of query heads.
/// @param[in] num_kv_heads Number of key/value heads (divides `num_q_heads`).
/// @param[in] scale Attention scaling factor (`1 / sqrt(256)`).
/// @param[in] kv_type Active KV cache storage format (`0 = F32, 1 = F16, 2 = Q8_0, 3 = Q4_0`).
__kernel void herald_amd_gfx1200_gqa_batch_sparse(
    __global float* out,
    __global const float* q,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    __global const uint* selected_indices,
    __global const uint* selected_counts,
    uint max_selected,
    uint num_q_heads,
    uint num_kv_heads,
    float scale,
    uint kv_type)
{
    uint qh = (uint)get_group_id(0);
    uint b = (uint)get_group_id(1);
    uint lane = (uint)get_local_id(0);
    uint group_size = num_q_heads / num_kv_heads;
    uint kvh = qh / group_size;
    uint count = selected_counts[b];
    __global const uint* tok_idx = selected_indices + (size_t)b * (size_t)max_selected;
    size_t q4_base = ((size_t)b * (size_t)num_q_heads + (size_t)qh) * 64u;
    size_t row_bytes = herald_kv_bytes(kv_type, (size_t)num_kv_heads * 256u);
    size_t head_bytes = herald_kv_bytes(kv_type, 256u);
    size_t kvh_byte_off = (size_t)kvh * head_bytes;

    __global const float4* q4 = (__global const float4*)q;
    float4 q_lo = q4[q4_base + lane];
    float4 q_hi = q4[q4_base + 32u + lane];
    float4 acc_lo = (float4)(0.0f);
    float4 acc_hi = (float4)(0.0f);
    float running_max = -FLT_MAX;
    float running_denom = 0.0f;

    for (uint i = 0u; i < count; ++i) {
        uint pos = tok_idx[i];
        size_t head_off = (size_t)pos * row_bytes + kvh_byte_off;
        float4 k_lo = herald_kv_load4_256(k_cache, head_off, lane, kv_type);
        float4 k_hi = herald_kv_load4_256(k_cache, head_off, lane + 32u, kv_type);
        float score = herald_amd_gfx1200_wave32_sum(dot(q_lo, k_lo) + dot(q_hi, k_hi)) * scale;
        float new_max = (i == 0u) ? score : fmax(running_max, score);
        float rescale = (i == 0u) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_denom = fma(running_denom, rescale, w);
        running_max = new_max;
        float4 v_lo = herald_kv_load4_256(v_cache, head_off, lane, kv_type);
        float4 v_hi = herald_kv_load4_256(v_cache, head_off, lane + 32u, kv_type);
        acc_lo = fma(acc_lo, (float4)(rescale), (float4)(w)*v_lo);
        acc_hi = fma(acc_hi, (float4)(rescale), (float4)(w)*v_hi);
    }

    float inv_d = (running_denom > 0.0f) ? (1.0f / running_denom) : 0.0f;
    __global float4* o4 = (__global float4*)out;
    o4[q4_base + lane] = acc_lo * inv_d;
    o4[q4_base + 32u + lane] = acc_hi * inv_d;
}
