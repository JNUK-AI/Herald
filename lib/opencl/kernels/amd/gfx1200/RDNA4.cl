/// @file
/// @brief AMD RDNA 4 (`gfx1200`) Wave32- and WMMA-optimized OpenCL kernel overrides (`REQ-007`, `REQ-008`, `REQ-009`, `REQ-010`, `REQ-011`, `OCL-002`, `OCL-005`).
/// @details Loaded in addition to `generic/` when `CL_DEVICE_VENDOR` / `CL_DEVICE_NAME` identifies AMD `gfx1200`.
///          Uses distinct `herald_amd_gfx1200_*` entry points for Wave32 quantized GEMV, spill-free small-batch
///          MTP verification GEMMs, Split-K FlashDecoding, register-resident batched Gated DeltaNet prefill, and
///          native RDNA 4 `v_wmma_f32_16x16x16_f16` batched prefill GEMMs (`AMD RDNA4 ISA`, `cl_khr_fp16`).

/// @brief Computes dequantized `Q4_K` matrix-vector product `dst = weights * vec` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details One 32-lane Wave32 workgroup processes one output row (`global = rows * 32, local = 32`).
///          Each `GGUF v3` `Q4_K` super-block is `144` bytes covering `256` elements (`d` fp16 @ 0,
///          `dmin` fp16 @ 2, 12 B packed scales @ 4, 128 B 4-bit nibbles @ 16). Lane `l` loads one
///          32-bit `uint` word (`q4w`) from `blk + 16`, so all 32 lanes coalesce into a single 128-byte
///          cache-line read. Scales/mins are decoded inline via 32-bit `uint` loads and `vload_half`
///          (`OpenCL C 1.2 §6.12.7`), avoiding `cl_khr_fp16`.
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
    __local float partial[32];
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 144u);

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 144u;
        // OpenCL C 1.2 §6.12.7: vload_half decodes IEEE fp16 without requiring cl_khr_fp16.
        float d = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        __global const uint* sc_u = (__global const uint*)(blk + 4u);
        uint s0 = sc_u[0];
        uint s1 = sc_u[1];
        uint s2 = sc_u[2];
        uint sc0 = 0u;
        uint m0 = 0u;
        uint sc1 = 0u;
        uint m1 = 0u;
        if (chunk < 2u) {
            uint sh0 = chunk * 16u;
            uint sh1 = sh0 + 8u;
            sc0 = (s0 >> sh0) & 63u;
            m0 = (s1 >> sh0) & 63u;
            sc1 = (s0 >> sh1) & 63u;
            m1 = (s1 >> sh1) & 63u;
        } else {
            uint j0 = chunk * 2u - 4u;
            uint j1 = j0 + 1u;
            uint b2_0 = (s2 >> (j0 * 8u)) & 0xFFu;
            uint b2_1 = (s2 >> (j1 * 8u)) & 0xFFu;
            sc0 = (b2_0 & 0x0Fu) | (((s0 >> (j0 * 8u + 6u)) & 3u) << 4);
            m0 = (b2_0 >> 4) | (((s1 >> (j0 * 8u + 6u)) & 3u) << 4);
            sc1 = (b2_1 & 0x0Fu) | (((s0 >> (j1 * 8u + 6u)) & 3u) << 4);
            m1 = (b2_1 >> 4) | (((s1 >> (j1 * 8u + 6u)) & 3u) << 4);
        }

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
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        partial[l] += partial[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        partial[l] += partial[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        partial[l] += partial[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        partial[l] += partial[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        dst[r] = partial[0] + partial[1];
    }
}

/// @brief Computes dequantized `Q5_K` matrix-vector product `dst = weights * vec` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details One 32-lane workgroup computes one output row (`global = rows * 32, local = 32`).
///          Each `GGUF v3` `Q5_K` super-block is `176` bytes covering `256` elements (`d` fp16 @ 0,
///          `dmin` fp16 @ 2, 12 B packed scales @ 4, 32 B high-bit mask `qh` @ 16, 128 B low nibbles
///          `ql` @ 48). Each 5-bit unsigned weight reconstructs `ql_nibble | (qh_bit << 4)`.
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
    uint blocks_per_row = cols / 256u;
    float acc = 0.0f;
    __local float partial[32];
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 176u);
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 176u;
        float d = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        __global const uchar* scales = blk + 4u;
        uchar qh_val = blk[16u + l];
        __global const uchar* ql = blk + 48u;
        __global const float* vb = vec + b * 256u + l;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uchar sc0 = 0;
            uchar m0 = 0;
            uchar sc1 = 0;
            uchar m1 = 0;
            herald_unpack_scale_min_k4(j * 2, scales, &sc0, &m0);
            herald_unpack_scale_min_k4(j * 2 + 1, scales, &sc1, &m1);
            float d1 = d * (float)sc0;
            float m1f = dmin * (float)m0;
            float d2 = d * (float)sc1;
            float m2f = dmin * (float)m1;
            uchar ql_val = ql[j * 32 + l];
            // Combine 4-bit low nibble with its corresponding 5th bit in qh_val.
            float q1 = (float)((ql_val & 0x0Fu) | (((qh_val >> (j * 2)) & 1u) << 4));
            float q2 = (float)((ql_val >> 4) | (((qh_val >> (j * 2 + 1)) & 1u) << 4));
            acc = fma(fma(d1, q1, -m1f), vb[j * 64], acc);
            acc = fma(fma(d2, q2, -m2f), vb[j * 64 + 32], acc);
        }
    }
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        if (l < offset) {
            partial[l] += partial[l + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0u) {
        dst[r] = partial[0];
    }
}

/// @brief Computes dequantized `Q6_K` matrix-vector product `dst = weights * vec` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details One 32-lane workgroup computes one output row (`global = rows * 32, local = 32`).
///          Each `GGUF v3` `Q6_K` super-block is `210` bytes covering `256` elements (`ql` 128 B @ 0,
///          `qh` 64 B @ 128, signed `char` scales 16 B @ 192, `d` fp16 @ 208 = `vload_half(104, ...)`).
///          Each 6-bit value is signed-centered by subtracting `32` (`[-32, 31]`).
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
    // Each group of 16 elements shares one signed 8-bit sub-block scale.
    uint is = l >> 4;
    uint blocks_per_row = cols / 256u;
    float acc = 0.0f;
    __local float partial[32];
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 210u);
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 210u;
        __global const uchar* ql = blk;
        __global const uchar* qh = blk + 128u;
        __global const char* sc = (__global const char*)(blk + 192u);
        // Byte offset 208 corresponds to half-element index 104 (OpenCL C 1.2 §6.12.7).
        float d = vload_half(104, (__global const half*)blk);
        __global const float* vb = vec + b * 256u + l;
#pragma unroll
        for (uint n = 0u; n < 2u; ++n) {
            uchar ql0 = ql[n * 64u + l];
            uchar ql1 = ql[n * 64u + 32u + l];
            uchar qhv = qh[n * 32u + l];
            int q1 = (int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
            acc = fma((d * (float)sc[n * 8u + is + 0u]) * (float)q1, vb[n * 128u + 0u], acc);
            acc = fma((d * (float)sc[n * 8u + is + 2u]) * (float)q2, vb[n * 128u + 32u], acc);
            acc = fma((d * (float)sc[n * 8u + is + 4u]) * (float)q3, vb[n * 128u + 64u], acc);
            acc = fma((d * (float)sc[n * 8u + is + 6u]) * (float)q4, vb[n * 128u + 96u], acc);
        }
    }
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        if (l < offset) {
            partial[l] += partial[l + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0u) {
        dst[r] = partial[0];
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
    __local float partial[32];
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
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        partial[l] += partial[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        partial[l] += partial[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        partial[l] += partial[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        partial[l] += partial[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        dst[r] = partial[0] + partial[1];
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
    __local float pg[32];
    __local float pu[32];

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
            __global const uint* sc_u = (__global const uint*)(gb + 4u);
            uint s0 = sc_u[0];
            uint s1 = sc_u[1];
            uint s2 = sc_u[2];
            uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
            if (chunk < 2u) {
                uint sh0 = chunk * 16u;
                uint sh1 = sh0 + 8u;
                sc0 = (s0 >> sh0) & 63u;
                m0 = (s1 >> sh0) & 63u;
                sc1 = (s0 >> sh1) & 63u;
                m1 = (s1 >> sh1) & 63u;
            } else {
                uint j0 = chunk * 2u - 4u;
                uint j1 = j0 + 1u;
                uint b2_0 = (s2 >> (j0 * 8u)) & 0xFFu;
                uint b2_1 = (s2 >> (j1 * 8u)) & 0xFFu;
                sc0 = (b2_0 & 0x0Fu) | (((s0 >> (j0 * 8u + 6u)) & 3u) << 4);
                m0 = (b2_0 >> 4) | (((s1 >> (j0 * 8u + 6u)) & 3u) << 4);
                sc1 = (b2_1 & 0x0Fu) | (((s0 >> (j1 * 8u + 6u)) & 3u) << 4);
                m1 = (b2_1 >> 4) | (((s1 >> (j1 * 8u + 6u)) & 3u) << 4);
            }
            uint q4w = ((__global const uint*)(gb + 16u))[l];
            float4 wlo = (float4)((float)(q4w & 0x0Fu), (float)((q4w >> 8) & 0x0Fu), (float)((q4w >> 16) & 0x0Fu), (float)((q4w >> 24) & 0x0Fu));
            float4 whi = (float4)((float)((q4w >> 4) & 0x0Fu), (float)((q4w >> 12) & 0x0Fu), (float)((q4w >> 20) & 0x0Fu), (float)((q4w >> 28) & 0x0Fu));
            acc_g = fma(d * (float)sc0, dot(wlo, vlo), fma(-(dmin * (float)m0), sum_lo, acc_g));
            acc_g = fma(d * (float)sc1, dot(whi, vhi), fma(-(dmin * (float)m1), sum_hi, acc_g));
        }

        {
            float d = vload_half(0, (__global const half*)ub);
            float dmin = vload_half(1, (__global const half*)ub);
            __global const uint* sc_u = (__global const uint*)(ub + 4u);
            uint s0 = sc_u[0];
            uint s1 = sc_u[1];
            uint s2 = sc_u[2];
            uint sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
            if (chunk < 2u) {
                uint sh0 = chunk * 16u;
                uint sh1 = sh0 + 8u;
                sc0 = (s0 >> sh0) & 63u;
                m0 = (s1 >> sh0) & 63u;
                sc1 = (s0 >> sh1) & 63u;
                m1 = (s1 >> sh1) & 63u;
            } else {
                uint j0 = chunk * 2u - 4u;
                uint j1 = j0 + 1u;
                uint b2_0 = (s2 >> (j0 * 8u)) & 0xFFu;
                uint b2_1 = (s2 >> (j1 * 8u)) & 0xFFu;
                sc0 = (b2_0 & 0x0Fu) | (((s0 >> (j0 * 8u + 6u)) & 3u) << 4);
                m0 = (b2_0 >> 4) | (((s1 >> (j0 * 8u + 6u)) & 3u) << 4);
                sc1 = (b2_1 & 0x0Fu) | (((s0 >> (j1 * 8u + 6u)) & 3u) << 4);
                m1 = (b2_1 >> 4) | (((s1 >> (j1 * 8u + 6u)) & 3u) << 4);
            }
            uint q4w = ((__global const uint*)(ub + 16u))[l];
            float4 wlo = (float4)((float)(q4w & 0x0Fu), (float)((q4w >> 8) & 0x0Fu), (float)((q4w >> 16) & 0x0Fu), (float)((q4w >> 24) & 0x0Fu));
            float4 whi = (float4)((float)((q4w >> 4) & 0x0Fu), (float)((q4w >> 12) & 0x0Fu), (float)((q4w >> 20) & 0x0Fu), (float)((q4w >> 28) & 0x0Fu));
            acc_u = fma(d * (float)sc0, dot(wlo, vlo), fma(-(dmin * (float)m0), sum_lo, acc_u));
            acc_u = fma(d * (float)sc1, dot(whi, vhi), fma(-(dmin * (float)m1), sum_hi, acc_u));
        }
    }
    pg[l] = acc_g;
    pu[l] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        pg[l] += pg[l + 16u];
        pu[l] += pu[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        pg[l] += pg[l + 8u];
        pu[l] += pu[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        pg[l] += pg[l + 4u];
        pu[l] += pu[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        pg[l] += pg[l + 2u];
        pu[l] += pu[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        float g = pg[0] + pg[1];
        dst[r] = (g / (1.0f + exp(-g))) * (pu[0] + pu[1]);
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
    // Scalar VGPR accumulators + separate LDS arrays prevent AMDGPU scratch spilling.
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    __local float p0[32];
    __local float p1[32];
    __local float p2[32];
    __local float p3[32];
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 144u);

    if (batch == 2u) {
        __global const float* m0 = mat;
        __global const float* m1 = mat + (size_t)cols;
        for (uint b = 0u; b < blocks_per_row; ++b) {
            __global const uchar* blk = row_ptr + (size_t)b * 144u;
            float d = vload_half(0, (__global const half*)blk);
            float dmin = vload_half(1, (__global const half*)blk);
            __global const uint* sc_u = (__global const uint*)(blk + 4u);
            uint s0 = sc_u[0];
            uint s1 = sc_u[1];
            uint s2 = sc_u[2];
            uint sc0 = 0u, mn0_u = 0u, sc1 = 0u, mn1_u = 0u;
            if (chunk < 2u) {
                uint sh0 = chunk * 16u;
                uint sh1 = sh0 + 8u;
                sc0 = (s0 >> sh0) & 63u;
                mn0_u = (s1 >> sh0) & 63u;
                sc1 = (s0 >> sh1) & 63u;
                mn1_u = (s1 >> sh1) & 63u;
            } else {
                uint j0 = chunk * 2u - 4u;
                uint j1 = j0 + 1u;
                uint b2_0 = (s2 >> (j0 * 8u)) & 0xFFu;
                uint b2_1 = (s2 >> (j1 * 8u)) & 0xFFu;
                sc0 = (b2_0 & 0x0Fu) | (((s0 >> (j0 * 8u + 6u)) & 3u) << 4);
                mn0_u = (b2_0 >> 4) | (((s1 >> (j0 * 8u + 6u)) & 3u) << 4);
                sc1 = (b2_1 & 0x0Fu) | (((s0 >> (j1 * 8u + 6u)) & 3u) << 4);
                mn1_u = (b2_1 >> 4) | (((s1 >> (j1 * 8u + 6u)) & 3u) << 4);
            }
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
        p0[l] = a0;
        p1[l] = a1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l < 16u) {
            p0[l] += p0[l + 16u];
            p1[l] += p1[l + 16u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l < 8u) {
            p0[l] += p0[l + 8u];
            p1[l] += p1[l + 8u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l < 4u) {
            p0[l] += p0[l + 4u];
            p1[l] += p1[l + 4u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l < 2u) {
            p0[l] += p0[l + 2u];
            p1[l] += p1[l + 2u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l == 0u) {
            dst[r] = p0[0] + p0[1];
            dst[(size_t)rows + (size_t)r] = p1[0] + p1[1];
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
        __global const uint* sc_u = (__global const uint*)(blk + 4u);
        uint s0 = sc_u[0];
        uint s1 = sc_u[1];
        uint s2 = sc_u[2];
        uint sc0 = 0u, mn0_u = 0u, sc1 = 0u, mn1_u = 0u;
        if (chunk < 2u) {
            uint sh0 = chunk * 16u;
            uint sh1 = sh0 + 8u;
            sc0 = (s0 >> sh0) & 63u;
            mn0_u = (s1 >> sh0) & 63u;
            sc1 = (s0 >> sh1) & 63u;
            mn1_u = (s1 >> sh1) & 63u;
        } else {
            uint j0 = chunk * 2u - 4u;
            uint j1 = j0 + 1u;
            uint b2_0 = (s2 >> (j0 * 8u)) & 0xFFu;
            uint b2_1 = (s2 >> (j1 * 8u)) & 0xFFu;
            sc0 = (b2_0 & 0x0Fu) | (((s0 >> (j0 * 8u + 6u)) & 3u) << 4);
            mn0_u = (b2_0 >> 4) | (((s1 >> (j0 * 8u + 6u)) & 3u) << 4);
            sc1 = (b2_1 & 0x0Fu) | (((s0 >> (j1 * 8u + 6u)) & 3u) << 4);
            mn1_u = (b2_1 >> 4) | (((s1 >> (j1 * 8u + 6u)) & 3u) << 4);
        }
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
    p0[l] = a0;
    p1[l] = a1;
    p2[l] = a2;
    p3[l] = a3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        p0[l] += p0[l + 16u];
        p1[l] += p1[l + 16u];
        p2[l] += p2[l + 16u];
        p3[l] += p3[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        p0[l] += p0[l + 8u];
        p1[l] += p1[l + 8u];
        p2[l] += p2[l + 8u];
        p3[l] += p3[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        p0[l] += p0[l + 4u];
        p1[l] += p1[l + 4u];
        p2[l] += p2[l + 4u];
        p3[l] += p3[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        p0[l] += p0[l + 2u];
        p1[l] += p1[l + 2u];
        p2[l] += p2[l + 2u];
        p3[l] += p3[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        dst[r] = p0[0] + p0[1];
        if (batch > 1u) {
            dst[(size_t)rows + (size_t)r] = p1[0] + p1[1];
        }
        if (batch > 2u) {
            dst[(size_t)rows * 2u + (size_t)r] = p2[0] + p2[1];
        }
        if (batch > 3u) {
            dst[(size_t)rows * 3u + (size_t)r] = p3[0] + p3[1];
        }
    }
}

/// @brief Wave32 tiny-batch (`batch <= 4`) `Q5_K` matrix multiply sharing weight reads (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = rows * 32, local = 32`. Dequantizes each 176-byte `Q5_K`
///          super-block once and accumulates across `1..4` verification tokens in registers.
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
    uint blocks_per_row = cols / 256u;
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    __local float p0[32];
    __local float p1[32];
    __local float p2[32];
    __local float p3[32];
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 176u);
    __global const float* m0 = mat;
    __global const float* m1 = (batch > 1u) ? (mat + (size_t)cols) : mat;
    __global const float* m2 = (batch > 2u) ? (mat + (size_t)cols * 2u) : mat;
    __global const float* m3 = (batch > 3u) ? (mat + (size_t)cols * 3u) : mat;

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 176u;
        float d = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        __global const uchar* scales = blk + 4u;
        uchar qh_val = blk[16u + l];
        __global const uchar* ql = blk + 48u;
        uint v_base = b * 256u + l;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uchar sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
            herald_unpack_scale_min_k4(j * 2, scales, &sc0, &mn0);
            herald_unpack_scale_min_k4(j * 2 + 1, scales, &sc1, &mn1);
            uchar ql_val = ql[j * 32 + l];
            float w1 = fma(d * (float)sc0, (float)((ql_val & 0x0Fu) | (((qh_val >> (j * 2)) & 1u) << 4)), -(dmin * (float)mn0));
            float w2 = fma(d * (float)sc1, (float)((ql_val >> 4) | (((qh_val >> (j * 2 + 1)) & 1u) << 4)), -(dmin * (float)mn1));
            uint off1 = v_base + (uint)(j * 64);
            uint off2 = off1 + 32u;
            a0 = fma(w1, m0[off1], fma(w2, m0[off2], a0));
            if (batch > 1u) {
                a1 = fma(w1, m1[off1], fma(w2, m1[off2], a1));
            }
            if (batch > 2u) {
                a2 = fma(w1, m2[off1], fma(w2, m2[off2], a2));
            }
            if (batch > 3u) {
                a3 = fma(w1, m3[off1], fma(w2, m3[off2], a3));
            }
        }
    }

    p0[l] = a0;
    p1[l] = a1;
    p2[l] = a2;
    p3[l] = a3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        p0[l] += p0[l + 16u];
        p1[l] += p1[l + 16u];
        p2[l] += p2[l + 16u];
        p3[l] += p3[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        p0[l] += p0[l + 8u];
        p1[l] += p1[l + 8u];
        p2[l] += p2[l + 8u];
        p3[l] += p3[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        p0[l] += p0[l + 4u];
        p1[l] += p1[l + 4u];
        p2[l] += p2[l + 4u];
        p3[l] += p3[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        p0[l] += p0[l + 2u];
        p1[l] += p1[l + 2u];
        p2[l] += p2[l + 2u];
        p3[l] += p3[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        dst[r] = p0[0] + p0[1];
        if (batch > 1u) {
            dst[(size_t)rows + (size_t)r] = p1[0] + p1[1];
        }
        if (batch > 2u) {
            dst[(size_t)rows * 2u + (size_t)r] = p2[0] + p2[1];
        }
        if (batch > 3u) {
            dst[(size_t)rows * 3u + (size_t)r] = p3[0] + p3[1];
        }
    }
}

/// @brief Wave32 tiny-batch (`batch <= 4`) `Q6_K` matrix multiply sharing weight reads (`REQ-009`, `OCL-002`).
/// @details Covers `ffn_down`, `attn_v`, and tied `m_lmHead` during MTP speculative verification.
///          Must be launched as `global = rows * 32, local = 32`.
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
    uint is = l >> 4;
    uint blocks_per_row = cols / 256u;
    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    __local float p0[32];
    __local float p1[32];
    __local float p2[32];
    __local float p3[32];
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 210u);
    __global const float* m0 = mat;
    __global const float* m1 = (batch > 1u) ? (mat + (size_t)cols) : mat;
    __global const float* m2 = (batch > 2u) ? (mat + (size_t)cols * 2u) : mat;
    __global const float* m3 = (batch > 3u) ? (mat + (size_t)cols * 3u) : mat;

    if (batch == 2u) {
        for (uint b = 0u; b < blocks_per_row; ++b) {
            __global const uchar* blk = row_ptr + (size_t)b * 210u;
            __global const uchar* ql = blk;
            __global const uchar* qh = blk + 128u;
            __global const char* sc = (__global const char*)(blk + 192u);
            float d = vload_half(104, (__global const half*)blk);
            uint v_base = b * 256u + l;
#pragma unroll
            for (uint n = 0u; n < 2u; ++n) {
                uchar ql0 = ql[n * 64u + l];
                uchar ql1 = ql[n * 64u + 32u + l];
                uchar qhv = qh[n * 32u + l];
                float w1 = (d * (float)sc[n * 8u + is + 0u]) * (float)((int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32);
                float w2 = (d * (float)sc[n * 8u + is + 2u]) * (float)((int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32);
                float w3 = (d * (float)sc[n * 8u + is + 4u]) * (float)((int)((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32);
                float w4 = (d * (float)sc[n * 8u + is + 6u]) * (float)((int)((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32);
                uint o = v_base + n * 128u;
                a0 = fma(w1, m0[o + 0u], fma(w2, m0[o + 32u], fma(w3, m0[o + 64u], fma(w4, m0[o + 96u], a0))));
                a1 = fma(w1, m1[o + 0u], fma(w2, m1[o + 32u], fma(w3, m1[o + 64u], fma(w4, m1[o + 96u], a1))));
            }
        }
        p0[l] = a0;
        p1[l] = a1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l < 16u) {
            p0[l] += p0[l + 16u];
            p1[l] += p1[l + 16u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l < 8u) {
            p0[l] += p0[l + 8u];
            p1[l] += p1[l + 8u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l < 4u) {
            p0[l] += p0[l + 4u];
            p1[l] += p1[l + 4u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l < 2u) {
            p0[l] += p0[l + 2u];
            p1[l] += p1[l + 2u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (l == 0u) {
            dst[r] = p0[0] + p0[1];
            dst[(size_t)rows + (size_t)r] = p1[0] + p1[1];
        }
        return;
    }

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 210u;
        __global const uchar* ql = blk;
        __global const uchar* qh = blk + 128u;
        __global const char* sc = (__global const char*)(blk + 192u);
        float d = vload_half(104, (__global const half*)blk);
        uint v_base = b * 256u + l;
#pragma unroll
        for (uint n = 0u; n < 2u; ++n) {
            uchar ql0 = ql[n * 64u + l];
            uchar ql1 = ql[n * 64u + 32u + l];
            uchar qhv = qh[n * 32u + l];
            float w1 = (d * (float)sc[n * 8u + is + 0u]) * (float)((int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32);
            float w2 = (d * (float)sc[n * 8u + is + 2u]) * (float)((int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32);
            float w3 = (d * (float)sc[n * 8u + is + 4u]) * (float)((int)((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32);
            float w4 = (d * (float)sc[n * 8u + is + 6u]) * (float)((int)((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32);
            uint o = v_base + n * 128u;
            a0 = fma(w1, m0[o + 0u], fma(w2, m0[o + 32u], fma(w3, m0[o + 64u], fma(w4, m0[o + 96u], a0))));
            if (batch > 1u) {
                a1 = fma(w1, m1[o + 0u], fma(w2, m1[o + 32u], fma(w3, m1[o + 64u], fma(w4, m1[o + 96u], a1))));
            }
            if (batch > 2u) {
                a2 = fma(w1, m2[o + 0u], fma(w2, m2[o + 32u], fma(w3, m2[o + 64u], fma(w4, m2[o + 96u], a2))));
            }
            if (batch > 3u) {
                a3 = fma(w1, m3[o + 0u], fma(w2, m3[o + 32u], fma(w3, m3[o + 64u], fma(w4, m3[o + 96u], a3))));
            }
        }
    }

    p0[l] = a0;
    p1[l] = a1;
    p2[l] = a2;
    p3[l] = a3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        p0[l] += p0[l + 16u];
        p1[l] += p1[l + 16u];
        p2[l] += p2[l + 16u];
        p3[l] += p3[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        p0[l] += p0[l + 8u];
        p1[l] += p1[l + 8u];
        p2[l] += p2[l + 8u];
        p3[l] += p3[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        p0[l] += p0[l + 4u];
        p1[l] += p1[l + 4u];
        p2[l] += p2[l + 4u];
        p3[l] += p3[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        p0[l] += p0[l + 2u];
        p1[l] += p1[l + 2u];
        p2[l] += p2[l + 2u];
        p3[l] += p3[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        dst[r] = p0[0] + p0[1];
        if (batch > 1u) {
            dst[(size_t)rows + (size_t)r] = p1[0] + p1[1];
        }
        if (batch > 2u) {
            dst[(size_t)rows * 2u + (size_t)r] = p2[0] + p2[1];
        }
        if (batch > 3u) {
            dst[(size_t)rows * 3u + (size_t)r] = p3[0] + p3[1];
        }
    }
}

/// @brief Stage 1 of Split-K FlashDecoding GQA attention for `head_dim == 256` (`REQ-009`, `OCL-002`).
/// @details Partitions `[0, seq_len)` across `split_k` workgroups per query head so long-context decode
///          saturates more GPU compute units. Must be launched as a 2D NDRange
///          `global = (num_q_heads * 64, split_k), local = (64, 1)`. Emits unnormalized online-softmax
///          numerators plus `(running_max, running_denom)` for `herald_gqa_splitk_combine`. Empty splits
///          write `partial_max = -FLT_MAX, partial_denom = 0.0f`.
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
    uint qh = (uint)get_group_id(0);
    uint s = (uint)get_group_id(1);
    uint lid = (uint)get_local_id(0);
    uint group_size = num_q_heads / num_kv_heads;
    uint kvh = qh / group_size;
    uint chunk = (seq_len + split_k - 1u) / split_k;
    uint t_start = s * chunk;
    uint t_end = min(seq_len, t_start + chunk);
    size_t meta_idx = (size_t)qh * (size_t)split_k + (size_t)s;

    __local float shared_dot[64];

    if (t_start >= t_end) {
        // Mark empty tail splits with denom = 0 so stage 2 skips them without producing NaN.
        ((__global float4*)partial_out)[meta_idx * 64u + lid] = (float4)(0.0f);
        if (lid == 0u) {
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

    float4 q_reg = q4[q4_base + lid];
    float4 acc_reg = (float4)(0.0f);
    float running_max = -FLT_MAX;
    float running_denom = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        size_t head_off = (size_t)t * row_bytes + kvh_byte_off;
        float4 k_vec = herald_kv_load4_256(k_cache, head_off, lid, kv_type);
        shared_dot[lid] = dot(q_reg, k_vec);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 32u) {
            shared_dot[lid] += shared_dot[lid + 32u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 16u) {
            shared_dot[lid] += shared_dot[lid + 16u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 8u) {
            shared_dot[lid] += shared_dot[lid + 8u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 4u) {
            shared_dot[lid] += shared_dot[lid + 4u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 2u) {
            shared_dot[lid] += shared_dot[lid + 2u];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float score = (shared_dot[0] + shared_dot[1]) * scale;
        float new_max = (t == t_start) ? score : fmax(running_max, score);
        float rescale = (t == t_start) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_denom = fma(running_denom, rescale, w);
        running_max = new_max;
        float4 v_vec = herald_kv_load4_256(v_cache, head_off, lid, kv_type);
        acc_reg = fma(acc_reg, (float4)(rescale), (float4)(w)*v_vec);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    ((__global float4*)partial_out)[meta_idx * 64u + lid] = acc_reg;
    if (lid == 0u) {
        partial_max[meta_idx] = running_max;
        partial_denom[meta_idx] = running_denom;
    }
}

/// @brief Stage 2 of Split-K FlashDecoding combining per-split log-sum-exp accumulators (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = num_q_heads * 64, local = 64` for `head_dim == 256`.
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
    uint lid = (uint)get_local_id(0);
    size_t meta_base = (size_t)qh * (size_t)split_k;

    float global_max = -FLT_MAX;
    for (uint s = 0u; s < split_k; ++s) {
        if (partial_denom[meta_base + s] > 0.0f) {
            global_max = fmax(global_max, partial_max[meta_base + s]);
        }
    }

    __global const float4* p4 = (__global const float4*)partial_out;
    float4 num = (float4)(0.0f);
    float den = 0.0f;
    for (uint s = 0u; s < split_k; ++s) {
        float ds = partial_denom[meta_base + s];
        // Skip empty splits so exp(-FLT_MAX - global_max) cannot underflow or propagate NaN.
        if (ds > 0.0f) {
            float scale = exp(partial_max[meta_base + s] - global_max);
            num = fma(p4[(meta_base + s) * 64u + lid], (float4)(scale), num);
            den = fma(ds, scale, den);
        }
    }
    ((__global float4*)out)[(size_t)qh * 64u + lid] = num * (1.0f / den);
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

/// @brief Inline helper unpacking two `(scale, min)` pairs for a `Q4_K`/`Q5_K` chunk (`AMD RDNA4 ISA`, `REQ-019`).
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
    if (chunk < 2u) {
        uint sh0 = chunk * 16u;
        uint sh1 = sh0 + 8u;
        *sc0 = (s0 >> sh0) & 63u;
        *m0 = (s1 >> sh0) & 63u;
        *sc1 = (s0 >> sh1) & 63u;
        *m1 = (s1 >> sh1) & 63u;
    } else {
        uint j0 = chunk * 2u - 4u;
        uint j1 = j0 + 1u;
        uint b2_0 = (s2 >> (j0 * 8u)) & 0xFFu;
        uint b2_1 = (s2 >> (j1 * 8u)) & 0xFFu;
        *sc0 = (b2_0 & 0x0Fu) | (((s0 >> (j0 * 8u + 6u)) & 3u) << 4);
        *m0 = (b2_0 >> 4) | (((s1 >> (j0 * 8u + 6u)) & 3u) << 4);
        *sc1 = (b2_1 & 0x0Fu) | (((s0 >> (j1 * 8u + 6u)) & 3u) << 4);
        *m1 = (b2_1 >> 4) | (((s1 >> (j1 * 8u + 6u)) & 3u) << 4);
    }
}

/// @brief Wave32 expert-indexed `Q4_K` matrix-vector product (`REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Uses inline 32-bit scale decoding, coalesced 128-byte nibble loads, `vload4` activations,
///          factored `dmin * m * sum(v)`, and unrolled 5-step Wave32 LDS reduction.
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
    __local float partial[32];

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
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        partial[l] += partial[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        partial[l] += partial[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        partial[l] += partial[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        partial[l] += partial[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = partial[0] + partial[1];
    }
}

/// @brief Wave32 expert-indexed `Q5_K` matrix-vector product (`REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Uses inline 32-bit scale decoding, coalesced `qhw` (`blk + 16u`) and `qlw` (`blk + 48u`)
///          loads, `vload4` activations, factored `dmin * m * sum(v)`, and unrolled Wave32 reduction.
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
    __local float partial[32];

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
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        partial[l] += partial[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        partial[l] += partial[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        partial[l] += partial[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        partial[l] += partial[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = partial[0] + partial[1];
    }
}

/// @brief Wave32 expert-indexed `Q6_K` matrix-vector product (`REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Must be launched as `global = (rows * 32, active), local = (32, 1)`.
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
    uint is = l >> 4;
    uint blocks_per_row = cols / 256u;
    __global const uchar* row_ptr = weights + (((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 210u);
    __global const float* v = x + (size_t)(k / x_group_size) * (size_t)cols;
    float acc = 0.0f;
    __local float partial[32];

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 210u;
        __global const uchar* ql = blk;
        __global const uchar* qh = blk + 128u;
        __global const char* sc = (__global const char*)(blk + 192u);
        float d = vload_half(104, (__global const half*)blk);
        __global const float* vb = v + b * 256u + l;
#pragma unroll
        for (uint n = 0u; n < 2u; ++n) {
            uchar ql0 = ql[n * 64u + l];
            uchar ql1 = ql[n * 64u + 32u + l];
            uchar qhv = qh[n * 32u + l];
            int q1 = (int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
            acc = fma((d * (float)sc[n * 8u + is + 0u]) * (float)q1, vb[n * 128u + 0u], acc);
            acc = fma((d * (float)sc[n * 8u + is + 2u]) * (float)q2, vb[n * 128u + 32u], acc);
            acc = fma((d * (float)sc[n * 8u + is + 4u]) * (float)q3, vb[n * 128u + 64u], acc);
            acc = fma((d * (float)sc[n * 8u + is + 6u]) * (float)q4, vb[n * 128u + 96u], acc);
        }
    }
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        partial[l] += partial[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        partial[l] += partial[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        partial[l] += partial[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        partial[l] += partial[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = partial[0] + partial[1];
    }
}

/// @brief Wave32 expert-indexed `Q8_0` matrix-vector product (4 blocks/wave, `REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Must be launched as `global = (rows * 32, active), local = (32, 1)`.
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
    __local float partial[32];

    for (uint b = blk_lane; b < blocks_per_row; b += 4u) {
        __global const uchar* blk = row_ptr + (size_t)b * 34u;
        float d = vload_half(0, (__global const half*)blk);
        char4 q4 = vload4(0, (__global const char*)(blk + 2u) + sub);
        float4 w4 = (float4)((float)q4.x, (float)q4.y, (float)q4.z, (float)q4.w);
        float4 v4 = vload4(0, v + b * 32u + sub);
        acc = fma(d, dot(w4, v4), acc);
    }
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        partial[l] += partial[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        partial[l] += partial[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        partial[l] += partial[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        partial[l] += partial[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = partial[0] + partial[1];
    }
}

/// @brief Wave32 expert-indexed `IQ4_XS` matrix-vector product (`REQ-008`, `REQ-019`, `OCL-002`, `OCL-005`).
/// @details Maps 8 sub-blocks across 32 lanes (4 lanes per sub-block), caches the 16-entry LUT in LDS,
///          performs coalesced 128-byte nibble loads and `vload4` activation reads, and reduces with
///          unrolled 5-step Wave32 LDS reduction.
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
    __local float partial[32];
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
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        partial[l] += partial[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        partial[l] += partial[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        partial[l] += partial[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        partial[l] += partial[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = partial[0] + partial[1];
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
    __local float pg[32];
    __local float pu[32];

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
    pg[l] = acc_g;
    pu[l] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        pg[l] += pg[l + 16u];
        pu[l] += pu[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        pg[l] += pg[l + 8u];
        pu[l] += pu[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        pg[l] += pg[l + 4u];
        pu[l] += pu[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        pg[l] += pg[l + 2u];
        pu[l] += pu[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        float g = pg[0] + pg[1];
        float u = pu[0] + pu[1];
        dst[(size_t)k * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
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
    __local float pg[32];
    __local float pu[32];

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
    pg[l] = acc_g;
    pu[l] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        pg[l] += pg[l + 16u];
        pu[l] += pu[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        pg[l] += pg[l + 8u];
        pu[l] += pu[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        pg[l] += pg[l + 4u];
        pu[l] += pu[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        pg[l] += pg[l + 2u];
        pu[l] += pu[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        float g = pg[0] + pg[1];
        float u = pu[0] + pu[1];
        dst[(size_t)k * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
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
    __local float pg[32];
    __local float pu[32];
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
    pg[l] = acc_g;
    pu[l] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) {
        pg[l] += pg[l + 16u];
        pu[l] += pu[l + 16u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) {
        pg[l] += pg[l + 8u];
        pu[l] += pu[l + 8u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) {
        pg[l] += pg[l + 4u];
        pu[l] += pu[l + 4u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) {
        pg[l] += pg[l + 2u];
        pu[l] += pu[l + 2u];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        float g = pg[0] + pg[1];
        float u = pu[0] + pu[1];
        dst[(size_t)k * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * u;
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
