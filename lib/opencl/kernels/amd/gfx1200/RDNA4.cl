/// @file
/// @brief AMD RDNA 4 (`gfx1200`) Wave32-optimized OpenCL C 1.2 kernel overrides (`REQ-007`, `REQ-008`, `REQ-009`, `REQ-010`, `REQ-011`, `OCL-002`, `OCL-005`).
/// @details Loaded in addition to `generic/` when `CL_DEVICE_VENDOR` / `CL_DEVICE_NAME` identifies AMD `gfx1200`.
///          Uses distinct `herald_amd_gfx1200_*` entry points for Wave32 quantized GEMV, spill-free small-batch
///          MTP verification GEMMs, and Split-K FlashDecoding.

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
    uint blocks_per_row = cols / 32u;
    float acc = 0.0f;
    __local float partial[32];
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 34u);

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 34u;
        // 34-byte Q8_0 stride is only 2-byte aligned; avoid 4-byte casts.
        float d = vload_half(0, (__global const half*)blk);
        char q = ((__global const char*)(blk + 2u))[l];
        acc = fma(d * (float)q, vec[b * 32u + l], acc);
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
// Section 6: Batched Prefill GEMM Kernels (64x32 LDS-Tiled)
