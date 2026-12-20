/// @file
/// @brief Portable generic OpenCL C 1.2 F32 and quantized GEMV/GEMM/embedding kernels (`REQ-007`, `REQ-008`, `REQ-009`, `REQ-010`, `REQ-011`, `OCL-002`, `OCL-005`).
/// @details Works across Wave32 and Wave64 OpenCL 1.2 devices without vendor-specific assumptions.

/// @brief Computes row-major FP32 matrix-vector product `dst = weights * vec` (`REQ-008`, `OCL-002`).
/// @details Uses one 128-lane workgroup per output row (`global = rows * 128, local = 128`). Takes a
///          vectorized `float4` `dot()` fast path when `cols` is divisible by 4, with a scalar FMA
///          fallback otherwise. Reduces partial sums in `partial[128]` LDS.
/// @param[out] dst Output vector of length `rows` floats.
/// @param[in] weights Row-major matrix of shape `[rows, cols]` floats.
/// @param[in] vec Input vector of length `cols` floats.
/// @param[in] rows Number of output rows.
/// @param[in] cols Inner dimension (columns per row).
__kernel void herald_matvec_f32(
    __global float* dst,
    __global const float* weights,
    __global const float* vec,
    uint rows,
    uint cols)
{
    uint r = (uint)get_group_id(0);
    if (r >= rows) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint row_offset = r * cols;
    float acc = 0.0f;
    __local float partial[128];
    if ((cols & 3u) == 0u) {
        uint cols4 = cols >> 2;
        __global const float4* w4 = (__global const float4*)(weights + row_offset);
        __global const float4* v4 = (__global const float4*)vec;
        for (uint c = lid; c < cols4; c += 128u) {
            acc += dot(w4[c], v4[c]);
        }
    } else {
        for (uint c = lid; c < cols; c += 128u) {
            acc = fma(weights[row_offset + c], vec[c], acc);
        }
    }
    partial[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 64u; offset > 0u; offset >>= 1) {
        if (lid < offset) {
            partial[lid] += partial[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        dst[r] = partial[0];
    }
}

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
__kernel void herald_matvec_q4_k(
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
__kernel void herald_matvec_q5_k(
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
__kernel void herald_matvec_q6_k(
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
__kernel void herald_matvec_q8_0(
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
__kernel void herald_fused_swiglu_q4_k(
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

/// @brief Gathers one FP32 token embedding row onto device memory (`REQ-009`, `OCL-002`).
/// @details Dispatched as a 1D NDRange of `cols` work-items.
/// @param[out] dst Output embedding vector of length `cols` floats.
/// @param[in] weights Row-major FP32 embedding table `[vocab, cols]`.
/// @param[in] token_id Validated vocabulary token index.
/// @param[in] cols Embedding hidden dimension.
__kernel void herald_embedding_lookup_f32(
    __global float* dst,
    __global const float* weights,
    uint token_id,
    uint cols)
{
    uint i = (uint)get_global_id(0);
    if (i < cols) {
        dst[i] = weights[(size_t)token_id * (size_t)cols + (size_t)i];
    }
}

/// @brief Dequantizes one `Q4_K` token embedding row directly on-device (`REQ-009`, `OCL-002`).
/// @details Launched with one 32-lane workgroup per 256-element super-block (`global = (cols / 256) * 32, local = 32`).
/// @param[out] dst Output FP32 embedding vector of length `cols` floats.
/// @param[in] weights Row-major `Q4_K` embedding table (`vocab * (cols / 256) * 144` bytes).
/// @param[in] token_id Validated vocabulary token index.
/// @param[in] cols Embedding hidden dimension (multiple of `256`).
__kernel void herald_embedding_lookup_q4_k(
    __global float* dst,
    __global const uchar* weights,
    uint token_id,
    uint cols)
{
    uint b = (uint)get_group_id(0);
    uint l = (uint)get_local_id(0);
    uint blocks_per_row = cols / 256u;
    __global const uchar* blk = weights + (((size_t)token_id * (size_t)blocks_per_row + (size_t)b) * 144u);
    float d = vload_half(0, (__global const half*)blk);
    float dmin = vload_half(1, (__global const half*)blk);
    __global const uchar* scales = blk + 4u;
    __global const uchar* q = blk + 16u;
    uint out_base = b * 256u + l;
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
        uchar qv = q[j * 32 + l];
        dst[out_base + j * 64] = fma(d1, (float)(qv & 0x0Fu), -m1f);
        dst[out_base + j * 64 + 32] = fma(d2, (float)(qv >> 4), -m2f);
    }
}

/// @brief Dequantizes one `Q5_K` token embedding row directly on-device (`REQ-009`, `OCL-002`).
/// @details Launched with one 32-lane workgroup per 256-element super-block (`global = (cols / 256) * 32, local = 32`).
/// @param[out] dst Output FP32 embedding vector of length `cols` floats.
/// @param[in] weights Row-major `Q5_K` embedding table (`vocab * (cols / 256) * 176` bytes).
/// @param[in] token_id Validated vocabulary token index.
/// @param[in] cols Embedding hidden dimension (multiple of `256`).
__kernel void herald_embedding_lookup_q5_k(
    __global float* dst,
    __global const uchar* weights,
    uint token_id,
    uint cols)
{
    uint b = (uint)get_group_id(0);
    uint l = (uint)get_local_id(0);
    uint blocks_per_row = cols / 256u;
    __global const uchar* blk = weights + (((size_t)token_id * (size_t)blocks_per_row + (size_t)b) * 176u);
    float d = vload_half(0, (__global const half*)blk);
    float dmin = vload_half(1, (__global const half*)blk);
    __global const uchar* scales = blk + 4u;
    uchar qh_val = blk[16u + l];
    __global const uchar* ql = blk + 48u;
    uint out_base = b * 256u + l;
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
        float q1 = (float)((ql_val & 0x0Fu) | (((qh_val >> (j * 2)) & 1u) << 4));
        float q2 = (float)((ql_val >> 4) | (((qh_val >> (j * 2 + 1)) & 1u) << 4));
        dst[out_base + j * 64] = fma(d1, q1, -m1f);
        dst[out_base + j * 64 + 32] = fma(d2, q2, -m2f);
    }
}

/// @brief Dequantizes one `Q6_K` token embedding row directly on-device (`REQ-009`, `OCL-002`).
/// @details Launched with one 32-lane workgroup per 256-element super-block (`global = (cols / 256) * 32, local = 32`).
/// @param[out] dst Output FP32 embedding vector of length `cols` floats.
/// @param[in] weights Row-major `Q6_K` embedding table (`vocab * (cols / 256) * 210` bytes).
/// @param[in] token_id Validated vocabulary token index.
/// @param[in] cols Embedding hidden dimension (multiple of `256`).
__kernel void herald_embedding_lookup_q6_k(
    __global float* dst,
    __global const uchar* weights,
    uint token_id,
    uint cols)
{
    uint b = (uint)get_group_id(0);
    uint l = (uint)get_local_id(0);
    uint is = l >> 4;
    uint blocks_per_row = cols / 256u;
    __global const uchar* blk = weights + (((size_t)token_id * (size_t)blocks_per_row + (size_t)b) * 210u);
    __global const uchar* ql = blk;
    __global const uchar* qh = blk + 128u;
    __global const char* sc = (__global const char*)(blk + 192u);
    float d = vload_half(104, (__global const half*)blk);
    uint out_base = b * 256u + l;
#pragma unroll
    for (uint n = 0u; n < 2u; ++n) {
        uchar ql0 = ql[n * 64u + l];
        uchar ql1 = ql[n * 64u + 32u + l];
        uchar qhv = qh[n * 32u + l];
        int q1 = (int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
        int q2 = (int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
        dst[out_base + n * 128u + 0u] = d * (float)sc[n * 8u + is + 0u] * (float)q1;
        dst[out_base + n * 128u + 32u] = d * (float)sc[n * 8u + is + 2u] * (float)q2;
        dst[out_base + n * 128u + 64u] = d * (float)sc[n * 8u + is + 4u] * (float)q3;
        dst[out_base + n * 128u + 96u] = d * (float)sc[n * 8u + is + 6u] * (float)q4;
    }
}

// ============================================================================
// Section 4: On-Device Sampling & Slice Helpers

/// @brief Computes batched FP32 matrix multiplication `dst = mat * weights^T` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details Uses a `64x32` output tile per workgroup (`128` work-items arranged logically as `16x8`,
///          each accumulating a `4x4` register tile). Must be launched as a 2D NDRange
///          `global = (ceil(rows/64)*128, ceil(batch/32)), local = (128, 1)`.
///          LDS tiles `As[64][33]` and `Bs[32][33]` add `+1` column padding to eliminate 32-way
///          LDS bank conflicts during inner-loop reads.
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major weight matrix `[rows, cols]` floats.
/// @param[in] mat Token-major input matrix `[batch, cols]` floats.
/// @param[in] rows Number of output columns (weight rows).
/// @param[in] cols Inner reduction dimension.
/// @param[in] batch Number of prompt tokens in the batch.
__kernel void herald_matmat_f32(
    __global float* dst,
    __global const float* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint wg_t = (uint)get_group_id(1) * 32u;
    uint lid = (uint)get_local_id(0);
    uint tx = lid & 7u;
    uint ty = lid >> 3;

    // +1 stride pads 32-float rows to 33 floats, avoiding LDS bank conflicts across lanes.
    __local float As[64][33];
    __local float Bs[32][33];

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    uint lr = lid >> 1;
    uint lc_half = (lid & 1u) * 16u;
    uint gr = wg_r + lr;
    uint bt = lid >> 2;
    uint bc = (lid & 3u) * 8u;
    uint gt = wg_t + bt;

    for (uint k_base = 0u; k_base < cols; k_base += 32u) {
        if (gr < rows) {
            __global const float* wp = weights + (size_t)gr * (size_t)cols + k_base + lc_half;
#pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                As[lr][lc_half + i] = (k_base + lc_half + i < cols) ? wp[i] : 0.0f;
            }
        } else {
#pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                As[lr][lc_half + i] = 0.0f;
            }
        }
        if (gt < batch) {
            __global const float* mp = mat + (size_t)gt * (size_t)cols + k_base + bc;
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                Bs[bt][bc + i] = (k_base + bc + i < cols) ? mp[i] : 0.0f;
            }
        } else {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                Bs[bt][bc + i] = 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
        for (uint k = 0u; k < 32u; ++k) {
            float a0 = As[ty * 4u + 0u][k], a1 = As[ty * 4u + 1u][k], a2 = As[ty * 4u + 2u][k], a3 = As[ty * 4u + 3u][k];
            float b0 = Bs[tx * 4u + 0u][k], b1 = Bs[tx * 4u + 1u][k], b2 = Bs[tx * 4u + 2u][k], b3 = Bs[tx * 4u + 3u][k];
            acc[0][0] = fma(a0, b0, acc[0][0]);
            acc[0][1] = fma(a0, b1, acc[0][1]);
            acc[0][2] = fma(a0, b2, acc[0][2]);
            acc[0][3] = fma(a0, b3, acc[0][3]);
            acc[1][0] = fma(a1, b0, acc[1][0]);
            acc[1][1] = fma(a1, b1, acc[1][1]);
            acc[1][2] = fma(a1, b2, acc[1][2]);
            acc[1][3] = fma(a1, b3, acc[1][3]);
            acc[2][0] = fma(a2, b0, acc[2][0]);
            acc[2][1] = fma(a2, b1, acc[2][1]);
            acc[2][2] = fma(a2, b2, acc[2][2]);
            acc[2][3] = fma(a2, b3, acc[2][3]);
            acc[3][0] = fma(a3, b0, acc[3][0]);
            acc[3][1] = fma(a3, b1, acc[3][1]);
            acc[3][2] = fma(a3, b2, acc[3][2]);
            acc[3][3] = fma(a3, b3, acc[3][3]);
        }
        // Ensure all work-items finish reading As/Bs before the next K-tile overwrites LDS.
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    for (uint i = 0u; i < 4u; ++i) {
        uint r = wg_r + ty * 4u + i;
        if (r < rows) {
            for (uint j = 0u; j < 4u; ++j) {
                uint t = wg_t + tx * 4u + j;
                if (t < batch) {
                    dst[(size_t)t * (size_t)rows + (size_t)r] = acc[i][j];
                }
            }
        }
    }
}

/// @brief Computes batched dequantized `Q4_K` matrix multiplication `dst = mat * weights^T` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details Must be launched as `global = (ceil(rows/64)*128, ceil(batch/32)), local = (128, 1)`.
///          Each workgroup unpacks all 8 `(scale, min)` pairs once per 144-byte `GGUF v3` `Q4_K`
///          super-block, streams dequantized 32-element sub-blocks into `As[64][33]`, and loads
///          input activations via `vload4` into `Bs[32][33]`. `+1` padding avoids LDS bank conflicts.
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major `Q4_K` weight tensor (`rows * (cols / 256) * 144` bytes).
/// @param[in] mat Token-major FP32 input matrix `[batch, cols]` floats.
/// @param[in] rows Number of output columns (weight rows).
/// @param[in] cols Inner dimension (must be a multiple of `256`).
/// @param[in] batch Number of prompt tokens in the batch.
__kernel void herald_matmat_q4_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint wg_t = (uint)get_group_id(1) * 32u;
    uint lid = (uint)get_local_id(0);
    uint tx = lid & 7u;
    uint ty = lid >> 3;

    __local float As[64][33];
    __local float Bs[32][33];

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    uint bpr = cols / 256u;
    uint lr = lid >> 1;
    uint lc_half = (lid & 1u) * 16u;
    uint gr = wg_r + lr;
    uint bt = lid >> 2;
    uint bc = (lid & 3u) * 8u;
    uint gt = wg_t + bt;

    for (uint b = 0u; b < bpr; ++b) {
        __global const uchar* blk = (gr < rows) ? (weights + ((size_t)gr * (size_t)bpr + (size_t)b) * 144u) : weights;
        float d = (gr < rows) ? vload_half(0, (__global const half*)blk) : 0.0f;
        float dmin = (gr < rows) ? vload_half(1, (__global const half*)blk) : 0.0f;
        __global const uchar* scales = blk + 4u;
        __global const uchar* qs = blk + 16u;

        // Pre-unpack all 8 sub-block scale/min pairs once per 256-element super-block.
        float ds[8];
        float dm[8];
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            uchar sc = 0;
            uchar m = 0;
            herald_unpack_scale_min_k4(sb, scales, &sc, &m);
            ds[sb] = d * (float)sc;
            dm[sb] = dmin * (float)m;
        }

        for (uint sb = 0u; sb < 8u; ++sb) {
            uint k_base = b * 256u + sb * 32u;
            uint q_off = (sb >> 1) * 32u + lc_half;
            uint hi = sb & 1u;
            float d_cur = ds[sb];
            float m_cur = dm[sb];

            if (gr < rows) {
#pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    uchar qv = qs[q_off + i];
                    uint q4 = hi ? (qv >> 4) : (qv & 0x0Fu);
                    As[lr][lc_half + i] = fma(d_cur, (float)q4, -m_cur);
                }
            } else {
#pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    As[lr][lc_half + i] = 0.0f;
                }
            }

            if (gt < batch) {
                __global const float* mp = mat + (size_t)gt * (size_t)cols + k_base + bc;
                float4 v0 = vload4(0, mp);
                float4 v1 = vload4(1, mp);
                Bs[bt][bc + 0u] = v0.x;
                Bs[bt][bc + 1u] = v0.y;
                Bs[bt][bc + 2u] = v0.z;
                Bs[bt][bc + 3u] = v0.w;
                Bs[bt][bc + 4u] = v1.x;
                Bs[bt][bc + 5u] = v1.y;
                Bs[bt][bc + 6u] = v1.z;
                Bs[bt][bc + 7u] = v1.w;
            } else {
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    Bs[bt][bc + i] = 0.0f;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
            for (uint k = 0u; k < 32u; ++k) {
                float a0 = As[ty * 4u + 0u][k], a1 = As[ty * 4u + 1u][k], a2 = As[ty * 4u + 2u][k], a3 = As[ty * 4u + 3u][k];
                float b0 = Bs[tx * 4u + 0u][k], b1 = Bs[tx * 4u + 1u][k], b2 = Bs[tx * 4u + 2u][k], b3 = Bs[tx * 4u + 3u][k];
                acc[0][0] = fma(a0, b0, acc[0][0]);
                acc[0][1] = fma(a0, b1, acc[0][1]);
                acc[0][2] = fma(a0, b2, acc[0][2]);
                acc[0][3] = fma(a0, b3, acc[0][3]);
                acc[1][0] = fma(a1, b0, acc[1][0]);
                acc[1][1] = fma(a1, b1, acc[1][1]);
                acc[1][2] = fma(a1, b2, acc[1][2]);
                acc[1][3] = fma(a1, b3, acc[1][3]);
                acc[2][0] = fma(a2, b0, acc[2][0]);
                acc[2][1] = fma(a2, b1, acc[2][1]);
                acc[2][2] = fma(a2, b2, acc[2][2]);
                acc[2][3] = fma(a2, b3, acc[2][3]);
                acc[3][0] = fma(a3, b0, acc[3][0]);
                acc[3][1] = fma(a3, b1, acc[3][1]);
                acc[3][2] = fma(a3, b2, acc[3][2]);
                acc[3][3] = fma(a3, b3, acc[3][3]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    for (uint i = 0u; i < 4u; ++i) {
        uint r = wg_r + ty * 4u + i;
        if (r < rows) {
            for (uint j = 0u; j < 4u; ++j) {
                uint t = wg_t + tx * 4u + j;
                if (t < batch) {
                    dst[(size_t)t * (size_t)rows + (size_t)r] = acc[i][j];
                }
            }
        }
    }
}

/// @brief Computes batched dequantized `Q5_K` matrix multiplication `dst = mat * weights^T` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details Must be launched as `global = (ceil(rows/64)*128, ceil(batch/32)), local = (128, 1)`.
///          Decodes `GGUF v3` 176-byte `Q5_K` super-blocks (4-bit `ql` + 1-bit `qh` per element) into
///          bank-conflict-padded `As[64][33]` and multiplies against `vload4`-loaded `Bs[32][33]`.
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major `Q5_K` weight tensor (`rows * (cols / 256) * 176` bytes).
/// @param[in] mat Token-major FP32 input matrix `[batch, cols]` floats.
/// @param[in] rows Number of output columns (weight rows).
/// @param[in] cols Inner dimension (must be a multiple of `256`).
/// @param[in] batch Number of prompt tokens in the batch.
__kernel void herald_matmat_q5_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint wg_t = (uint)get_group_id(1) * 32u;
    uint lid = (uint)get_local_id(0);
    uint tx = lid & 7u;
    uint ty = lid >> 3;

    __local float As[64][33];
    __local float Bs[32][33];

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    uint bpr = cols / 256u;
    uint lr = lid >> 1;
    uint lc_half = (lid & 1u) * 16u;
    uint gr = wg_r + lr;
    uint bt = lid >> 2;
    uint bc = (lid & 3u) * 8u;
    uint gt = wg_t + bt;

    for (uint b = 0u; b < bpr; ++b) {
        __global const uchar* blk = (gr < rows) ? (weights + ((size_t)gr * (size_t)bpr + (size_t)b) * 176u) : weights;
        float d = (gr < rows) ? vload_half(0, (__global const half*)blk) : 0.0f;
        float dmin = (gr < rows) ? vload_half(1, (__global const half*)blk) : 0.0f;
        __global const uchar* scales = blk + 4u;
        __global const uchar* qh = blk + 16u;
        __global const uchar* ql = blk + 48u;

        float ds[8];
        float dm[8];
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            uchar sc = 0;
            uchar m = 0;
            herald_unpack_scale_min_k4(sb, scales, &sc, &m);
            ds[sb] = d * (float)sc;
            dm[sb] = dmin * (float)m;
        }

        for (uint sb = 0u; sb < 8u; ++sb) {
            uint k_base = b * 256u + sb * 32u;
            uint q_off = (sb >> 1) * 32u + lc_half;
            uint hi = sb & 1u;
            float d_cur = ds[sb];
            float m_cur = dm[sb];

            if (gr < rows) {
#pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    uchar qv = ql[q_off + i];
                    uchar qhv = qh[lc_half + i];
                    uint q5 = (hi ? (qv >> 4) : (qv & 0x0Fu)) | (((qhv >> sb) & 1u) << 4);
                    As[lr][lc_half + i] = fma(d_cur, (float)q5, -m_cur);
                }
            } else {
#pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    As[lr][lc_half + i] = 0.0f;
                }
            }

            if (gt < batch) {
                __global const float* mp = mat + (size_t)gt * (size_t)cols + k_base + bc;
                float4 v0 = vload4(0, mp);
                float4 v1 = vload4(1, mp);
                Bs[bt][bc + 0u] = v0.x;
                Bs[bt][bc + 1u] = v0.y;
                Bs[bt][bc + 2u] = v0.z;
                Bs[bt][bc + 3u] = v0.w;
                Bs[bt][bc + 4u] = v1.x;
                Bs[bt][bc + 5u] = v1.y;
                Bs[bt][bc + 6u] = v1.z;
                Bs[bt][bc + 7u] = v1.w;
            } else {
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    Bs[bt][bc + i] = 0.0f;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
            for (uint k = 0u; k < 32u; ++k) {
                float a0 = As[ty * 4u + 0u][k], a1 = As[ty * 4u + 1u][k], a2 = As[ty * 4u + 2u][k], a3 = As[ty * 4u + 3u][k];
                float b0 = Bs[tx * 4u + 0u][k], b1 = Bs[tx * 4u + 1u][k], b2 = Bs[tx * 4u + 2u][k], b3 = Bs[tx * 4u + 3u][k];
                acc[0][0] = fma(a0, b0, acc[0][0]);
                acc[0][1] = fma(a0, b1, acc[0][1]);
                acc[0][2] = fma(a0, b2, acc[0][2]);
                acc[0][3] = fma(a0, b3, acc[0][3]);
                acc[1][0] = fma(a1, b0, acc[1][0]);
                acc[1][1] = fma(a1, b1, acc[1][1]);
                acc[1][2] = fma(a1, b2, acc[1][2]);
                acc[1][3] = fma(a1, b3, acc[1][3]);
                acc[2][0] = fma(a2, b0, acc[2][0]);
                acc[2][1] = fma(a2, b1, acc[2][1]);
                acc[2][2] = fma(a2, b2, acc[2][2]);
                acc[2][3] = fma(a2, b3, acc[2][3]);
                acc[3][0] = fma(a3, b0, acc[3][0]);
                acc[3][1] = fma(a3, b1, acc[3][1]);
                acc[3][2] = fma(a3, b2, acc[3][2]);
                acc[3][3] = fma(a3, b3, acc[3][3]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    for (uint i = 0u; i < 4u; ++i) {
        uint r = wg_r + ty * 4u + i;
        if (r < rows) {
            for (uint j = 0u; j < 4u; ++j) {
                uint t = wg_t + tx * 4u + j;
                if (t < batch) {
                    dst[(size_t)t * (size_t)rows + (size_t)r] = acc[i][j];
                }
            }
        }
    }
}

/// @brief Computes batched dequantized `Q6_K` matrix multiplication `dst = mat * weights^T` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details Must be launched as `global = (ceil(rows/64)*128, ceil(batch/32)), local = (128, 1)`.
///          Decodes `GGUF v3` 210-byte `Q6_K` super-blocks (4-bit `ql` + 2-bit `qh`, signed `-32`,
///          signed `char` scales, fp16 `d` via `vload_half(104, ...)`) into `As[64][33]`.
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major `Q6_K` weight tensor (`rows * (cols / 256) * 210` bytes).
/// @param[in] mat Token-major FP32 input matrix `[batch, cols]` floats.
/// @param[in] rows Number of output columns (weight rows).
/// @param[in] cols Inner dimension (must be a multiple of `256`).
/// @param[in] batch Number of prompt tokens in the batch.
__kernel void herald_matmat_q6_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint wg_r = (uint)get_group_id(0) * 64u;
    uint wg_t = (uint)get_group_id(1) * 32u;
    uint lid = (uint)get_local_id(0);
    uint tx = lid & 7u;
    uint ty = lid >> 3;

    __local float As[64][33];
    __local float Bs[32][33];

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    uint bpr = cols / 256u;
    uint lr = lid >> 1;
    uint lc_half = (lid & 1u) * 16u;
    uint gr = wg_r + lr;
    uint bt = lid >> 2;
    uint bc = (lid & 3u) * 8u;
    uint gt = wg_t + bt;

    for (uint b = 0u; b < bpr; ++b) {
        __global const uchar* blk = (gr < rows) ? (weights + ((size_t)gr * (size_t)bpr + (size_t)b) * 210u) : weights;
        float d = (gr < rows) ? vload_half(104, (__global const half*)blk) : 0.0f;
        __global const uchar* ql = blk;
        __global const uchar* qh = blk + 128u;
        __global const char* sc = (__global const char*)(blk + 192u);

        for (uint sb = 0u; sb < 8u; ++sb) {
            uint k_base = b * 256u + sb * 32u;
            uint n = sb >> 2;
            uint q_part = sb & 3u;
            uint ql_off = n * 64u + (q_part & 1u) * 32u + lc_half;
            uint qh_off = n * 32u + lc_half;
            uint qh_shift = q_part * 2u;
            uint use_hi = q_part >> 1;
            uint sc_idx = n * 8u + q_part * 2u + (lc_half >> 4);
            float d_cur = (gr < rows) ? (d * (float)sc[sc_idx]) : 0.0f;

            if (gr < rows) {
#pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    uchar qlv = ql[ql_off + i];
                    uchar qhv = qh[qh_off + i];
                    uint qlo = use_hi ? (qlv >> 4) : (qlv & 0x0Fu);
                    int q6 = (int)(qlo | (((qhv >> qh_shift) & 3u) << 4)) - 32;
                    As[lr][lc_half + i] = d_cur * (float)q6;
                }
            } else {
#pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    As[lr][lc_half + i] = 0.0f;
                }
            }

            if (gt < batch) {
                __global const float* mp = mat + (size_t)gt * (size_t)cols + k_base + bc;
                float4 v0 = vload4(0, mp);
                float4 v1 = vload4(1, mp);
                Bs[bt][bc + 0u] = v0.x;
                Bs[bt][bc + 1u] = v0.y;
                Bs[bt][bc + 2u] = v0.z;
                Bs[bt][bc + 3u] = v0.w;
                Bs[bt][bc + 4u] = v1.x;
                Bs[bt][bc + 5u] = v1.y;
                Bs[bt][bc + 6u] = v1.z;
                Bs[bt][bc + 7u] = v1.w;
            } else {
#pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    Bs[bt][bc + i] = 0.0f;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
            for (uint k = 0u; k < 32u; ++k) {
                float a0 = As[ty * 4u + 0u][k], a1 = As[ty * 4u + 1u][k], a2 = As[ty * 4u + 2u][k], a3 = As[ty * 4u + 3u][k];
                float b0 = Bs[tx * 4u + 0u][k], b1 = Bs[tx * 4u + 1u][k], b2 = Bs[tx * 4u + 2u][k], b3 = Bs[tx * 4u + 3u][k];
                acc[0][0] = fma(a0, b0, acc[0][0]);
                acc[0][1] = fma(a0, b1, acc[0][1]);
                acc[0][2] = fma(a0, b2, acc[0][2]);
                acc[0][3] = fma(a0, b3, acc[0][3]);
                acc[1][0] = fma(a1, b0, acc[1][0]);
                acc[1][1] = fma(a1, b1, acc[1][1]);
                acc[1][2] = fma(a1, b2, acc[1][2]);
                acc[1][3] = fma(a1, b3, acc[1][3]);
                acc[2][0] = fma(a2, b0, acc[2][0]);
                acc[2][1] = fma(a2, b1, acc[2][1]);
                acc[2][2] = fma(a2, b2, acc[2][2]);
                acc[2][3] = fma(a2, b3, acc[2][3]);
                acc[3][0] = fma(a3, b0, acc[3][0]);
                acc[3][1] = fma(a3, b1, acc[3][1]);
                acc[3][2] = fma(a3, b2, acc[3][2]);
                acc[3][3] = fma(a3, b3, acc[3][3]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    for (uint i = 0u; i < 4u; ++i) {
        uint r = wg_r + ty * 4u + i;
        if (r < rows) {
            for (uint j = 0u; j < 4u; ++j) {
                uint t = wg_t + tx * 4u + j;
                if (t < batch) {
                    dst[(size_t)t * (size_t)rows + (size_t)r] = acc[i][j];
                }
            }
        }
    }
}

// ============================================================================
// Section 7: Batched Prefill Layer Operations

/// @brief Computes batched dequantized `Q8_0` matrix multiplication `dst = mat * weights^T` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details Used for `Qwen3.5-4B` MTP projection `blk.32.nextn.eh_proj.weight`. One 32-lane workgroup
///          handles one `(row, token)` pair (`global = (rows * 32, batch), local = (32, 1)`).
/// @param[out] dst Token-major output matrix `[batch, rows]` floats.
/// @param[in] weights Row-major `Q8_0` weight tensor (`rows * (cols / 32) * 34` bytes).
/// @param[in] mat Token-major FP32 input matrix `[batch, cols]` floats.
/// @param[in] rows Number of output rows.
/// @param[in] cols Inner dimension (must be a multiple of `32`).
/// @param[in] batch Number of tokens in the batch.
__kernel void herald_matmat_q8_0(
    __global float* dst,
    __global const uchar* weights,
    __global const float* mat,
    uint rows,
    uint cols,
    uint batch)
{
    uint r = (uint)get_group_id(0);
    uint t = (uint)get_group_id(1);
    if (r >= rows || t >= batch) {
        return;
    }
    uint l = (uint)get_local_id(0);
    uint blocks_per_row = cols / 32u;
    float acc = 0.0f;
    __local float partial[32];
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 34u);
    __global const float* vec = mat + (size_t)t * (size_t)cols;

    uint blk_lane = l >> 3;
    uint sub = (l & 7u) * 4u;
    for (uint b = blk_lane; b < blocks_per_row; b += 4u) {
        __global const uchar* blk = row_ptr + (size_t)b * 34u;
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
        dst[(size_t)t * (size_t)rows + (size_t)r] = partial[0] + partial[1];
    }
}

/// @brief Gathers a batch of FP32 token embedding rows (`REQ-009`, `OCL-002`).
/// @details Dispatched as a 1D NDRange of `batch * cols` work-items.
/// @param[out] dst Output buffer `[batch, cols]` floats.
/// @param[in] weights Row-major FP32 embedding table `[vocab, cols]`.
/// @param[in] token_ids Device buffer of `batch` validated token IDs.
/// @param[in] cols Embedding hidden dimension.
/// @param[in] batch Number of tokens to gather.
__kernel void herald_embedding_lookup_batch_f32(
    __global float* dst,
    __global const float* weights,
    __global const uint* token_ids,
    uint cols,
    uint batch)
{
    uint gid = (uint)get_global_id(0);
    uint total = batch * cols;
    if (gid >= total) {
        return;
    }
    uint t = gid / cols;
    uint c = gid % cols;
    uint tid = token_ids[t];
    dst[gid] = weights[(size_t)tid * (size_t)cols + (size_t)c];
}

/// @brief Dequantizes a batch of `Q4_K` token embedding rows (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = ((cols / 256) * 32, batch), local = (32, 1)`.
/// @param[out] dst Output buffer `[batch, cols]` floats.
/// @param[in] weights Row-major `Q4_K` embedding table (`vocab * (cols / 256) * 144` bytes).
/// @param[in] token_ids Device buffer of `batch` validated token IDs.
/// @param[in] cols Embedding hidden dimension (multiple of `256`).
__kernel void herald_embedding_lookup_batch_q4_k(
    __global float* dst,
    __global const uchar* weights,
    __global const uint* token_ids,
    uint cols)
{
    uint b = (uint)get_group_id(0);
    uint t = (uint)get_group_id(1);
    uint l = (uint)get_local_id(0);
    uint blocks_per_row = cols / 256u;
    uint tid = token_ids[t];
    __global const uchar* blk = weights + (((size_t)tid * (size_t)blocks_per_row + (size_t)b) * 144u);
    float d = vload_half(0, (__global const half*)blk);
    float dmin = vload_half(1, (__global const half*)blk);
    __global const uchar* scales = blk + 4u;
    __global const uchar* q = blk + 16u;
    size_t out_base = (size_t)t * (size_t)cols + (size_t)(b * 256u + l);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        herald_unpack_scale_min_k4(j * 2, scales, &sc0, &m0);
        herald_unpack_scale_min_k4(j * 2 + 1, scales, &sc1, &m1);
        uchar qv = q[j * 32 + l];
        dst[out_base + j * 64] = fma(d * (float)sc0, (float)(qv & 0x0Fu), -(dmin * (float)m0));
        dst[out_base + j * 64 + 32] = fma(d * (float)sc1, (float)(qv >> 4), -(dmin * (float)m1));
    }
}

/// @brief Dequantizes a batch of `Q5_K` token embedding rows (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = ((cols / 256) * 32, batch), local = (32, 1)`.
/// @param[out] dst Output buffer `[batch, cols]` floats.
/// @param[in] weights Row-major `Q5_K` embedding table (`vocab * (cols / 256) * 176` bytes).
/// @param[in] token_ids Device buffer of `batch` validated token IDs.
/// @param[in] cols Embedding hidden dimension (multiple of `256`).
__kernel void herald_embedding_lookup_batch_q5_k(
    __global float* dst,
    __global const uchar* weights,
    __global const uint* token_ids,
    uint cols)
{
    uint b = (uint)get_group_id(0);
    uint t = (uint)get_group_id(1);
    uint l = (uint)get_local_id(0);
    uint blocks_per_row = cols / 256u;
    uint tid = token_ids[t];
    __global const uchar* blk = weights + (((size_t)tid * (size_t)blocks_per_row + (size_t)b) * 176u);
    float d = vload_half(0, (__global const half*)blk);
    float dmin = vload_half(1, (__global const half*)blk);
    __global const uchar* scales = blk + 4u;
    uchar qh_val = blk[16u + l];
    __global const uchar* ql = blk + 48u;
    size_t out_base = (size_t)t * (size_t)cols + (size_t)(b * 256u + l);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uchar sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        herald_unpack_scale_min_k4(j * 2, scales, &sc0, &m0);
        herald_unpack_scale_min_k4(j * 2 + 1, scales, &sc1, &m1);
        uchar ql_val = ql[j * 32 + l];
        float q1 = (float)((ql_val & 0x0Fu) | (((qh_val >> (j * 2)) & 1u) << 4));
        float q2 = (float)((ql_val >> 4) | (((qh_val >> (j * 2 + 1)) & 1u) << 4));
        dst[out_base + j * 64] = fma(d * (float)sc0, q1, -(dmin * (float)m0));
        dst[out_base + j * 64 + 32] = fma(d * (float)sc1, q2, -(dmin * (float)m1));
    }
}

/// @brief Dequantizes a batch of `Q6_K` token embedding rows (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = ((cols / 256) * 32, batch), local = (32, 1)`.
/// @param[out] dst Output buffer `[batch, cols]` floats.
/// @param[in] weights Row-major `Q6_K` embedding table (`vocab * (cols / 256) * 210` bytes).
/// @param[in] token_ids Device buffer of `batch` validated token IDs.
/// @param[in] cols Embedding hidden dimension (multiple of `256`).
__kernel void herald_embedding_lookup_batch_q6_k(
    __global float* dst,
    __global const uchar* weights,
    __global const uint* token_ids,
    uint cols)
{
    uint b = (uint)get_group_id(0);
    uint t = (uint)get_group_id(1);
    uint l = (uint)get_local_id(0);
    uint is = l >> 4;
    uint blocks_per_row = cols / 256u;
    uint tid = token_ids[t];
    __global const uchar* blk = weights + (((size_t)tid * (size_t)blocks_per_row + (size_t)b) * 210u);
    __global const uchar* ql = blk;
    __global const uchar* qh = blk + 128u;
    __global const char* sc = (__global const char*)(blk + 192u);
    float d = vload_half(104, (__global const half*)blk);
    size_t out_base = (size_t)t * (size_t)cols + (size_t)(b * 256u + l);
#pragma unroll
    for (uint n = 0u; n < 2u; ++n) {
        uchar ql0 = ql[n * 64u + l];
        uchar ql1 = ql[n * 64u + 32u + l];
        uchar qhv = qh[n * 32u + l];
        int q1 = (int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
        int q2 = (int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
        dst[out_base + n * 128u + 0u] = d * (float)sc[n * 8u + is + 0u] * (float)q1;
        dst[out_base + n * 128u + 32u] = d * (float)sc[n * 8u + is + 2u] * (float)q2;
        dst[out_base + n * 128u + 64u] = d * (float)sc[n * 8u + is + 4u] * (float)q3;
        dst[out_base + n * 128u + 96u] = d * (float)sc[n * 8u + is + 6u] * (float)q4;
    }
}

/// @brief Expert-indexed FP32 matrix-vector product (`global = (rows * 32, active), local = (32, 1)`, `REQ-019`).
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] weights Contiguous 3D expert weight tensor `[num_experts, rows, cols]` floats.
/// @param[in] x Input activation buffer (`[active, cols]` indexed by `k / x_group_size`, else `[cols]`).
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert.
/// @param[in] x_group_size Number of consecutive expert slots sharing one input slice.

__kernel void herald_moe_matvec_f32(
    __global float* dst,
    __global const float* weights,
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
    __global const float* row_ptr = weights + (((size_t)e * (size_t)rows + (size_t)r) * (size_t)cols);
    __global const float* v = x + (size_t)(k / x_group_size) * (size_t)cols;
    float acc = 0.0f;
    for (uint c = l; c < cols; c += 32u) {
        acc = fma(row_ptr[c], v[c], acc);
    }
    __local float partial[32];
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 16u; off > 0u; off >>= 1) {
        if (l < off) {
            partial[l] += partial[l + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = partial[0];
    }
}

/// @brief Expert-indexed `Q4_K` matrix-vector product (`global = (rows * 32, active), local = (32, 1)`, `REQ-019`).
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] weights Contiguous 3D `Q4_K` expert weight tensor bytes.
/// @param[in] x Input activation buffer (`[active, cols]` indexed by `k / x_group_size`, else `[cols]`).
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] x_group_size Number of consecutive expert slots sharing one input slice.
__kernel void herald_moe_matvec_q4_k(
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
        uchar sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        herald_unpack_scale_min_k4((int)(chunk * 2u), blk + 4u, &sc0, &m0);
        herald_unpack_scale_min_k4((int)(chunk * 2u + 1u), blk + 4u, &sc1, &m1);
        __global const uchar* qs = blk + 16u + chunk * 32u + sub;
        uint q4w = *(__global const uint*)qs;
        __global const float* vlo = v + b * 256u + chunk * 64u + sub;
        __global const float* vhi = vlo + 32u;
        float d0 = d * (float)sc0, mn0 = dmin * (float)m0;
        float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint bv = (q4w >> (i * 8u)) & 0xFFu;
            acc = fma(fma(d0, (float)(bv & 0x0Fu), -mn0), vlo[i], acc);
            acc = fma(fma(d1, (float)(bv >> 4), -mn1), vhi[i], acc);
        }
    }
    __local float partial[32];
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 16u; off > 0u; off >>= 1) {
        if (l < off) {
            partial[l] += partial[l + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = partial[0];
    }
}

/// @brief Expert-indexed `Q5_K` matrix-vector product (`global = (rows * 32, active), local = (32, 1)`, `REQ-019`).
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] weights Contiguous 3D `Q5_K` expert weight tensor bytes.
/// @param[in] x Input activation buffer (`[active, cols]` indexed by `k / x_group_size`, else `[cols]`).
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] x_group_size Number of consecutive expert slots sharing one input slice.
__kernel void herald_moe_matvec_q5_k(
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
    __global const uchar* row_ptr = weights + (((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 176u);
    __global const float* v = x + (size_t)(k / x_group_size) * (size_t)cols;
    float acc = 0.0f;
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 176u;
        float d = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        uchar sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        herald_unpack_scale_min_k4((int)(chunk * 2u), blk + 4u, &sc0, &m0);
        herald_unpack_scale_min_k4((int)(chunk * 2u + 1u), blk + 4u, &sc1, &m1);
        __global const uchar* qh = blk + 16u + sub;
        __global const uchar* ql = blk + 48u + chunk * 32u + sub;
        uint qhw = *(__global const uint*)qh;
        uint qlw = *(__global const uint*)ql;
        __global const float* vlo = v + b * 256u + chunk * 64u + sub;
        __global const float* vhi = vlo + 32u;
        float d0 = d * (float)sc0, mn0 = dmin * (float)m0;
        float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
        uint sh0 = chunk * 2u;
        uint sh1 = chunk * 2u + 1u;
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            uint bv = (qlw >> (i * 8u)) & 0xFFu;
            uint hv = (qhw >> (i * 8u)) & 0xFFu;
            float q0 = (float)((bv & 0x0Fu) | (((hv >> sh0) & 1u) << 4));
            float q1 = (float)((bv >> 4) | (((hv >> sh1) & 1u) << 4));
            acc = fma(fma(d0, q0, -mn0), vlo[i], acc);
            acc = fma(fma(d1, q1, -mn1), vhi[i], acc);
        }
    }
    __local float partial[32];
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 16u; off > 0u; off >>= 1) {
        if (l < off) {
            partial[l] += partial[l + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = partial[0];
    }
}

/// @brief Expert-indexed `Q6_K` matrix-vector product (`global = (rows * 32, active), local = (32, 1)`, `REQ-019`).
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] weights Contiguous 3D `Q6_K` expert weight tensor bytes.
/// @param[in] x Input activation buffer (`[active, cols]` indexed by `k / x_group_size`, else `[cols]`).
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] x_group_size Number of consecutive expert slots sharing one input slice.
__kernel void herald_moe_matvec_q6_k(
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
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 210u;
        __global const uchar* ql = blk;
        __global const uchar* qh = blk + 128u;
        __global const char* sc = (__global const char*)(blk + 192u);
        float d = vload_half(104, (__global const half*)blk);
#pragma unroll
        for (uint n = 0u; n < 2u; ++n) {
            uchar ql0 = ql[n * 64u + l];
            uchar ql1 = ql[n * 64u + 32u + l];
            uchar qhv = qh[n * 32u + l];
            int q1 = (int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
            __global const float* vb = v + b * 256u + n * 128u + l;
            acc = fma(d * (float)sc[n * 8u + is + 0u] * (float)q1, vb[0u], acc);
            acc = fma(d * (float)sc[n * 8u + is + 2u] * (float)q2, vb[32u], acc);
            acc = fma(d * (float)sc[n * 8u + is + 4u] * (float)q3, vb[64u], acc);
            acc = fma(d * (float)sc[n * 8u + is + 6u] * (float)q4, vb[96u], acc);
        }
    }
    __local float partial[32];
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 16u; off > 0u; off >>= 1) {
        if (l < off) {
            partial[l] += partial[l + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = partial[0];
    }
}

/// @brief Expert-indexed `Q8_0` matrix-vector product (`global = (rows * 32, active), local = (32, 1)`, `REQ-019`).
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] weights Contiguous 3D `Q8_0` expert weight tensor bytes.
/// @param[in] x Input activation buffer (`[active, cols]` indexed by `k / x_group_size`, else `[cols]`).
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `32`).
/// @param[in] x_group_size Number of consecutive expert slots sharing one input slice.
__kernel void herald_moe_matvec_q8_0(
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
    uint blocks_per_row = cols / 32u;
    __global const uchar* row_ptr = weights + (((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 34u);
    __global const float* v = x + (size_t)(k / x_group_size) * (size_t)cols;
    float acc = 0.0f;
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 34u;
        float d = vload_half(0, (__global const half*)blk);
        char q = ((__global const char*)(blk + 2u))[l];
        acc = fma(d * (float)q, v[b * 32u + l], acc);
    }
    __local float partial[32];
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 16u; off > 0u; off >>= 1) {
        if (l < off) {
            partial[l] += partial[l + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = partial[0];
    }
}

/// @brief Non-linear 4-bit `IQ4_NL` / `IQ4_XS` lookup table (`GGUF v3`, `REQ-019`).
__constant char k_iq4_nl_lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

/// @brief Expert-indexed `IQ4_XS` matrix-vector product (`global = (rows * 32, active), local = (32, 1)`, `REQ-019`).
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] weights Contiguous 3D `IQ4_XS` expert weight tensor bytes (`136` B / `256` elems).
/// @param[in] x Input activation buffer (`[active, cols]` indexed by `k / x_group_size`, else `[cols]`).
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] x_group_size Number of consecutive expert slots sharing one input slice.
__kernel void herald_moe_matvec_iq4_xs(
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
    uint blocks_per_row = cols / 256u;
    __global const uchar* row_ptr = weights + (((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 136u);
    __global const float* v = x + (size_t)(k / x_group_size) * (size_t)cols;
    float acc = 0.0f;
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 136u;
        float d = vload_half(0, (__global const half*)blk);
        uint sh = (uint)blk[2u] | ((uint)blk[3u] << 8);
        __global const uchar* sl = blk + 4u;
        __global const uchar* qs = blk + 8u;
#pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            int ls = (int)(((sl[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) | (((sh >> (2u * ib)) & 3u) << 4));
            float dl = d * (float)(ls - 32);
            uchar q = qs[ib * 16u + (l & 15u)];
            uint idx = (l < 16u) ? (uint)(q & 0x0Fu) : (uint)(q >> 4);
            acc = fma(dl * (float)k_iq4_nl_lut[idx], v[b * 256u + ib * 32u + l], acc);
        }
    }
    __local float partial[32];
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 16u; off > 0u; off >>= 1) {
        if (l < off) {
            partial[l] += partial[l + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0u) {
        dst[(size_t)k * (size_t)rows + (size_t)r] = partial[0];
    }
}

/// @brief Fused expert-indexed `Q4_K` SwiGLU projection `silu(gate * x) * (up * x)` (`REQ-019`, `OCL-002`).
/// @details Must be launched as `global = (rows * 32, active), local = (32, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] gate_weights Contiguous 3D `Q4_K` expert gate weights.
/// @param[in] up_weights Contiguous 3D `Q4_K` expert up weights.
/// @param[in] x Shared input activation vector `[cols]` floats.
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] top_k Active experts per token.
__kernel void herald_moe_fused_swiglu_q4_k(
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
        uchar gsc0 = 0u, gm0 = 0u, gsc1 = 0u, gm1 = 0u;
        uchar usc0 = 0u, um0 = 0u, usc1 = 0u, um1 = 0u;
        herald_unpack_scale_min_k4((int)(chunk * 2u), gblk + 4u, &gsc0, &gm0);
        herald_unpack_scale_min_k4((int)(chunk * 2u + 1u), gblk + 4u, &gsc1, &gm1);
        herald_unpack_scale_min_k4((int)(chunk * 2u), ublk + 4u, &usc0, &um0);
        herald_unpack_scale_min_k4((int)(chunk * 2u + 1u), ublk + 4u, &usc1, &um1);
        uint gq4 = *(__global const uint*)(gblk + 16u + chunk * 32u + sub);
        uint uq4 = *(__global const uint*)(ublk + 16u + chunk * 32u + sub);
        __global const float* vlo = x + (size_t)(k / top_k) * (size_t)cols + b * 256u + chunk * 64u + sub;
        __global const float* vhi = vlo + 32u;
        float gd0 = gd * (float)gsc0, gmn0 = gm * (float)gm0;
        float gd1 = gd * (float)gsc1, gmn1 = gm * (float)gm1;
        float ud0 = ud * (float)usc0, umn0 = um * (float)um0;
        float ud1 = ud * (float)usc1, umn1 = um * (float)um1;
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            float vl = vlo[i];
            float vh = vhi[i];
            uint gb = (gq4 >> (i * 8u)) & 0xFFu;
            uint ub = (uq4 >> (i * 8u)) & 0xFFu;
            acc_g = fma(fma(gd0, (float)(gb & 0x0Fu), -gmn0), vl, acc_g);
            acc_g = fma(fma(gd1, (float)(gb >> 4), -gmn1), vh, acc_g);
            acc_u = fma(fma(ud0, (float)(ub & 0x0Fu), -umn0), vl, acc_u);
            acc_u = fma(fma(ud1, (float)(ub >> 4), -umn1), vh, acc_u);
        }
    }
    __local float pg[32];
    __local float pu[32];
    pg[l] = acc_g;
    pu[l] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 16u; off > 0u; off >>= 1) {
        if (l < off) {
            pg[l] += pg[l + off];
            pu[l] += pu[l + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0u) {
        float g = pg[0];
        dst[(size_t)k * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * pu[0];
    }
}

/// @brief Fused expert-indexed `Q5_K` SwiGLU projection `silu(gate * x) * (up * x)` (`REQ-019`, `OCL-002`).
/// @details Must be launched as `global = (rows * 32, active), local = (32, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] gate_weights Contiguous 3D `Q5_K` expert gate weights.
/// @param[in] up_weights Contiguous 3D `Q5_K` expert up weights.
/// @param[in] x Shared input activation vector `[cols]` floats.
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] top_k Active experts per token.
__kernel void herald_moe_fused_swiglu_q5_k(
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
    size_t row_off = ((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 176u;
    __global const uchar* g_ptr = gate_weights + row_off;
    __global const uchar* u_ptr = up_weights + row_off;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    uint sh0 = chunk * 2u;
    uint sh1 = chunk * 2u + 1u;
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* gblk = g_ptr + (size_t)b * 176u;
        __global const uchar* ublk = u_ptr + (size_t)b * 176u;
        float gd = vload_half(0, (__global const half*)gblk);
        float gm = vload_half(1, (__global const half*)gblk);
        float ud = vload_half(0, (__global const half*)ublk);
        float um = vload_half(1, (__global const half*)ublk);
        uchar gsc0 = 0u, gm0 = 0u, gsc1 = 0u, gm1 = 0u;
        uchar usc0 = 0u, um0 = 0u, usc1 = 0u, um1 = 0u;
        herald_unpack_scale_min_k4((int)(chunk * 2u), gblk + 4u, &gsc0, &gm0);
        herald_unpack_scale_min_k4((int)(chunk * 2u + 1u), gblk + 4u, &gsc1, &gm1);
        herald_unpack_scale_min_k4((int)(chunk * 2u), ublk + 4u, &usc0, &um0);
        herald_unpack_scale_min_k4((int)(chunk * 2u + 1u), ublk + 4u, &usc1, &um1);
        uint gqhw = *(__global const uint*)(gblk + 16u + sub);
        uint gqlw = *(__global const uint*)(gblk + 48u + chunk * 32u + sub);
        uint uqhw = *(__global const uint*)(ublk + 16u + sub);
        uint uqlw = *(__global const uint*)(ublk + 48u + chunk * 32u + sub);
        __global const float* vlo = x + (size_t)(k / top_k) * (size_t)cols + b * 256u + chunk * 64u + sub;
        __global const float* vhi = vlo + 32u;
        float gd0 = gd * (float)gsc0, gmn0 = gm * (float)gm0;
        float gd1 = gd * (float)gsc1, gmn1 = gm * (float)gm1;
        float ud0 = ud * (float)usc0, umn0 = um * (float)um0;
        float ud1 = ud * (float)usc1, umn1 = um * (float)um1;
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            float vl = vlo[i];
            float vh = vhi[i];
            uint gbv = (gqlw >> (i * 8u)) & 0xFFu;
            uint ghv = (gqhw >> (i * 8u)) & 0xFFu;
            uint ubv = (uqlw >> (i * 8u)) & 0xFFu;
            uint uhv = (uqhw >> (i * 8u)) & 0xFFu;
            float gq0 = (float)((gbv & 0x0Fu) | (((ghv >> sh0) & 1u) << 4));
            float gq1 = (float)((gbv >> 4) | (((ghv >> sh1) & 1u) << 4));
            float uq0 = (float)((ubv & 0x0Fu) | (((uhv >> sh0) & 1u) << 4));
            float uq1 = (float)((ubv >> 4) | (((uhv >> sh1) & 1u) << 4));
            acc_g = fma(fma(gd0, gq0, -gmn0), vl, acc_g);
            acc_g = fma(fma(gd1, gq1, -gmn1), vh, acc_g);
            acc_u = fma(fma(ud0, uq0, -umn0), vl, acc_u);
            acc_u = fma(fma(ud1, uq1, -umn1), vh, acc_u);
        }
    }
    __local float pg[32];
    __local float pu[32];
    pg[l] = acc_g;
    pu[l] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 16u; off > 0u; off >>= 1) {
        if (l < off) {
            pg[l] += pg[l + off];
            pu[l] += pu[l + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0u) {
        float g = pg[0];
        dst[(size_t)k * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * pu[0];
    }
}

/// @brief Fused expert-indexed `IQ4_XS` SwiGLU projection `silu(gate * x) * (up * x)` (`REQ-019`, `OCL-002`).
/// @details Must be launched as `global = (rows * 32, active), local = (32, 1)`.
/// @param[out] dst Output buffer `[active * rows]` floats.
/// @param[in] gate_weights Contiguous 3D `IQ4_XS` expert gate weights (`136` B / `256` elems).
/// @param[in] up_weights Contiguous 3D `IQ4_XS` expert up weights (`136` B / `256` elems).
/// @param[in] x Shared input activation vector `[cols]` floats.
/// @param[in] expert_ids Device array of `active` expert indices.
/// @param[in] rows Output rows per expert.
/// @param[in] cols Inner dimension per expert (multiple of `256`).
/// @param[in] top_k Active experts per token.
__kernel void herald_moe_fused_swiglu_iq4_xs(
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
    uint blocks_per_row = cols / 256u;
    size_t row_off = ((size_t)e * (size_t)rows + (size_t)r) * (size_t)blocks_per_row * 136u;
    __global const uchar* g_ptr = gate_weights + row_off;
    __global const uchar* u_ptr = up_weights + row_off;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* gblk = g_ptr + (size_t)b * 136u;
        __global const uchar* ublk = u_ptr + (size_t)b * 136u;
        float gd = vload_half(0, (__global const half*)gblk);
        uint gsh = (uint)gblk[2u] | ((uint)gblk[3u] << 8);
        __global const uchar* gsl = gblk + 4u;
        __global const uchar* gqs = gblk + 8u;
        float ud = vload_half(0, (__global const half*)ublk);
        uint ush = (uint)ublk[2u] | ((uint)ublk[3u] << 8);
        __global const uchar* usl = ublk + 4u;
        __global const uchar* uqs = ublk + 8u;
#pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            float xv = x[(size_t)(k / top_k) * (size_t)cols + b * 256u + ib * 32u + l];
            int gls = (int)(((gsl[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) | (((gsh >> (2u * ib)) & 3u) << 4));
            float gdl = gd * (float)(gls - 32);
            uchar gq = gqs[ib * 16u + (l & 15u)];
            uint gidx = (l < 16u) ? (uint)(gq & 0x0Fu) : (uint)(gq >> 4);
            acc_g = fma(gdl * (float)k_iq4_nl_lut[gidx], xv, acc_g);

            int uls = (int)(((usl[ib >> 1] >> (4u * (ib & 1u))) & 0x0Fu) | (((ush >> (2u * ib)) & 3u) << 4));
            float udl = ud * (float)(uls - 32);
            uchar uq = uqs[ib * 16u + (l & 15u)];
            uint uidx = (l < 16u) ? (uint)(uq & 0x0Fu) : (uint)(uq >> 4);
            acc_u = fma(udl * (float)k_iq4_nl_lut[uidx], xv, acc_u);
        }
    }
    __local float pg[32];
    __local float pu[32];
    pg[l] = acc_g;
    pu[l] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 16u; off > 0u; off >>= 1) {
        if (l < off) {
            pg[l] += pg[l + off];
            pu[l] += pu[l + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0u) {
        float g = pg[0];
        dst[(size_t)k * (size_t)rows + (size_t)r] = (g / (1.0f + exp(-g))) * pu[0];
    }
}
