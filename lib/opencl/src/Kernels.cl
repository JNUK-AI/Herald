/// @file
/// @brief Portable OpenCL C 1.2 kernel library implementing all 46 Herald GPU compute kernels.
/// @details Implements the device-side primitives backing `OpenCL::OpenCLBackend` under `REQ-007`,
///          `REQ-008`, `REQ-009`, `REQ-010`, `REQ-011`, and library requirement `OCL-002`.
///          Uses strictly **OpenCL C 1.2** core C99 features — no vendor extensions, no `cl_khr_fp16`
///          pragma, no subgroups, and every `__local` array declared at outermost kernel scope — so
///          all kernels compile cleanly across AMD `gfx1200`, Polaris, NVIDIA Kepler, and NVIDIA Maxwell.
///          Quantized weight kernels follow the `GGUF v3` super-block layouts (`Q4_K`, `Q5_K`, `Q6_K`,
///          256 elements per super-block) and `vload_half` (`OpenCL C 1.2 §6.12.7`). Sequence-mixing
///          kernels implement the `Qwen3.5-4B` hybrid Gated DeltaNet + grouped-query attention (GQA)
///          architecture, including Split-K FlashDecoding for long-context decode.

// ============================================================================
// Section 0: Shared Quantization Helpers
// ============================================================================

/// @brief Unpacks one 6-bit scale and one 6-bit minimum from a `GGUF v3` `Q4_K`/`Q5_K` super-block.
/// @details `Q4_K` and `Q5_K` pack 8 pairs of 6-bit unsigned `(scale, min)` values into 12 bytes
///          (`scales[0..11]`): indices `0..3` store their 6-bit values directly in the low 6 bits of
///          `scales[index]` and `scales[index + 4]`, while indices `4..7` split their low 4 bits into
///          `scales[index + 4]` (low/high nibble) and their upper 2 bits into the top 2 bits of
///          `scales[index - 4]` and `scales[index]`. Cited by `REQ-009` and `OCL-002`.
/// @param[in] index Sub-block index in `[0, 7]`.
/// @param[in] scales Pointer to the 12-byte packed scale/min field at super-block byte offset `4`.
/// @param[out] scale_out Unpacked 6-bit scale value in `[0, 63]`.
/// @param[out] min_out Unpacked 6-bit minimum value in `[0, 63]`.
static inline void herald_unpack_scale_min_k4(int index, __global const uchar* scales, uchar* scale_out, uchar* min_out)
{
    if (index < 4) {
        *scale_out = (uchar)(scales[index] & 63u);
        *min_out = (uchar)(scales[index + 4] & 63u);
    } else {
        // Indices 4..7 combine 4 low bits from bytes 8..11 with 2 high bits tucked into bytes 0..7.
        *scale_out = (uchar)((scales[index + 4] & 0x0Fu) | ((scales[index - 4] >> 6) << 4));
        *min_out = (uchar)((scales[index + 4] >> 4) | ((scales[index] >> 6) << 4));
    }
}

// ============================================================================
// Section 1: Elementwise & Normalization Decode Primitives
// ============================================================================

/// @brief Computes elementwise addition `dst[i] = a[i] + b[i]` (`REQ-008`, `OCL-002`).
/// @details Dispatched as a 1D NDRange with `global_work_size >= count` and driver-chosen local size.
///          Out-of-range work-items exit immediately via the bounds guard.
/// @param[out] dst Output buffer of length `count` floats.
/// @param[in] a First input buffer of length `count` floats.
/// @param[in] b Second input buffer of length `count` floats.
/// @param[in] count Number of float elements to add.
__kernel void herald_add(
    __global float* dst,
    __global const float* a,
    __global const float* b,
    uint count)
{
    uint i = (uint)get_global_id(0);
    if (i < count) {
        dst[i] = a[i] + b[i];
    }
}

/// @brief Applies weighted RMS normalization across a single vector (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details Computes `dst[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i]`. Must be launched as a
///          single workgroup of `256` work-items (`global=256, local=256`). Uses 256-float LDS
///          (`shared[256]`) and a power-of-two tree reduction (`offset = 128..1`).
/// @param[out] dst Output buffer of length `count` floats (may alias `x`).
/// @param[in] x Input activation vector of length `count` floats.
/// @param[in] weight Per-element scale vector of length `count` floats.
/// @param[in] count Vector dimension (number of floats).
/// @param[in] eps Small positive epsilon preventing division by zero.
__kernel void herald_rms_norm(
    __global float* dst,
    __global const float* x,
    __global const float* weight,
    uint count,
    float eps)
{
    uint lid = (uint)get_local_id(0);
    // Outermost-scope LDS required by OpenCL C 1.2 for portable compilation.
    __local float shared[256];

    float sum_sq = 0.0f;
    for (uint i = lid; i < count; i += 256u) {
        float v = x[i];
        sum_sq = fma(v, v, sum_sq);
    }
    shared[lid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 128u; offset > 0u; offset >>= 1) {
        if (lid < offset) {
            shared[lid] += shared[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // shared[0] holds the total sum of squares across all 256 lanes after the final barrier.
    float inv_rms = 1.0f / sqrt(shared[0] / (float)count + eps);
    for (uint i = lid; i < count; i += 256u) {
        dst[i] = x[i] * inv_rms * weight[i];
    }
}

/// @brief Computes SwiGLU elementwise activation `dst[i] = silu(gate[i]) * up[i]` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details Dispatched as a 1D NDRange with `global_work_size >= count` and driver-chosen local size.
///          Uses `silu(g) = g / (1 + exp(-g))`.
/// @param[out] dst Output buffer of length `count` floats.
/// @param[in] gate Gate projection buffer of length `count` floats.
/// @param[in] up Up projection buffer of length `count` floats.
/// @param[in] count Number of float elements to process.
__kernel void herald_silu_mul(
    __global float* dst,
    __global const float* gate,
    __global const float* up,
    uint count)
{
    uint i = (uint)get_global_id(0);
    if (i < count) {
        float g = gate[i];
        float silu = g / (1.0f + exp(-g));
        dst[i] = silu * up[i];
    }
}

/// @brief Computes numerically stable softmax over a single vector (`REQ-008`, `OCL-002`).
/// @details Uses two-pass max-shifted exponentiation: first finds `max(x)` via a 64-lane tree
///          reduction, then writes `exp(x[i] - max_val)`, reduces the sum, and scales by `1 / sum`.
///          Must be launched as `global=64, local=64`.
/// @param[out] dst Output probability vector of length `count` floats (may alias `x`).
/// @param[in] x Input logit vector of length `count` floats.
/// @param[in] count Number of elements in the vector.
__kernel void herald_softmax(
    __global float* dst,
    __global const float* x,
    uint count)
{
    uint lid = (uint)get_local_id(0);
    __local float shared[64];

    float local_max = -FLT_MAX;
    for (uint i = lid; i < count; i += 64u) {
        float v = x[i];
        if (v > local_max) {
            local_max = v;
        }
    }
    shared[lid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 32u; offset > 0u; offset >>= 1) {
        if (lid < offset) {
            float other = shared[lid + offset];
            if (other > shared[lid]) {
                shared[lid] = other;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float max_val = shared[0];
    // Prevent slower lanes from reading shared[0] after faster lanes overwrite it with partial sums.
    barrier(CLK_LOCAL_MEM_FENCE);

    float local_sum = 0.0f;
    for (uint i = lid; i < count; i += 64u) {
        float e = exp(x[i] - max_val);
        dst[i] = e;
        local_sum += e;
    }
    shared[lid] = local_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 32u; offset > 0u; offset >>= 1) {
        if (lid < offset) {
            shared[lid] += shared[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv_sum = 1.0f / shared[0];
    for (uint i = lid; i < count; i += 64u) {
        dst[i] *= inv_sum;
    }
}

/// @brief Applies partial Rotary Position Embedding (RoPE) for a single token (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details Uses half-split NeoX pairing `(idx, idx + rotary_dim / 2)` for dimensions in
///          `[0, rotary_dim)` and copies `[rotary_dim, head_dim)` unchanged (`Qwen3.5-4B` partial RoPE).
///          Dispatched as a 1D NDRange of `num_heads * (head_dim - rotary_dim / 2)` work-items.
/// @param[out] dst Output tensor of shape `[num_heads, head_dim]` floats.
/// @param[in] src Input tensor of shape `[num_heads, head_dim]` floats.
/// @param[in] num_heads Number of attention heads.
/// @param[in] head_dim Elements per head.
/// @param[in] rotary_dim Even number of rotated elements per head (`<= head_dim`).
/// @param[in] position Zero-based token sequence position.
/// @param[in] theta_base RoPE frequency base (e.g., `10000000.0f` for Qwen3.5).
__kernel void herald_rope(
    __global float* dst,
    __global const float* src,
    uint num_heads,
    uint head_dim,
    uint rotary_dim,
    uint position,
    float theta_base)
{
    uint gid = (uint)get_global_id(0);
    uint half_rot = rotary_dim / 2u;
    uint stride = head_dim - half_rot;
    uint total = num_heads * stride;
    if (gid >= total) {
        return;
    }
    uint h = gid / stride;
    uint idx = gid % stride;
    uint head_offset = h * head_dim;
    if (idx < half_rot) {
        float exp_val = (float)(2u * idx) / (float)rotary_dim;
        float angle = (float)position / pow(theta_base, exp_val);
        float cos_a = cos(angle);
        float sin_a = sin(angle);
        float x0 = src[head_offset + idx];
        float x1 = src[head_offset + half_rot + idx];
        dst[head_offset + idx] = x0 * cos_a - x1 * sin_a;
        dst[head_offset + half_rot + idx] = x0 * sin_a + x1 * cos_a;
    } else {
        // Non-rotary tail dimensions pass through untouched.
        uint d = rotary_dim + (idx - half_rot);
        dst[head_offset + d] = src[head_offset + d];
    }
}

/// @brief De-interleaves paired `[first_g, second_g]` groups into two contiguous buffers (`REQ-009`, `OCL-002`).
/// @details Splits `src` of layout `[num_groups, 2, half_width]` into `first_out` and `second_out`
///          each of shape `[num_groups, half_width]`. Used to separate Qwen3.5 query/gate projections.
///          Dispatched as a 1D NDRange of `num_groups * half_width` work-items.
/// @param[out] first_out First half output buffer of length `num_groups * half_width` floats.
/// @param[out] second_out Second half output buffer of length `num_groups * half_width` floats.
/// @param[in] src Interleaved input buffer of length `num_groups * 2 * half_width` floats.
/// @param[in] num_groups Number of interleaved groups (typically `num_q_heads`).
/// @param[in] half_width Number of floats per half-group (typically `head_dim`).
__kernel void herald_split_interleaved(
    __global float* first_out,
    __global float* second_out,
    __global const float* src,
    uint num_groups,
    uint half_width)
{
    uint gid = (uint)get_global_id(0);
    uint total = num_groups * half_width;
    if (gid >= total) {
        return;
    }
    uint g = gid / half_width;
    uint i = gid % half_width;
    uint src_base = (2u * g) * half_width;
    first_out[gid] = src[src_base + i];
    second_out[gid] = src[src_base + half_width + i];
}

/// @brief Applies per-head RMS normalization sharing one weight vector across heads (`REQ-009`, `OCL-002`).
/// @details Used for Qwen3.5 Q/K head norms before RoPE. Must be launched as `global = num_heads * 64, local = 64`
///          (one 64-lane workgroup per head). Uses `shared[64]` LDS for the sum-of-squares reduction.
/// @param[out] dst Output buffer of shape `[num_heads, head_dim]` floats (may alias `src`).
/// @param[in] src Input buffer of shape `[num_heads, head_dim]` floats.
/// @param[in] weight Shared per-dimension scale vector of length `head_dim` floats.
/// @param[in] num_heads Number of attention heads.
/// @param[in] head_dim Elements per head.
/// @param[in] eps Small positive epsilon preventing division by zero.
__kernel void herald_head_rms_norm(
    __global float* dst,
    __global const float* src,
    __global const float* weight,
    uint num_heads,
    uint head_dim,
    float eps)
{
    uint h = (uint)get_group_id(0);
    if (h >= num_heads) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint base = h * head_dim;
    __local float shared[64];

    float sum_sq = 0.0f;
    for (uint i = lid; i < head_dim; i += 64u) {
        float v = src[base + i];
        sum_sq += v * v;
    }
    shared[lid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 32u; offset > 0u; offset >>= 1) {
        if (lid < offset) {
            shared[lid] += shared[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv_rms = 1.0f / sqrt(shared[0] / (float)head_dim + eps);
    for (uint i = lid; i < head_dim; i += 64u) {
        dst[base + i] = src[base + i] * inv_rms * weight[i];
    }
}

/// @brief Applies elementwise sigmoid gating `dst[i] = a[i] * sigmoid(gate[i])` (`REQ-009`, `OCL-002`).
/// @details Used to gate Qwen3.5 full-attention outputs before the output projection. Dispatched as
///          a 1D NDRange with `global_work_size >= count`.
/// @param[out] dst Output buffer of length `count` floats (may alias `a`).
/// @param[in] a Input activation buffer of length `count` floats.
/// @param[in] gate Pre-sigmoid gate buffer of length `count` floats.
/// @param[in] count Number of float elements to gate.
__kernel void herald_sigmoid_mul(
    __global float* dst,
    __global const float* a,
    __global const float* gate,
    uint count)
{
    uint i = (uint)get_global_id(0);
    if (i < count) {
        float sig = 1.0f / (1.0f + exp(-gate[i]));
        dst[i] = a[i] * sig;
    }
}

/// @brief Appends one token's K and V vectors into the KV cache at `position` (`REQ-009`, `OCL-002`).
/// @details Writes `k_src[0..kv_dim)` and `v_src[0..kv_dim)` into row `position` of the token-major
///          caches `[max_seq, kv_dim]`. Dispatched as a 1D NDRange of `kv_dim` work-items.
/// @param[out] k_cache Token-major key cache buffer `[max_seq, kv_dim]`.
/// @param[out] v_cache Token-major value cache buffer `[max_seq, kv_dim]`.
/// @param[in] k_src Current token key vector of length `kv_dim` floats.
/// @param[in] v_src Current token value vector of length `kv_dim` floats.
/// @param[in] position Zero-based slot index to populate in the KV cache.
/// @param[in] kv_dim Total key/value dimension (`num_kv_heads * head_dim`).
__kernel void herald_kv_cache_append(
    __global float* k_cache,
    __global float* v_cache,
    __global const float* k_src,
    __global const float* v_src,
    uint position,
    uint kv_dim)
{
    uint i = (uint)get_global_id(0);
    if (i < kv_dim) {
        size_t offset = (size_t)position * (size_t)kv_dim + (size_t)i;
        k_cache[offset] = k_src[i];
        v_cache[offset] = v_src[i];
    }
}

/// @brief Executes one step of depthwise causal 1D convolution followed by SiLU (`REQ-009`, `OCL-002`).
/// @details Advances the sliding `conv_state` window of width `kernel_size - 1` per channel, computes
///          the causal dot product against `weights[c, 0..kernel_size)`, and emits `silu(acc)`.
///          Dispatched as a 1D NDRange of `conv_dim` work-items (one work-item per channel).
/// @param[out] out Output vector of length `conv_dim` floats.
/// @param[in,out] conv_state Per-channel ring/shift buffer of shape `[conv_dim, kernel_size - 1]`.
/// @param[in] input Current token input vector of length `conv_dim` floats.
/// @param[in] weights Depthwise convolution weights of shape `[conv_dim, kernel_size]`.
/// @param[in] conv_dim Number of independent convolution channels.
/// @param[in] kernel_size Convolution kernel width (`>= 2`; typically `4` for Qwen3.5).
__kernel void herald_causal_conv1d_silu(
    __global float* out,
    __global float* conv_state,
    __global const float* input,
    __global const float* weights,
    uint conv_dim,
    uint kernel_size)
{
    uint c = (uint)get_global_id(0);
    if (c >= conv_dim) {
        return;
    }
    uint state_width = kernel_size - 1u;
    size_t s_base = (size_t)c * (size_t)state_width;
    size_t w_base = (size_t)c * (size_t)kernel_size;
    float x = input[c];

    float acc = 0.0f;
    for (uint k = 0u; k < state_width; ++k) {
        acc += conv_state[s_base + k] * weights[w_base + k];
    }
    acc += x * weights[w_base + state_width];

    // Shift history left by one slot and append current sample as the newest tap.
    for (uint k = 0u; k + 1u < state_width; ++k) {
        conv_state[s_base + k] = conv_state[s_base + k + 1u];
    }
    conv_state[s_base + state_width - 1u] = x;

    out[c] = acc / (1.0f + exp(-acc));
}

/// @brief Prepares normalized Q/K, raw V, decay, and beta parameters for Gated DeltaNet (`REQ-009`, `OCL-002`).
/// @details Maps value heads to key heads cyclically (`kh = vh % num_k_heads`, matching Qwen3.5's
///          `llama.cpp`/GGUF tiling), L2-normalizes Q (scaled by `1 / sqrt(state_dim)`) and K with
///          `eps` stability, computes `decay = exp(ssm_a[vh] * softplus(alpha_raw[vh] + dt_bias[vh]))`,
///          and computes `beta = sigmoid(beta_raw[vh])`. Must be launched as `global = num_v_heads * 64, local = 64`.
/// @param[out] q_out Normalized, scaled query vectors of shape `[num_v_heads, state_dim]`.
/// @param[out] k_out Normalized key vectors of shape `[num_v_heads, state_dim]`.
/// @param[out] v_out Value vectors copied per head of shape `[num_v_heads, state_dim]`.
/// @param[out] decay_out Per-head multiplicative state decay factor of length `num_v_heads`.
/// @param[out] beta_out Per-head delta-rule learning rate of length `num_v_heads`.
/// @param[in] conv_qkv Concatenated `[Q, K, V]` output of causal conv1d (`2 * num_k_heads * state_dim + num_v_heads * state_dim`).
/// @param[in] alpha_raw Raw per-head alpha projection of length `num_v_heads`.
/// @param[in] beta_raw Raw per-head beta projection of length `num_v_heads`.
/// @param[in] dt_bias Learned per-head softplus bias of length `num_v_heads`.
/// @param[in] ssm_a Learned per-head negative log-decay multiplier of length `num_v_heads`.
/// @param[in] num_k_heads Number of key/query heads before cyclic tiling.
/// @param[in] num_v_heads Number of value/state heads.
/// @param[in] state_dim Vector dimension per head (`S`).
/// @param[in] eps Small positive epsilon inside L2-norm square root.
__kernel void herald_deltanet_prepare(
    __global float* q_out,
    __global float* k_out,
    __global float* v_out,
    __global float* decay_out,
    __global float* beta_out,
    __global const float* conv_qkv,
    __global const float* alpha_raw,
    __global const float* beta_raw,
    __global const float* dt_bias,
    __global const float* ssm_a,
    uint num_k_heads,
    uint num_v_heads,
    uint state_dim,
    float eps)
{
    uint vh = (uint)get_group_id(0);
    if (vh >= num_v_heads) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    // Cyclic Q/K head mapping matches Qwen3.5 GGUF layout (num_v_heads is a multiple of num_k_heads).
    uint kh = vh % num_k_heads;
    uint k_total = num_k_heads * state_dim;
    uint q_src_base = kh * state_dim;
    uint k_src_base = k_total + kh * state_dim;
    uint v_src_base = 2u * k_total + vh * state_dim;
    uint dst_base = vh * state_dim;

    __local float shared_q[64];
    __local float shared_k[64];

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (uint d = lid; d < state_dim; d += 64u) {
        float qv = conv_qkv[q_src_base + d];
        float kv = conv_qkv[k_src_base + d];
        q_sq += qv * qv;
        k_sq += kv * kv;
    }
    shared_q[lid] = q_sq;
    shared_k[lid] = k_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 32u; offset > 0u; offset >>= 1) {
        if (lid < offset) {
            shared_q[lid] += shared_q[lid + offset];
            shared_k[lid] += shared_k[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float q_scale = 1.0f / sqrt((float)state_dim);
    float q_inv = q_scale / sqrt(shared_q[0] + eps);
    float k_inv = 1.0f / sqrt(shared_k[0] + eps);

    for (uint d = lid; d < state_dim; d += 64u) {
        q_out[dst_base + d] = conv_qkv[q_src_base + d] * q_inv;
        k_out[dst_base + d] = conv_qkv[k_src_base + d] * k_inv;
        v_out[dst_base + d] = conv_qkv[v_src_base + d];
    }

    if (lid == 0u) {
        float x = alpha_raw[vh] + dt_bias[vh];
        // Clamp softplus linearly above 20.0f to avoid exp(x) overflow while keeping error < 2e-9.
        float softplus = (x > 20.0f) ? x : log1p(exp(x));
        decay_out[vh] = exp(ssm_a[vh] * softplus);
        beta_out[vh] = 1.0f / (1.0f + exp(-beta_raw[vh]));
    }
}

/// @brief Applies per-head RMSNorm fused with SiLU gating (`REQ-009`, `OCL-002`).
/// @details Computes `dst = rms_norm(src, weight, eps) * silu(gate)` per head in a single pass.
///          Must be launched as `global = num_heads * 64, local = 64`.
/// @param[out] dst Output tensor of shape `[num_heads, head_dim]` floats.
/// @param[in] src Input tensor of shape `[num_heads, head_dim]` floats.
/// @param[in] weight Shared per-dimension scale vector of length `head_dim` floats.
/// @param[in] gate Pre-SiLU gate tensor of shape `[num_heads, head_dim]` floats.
/// @param[in] num_heads Number of heads.
/// @param[in] head_dim Elements per head.
/// @param[in] eps Small positive epsilon preventing division by zero.
__kernel void herald_gated_rms_norm_silu(
    __global float* dst,
    __global const float* src,
    __global const float* weight,
    __global const float* gate,
    uint num_heads,
    uint head_dim,
    float eps)
{
    uint h = (uint)get_group_id(0);
    if (h >= num_heads) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint base = h * head_dim;
    __local float shared[64];

    float sum_sq = 0.0f;
    for (uint i = lid; i < head_dim; i += 64u) {
        float v = src[base + i];
        sum_sq += v * v;
    }
    shared[lid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 32u; offset > 0u; offset >>= 1) {
        if (lid < offset) {
            shared[lid] += shared[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv_rms = 1.0f / sqrt(shared[0] / (float)head_dim + eps);
    for (uint i = lid; i < head_dim; i += 64u) {
        float g = gate[base + i];
        float silu_g = g / (1.0f + exp(-g));
        dst[base + i] = src[base + i] * inv_rms * weight[i] * silu_g;
    }
}

/// @brief Fuses in-place residual add `x += residual` with RMSNorm into `norm_out` (`REQ-008`, `REQ-009`, `OCL-002`).
/// @details Eliminates one global memory round-trip between Transformer residual additions and the
///          subsequent layer norm. Must be launched as `global = 256, local = 256`.
/// @param[out] norm_out Normalized output vector of length `count` floats.
/// @param[in,out] x Running residual stream updated in-place to `x + residual`.
/// @param[in] residual Branch output vector of length `count` floats to accumulate.
/// @param[in] weight Per-element RMSNorm scale vector of length `count` floats.
/// @param[in] count Hidden dimension length.
/// @param[in] eps Small positive epsilon preventing division by zero.
__kernel void herald_add_rms_norm(
    __global float* norm_out,
    __global float* x,
    __global const float* residual,
    __global const float* weight,
    uint count,
    float eps)
{
    uint lid = (uint)get_local_id(0);
    __local float shared[256];

    float sum_sq = 0.0f;
    for (uint i = lid; i < count; i += 256u) {
        float v = x[i] + residual[i];
        x[i] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    shared[lid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 128u; offset > 0u; offset >>= 1) {
        if (lid < offset) {
            shared[lid] += shared[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv_rms = 1.0f / sqrt(shared[0] / (float)count + eps);
    for (uint i = lid; i < count; i += 256u) {
        norm_out[i] = x[i] * inv_rms * weight[i];
    }
}

// ============================================================================
// Section 2: Decode GEMV & Fused MLP Primitives
// ============================================================================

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
// ============================================================================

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
// ============================================================================

/// @brief Stage 1 of two-stage deterministic argmax reduction over vocabulary logits (`REQ-009`, `OCL-002`).
/// @details Uses a grid-stride scan per 256-lane workgroup (`local = 256`, up to `64` groups).
///          Ties break deterministically toward the **lowest** token index so greedy decoding matches
///          the CPU oracle verbatim.
/// @param[out] out_vals Per-workgroup maximum logit values (`num_groups` floats).
/// @param[out] out_ids Per-workgroup winning token indices (`num_groups` uints).
/// @param[in] x Input logit vector of length `count` floats.
/// @param[in] count Number of logits (vocabulary size).
__kernel void herald_argmax_stage1(
    __global float* out_vals,
    __global uint* out_ids,
    __global const float* x,
    uint count)
{
    uint gid = (uint)get_group_id(0);
    uint lid = (uint)get_local_id(0);
    uint stride = (uint)get_num_groups(0) * 256u;
    float best_v = -FLT_MAX;
    uint best_i = 0u;
    for (uint i = gid * 256u + lid; i < count; i += stride) {
        float v = x[i];
        // Deterministic lowest-index tie-break matches CPU greedy sampling.
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    __local float sv[256];
    __local uint si[256];
    sv[lid] = best_v;
    si[lid] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint o = 128u; o > 0u; o >>= 1) {
        if (lid < o) {
            if (sv[lid + o] > sv[lid] || (sv[lid + o] == sv[lid] && si[lid + o] < si[lid])) {
                sv[lid] = sv[lid + o];
                si[lid] = si[lid + o];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        out_vals[gid] = sv[0];
        out_ids[gid] = si[0];
    }
}

/// @brief Stage 2 final single-workgroup reduction for on-device argmax (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = 64, local = 64` with `stage1_count <= 64`. Preserves
///          lowest-index deterministic tie-breaking across all stage-1 winners.
/// @param[out] out_val Single-element buffer receiving the global maximum logit.
/// @param[out] out_idx Single-element buffer receiving the winning token index.
/// @param[in] stage1_vals Per-workgroup maximum values from `herald_argmax_stage1`.
/// @param[in] stage1_ids Per-workgroup winning indices from `herald_argmax_stage1`.
/// @param[in] stage1_count Number of valid entries in `stage1_vals`/`stage1_ids` (`<= 64`).
__kernel void herald_argmax_stage2(
    __global float* out_val,
    __global uint* out_idx,
    __global const float* stage1_vals,
    __global const uint* stage1_ids,
    uint stage1_count)
{
    uint lid = (uint)get_local_id(0);
    __local float sv[64];
    __local uint si[64];
    float v = (lid < stage1_count) ? stage1_vals[lid] : -FLT_MAX;
    uint idx = (lid < stage1_count) ? stage1_ids[lid] : 0u;
    sv[lid] = v;
    si[lid] = idx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint o = 32u; o > 0u; o >>= 1) {
        if (lid < o) {
            if (sv[lid + o] > sv[lid] || (sv[lid + o] == sv[lid] && si[lid + o] < si[lid])) {
                sv[lid] = sv[lid + o];
                si[lid] = si[lid + o];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        out_val[0] = sv[0];
        out_idx[0] = si[0];
    }
}

/// @brief Compacts logits within `margin` of the global maximum for host-side sampling (`REQ-009`, `OCL-002`).
/// @details Uses OpenCL C 1.2 `atomic_inc` (`§6.12.11`) to append `(value, token_id)` pairs into a
///          small host-read buffer, avoiding a full-vocab PCIe readback during nucleus/top-K sampling.
///          Caller must zero-initialize `out_count` before dispatch. Dispatched as 1D `count` work-items.
/// @param[out] out_vals Compacted candidate logit buffer of capacity `max_out`.
/// @param[out] out_ids Compacted candidate token ID buffer of capacity `max_out`.
/// @param[in,out] out_count Atomic counter tracking total qualifying candidates (may exceed `max_out`).
/// @param[in] x Full logit vector of length `count` floats.
/// @param[in] max_val_buf Single-element buffer holding `max(x)` from `herald_argmax_stage2`.
/// @param[in] count Number of logits (vocabulary size).
/// @param[in] margin Non-negative window below `max(x)` to retain.
/// @param[in] max_out Maximum number of entries written to `out_vals`/`out_ids`.
__kernel void herald_filter_logits_above(
    __global float* out_vals,
    __global uint* out_ids,
    __global uint* out_count,
    __global const float* x,
    __global const float* max_val_buf,
    uint count,
    float margin,
    uint max_out)
{
    uint i = (uint)get_global_id(0);
    if (i >= count) {
        return;
    }
    float thresh = max_val_buf[0] - margin;
    float v = x[i];
    if (v >= thresh) {
        // OpenCL C 1.2 §6.12.11 atomic_inc: bounds-guard writes while letting host detect overflow via out_count.
        uint slot = atomic_inc(out_count);
        if (slot < max_out) {
            out_vals[slot] = v;
            out_ids[slot] = i;
        }
    }
}

/// @brief Copies a contiguous float slice from `src[src_offset..src_offset+count)` into `dst` (`REQ-009`, `OCL-002`).
/// @details Used to extract the final token's hidden state from a batched prefill tensor without
///          host synchronization. Dispatched as a 1D NDRange of `count` work-items.
/// @param[out] dst Destination buffer of length `count` floats.
/// @param[in] src Source buffer containing at least `src_offset + count` floats.
/// @param[in] src_offset Starting float element offset within `src`.
/// @param[in] count Number of float elements to copy.
__kernel void herald_copy_float_slice(
    __global float* dst,
    __global const float* src,
    uint src_offset,
    uint count)
{
    uint i = (uint)get_global_id(0);
    if (i < count) {
        dst[i] = src[(size_t)src_offset + (size_t)i];
    }
}

// ============================================================================
// Section 5: Decode Sequence Mixing & Split-K FlashDecoding
// ============================================================================

/// @brief Executes one recurrent Gated DeltaNet decode step per head (`REQ-009`, `OCL-002`).
/// @details Updates `state[h]` in-place (`S <- g*S + beta*(v - (g*S)^T k) * k^T`) and writes
///          `out[h] = S^T q`. Must be launched as `global = num_heads * 128, local = 128`.
///          Uses three paths: specialized `head_dim == 128` LDS path (1 lane per column), generic
///          `head_dim <= 256` LDS-cached path, and a global-memory fallback for `head_dim > 256`.
/// @param[out] out Output tensor of shape `[num_heads, head_dim]` floats.
/// @param[in,out] state Recurrent state tensor of shape `[num_heads, head_dim, head_dim]` floats.
/// @param[in] q Query vectors of shape `[num_heads, head_dim]` floats.
/// @param[in] k Key vectors of shape `[num_heads, head_dim]` floats.
/// @param[in] v Value vectors of shape `[num_heads, head_dim]` floats.
/// @param[in] decay Per-head multiplicative decay scalar `g` of length `num_heads`.
/// @param[in] beta Per-head delta-rule learning rate scalar of length `num_heads`.
/// @param[in] num_heads Number of value/state heads.
/// @param[in] head_dim Square state matrix dimension per head (`S`).
__kernel void herald_gated_deltanet_step(
    __global float* out,
    __global float* state,
    __global const float* q,
    __global const float* k,
    __global const float* v,
    __global const float* decay,
    __global const float* beta,
    uint num_heads,
    uint head_dim)
{
    uint h = (uint)get_group_id(0);
    if (h >= num_heads) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    float g = decay[h];
    float b = beta[h];
    uint vec_base = h * head_dim;
    uint s_base = h * head_dim * head_dim;

    __local float k_loc[256];
    __local float q_loc[256];

    if (head_dim == 128u) {
        // Cache k and q once in LDS so all 128 column lanes broadcast them without redundant global reads.
        k_loc[lid] = k[vec_base + lid];
        q_loc[lid] = q[vec_base + lid];
        barrier(CLK_LOCAL_MEM_FENCE);

        float pred = 0.0f;
        for (uint i = 0u; i < 128u; ++i) {
            pred = fma(state[s_base + i * 128u + lid] * g, k_loc[i], pred);
        }
        float b_err = b * (v[vec_base + lid] - pred);
        float acc = 0.0f;
        for (uint i = 0u; i < 128u; ++i) {
            uint s_idx = s_base + i * 128u + lid;
            float s_new = fma(state[s_idx], g, b_err * k_loc[i]);
            state[s_idx] = s_new;
            acc = fma(s_new, q_loc[i], acc);
        }
        out[vec_base + lid] = acc;
        return;
    }

    if (head_dim <= 256u) {
        for (uint i = lid; i < head_dim; i += 128u) {
            k_loc[i] = k[vec_base + i];
            q_loc[i] = q[vec_base + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint j = lid; j < head_dim; j += 128u) {
            float pred = 0.0f;
            for (uint i = 0u; i < head_dim; ++i) {
                pred = fma(state[s_base + i * head_dim + j] * g, k_loc[i], pred);
            }
            float b_err = b * (v[vec_base + j] - pred);
            float acc = 0.0f;
            for (uint i = 0u; i < head_dim; ++i) {
                uint s_idx = s_base + i * head_dim + j;
                float s_new = fma(state[s_idx], g, b_err * k_loc[i]);
                state[s_idx] = s_new;
                acc = fma(s_new, q_loc[i], acc);
            }
            out[vec_base + j] = acc;
        }
        return;
    }

    // Fallback for head_dim > 256 reading k/q from global memory.
    for (uint j = lid; j < head_dim; j += 128u) {
        float pred = 0.0f;
        for (uint i = 0u; i < head_dim; ++i) {
            pred = fma(state[s_base + i * head_dim + j] * g, k[vec_base + i], pred);
        }
        float b_err = b * (v[vec_base + j] - pred);
        float acc = 0.0f;
        for (uint i = 0u; i < head_dim; ++i) {
            uint s_idx = s_base + i * head_dim + j;
            float s_new = fma(state[s_idx], g, b_err * k[vec_base + i]);
            state[s_idx] = s_new;
            acc = fma(s_new, q[vec_base + i], acc);
        }
        out[vec_base + j] = acc;
    }
}

/// @brief Computes single-token grouped-query attention (GQA) via online softmax (`REQ-009`, `OCL-002`).
/// @details One 64-lane workgroup handles one query head (`global = num_q_heads * 64, local = 64`).
///          Maintains running `(max, denom, acc)` in a single pass over `t = 0..seq_len-1` without
///          materializing attention score buffers. Uses a specialized `float4` register-resident
///          path when `head_dim == 256` (1 `float4` per lane across 64 lanes), a tiled register path
///          for `head_dim <= 512`, and a global-memory fallback for `head_dim > 512`.
/// @param[out] out Output tensor of shape `[num_q_heads, head_dim]` floats.
/// @param[in] q Query tensor of shape `[num_q_heads, head_dim]` floats.
/// @param[in] k_cache Token-major key cache `[max_seq, num_kv_heads, head_dim]`.
/// @param[in] v_cache Token-major value cache `[max_seq, num_kv_heads, head_dim]`.
/// @param[in] num_q_heads Number of query heads.
/// @param[in] num_kv_heads Number of key/value heads (divides `num_q_heads`).
/// @param[in] head_dim Dimension of each attention head.
/// @param[in] seq_len Number of cached tokens to attend over (`>= 1`).
/// @param[in] scale Attention scaling factor (typically `1 / sqrt(head_dim)`).
__kernel void herald_gqa_attention(
    __global float* out,
    __global const float* q,
    __global const float* k_cache,
    __global const float* v_cache,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    uint seq_len,
    float scale)
{
    uint qh = (uint)get_group_id(0);
    if (qh >= num_q_heads) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint group_size = num_q_heads / num_kv_heads;
    uint kvh = qh / group_size;
    uint q_base = qh * head_dim;

    __local float shared_dot[64];

    if (head_dim == 256u) {
        __global const float4* q4 = (__global const float4*)q;
        __global const float4* k4 = (__global const float4*)k_cache;
        __global const float4* v4 = (__global const float4*)v_cache;
        uint q4_base = q_base >> 2;
        uint stride4 = (num_kv_heads * 256u) >> 2;
        uint kvh_off4 = (kvh * 256u) >> 2;

        // 64 lanes * float4 == 256 elements: entire Q and output accumulator stay in registers.
        float4 q_reg = q4[q4_base + lid];
        float4 acc_reg = (float4)(0.0f);
        float running_max = -FLT_MAX;
        float running_denom = 0.0f;

        for (uint t = 0u; t < seq_len; ++t) {
            uint kv4_idx = t * stride4 + kvh_off4 + lid;
            shared_dot[lid] = dot(q_reg, k4[kv4_idx]);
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

            // Online softmax rescaling avoids overflow and eliminates a second pass over the KV cache.
            float score = (shared_dot[0] + shared_dot[1]) * scale;
            float new_max = (t == 0u) ? score : fmax(running_max, score);
            float rescale = (t == 0u) ? 0.0f : exp(running_max - new_max);
            float w = exp(score - new_max);
            running_denom = fma(running_denom, rescale, w);
            running_max = new_max;

            acc_reg = fma(acc_reg, (float4)(rescale), (float4)(w)*v4[kv4_idx]);
            // Guard shared_dot[] before the next token iteration overwrites it.
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        ((__global float4*)out)[q4_base + lid] = acc_reg * (1.0f / running_denom);
        return;
    }

    if (head_dim <= 512u) {
        float q_reg[8];
        float acc_reg[8];
        for (uint k = 0u; k < 8u; ++k) {
            uint d = lid + k * 64u;
            q_reg[k] = (d < head_dim) ? q[q_base + d] : 0.0f;
            acc_reg[k] = 0.0f;
        }

        float running_max = -FLT_MAX;
        float running_denom = 0.0f;

        for (uint t = 0u; t < seq_len; ++t) {
            uint kv_base = (t * num_kv_heads + kvh) * head_dim;
            float partial = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint d = lid + k * 64u;
                if (d < head_dim) {
                    partial += q_reg[k] * k_cache[kv_base + d];
                }
            }
            shared_dot[lid] = partial;
            barrier(CLK_LOCAL_MEM_FENCE);

            for (uint offset = 32u; offset > 0u; offset >>= 1) {
                if (lid < offset) {
                    shared_dot[lid] += shared_dot[lid + offset];
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            float score = shared_dot[0] * scale;
            float new_max = (t == 0u) ? score : fmax(running_max, score);
            float rescale = (t == 0u) ? 0.0f : exp(running_max - new_max);
            float w = exp(score - new_max);
            running_denom = running_denom * rescale + w;
            running_max = new_max;

            for (uint k = 0u; k < 8u; ++k) {
                uint d = lid + k * 64u;
                if (d < head_dim) {
                    acc_reg[k] = acc_reg[k] * rescale + w * v_cache[kv_base + d];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        float inv_denom = 1.0f / running_denom;
        for (uint k = 0u; k < 8u; ++k) {
            uint d = lid + k * 64u;
            if (d < head_dim) {
                out[q_base + d] = acc_reg[k] * inv_denom;
            }
        }
        return;
    }

    // Fallback for head_dim > 512 using workgroup-parallel reduction over global output buffer.
    for (uint d = lid; d < head_dim; d += 64u) {
        out[q_base + d] = 0.0f;
    }
    float running_max = -FLT_MAX;
    float running_denom = 0.0f;
    for (uint t = 0u; t < seq_len; ++t) {
        uint kv_base = (t * num_kv_heads + kvh) * head_dim;
        float partial = 0.0f;
        for (uint d = lid; d < head_dim; d += 64u) {
            partial += q[q_base + d] * k_cache[kv_base + d];
        }
        shared_dot[lid] = partial;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint offset = 32u; offset > 0u; offset >>= 1) {
            if (lid < offset) {
                shared_dot[lid] += shared_dot[lid + offset];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        float score = shared_dot[0] * scale;
        float new_max = (t == 0u) ? score : fmax(running_max, score);
        float rescale = (t == 0u) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_denom = running_denom * rescale + w;
        running_max = new_max;

        for (uint d = lid; d < head_dim; d += 64u) {
            out[q_base + d] = out[q_base + d] * rescale + w * v_cache[kv_base + d];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv_denom = 1.0f / running_denom;
    for (uint d = lid; d < head_dim; d += 64u) {
        out[q_base + d] *= inv_denom;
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
/// @param[in] k_cache Token-major key cache `[max_seq, num_kv_heads, 256]`.
/// @param[in] v_cache Token-major value cache `[max_seq, num_kv_heads, 256]`.
/// @param[in] num_q_heads Number of query heads.
/// @param[in] num_kv_heads Number of key/value heads (divides `num_q_heads`).
/// @param[in] seq_len Total cached sequence length (`>= 1`).
/// @param[in] split_k Number of sequence-axis partitions per head.
/// @param[in] scale Attention scaling factor (`1 / sqrt(256)`).
__kernel void herald_gqa_splitk_stage1(
    __global float* partial_out,
    __global float* partial_max,
    __global float* partial_denom,
    __global const float* q,
    __global const float* k_cache,
    __global const float* v_cache,
    uint num_q_heads,
    uint num_kv_heads,
    uint seq_len,
    uint split_k,
    float scale)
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
    __global const float4* k4 = (__global const float4*)k_cache;
    __global const float4* v4 = (__global const float4*)v_cache;
    size_t q4_base = (size_t)qh * 64u;
    uint stride4 = (num_kv_heads * 256u) >> 2;
    uint kvh_off4 = (kvh * 256u) >> 2;

    float4 q_reg = q4[q4_base + lid];
    float4 acc_reg = (float4)(0.0f);
    float running_max = -FLT_MAX;
    float running_denom = 0.0f;

    for (uint t = t_start; t < t_end; ++t) {
        size_t kv4_idx = (size_t)t * (size_t)stride4 + (size_t)kvh_off4 + lid;
        shared_dot[lid] = dot(q_reg, k4[kv4_idx]);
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
        acc_reg = fma(acc_reg, (float4)(rescale), (float4)(w)*v4[kv4_idx]);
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
__kernel void herald_gqa_splitk_combine(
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
// ============================================================================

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
// ============================================================================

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

/// @brief Applies weighted RMSNorm independently to each token row in a batch (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = batch * 256, local = 256` (one workgroup per token row).
/// @param[out] dst Output tensor `[batch, count]` floats (may alias `x`).
/// @param[in] x Input tensor `[batch, count]` floats.
/// @param[in] weight Shared per-element scale vector of length `count` floats.
/// @param[in] count Hidden dimension length per token.
/// @param[in] eps Small positive epsilon preventing division by zero.
__kernel void herald_rms_norm_batch(
    __global float* dst,
    __global const float* x,
    __global const float* weight,
    uint count,
    float eps)
{
    uint b = (uint)get_group_id(0);
    uint lid = (uint)get_local_id(0);
    size_t base = (size_t)b * (size_t)count;
    __local float shared[256];
    float sum_sq = 0.0f;
    for (uint i = lid; i < count; i += 256u) {
        float v = x[base + i];
        sum_sq = fma(v, v, sum_sq);
    }
    shared[lid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint o = 128u; o > 0u; o >>= 1) {
        if (lid < o) {
            shared[lid] += shared[lid + o];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.0f / sqrt(shared[0] / (float)count + eps);
    for (uint i = lid; i < count; i += 256u) {
        dst[base + i] = x[base + i] * inv * weight[i];
    }
}

/// @brief Fuses batched in-place residual add `x += residual` with RMSNorm (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = batch * 256, local = 256` (one workgroup per token row).
/// @param[out] norm_out Normalized output tensor `[batch, count]` floats.
/// @param[in,out] x Running residual tensor `[batch, count]` updated in-place to `x + residual`.
/// @param[in] residual Branch output tensor `[batch, count]` floats.
/// @param[in] weight Shared per-element scale vector of length `count` floats.
/// @param[in] count Hidden dimension length per token.
/// @param[in] eps Small positive epsilon preventing division by zero.
__kernel void herald_add_rms_norm_batch(
    __global float* norm_out,
    __global float* x,
    __global const float* residual,
    __global const float* weight,
    uint count,
    float eps)
{
    uint b = (uint)get_group_id(0);
    uint lid = (uint)get_local_id(0);
    size_t base = (size_t)b * (size_t)count;
    __local float shared[256];
    float sum_sq = 0.0f;
    for (uint i = lid; i < count; i += 256u) {
        float v = x[base + i] + residual[base + i];
        x[base + i] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    shared[lid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint o = 128u; o > 0u; o >>= 1) {
        if (lid < o) {
            shared[lid] += shared[lid + o];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = 1.0f / sqrt(shared[0] / (float)count + eps);
    for (uint i = lid; i < count; i += 256u) {
        norm_out[base + i] = x[base + i] * inv * weight[i];
    }
}

/// @brief Applies partial RoPE across a batch of contiguous token positions (`REQ-009`, `OCL-002`).
/// @details Token `b` in `[0, batch)` uses absolute position `pos_start + b`. Dispatched as a 1D
///          NDRange of `batch * num_heads * (head_dim - rotary_dim / 2)` work-items.
/// @param[out] dst Output tensor `[batch, num_heads, head_dim]` floats.
/// @param[in] src Input tensor `[batch, num_heads, head_dim]` floats.
/// @param[in] num_heads Number of attention heads.
/// @param[in] head_dim Elements per head.
/// @param[in] rotary_dim Even number of rotated elements per head (`<= head_dim`).
/// @param[in] pos_start Sequence position of token `0` in this batch.
/// @param[in] theta_base RoPE frequency base.
/// @param[in] batch Number of tokens in the batch.
__kernel void herald_rope_batch(
    __global float* dst,
    __global const float* src,
    uint num_heads,
    uint head_dim,
    uint rotary_dim,
    uint pos_start,
    float theta_base,
    uint batch)
{
    uint gid = (uint)get_global_id(0);
    uint half_rot = rotary_dim / 2u;
    uint stride = head_dim - half_rot;
    uint per_tok = num_heads * stride;
    uint total = batch * per_tok;
    if (gid >= total) {
        return;
    }
    uint b = gid / per_tok;
    uint rem = gid % per_tok;
    uint h = rem / stride;
    uint idx = rem % stride;
    size_t head_offset = (size_t)b * (size_t)(num_heads * head_dim) + (size_t)(h * head_dim);
    if (idx < half_rot) {
        float exp_val = (float)(2u * idx) / (float)rotary_dim;
        float angle = (float)(pos_start + b) / pow(theta_base, exp_val);
        float cos_a = cos(angle);
        float sin_a = sin(angle);
        float x0 = src[head_offset + idx];
        float x1 = src[head_offset + half_rot + idx];
        dst[head_offset + idx] = x0 * cos_a - x1 * sin_a;
        dst[head_offset + half_rot + idx] = x0 * sin_a + x1 * cos_a;
    } else {
        uint d = rotary_dim + (idx - half_rot);
        dst[head_offset + d] = src[head_offset + d];
    }
}

/// @brief Appends `batch` consecutive K and V token vectors into the KV cache (`REQ-009`, `OCL-002`).
/// @details Dispatched as a 1D NDRange of `batch * kv_dim` work-items.
/// @param[out] k_cache Token-major key cache `[max_seq, kv_dim]`.
/// @param[out] v_cache Token-major value cache `[max_seq, kv_dim]`.
/// @param[in] k_src Batch key tensor `[batch, kv_dim]` floats.
/// @param[in] v_src Batch value tensor `[batch, kv_dim]` floats.
/// @param[in] pos_start First destination token slot in the KV cache.
/// @param[in] kv_dim Key/value vector length per token (`num_kv_heads * head_dim`).
/// @param[in] batch Number of tokens to append.
__kernel void herald_kv_cache_append_batch(
    __global float* k_cache,
    __global float* v_cache,
    __global const float* k_src,
    __global const float* v_src,
    uint pos_start,
    uint kv_dim,
    uint batch)
{
    uint gid = (uint)get_global_id(0);
    uint total = batch * kv_dim;
    if (gid >= total) {
        return;
    }
    size_t dst_idx = (size_t)pos_start * (size_t)kv_dim + (size_t)gid;
    k_cache[dst_idx] = k_src[gid];
    v_cache[dst_idx] = v_src[gid];
}

/// @brief Runs batched causal depthwise 1D convolution with SiLU sequentially per channel (`REQ-009`, `OCL-002`).
/// @details Dispatched as a 1D NDRange of `conv_dim` work-items (one lane per independent channel).
///          Includes a register-shifted fast path for `kernel_size == 4` (Qwen3.5 default) that keeps
///          the 3-tap history window and 4 filter weights in registers across the entire batch.
/// @param[out] out Output tensor `[batch, conv_dim]` floats.
/// @param[in,out] conv_state Per-channel state window `[conv_dim, kernel_size - 1]`.
/// @param[in] input Input tensor `[batch, conv_dim]` floats.
/// @param[in] weights Depthwise convolution weights `[conv_dim, kernel_size]`.
/// @param[in] conv_dim Number of independent convolution channels.
/// @param[in] kernel_size Convolution width (`>= 2`; fast path for `4`).
/// @param[in] batch Number of tokens to step through sequentially.
__kernel void herald_causal_conv1d_silu_batch(
    __global float* out,
    __global float* conv_state,
    __global const float* input,
    __global const float* weights,
    uint conv_dim,
    uint kernel_size,
    uint batch)
{
    uint c = (uint)get_global_id(0);
    if (c >= conv_dim) {
        return;
    }
    uint state_width = kernel_size - 1u;
    size_t s_base = (size_t)c * (size_t)state_width;
    size_t w_base = (size_t)c * (size_t)kernel_size;

    if (kernel_size == 4u) {
        // Keep the 3-element ring state and 4 filter taps in registers across the whole batch.
        float s0 = conv_state[s_base + 0u];
        float s1 = conv_state[s_base + 1u];
        float s2 = conv_state[s_base + 2u];
        float w0 = weights[w_base + 0u];
        float w1 = weights[w_base + 1u];
        float w2 = weights[w_base + 2u];
        float w3 = weights[w_base + 3u];
        for (uint t = 0u; t < batch; ++t) {
            size_t idx = (size_t)t * (size_t)conv_dim + (size_t)c;
            float x = input[idx];
            float acc = fma(s0, w0, fma(s1, w1, fma(s2, w2, x * w3)));
            s0 = s1;
            s1 = s2;
            s2 = x;
            out[idx] = acc / (1.0f + exp(-acc));
        }
        conv_state[s_base + 0u] = s0;
        conv_state[s_base + 1u] = s1;
        conv_state[s_base + 2u] = s2;
        return;
    }

    for (uint t = 0u; t < batch; ++t) {
        size_t idx = (size_t)t * (size_t)conv_dim + (size_t)c;
        float x = input[idx];
        float acc = 0.0f;
        for (uint k = 0u; k < state_width; ++k) {
            acc = fma(conv_state[s_base + k], weights[w_base + k], acc);
        }
        acc = fma(x, weights[w_base + state_width], acc);
        for (uint k = 0u; k + 1u < state_width; ++k) {
            conv_state[s_base + k] = conv_state[s_base + k + 1u];
        }
        conv_state[s_base + state_width - 1u] = x;
        out[idx] = acc / (1.0f + exp(-acc));
    }
}

/// @brief Batched preparation of Gated DeltaNet Q/K/V, decay, and beta parameters (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = (num_v_heads * 64, batch), local = (64, 1)`. Applies cyclic
///          `kh = vh % num_k_heads` tiling, L2 normalization, `1 / sqrt(state_dim)` query scaling,
///          overflow-clamped softplus decay, and sigmoid beta per `(token, head)`.
/// @param[out] q_out Output tensor `[batch, num_v_heads, state_dim]`.
/// @param[out] k_out Output tensor `[batch, num_v_heads, state_dim]`.
/// @param[out] v_out Output tensor `[batch, num_v_heads, state_dim]`.
/// @param[out] decay_out Output decay scalars `[batch, num_v_heads]`.
/// @param[out] beta_out Output beta scalars `[batch, num_v_heads]`.
/// @param[in] conv_qkv Batched conv1d output `[batch, 2 * num_k_heads * state_dim + num_v_heads * state_dim]`.
/// @param[in] alpha_raw Batched alpha projections `[batch, num_v_heads]`.
/// @param[in] beta_raw Batched beta projections `[batch, num_v_heads]`.
/// @param[in] dt_bias Per-head softplus bias `[num_v_heads]`.
/// @param[in] ssm_a Per-head negative log-decay multiplier `[num_v_heads]`.
/// @param[in] num_k_heads Number of key/query heads before cyclic tiling.
/// @param[in] num_v_heads Number of value/state heads.
/// @param[in] state_dim Vector dimension per head (`S`).
/// @param[in] eps Small positive epsilon inside L2-norm square root.
__kernel void herald_deltanet_prepare_batch(
    __global float* q_out,
    __global float* k_out,
    __global float* v_out,
    __global float* decay_out,
    __global float* beta_out,
    __global const float* conv_qkv,
    __global const float* alpha_raw,
    __global const float* beta_raw,
    __global const float* dt_bias,
    __global const float* ssm_a,
    uint num_k_heads,
    uint num_v_heads,
    uint state_dim,
    float eps)
{
    uint vh = (uint)get_group_id(0);
    uint t = (uint)get_group_id(1);
    uint lid = (uint)get_local_id(0);
    uint kh = vh % num_k_heads;
    uint k_total = num_k_heads * state_dim;
    uint v_total = num_v_heads * state_dim;
    uint qkv_total = 2u * k_total + v_total;
    size_t t_qkv = (size_t)t * (size_t)qkv_total;
    size_t t_val = (size_t)t * (size_t)v_total;
    size_t q_src_base = t_qkv + (size_t)(kh * state_dim);
    size_t k_src_base = t_qkv + (size_t)(k_total + kh * state_dim);
    size_t v_src_base = t_qkv + (size_t)(2u * k_total + vh * state_dim);
    size_t dst_base = t_val + (size_t)(vh * state_dim);

    __local float shared_q[64];
    __local float shared_k[64];

    float q_sq = 0.0f;
    float k_sq = 0.0f;
    for (uint d = lid; d < state_dim; d += 64u) {
        float qv = conv_qkv[q_src_base + d];
        float kv = conv_qkv[k_src_base + d];
        q_sq = fma(qv, qv, q_sq);
        k_sq = fma(kv, kv, k_sq);
    }
    shared_q[lid] = q_sq;
    shared_k[lid] = k_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 32u; offset > 0u; offset >>= 1) {
        if (lid < offset) {
            shared_q[lid] += shared_q[lid + offset];
            shared_k[lid] += shared_k[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float q_scale = 1.0f / sqrt((float)state_dim);
    float q_inv = q_scale / sqrt(shared_q[0] + eps);
    float k_inv = 1.0f / sqrt(shared_k[0] + eps);

    for (uint d = lid; d < state_dim; d += 64u) {
        q_out[dst_base + d] = conv_qkv[q_src_base + d] * q_inv;
        k_out[dst_base + d] = conv_qkv[k_src_base + d] * k_inv;
        v_out[dst_base + d] = conv_qkv[v_src_base + d];
    }

    if (lid == 0u) {
        size_t h_idx = (size_t)t * (size_t)num_v_heads + (size_t)vh;
        float x = alpha_raw[h_idx] + dt_bias[vh];
        float softplus = (x > 20.0f) ? x : log1p(exp(x));
        decay_out[h_idx] = exp(ssm_a[vh] * softplus);
        beta_out[h_idx] = 1.0f / (1.0f + exp(-beta_raw[h_idx]));
    }
}

/// @brief Steps the recurrent Gated DeltaNet state across `batch` tokens per head (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = num_heads * 128, local = 128`. One workgroup owns one
///          independent head and steps sequentially through `t = 0..batch-1` so state updates match
///          decode bit-for-bit. Uses LDS caching (`k_loc`, `q_loc`) for `head_dim == 128`.
/// @param[out] out Output tensor `[batch, num_heads, head_dim]` floats.
/// @param[in,out] state Recurrent state tensor `[num_heads, head_dim, head_dim]` floats.
/// @param[in] q Query tensor `[batch, num_heads, head_dim]` floats.
/// @param[in] k Key tensor `[batch, num_heads, head_dim]` floats.
/// @param[in] v Value tensor `[batch, num_heads, head_dim]` floats.
/// @param[in] decay Decay scalars `[batch, num_heads]` floats.
/// @param[in] beta Beta scalars `[batch, num_heads]` floats.
/// @param[in] num_heads Number of value/state heads.
/// @param[in] head_dim Square state matrix dimension per head (`S`).
/// @param[in] batch Number of tokens to process sequentially.
__kernel void herald_gated_deltanet_batch(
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
    if (h >= num_heads) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint vec_total = num_heads * head_dim;
    size_t s_base = (size_t)h * (size_t)(head_dim * head_dim);

    __local float k_loc[256];
    __local float q_loc[256];

    if (head_dim == 128u) {
        for (uint t = 0u; t < batch; ++t) {
            size_t vec_base = (size_t)t * (size_t)vec_total + (size_t)(h * 128u);
            size_t h_idx = (size_t)t * (size_t)num_heads + (size_t)h;
            float g = decay[h_idx];
            float b = beta[h_idx];
            k_loc[lid] = k[vec_base + lid];
            q_loc[lid] = q[vec_base + lid];
            barrier(CLK_LOCAL_MEM_FENCE);

            float pred = 0.0f;
            for (uint i = 0u; i < 128u; ++i) {
                pred = fma(state[s_base + i * 128u + lid] * g, k_loc[i], pred);
            }
            float b_err = b * (v[vec_base + lid] - pred);
            float acc = 0.0f;
            for (uint i = 0u; i < 128u; ++i) {
                size_t s_idx = s_base + i * 128u + lid;
                float s_new = fma(state[s_idx], g, b_err * k_loc[i]);
                state[s_idx] = s_new;
                acc = fma(s_new, q_loc[i], acc);
            }
            out[vec_base + lid] = acc;
            // Prevent next token step from overwriting k_loc/q_loc while lanes finish the dot product.
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        return;
    }

    for (uint t = 0u; t < batch; ++t) {
        size_t vec_base = (size_t)t * (size_t)vec_total + (size_t)(h * head_dim);
        size_t h_idx = (size_t)t * (size_t)num_heads + (size_t)h;
        float g = decay[h_idx];
        float b = beta[h_idx];
        for (uint j = lid; j < head_dim; j += 128u) {
            float pred = 0.0f;
            for (uint i = 0u; i < head_dim; ++i) {
                pred = fma(state[s_base + i * head_dim + j] * g, k[vec_base + i], pred);
            }
            float b_err = b * (v[vec_base + j] - pred);
            float acc = 0.0f;
            for (uint i = 0u; i < head_dim; ++i) {
                size_t s_idx = s_base + i * head_dim + j;
                float s_new = fma(state[s_idx], g, b_err * k[vec_base + i]);
                state[s_idx] = s_new;
                acc = fma(s_new, q[vec_base + i], acc);
            }
            out[vec_base + j] = acc;
        }
    }
}

/// @brief Computes causal batched grouped-query attention (GQA) via online softmax (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = (num_q_heads * 64, batch), local = (64, 1)`. Token `b`
///          attends causally over KV cache entries `[0, pos_start + b + 1)`. Uses a register-resident
///          `float4` fast path when `head_dim == 256` and a global-accumulator fallback otherwise.
/// @param[out] out Output tensor `[batch, num_q_heads, head_dim]` floats.
/// @param[in] q Query tensor `[batch, num_q_heads, head_dim]` floats.
/// @param[in] k_cache Token-major key cache `[max_seq, num_kv_heads, head_dim]`.
/// @param[in] v_cache Token-major value cache `[max_seq, num_kv_heads, head_dim]`.
/// @param[in] num_q_heads Number of query heads.
/// @param[in] num_kv_heads Number of key/value heads (divides `num_q_heads`).
/// @param[in] head_dim Attention head dimension.
/// @param[in] pos_start Sequence position of token `0` in this batch.
/// @param[in] scale Attention scaling factor (typically `1 / sqrt(head_dim)`).
__kernel void herald_gqa_attention_batch(
    __global float* out,
    __global const float* q,
    __global const float* k_cache,
    __global const float* v_cache,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    uint pos_start,
    float scale)
{
    uint qh = (uint)get_group_id(0);
    uint b = (uint)get_group_id(1);
    uint lid = (uint)get_local_id(0);
    uint group_size = num_q_heads / num_kv_heads;
    uint kvh = qh / group_size;
    // Causal mask: batch token b attends only to [0, pos_start + b].
    uint seq_len = pos_start + b + 1u;
    size_t q_base = ((size_t)b * (size_t)num_q_heads + (size_t)qh) * (size_t)head_dim;

    __local float shared_dot[64];

    if (head_dim == 256u) {
        __global const float4* q4 = (__global const float4*)q;
        __global const float4* k4 = (__global const float4*)k_cache;
        __global const float4* v4 = (__global const float4*)v_cache;
        size_t q4_base = q_base >> 2;
        uint stride4 = (num_kv_heads * 256u) >> 2;
        uint kvh_off4 = (kvh * 256u) >> 2;

        float4 q_reg = q4[q4_base + lid];
        float4 acc_reg = (float4)(0.0f);
        float running_max = -FLT_MAX;
        float running_denom = 0.0f;

        for (uint t = 0u; t < seq_len; ++t) {
            size_t kv4_idx = (size_t)t * (size_t)stride4 + (size_t)kvh_off4 + lid;
            shared_dot[lid] = dot(q_reg, k4[kv4_idx]);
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
            float new_max = (t == 0u) ? score : fmax(running_max, score);
            float rescale = (t == 0u) ? 0.0f : exp(running_max - new_max);
            float w = exp(score - new_max);
            running_denom = fma(running_denom, rescale, w);
            running_max = new_max;
            acc_reg = fma(acc_reg, (float4)(rescale), (float4)(w)*v4[kv4_idx]);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        ((__global float4*)out)[q4_base + lid] = acc_reg * (1.0f / running_denom);
        return;
    }

    for (uint d = lid; d < head_dim; d += 64u) {
        out[q_base + d] = 0.0f;
    }
    float running_max = -FLT_MAX;
    float running_denom = 0.0f;
    for (uint t = 0u; t < seq_len; ++t) {
        size_t kv_base = ((size_t)t * (size_t)num_kv_heads + (size_t)kvh) * (size_t)head_dim;
        float partial = 0.0f;
        for (uint d = lid; d < head_dim; d += 64u) {
            partial = fma(q[q_base + d], k_cache[kv_base + d], partial);
        }
        shared_dot[lid] = partial;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint o = 32u; o > 0u; o >>= 1) {
            if (lid < o) {
                shared_dot[lid] += shared_dot[lid + o];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float score = shared_dot[0] * scale;
        float new_max = (t == 0u) ? score : fmax(running_max, score);
        float rescale = (t == 0u) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_denom = fma(running_denom, rescale, w);
        running_max = new_max;
        for (uint d = lid; d < head_dim; d += 64u) {
            out[q_base + d] = fma(out[q_base + d], rescale, w * v_cache[kv_base + d]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_denom = 1.0f / running_denom;
    for (uint d = lid; d < head_dim; d += 64u) {
        out[q_base + d] *= inv_denom;
    }
}
