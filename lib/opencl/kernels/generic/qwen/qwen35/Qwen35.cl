/// @file
/// @brief Qwen3.5-4B model-specific OpenCL C 1.2 kernels (`REQ-007`, `REQ-008`, `REQ-009`, `REQ-010`, `REQ-011`, `OCL-002`, `OCL-005`).
/// @details Implements Gated DeltaNet preparation, causal conv1d + SiLU, gated RMSNorm, fused residual
///          add + RMSNorm, and zero-copy speculative rollback snapshot kernels under `generic/qwen/qwen35/`.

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

/// @brief Batched causal depthwise 1D convolution + SiLU saving rollback snapshots (`REQ-009`, `OCL-002`).
/// @details Eliminates per-token `clEnqueueCopyBuffer` slicing during MTP speculative verification.
///          Dispatched as a 1D NDRange of `conv_dim` work-items. Writes the rolling state after
///          token `t < batch - 1` directly into `snap0`, `snap1`, or `snap2` (`2 <= batch <= 4`).
/// @param[out] out Output tensor `[batch, conv_dim]` floats.
/// @param[in,out] conv_state Per-channel rolling state window `[conv_dim, kernel_size - 1]`.
/// @param[in] input Input tensor `[batch, conv_dim]` floats.
/// @param[in] weights Depthwise convolution weights `[conv_dim, kernel_size]`.
/// @param[out] snap0 Rollback snapshot buffer after token `0` (same size as `conv_state`).
/// @param[out] snap1 Rollback snapshot buffer after token `1` (used when `batch >= 3`; may alias `snap0` otherwise).
/// @param[out] snap2 Rollback snapshot buffer after token `2` (used when `batch == 4`; may alias `snap0` otherwise).
/// @param[in] conv_dim Number of independent convolution channels.
/// @param[in] kernel_size Convolution width (`>= 2`; fast path for `4`).
/// @param[in] batch Number of tokens (`2 <= batch <= 4`).
__kernel void herald_causal_conv1d_silu_batch_snap(
    __global float* out,
    __global float* conv_state,
    __global const float* input,
    __global const float* weights,
    __global float* snap0,
    __global float* snap1,
    __global float* snap2,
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
            if (t == 0u) {
                snap0[s_base + 0u] = s0;
                snap0[s_base + 1u] = s1;
                snap0[s_base + 2u] = s2;
            } else if (t == 1u && batch > 2u) {
                snap1[s_base + 0u] = s0;
                snap1[s_base + 1u] = s1;
                snap1[s_base + 2u] = s2;
            } else if (t == 2u && batch > 3u) {
                snap2[s_base + 0u] = s0;
                snap2[s_base + 1u] = s1;
                snap2[s_base + 2u] = s2;
            }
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
        if (t == 0u) {
            for (uint k = 0u; k < state_width; ++k) {
                snap0[s_base + k] = conv_state[s_base + k];
            }
        } else if (t == 1u && batch > 2u) {
            for (uint k = 0u; k < state_width; ++k) {
                snap1[s_base + k] = conv_state[s_base + k];
            }
        } else if (t == 2u && batch > 3u) {
            for (uint k = 0u; k < state_width; ++k) {
                snap2[s_base + k] = conv_state[s_base + k];
            }
        }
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

/// @brief Steps Gated DeltaNet across `batch` tokens and saves rollback snapshots (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = num_heads * 128, local = 128`. Keeps the entire state
///          update on-device without per-token `clEnqueueCopyBuffer` slicing (`2 <= batch <= 4`).
/// @param[out] out Output tensor `[batch, num_heads, head_dim]` floats.
/// @param[in,out] state Recurrent state tensor `[num_heads, head_dim, head_dim]` floats.
/// @param[in] q Query tensor `[batch, num_heads, head_dim]` floats.
/// @param[in] k Key tensor `[batch, num_heads, head_dim]` floats.
/// @param[in] v Value tensor `[batch, num_heads, head_dim]` floats.
/// @param[in] decay Decay scalars `[batch, num_heads]` floats.
/// @param[in] beta Beta scalars `[batch, num_heads]` floats.
/// @param[out] snap0 Rollback snapshot buffer after token `0` (same size as `state`).
/// @param[out] snap1 Rollback snapshot buffer after token `1` (used when `batch >= 3`; may alias `snap0` otherwise).
/// @param[out] snap2 Rollback snapshot buffer after token `2` (used when `batch == 4`; may alias `snap0` otherwise).
/// @param[in] num_heads Number of value/state heads.
/// @param[in] head_dim Square state matrix dimension per head (`S`).
/// @param[in] batch Number of tokens (`2 <= batch <= 4`).
__kernel void herald_gated_deltanet_batch_snap(
    __global float* out,
    __global float* state,
    __global const float* q,
    __global const float* k,
    __global const float* v,
    __global const float* decay,
    __global const float* beta,
    __global float* snap0,
    __global float* snap1,
    __global float* snap2,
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
            // Fuse snapshot write directly into the state-update pass (saves 48 MB extra VRAM read).
            if (t == 0u) {
                for (uint i = 0u; i < 128u; ++i) {
                    size_t s_idx = s_base + i * 128u + lid;
                    float s_new = fma(state[s_idx], g, b_err * k_loc[i]);
                    state[s_idx] = s_new;
                    snap0[s_idx] = s_new;
                    acc = fma(s_new, q_loc[i], acc);
                }
            } else if (t == 1u && batch > 2u) {
                for (uint i = 0u; i < 128u; ++i) {
                    size_t s_idx = s_base + i * 128u + lid;
                    float s_new = fma(state[s_idx], g, b_err * k_loc[i]);
                    state[s_idx] = s_new;
                    snap1[s_idx] = s_new;
                    acc = fma(s_new, q_loc[i], acc);
                }
            } else if (t == 2u && batch > 3u) {
                for (uint i = 0u; i < 128u; ++i) {
                    size_t s_idx = s_base + i * 128u + lid;
                    float s_new = fma(state[s_idx], g, b_err * k_loc[i]);
                    state[s_idx] = s_new;
                    snap2[s_idx] = s_new;
                    acc = fma(s_new, q_loc[i], acc);
                }
            } else {
                for (uint i = 0u; i < 128u; ++i) {
                    size_t s_idx = s_base + i * 128u + lid;
                    float s_new = fma(state[s_idx], g, b_err * k_loc[i]);
                    state[s_idx] = s_new;
                    acc = fma(s_new, q_loc[i], acc);
                }
            }
            out[vec_base + lid] = acc;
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
                if (t == 0u) {
                    snap0[s_idx] = s_new;
                } else if (t == 1u && batch > 2u) {
                    snap1[s_idx] = s_new;
                } else if (t == 2u && batch > 3u) {
                    snap2[s_idx] = s_new;
                }
                acc = fma(s_new, q[vec_base + i], acc);
            }
            out[vec_base + j] = acc;
        }
    }
}
