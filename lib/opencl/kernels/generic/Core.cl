/// @file
/// @brief Portable generic OpenCL C 1.2 core elementwise, norm, RoPE, KV-cache, GQA, and argmax kernels (`REQ-007`, `REQ-008`, `REQ-009`, `REQ-010`, `REQ-011`, `OCL-002`, `OCL-005`).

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

/// @brief Appends one token's K and V vectors into a quantized active KV cache (`REQ-009`, `OCL-002`).
/// @details Uses strictly OpenCL C 1.2 core `vstore_half_rte`. For `kv_type == 1 (F16)`, dispatch
///          `kv_dim` work-items. For `kv_type == 2 (Q8_0)` or `3 (Q4_0)`, dispatch `kv_dim / 32`
///          work-items (one work-item per 32-element block; requires `kv_dim % 32 == 0`).
/// @param[out] k_cache Byte-addressed destination key cache buffer.
/// @param[out] v_cache Byte-addressed destination value cache buffer.
/// @param[in] k_src Source key vector of length `kv_dim` floats.
/// @param[in] v_src Source value vector of length `kv_dim` floats.
/// @param[in] position Zero-based slot index to populate in the KV cache.
/// @param[in] kv_dim Total key/value dimension (`num_kv_heads * head_dim`).
/// @param[in] kv_type Active KV cache storage format (`1 = F16, 2 = Q8_0, 3 = Q4_0`).
__kernel void herald_kv_cache_append_quant(
    __global uchar* k_cache,
    __global uchar* v_cache,
    __global const float* k_src,
    __global const float* v_src,
    uint position,
    uint kv_dim,
    uint kv_type)
{
    uint gid = (uint)get_global_id(0);
    size_t row_bytes = herald_kv_bytes(kv_type, (size_t)kv_dim);
    size_t row_off = (size_t)position * row_bytes;

    if (kv_type == 1u) {
        if (gid < kv_dim) {
            vstore_half_rte(k_src[gid], (size_t)gid, (__global half*)(k_cache + row_off));
            vstore_half_rte(v_src[gid], (size_t)gid, (__global half*)(v_cache + row_off));
        }
        return;
    }

    uint num_blocks = kv_dim >> 5;
    if (gid >= num_blocks) {
        return;
    }
    uint base = gid << 5;
    if (kv_type == 2u) {
        __global uchar* kb = k_cache + row_off + (size_t)gid * 34u;
        __global uchar* vb = v_cache + row_off + (size_t)gid * 34u;
        float k_amax = 0.0f;
        float v_amax = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            k_amax = fmax(k_amax, fabs(k_src[base + i]));
            v_amax = fmax(v_amax, fabs(v_src[base + i]));
        }
        float kd = k_amax / 127.0f;
        float vd = v_amax / 127.0f;
        float kid = (kd != 0.0f) ? (1.0f / kd) : 0.0f;
        float vid = (vd != 0.0f) ? (1.0f / vd) : 0.0f;
        vstore_half_rte(kd, 0, (__global half*)kb);
        vstore_half_rte(vd, 0, (__global half*)vb);
        for (uint i = 0u; i < 32u; ++i) {
            float kq = clamp(round(k_src[base + i] * kid), -127.0f, 127.0f);
            float vq = clamp(round(v_src[base + i] * vid), -127.0f, 127.0f);
            kb[2u + i] = (uchar)((char)((int)kq));
            vb[2u + i] = (uchar)((char)((int)vq));
        }
        return;
    }

    // Q4_0: d = max_val / -8.0f matching GGML quantize_row_q4_0_ref and Gguf::quantizeQ40.
    __global uchar* kb = k_cache + row_off + (size_t)gid * 18u;
    __global uchar* vb = v_cache + row_off + (size_t)gid * 18u;
    float k_amax = 0.0f;
    float k_maxv = 0.0f;
    float v_amax = 0.0f;
    float v_maxv = 0.0f;
    for (uint i = 0u; i < 32u; ++i) {
        float kv = k_src[base + i];
        float vv = v_src[base + i];
        if (fabs(kv) > k_amax) {
            k_amax = fabs(kv);
            k_maxv = kv;
        }
        if (fabs(vv) > v_amax) {
            v_amax = fabs(vv);
            v_maxv = vv;
        }
    }
    float kd = k_maxv / -8.0f;
    float vd = v_maxv / -8.0f;
    float kid = (kd != 0.0f) ? (1.0f / kd) : 0.0f;
    float vid = (vd != 0.0f) ? (1.0f / vd) : 0.0f;
    vstore_half_rte(kd, 0, (__global half*)kb);
    vstore_half_rte(vd, 0, (__global half*)vb);
    for (uint i = 0u; i < 16u; ++i) {
        uchar k0 = (uchar)((int)clamp(k_src[base + i] * kid + 8.5f, 0.0f, 15.0f));
        uchar k1 = (uchar)((int)clamp(k_src[base + i + 16u] * kid + 8.5f, 0.0f, 15.0f));
        uchar v0 = (uchar)((int)clamp(v_src[base + i] * vid + 8.5f, 0.0f, 15.0f));
        uchar v1 = (uchar)((int)clamp(v_src[base + i + 16u] * vid + 8.5f, 0.0f, 15.0f));
        kb[2u + i] = (uchar)(k0 | (k1 << 4));
        vb[2u + i] = (uchar)(v0 | (v1 << 4));
    }
}

/// @brief Computes single-token grouped-query attention (GQA) via online softmax (`REQ-009`, `OCL-002`).
/// @details One 64-lane workgroup handles one query head (`global = num_q_heads * 64, local = 64`).
///          Maintains running `(max, denom, acc)` in a single pass over `t = 0..seq_len-1` without
///          materializing attention score buffers. Supports `F32`, `F16`, `Q8_0`, and `Q4_0` active
///          KV caches via `herald_kv_load4_256` and `herald_kv_load_elem`.
/// @param[out] out Output tensor of shape `[num_q_heads, head_dim]` floats.
/// @param[in] q Query tensor of shape `[num_q_heads, head_dim]` floats.
/// @param[in] k_cache Byte-addressed token-major key cache `[max_seq, num_kv_heads, head_dim]`.
/// @param[in] v_cache Byte-addressed token-major value cache `[max_seq, num_kv_heads, head_dim]`.
/// @param[in] num_q_heads Number of query heads.
/// @param[in] num_kv_heads Number of key/value heads (divides `num_q_heads`).
/// @param[in] head_dim Dimension of each attention head.
/// @param[in] seq_len Number of cached tokens to attend over (`>= 1`).
/// @param[in] scale Attention scaling factor (typically `1 / sqrt(head_dim)`).
/// @param[in] kv_type Active KV cache storage format (`0 = F32, 1 = F16, 2 = Q8_0, 3 = Q4_0`).
__kernel void herald_gqa_attention(
    __global float* out,
    __global const float* q,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    uint seq_len,
    float scale,
    uint kv_type)
{
    uint qh = (uint)get_group_id(0);
    if (qh >= num_q_heads) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint group_size = num_q_heads / num_kv_heads;
    uint kvh = qh / group_size;
    uint q_base = qh * head_dim;
    size_t row_bytes = herald_kv_bytes(kv_type, (size_t)num_kv_heads * (size_t)head_dim);
    size_t head_bytes = herald_kv_bytes(kv_type, (size_t)head_dim);
    size_t kvh_byte_off = (size_t)kvh * head_bytes;

    __local float shared_dot[64];

    if (head_dim == 256u) {
        __global const float4* q4 = (__global const float4*)q;
        uint q4_base = q_base >> 2;

        // 64 lanes * float4 == 256 elements: entire Q and output accumulator stay in registers.
        float4 q_reg = q4[q4_base + lid];
        float4 acc_reg = (float4)(0.0f);
        float running_max = -FLT_MAX;
        float running_denom = 0.0f;

        for (uint t = 0u; t < seq_len; ++t) {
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

            // Online softmax rescaling avoids overflow and eliminates a second pass over the KV cache.
            float score = (shared_dot[0] + shared_dot[1]) * scale;
            float new_max = (t == 0u) ? score : fmax(running_max, score);
            float rescale = (t == 0u) ? 0.0f : exp(running_max - new_max);
            float w = exp(score - new_max);
            running_denom = fma(running_denom, rescale, w);
            running_max = new_max;

            float4 v_vec = herald_kv_load4_256(v_cache, head_off, lid, kv_type);
            acc_reg = fma(acc_reg, (float4)(rescale), (float4)(w)*v_vec);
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
            size_t head_off = (size_t)t * row_bytes + kvh_byte_off;
            float partial = 0.0f;
            for (uint k = 0u; k < 8u; ++k) {
                uint d = lid + k * 64u;
                if (d < head_dim) {
                    partial += q_reg[k] * herald_kv_load_elem(k_cache, head_off, d, kv_type);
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
                    acc_reg[k] = acc_reg[k] * rescale + w * herald_kv_load_elem(v_cache, head_off, d, kv_type);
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
        size_t head_off = (size_t)t * row_bytes + kvh_byte_off;
        float partial = 0.0f;
        for (uint d = lid; d < head_dim; d += 64u) {
            partial += q[q_base + d] * herald_kv_load_elem(k_cache, head_off, d, kv_type);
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
            out[q_base + d] = out[q_base + d] * rescale + w * herald_kv_load_elem(v_cache, head_off, d, kv_type);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float inv_denom = 1.0f / running_denom;
    for (uint d = lid; d < head_dim; d += 64u) {
        out[q_base + d] *= inv_denom;
    }
}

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

/// @brief Deterministic descending comparison for `(value, index)` top-K selection (`REQ-009`, `REQ-019`, `OCL-002`).
/// @details Non-NaN values always outrank NaN; larger values win; equal values prefer the smaller index.
/// @param[in] av First candidate value.
/// @param[in] ai First candidate token index.
/// @param[in] bv Second candidate value.
/// @param[in] bi Second candidate token index.
/// @return `true` when `(av, ai)` ranks strictly ahead of `(bv, bi)`.
static inline bool herald_topk_better(float av, uint ai, float bv, uint bi)
{
    if (ai == 0xFFFFFFFFu || bi == 0xFFFFFFFFu) {
        return ai != 0xFFFFFFFFu;
    }
    if (av != bv) {
        bool an = isnan(av);
        bool bn = isnan(bv);
        if (an || bn) {
            return !an && bn;
        }
        return av > bv;
    }
    return ai < bi;
}

/// @brief Sorts 512 `(value, index)` pairs in local memory in descending order (`REQ-009`, `REQ-019`, `OCL-002`).
/// @details Executed collaboratively by a 256-work-item workgroup using a bitonic sorting network
///          ported from `smolServe` (`bitonic_sort_512_desc`). Requires OpenCL C 1.2 local barriers only.
/// @param[in,out] s_val Local float array of length 512.
/// @param[in,out] s_idx Local uint array of length 512.
static inline void herald_bitonic_sort_512_desc(__local float* s_val, __local uint* s_idx)
{
    uint lid = (uint)get_local_id(0);
    for (uint size = 2u; size <= 512u; size <<= 1) {
        for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
            barrier(CLK_LOCAL_MEM_FENCE);
            uint mask = stride - 1u;
            uint i0 = ((lid & ~mask) << 1) | (lid & mask);
            uint i1 = i0 | stride;
            bool dir_desc = ((i0 & size) == 0u);
            float v0 = s_val[i0];
            uint idx0 = s_idx[i0];
            float v1 = s_val[i1];
            uint idx1 = s_idx[i1];
            if (!(v0 == v1 && idx0 == idx1)) {
                bool first_better = herald_topk_better(v0, idx0, v1, idx1);
                if (dir_desc ? !first_better : first_better) {
                    s_val[i0] = v1;
                    s_idx[i0] = idx1;
                    s_val[i1] = v0;
                    s_idx[i1] = idx0;
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

/// @brief Applies repetition and presence penalties in-place to logits for unique `seen_ids` (`REQ-009`, `REQ-019`, `OCL-002`).
/// @details Dispatched as 1D NDRange covering `seen_count` unique global token IDs. Skips IDs outside
///          `[token_offset, token_offset + vocab_count)` so tensor-parallel shards update only owned rows.
/// @param[in,out] logits Logit vector of length `vocab_count` modified in-place.
/// @param[in] vocab_count Number of logits in this buffer/shard.
/// @param[in] seen_ids Unique global token IDs already generated.
/// @param[in] seen_count Number of entries in `seen_ids`.
/// @param[in] rep_penalty Positive multiplicative repetition penalty (`1.0` disables).
/// @param[in] presence_penalty Additive presence penalty (`0.0` disables).
/// @param[in] apply_rep Non-zero when `|rep_penalty - 1.0| > 1e-6`.
/// @param[in] token_offset Global token index corresponding to `logits[0]`.
__kernel void herald_apply_token_penalties(
    __global float* logits,
    uint vocab_count,
    __global const uint* seen_ids,
    uint seen_count,
    float rep_penalty,
    float presence_penalty,
    uint apply_rep,
    uint token_offset)
{
    uint idx = (uint)get_global_id(0);
    if (idx >= seen_count) {
        return;
    }
    uint tok = seen_ids[idx];
    if (tok < token_offset) {
        return;
    }
    uint local_idx = tok - token_offset;
    if (local_idx >= vocab_count) {
        return;
    }
    float v = logits[local_idx];
    if (apply_rep != 0u) {
        v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
    }
    if (presence_penalty != 0.0f) {
        v -= presence_penalty;
    }
    logits[local_idx] = v;
}

/// @brief Stage 1 multi-workgroup bitonic top-K selection over a logit vector (`REQ-009`, `REQ-019`, `OCL-002`).
/// @details Must be launched with `local = 256` and `global = num_groups * 256` (`1 <= k <= 256`).
///          Each workgroup maintains the running top `k` candidates in `sv[0..k)` while streaming
///          256-element tiles into `sv[256..512)`, writing descending `(val, id)` pairs to
///          `out_vals[gid * k + tid]` and `out_ids[gid * k + tid]`.
/// @param[out] out_vals Per-workgroup top-K values (`num_groups * k` floats).
/// @param[out] out_ids Per-workgroup top-K indices (`num_groups * k` uints).
/// @param[in] x Input logit vector (`count` floats).
/// @param[in] count Number of elements in `x`.
/// @param[in] k Number of top elements to retain per group (`1 <= k <= 256`).
__kernel void herald_topk_stage1(
    __global float* out_vals,
    __global uint* out_ids,
    __global const float* x,
    uint count,
    uint k)
{
    __local float sv[512];
    __local uint si[512];
    uint gid = (uint)get_group_id(0);
    uint lid = (uint)get_local_id(0);
    uint num_groups = (uint)get_num_groups(0);
    uint tile_step = num_groups * 256u;

    uint i0 = gid * 256u + lid;
    uint i1 = tile_step + i0;
    sv[lid] = (i0 < count) ? x[i0] : -INFINITY;
    si[lid] = (i0 < count) ? i0 : 0xFFFFFFFFu;
    sv[256u + lid] = (i1 < count) ? x[i1] : -INFINITY;
    si[256u + lid] = (i1 < count) ? i1 : 0xFFFFFFFFu;
    herald_bitonic_sort_512_desc(sv, si);

    for (uint base = 2u * tile_step + gid * 256u; base < count; base += tile_step) {
        if (lid >= k) {
            sv[lid] = -INFINITY;
            si[lid] = 0xFFFFFFFFu;
        }
        uint idx = base + lid;
        sv[256u + lid] = (idx < count) ? x[idx] : -INFINITY;
        si[256u + lid] = (idx < count) ? idx : 0xFFFFFFFFu;
        herald_bitonic_sort_512_desc(sv, si);
    }

    if (lid < k) {
        uint out_off = gid * k + lid;
        out_vals[out_off] = sv[lid];
        out_ids[out_off] = si[lid];
    }
}

/// @brief Stage 2 single-workgroup bitonic top-K reduction (`REQ-009`, `REQ-019`, `OCL-002`).
/// @details Must be launched as `global = 256, local = 256` with `1 <= k <= 256`. Reduces
///          `stage1_count` candidate pairs from `herald_topk_stage1` into the exact global
///          descending top `k`.
/// @param[out] out_vals Output top-K logit values (`k` floats).
/// @param[out] out_ids Output top-K token indices (`k` uints).
/// @param[in] stage1_vals Stage-1 candidate values (`stage1_count` floats).
/// @param[in] stage1_ids Stage-1 candidate indices (`stage1_count` uints).
/// @param[in] stage1_count Number of stage-1 candidates (`num_groups * k`).
/// @param[in] k Number of final top elements to emit (`1 <= k <= 256`).
__kernel void herald_topk_stage2(
    __global float* out_vals,
    __global uint* out_ids,
    __global const float* stage1_vals,
    __global const uint* stage1_ids,
    uint stage1_count,
    uint k)
{
    __local float sv[512];
    __local uint si[512];
    uint lid = (uint)get_local_id(0);

    sv[lid] = (lid < stage1_count) ? stage1_vals[lid] : -INFINITY;
    si[lid] = (lid < stage1_count) ? stage1_ids[lid] : 0xFFFFFFFFu;
    uint i1 = 256u + lid;
    sv[i1] = (i1 < stage1_count) ? stage1_vals[i1] : -INFINITY;
    si[i1] = (i1 < stage1_count) ? stage1_ids[i1] : 0xFFFFFFFFu;
    herald_bitonic_sort_512_desc(sv, si);

    for (uint base = 512u; base < stage1_count; base += 256u) {
        if (lid >= k) {
            sv[lid] = -INFINITY;
            si[lid] = 0xFFFFFFFFu;
        }
        uint idx = base + lid;
        sv[256u + lid] = (idx < stage1_count) ? stage1_vals[idx] : -INFINITY;
        si[256u + lid] = (idx < stage1_count) ? stage1_ids[idx] : 0xFFFFFFFFu;
        herald_bitonic_sort_512_desc(sv, si);
    }

    if (lid < k) {
        out_vals[lid] = sv[lid];
        out_ids[lid] = si[lid];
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

/// @brief Appends `batch` consecutive K/V vectors into a quantized active KV cache (`REQ-009`, `OCL-002`).
/// @details Uses strictly OpenCL C 1.2 core `vstore_half_rte`. For `kv_type == 1 (F16)`, dispatch
///          `batch * kv_dim` work-items. For `kv_type == 2 (Q8_0)` or `3 (Q4_0)`, dispatch
///          `batch * (kv_dim / 32)` work-items (one work-item per 32-element block).
/// @param[out] k_cache Byte-addressed destination key cache buffer.
/// @param[out] v_cache Byte-addressed destination value cache buffer.
/// @param[in] k_src Batch key tensor `[batch, kv_dim]` floats.
/// @param[in] v_src Batch value tensor `[batch, kv_dim]` floats.
/// @param[in] pos_start First destination token slot in the KV cache.
/// @param[in] kv_dim Key/value vector length per token (`num_kv_heads * head_dim`).
/// @param[in] batch Number of tokens to append.
/// @param[in] kv_type Active KV cache storage format (`1 = F16, 2 = Q8_0, 3 = Q4_0`).
__kernel void herald_kv_cache_append_batch_quant(
    __global uchar* k_cache,
    __global uchar* v_cache,
    __global const float* k_src,
    __global const float* v_src,
    uint pos_start,
    uint kv_dim,
    uint batch,
    uint kv_type)
{
    uint gid = (uint)get_global_id(0);
    size_t row_bytes = herald_kv_bytes(kv_type, (size_t)kv_dim);

    if (kv_type == 1u) {
        uint total = batch * kv_dim;
        if (gid >= total) {
            return;
        }
        uint b = gid / kv_dim;
        uint i = gid % kv_dim;
        size_t row_off = ((size_t)pos_start + (size_t)b) * row_bytes;
        vstore_half_rte(k_src[gid], (size_t)i, (__global half*)(k_cache + row_off));
        vstore_half_rte(v_src[gid], (size_t)i, (__global half*)(v_cache + row_off));
        return;
    }

    uint blocks_per_row = kv_dim >> 5;
    uint total_blocks = batch * blocks_per_row;
    if (gid >= total_blocks) {
        return;
    }
    uint b = gid / blocks_per_row;
    uint blk = gid % blocks_per_row;
    size_t row_off = ((size_t)pos_start + (size_t)b) * row_bytes;
    size_t base = (size_t)b * (size_t)kv_dim + (size_t)(blk << 5);

    if (kv_type == 2u) {
        __global uchar* kb = k_cache + row_off + (size_t)blk * 34u;
        __global uchar* vb = v_cache + row_off + (size_t)blk * 34u;
        float k_amax = 0.0f;
        float v_amax = 0.0f;
        for (uint i = 0u; i < 32u; ++i) {
            k_amax = fmax(k_amax, fabs(k_src[base + i]));
            v_amax = fmax(v_amax, fabs(v_src[base + i]));
        }
        float kd = k_amax / 127.0f;
        float vd = v_amax / 127.0f;
        float kid = (kd != 0.0f) ? (1.0f / kd) : 0.0f;
        float vid = (vd != 0.0f) ? (1.0f / vd) : 0.0f;
        vstore_half_rte(kd, 0, (__global half*)kb);
        vstore_half_rte(vd, 0, (__global half*)vb);
        for (uint i = 0u; i < 32u; ++i) {
            float kq = clamp(round(k_src[base + i] * kid), -127.0f, 127.0f);
            float vq = clamp(round(v_src[base + i] * vid), -127.0f, 127.0f);
            kb[2u + i] = (uchar)((char)((int)kq));
            vb[2u + i] = (uchar)((char)((int)vq));
        }
        return;
    }

    __global uchar* kb = k_cache + row_off + (size_t)blk * 18u;
    __global uchar* vb = v_cache + row_off + (size_t)blk * 18u;
    float k_amax = 0.0f;
    float k_maxv = 0.0f;
    float v_amax = 0.0f;
    float v_maxv = 0.0f;
    for (uint i = 0u; i < 32u; ++i) {
        float kv = k_src[base + i];
        float vv = v_src[base + i];
        if (fabs(kv) > k_amax) {
            k_amax = fabs(kv);
            k_maxv = kv;
        }
        if (fabs(vv) > v_amax) {
            v_amax = fabs(vv);
            v_maxv = vv;
        }
    }
    float kd = k_maxv / -8.0f;
    float vd = v_maxv / -8.0f;
    float kid = (kd != 0.0f) ? (1.0f / kd) : 0.0f;
    float vid = (vd != 0.0f) ? (1.0f / vd) : 0.0f;
    vstore_half_rte(kd, 0, (__global half*)kb);
    vstore_half_rte(vd, 0, (__global half*)vb);
    for (uint i = 0u; i < 16u; ++i) {
        uchar k0 = (uchar)((int)clamp(k_src[base + i] * kid + 8.5f, 0.0f, 15.0f));
        uchar k1 = (uchar)((int)clamp(k_src[base + i + 16u] * kid + 8.5f, 0.0f, 15.0f));
        uchar v0 = (uchar)((int)clamp(v_src[base + i] * vid + 8.5f, 0.0f, 15.0f));
        uchar v1 = (uchar)((int)clamp(v_src[base + i + 16u] * vid + 8.5f, 0.0f, 15.0f));
        kb[2u + i] = (uchar)(k0 | (k1 << 4));
        vb[2u + i] = (uchar)(v0 | (v1 << 4));
    }
}

/// @brief Computes causal batched grouped-query attention (GQA) via online softmax (`REQ-009`, `OCL-002`).
/// @details Must be launched as `global = (num_q_heads * 64, batch), local = (64, 1)`. Token `b`
///          attends causally over KV cache entries `[0, pos_start + b + 1)`. Supports `F32`, `F16`,
///          `Q8_0`, and `Q4_0` active KV caches via `herald_kv_load4_256` and `herald_kv_load_elem`.
/// @param[out] out Output tensor `[batch, num_q_heads, head_dim]` floats.
/// @param[in] q Query tensor `[batch, num_q_heads, head_dim]` floats.
/// @param[in] k_cache Byte-addressed token-major key cache `[max_seq, num_kv_heads, head_dim]`.
/// @param[in] v_cache Byte-addressed token-major value cache `[max_seq, num_kv_heads, head_dim]`.
/// @param[in] num_q_heads Number of query heads.
/// @param[in] num_kv_heads Number of key/value heads (divides `num_q_heads`).
/// @param[in] head_dim Attention head dimension.
/// @param[in] pos_start Sequence position of token `0` in this batch.
/// @param[in] scale Attention scaling factor (typically `1 / sqrt(head_dim)`).
/// @param[in] kv_type Active KV cache storage format (`0 = F32, 1 = F16, 2 = Q8_0, 3 = Q4_0`).
__kernel void herald_gqa_attention_batch(
    __global float* out,
    __global const float* q,
    __global const uchar* k_cache,
    __global const uchar* v_cache,
    uint num_q_heads,
    uint num_kv_heads,
    uint head_dim,
    uint pos_start,
    float scale,
    uint kv_type)
{
    uint qh = (uint)get_group_id(0);
    uint b = (uint)get_group_id(1);
    uint lid = (uint)get_local_id(0);
    uint group_size = num_q_heads / num_kv_heads;
    uint kvh = qh / group_size;
    // Causal mask: batch token b attends only to [0, pos_start + b].
    uint seq_len = pos_start + b + 1u;
    size_t q_base = ((size_t)b * (size_t)num_q_heads + (size_t)qh) * (size_t)head_dim;
    size_t row_bytes = herald_kv_bytes(kv_type, (size_t)num_kv_heads * (size_t)head_dim);
    size_t head_bytes = herald_kv_bytes(kv_type, (size_t)head_dim);
    size_t kvh_byte_off = (size_t)kvh * head_bytes;

    __local float shared_dot[64];

    if (head_dim == 256u) {
        __global const float4* q4 = (__global const float4*)q;
        size_t q4_base = q_base >> 2;

        float4 q_reg = q4[q4_base + lid];
        float4 acc_reg = (float4)(0.0f);
        float running_max = -FLT_MAX;
        float running_denom = 0.0f;

        for (uint t = 0u; t < seq_len; ++t) {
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
            float new_max = (t == 0u) ? score : fmax(running_max, score);
            float rescale = (t == 0u) ? 0.0f : exp(running_max - new_max);
            float w = exp(score - new_max);
            running_denom = fma(running_denom, rescale, w);
            running_max = new_max;
            float4 v_vec = herald_kv_load4_256(v_cache, head_off, lid, kv_type);
            acc_reg = fma(acc_reg, (float4)(rescale), (float4)(w)*v_vec);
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
        size_t head_off = (size_t)t * row_bytes + kvh_byte_off;
        float partial = 0.0f;
        for (uint d = lid; d < head_dim; d += 64u) {
            partial = fma(q[q_base + d], herald_kv_load_elem(k_cache, head_off, d, kv_type), partial);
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
            out[q_base + d] = fma(out[q_base + d], rescale, w * herald_kv_load_elem(v_cache, head_off, d, kv_type));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_denom = 1.0f / running_denom;
    for (uint d = lid; d < head_dim; d += 64u) {
        out[q_base + d] *= inv_denom;
    }
}

// ============================================================================
// Section 8: Q8_0 MTP & Wave32 Small-Batch Verification GEMM Kernels

/// @brief Computes grouped RMSNorm over `groups` independent streams (`REQ-019`, `OCL-002`).
/// @details One 128-lane workgroup processes one stream (`global = groups * 128, local = 128`).
/// @param[out] dst Output buffer `[groups * group_size]` floats.
/// @param[in] x Input buffer `[groups * group_size]` floats.
/// @param[in] weight Gamma vector (`group_size` if `weight_broadcast != 0`, else `weight_groups * group_size`).
/// @param[in] group_size Elements per stream.
/// @param[in] weight_broadcast Non-zero to broadcast `weight[0..group_size)` across streams.
/// @param[in] weight_groups Number of weight groups to wrap across batched tokens (`hc_count`).
/// @param[in] eps Positive stability epsilon.
__kernel void herald_grouped_rms_norm(
    __global float* dst,
    __global const float* x,
    __global const float* weight,
    uint group_size,
    uint weight_broadcast,
    uint weight_groups,
    float eps)
{
    uint g = (uint)get_group_id(0);
    uint lid = (uint)get_local_id(0);
    uint base = g * group_size;
    float sum_sq = 0.0f;
    for (uint i = lid; i < group_size; i += 128u) {
        float v = x[base + i];
        sum_sq = fma(v, v, sum_sq);
    }
    __local float partial[128];
    partial[lid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint offset = 64u; offset > 0u; offset >>= 1) {
        if (lid < offset) {
            partial[lid] += partial[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(partial[0] / (float)group_size + eps);
    uint w_base = (weight_broadcast != 0u) ? 0u : ((g % weight_groups) * group_size);
    for (uint i = lid; i < group_size; i += 128u) {
        dst[base + i] = x[base + i] * inv * weight[w_base + i];
    }
}

/// @brief Copies a contiguous slice from each row of a token-major matrix (`REQ-008`, `REQ-019`, `OCL-002`).
/// @param[out] dst Output buffer `[batch, slice_len]` floats.
/// @param[in] src Input token-major matrix `[batch, src_stride]` floats.
/// @param[in] src_stride Elements per token row in `src`.
/// @param[in] src_offset Starting column offset within each row.
/// @param[in] slice_len Number of floats copied per token.
/// @param[in] batch Number of tokens.
__kernel void herald_copy_float_slice_batch(
    __global float* dst,
    __global const float* src,
    uint src_stride,
    uint src_offset,
    uint slice_len,
    uint batch)
{
    uint gid = (uint)get_global_id(0);
    uint total = batch * slice_len;
    if (gid >= total) {
        return;
    }
    uint t = gid / slice_len;
    uint c = gid - t * slice_len;
    dst[gid] = src[(size_t)t * (size_t)src_stride + src_offset + c];
}

/// @brief Applies in-place Hyper-Connection bottleneck activation across a batch (`REQ-019`, `OCL-002`).
/// @details When `write_lo_only != 0`, also writes the tightly packed `[batch, lo_dim]` activated
///          slice directly to `lo_only_dst` to eliminate a separate copy dispatch.
/// @param[in,out] lo_inject Buffer holding `batch * (lo_dim + hc_count)` floats.
/// @param[out] lo_only_dst Optional output buffer holding `batch * lo_dim` floats (unused when `write_lo_only == 0`).
/// @param[in] lo_dim Low-rank bottleneck width.
/// @param[in] hc_count Number of residual streams.
/// @param[in] batch Number of tokens.
/// @param[in] write_lo_only Non-zero to write activated `[0, lo_dim)` slices into `lo_only_dst`.
__kernel void herald_hc_activate_lo(
    __global float* lo_inject,
    __global float* lo_only_dst,
    uint lo_dim,
    uint hc_count,
    uint batch,
    uint write_lo_only)
{
    uint idx = (uint)get_global_id(0);
    uint stride = lo_dim + hc_count;
    uint total = batch * stride;
    if (idx >= total) {
        return;
    }
    uint local_idx = idx % stride;
    float v = lo_inject[idx] / (float)hc_count;
    if (local_idx < lo_dim) {
        float act = v / (1.0f + exp(-v));
        lo_inject[idx] = act;
        if (write_lo_only != 0u) {
            uint t = idx / stride;
            lo_only_dst[(size_t)t * (size_t)lo_dim + local_idx] = act;
        }
    } else {
        lo_inject[idx] = v;
    }
}

/// @brief Combines `hc_count` gated Hyper-Connection streams into hidden vectors across a batch (`REQ-019`, `OCL-002`).
/// @param[out] mixed_out Output matrix `[batch, hidden_dim]` floats.
/// @param[in] xn Grouped-normed streams `[batch, hc_count * hidden_dim]` floats.
/// @param[in] gate Gate logits `[batch, hc_count * hidden_dim]` floats.
/// @param[in] hc_count Number of residual streams.
/// @param[in] hidden_dim Per-stream width.
/// @param[in] batch Number of tokens.
__kernel void herald_hc_combine_streams(
    __global float* mixed_out,
    __global const float* xn,
    __global const float* gate,
    uint hc_count,
    uint hidden_dim,
    uint batch)
{
    uint gid = (uint)get_global_id(0);
    uint total = batch * hidden_dim;
    if (gid >= total) {
        return;
    }
    uint t = gid / hidden_dim;
    uint d = gid - t * hidden_dim;
    uint base = t * hc_count * hidden_dim;
    float acc = 0.0f;
    for (uint s = 0u; s < hc_count; ++s) {
        uint idx = base + s * hidden_dim + d;
        acc += xn[idx] / (1.0f + exp(-gate[idx]));
    }
    mixed_out[gid] = acc / (float)hc_count;
}

/// @brief Injects sublayer outputs back into `hc_count` Hyper-Connection residual streams across a batch (`REQ-019`, `OCL-002`).
/// @param[in,out] res_hc Residual streams `[batch, hc_count * hidden_dim]` floats.
/// @param[in] block_out Sublayer outputs `[batch, hidden_dim]` floats.
/// @param[in] lo_inject Bottleneck + inject logits `[batch, lo_dim + hc_count]` floats.
/// @param[in] lo_dim Offset to inject scalars inside each token's `lo_inject` slice.
/// @param[in] hc_count Number of residual streams.
/// @param[in] hidden_dim Per-stream width.
/// @param[in] batch Number of tokens.
__kernel void herald_hc_residual_inject(
    __global float* res_hc,
    __global const float* block_out,
    __global const float* lo_inject,
    uint lo_dim,
    uint hc_count,
    uint hidden_dim,
    uint batch)
{
    uint gid = (uint)get_global_id(0);
    uint hc_dim = hc_count * hidden_dim;
    uint total = batch * hc_dim;
    if (gid >= total) {
        return;
    }
    uint t = gid / hc_dim;
    uint rem = gid - t * hc_dim;
    uint s = rem / hidden_dim;
    uint d = rem - s * hidden_dim;
    uint lo_base = t * (lo_dim + hc_count);
    float w = 2.0f / (1.0f + exp(-lo_inject[lo_base + lo_dim + s]));
    res_hc[gid] = fma(w, block_out[t * hidden_dim + d], res_hc[gid]);
}

/// @brief Fused Hyper-Connection residual injection and grouped RMSNorm (`REQ-008`, `REQ-019`, `OCL-002`).
/// @details Must be launched as `global = batch * hc_count * 128, local = 128`.
///          Uses a register-buffered `float4` fast path for `hidden_dim == 2048` (four `float4` registers
///          per lane, zero `res_hc` re-read after Pass 1 write) and a general scalar fallback otherwise.
/// @param[in,out] res_hc Residual streams `[batch, hc_count * hidden_dim]` floats.
/// @param[out] norm_out Normalized residual streams `[batch, hc_count * hidden_dim]` floats.
/// @param[in] block_out Sublayer outputs `[batch, hidden_dim]` floats.
/// @param[in] lo_inject Bottleneck + inject logits `[batch, lo_dim + hc_count]` floats.
/// @param[in] norm_weight RMSNorm scale weights (`hidden_dim` if `weight_broadcast != 0`, else `weight_groups * hidden_dim`).
/// @param[in] lo_dim Offset to inject scalars inside each token's `lo_inject` slice.
/// @param[in] hc_count Number of residual streams.
/// @param[in] hidden_dim Per-stream width.
/// @param[in] weight_broadcast Non-zero when all streams share one weight vector.
/// @param[in] eps Positive numerical stability epsilon.
/// @param[in] weight_groups Number of repeating weight groups in `norm_weight`.
/// @param[in] batch Number of tokens.
__kernel void herald_hc_residual_inject_and_norm(
    __global float* res_hc,
    __global float* norm_out,
    __global const float* block_out,
    __global const float* lo_inject,
    __global const float* norm_weight,
    uint lo_dim,
    uint hc_count,
    uint hidden_dim,
    uint weight_broadcast,
    float eps,
    uint weight_groups,
    uint batch)
{
    // OpenCL C 1.2: __local arrays must be declared in the outermost kernel scope.
    __local float partial[128];
    uint g = (uint)get_group_id(0);
    if (g >= batch * hc_count) {
        return;
    }
    uint lid = (uint)get_local_id(0);
    uint t = g / hc_count;
    uint s = g - t * hc_count;
    size_t base = (size_t)g * (size_t)hidden_dim;
    size_t b_base = (size_t)t * (size_t)hidden_dim;
    uint w_base = (weight_broadcast != 0u) ? 0u : ((g % weight_groups) * hidden_dim);
    float w = 2.0f / (1.0f + exp(-lo_inject[(size_t)t * (size_t)(lo_dim + hc_count) + lo_dim + s]));

    if (hidden_dim == 2048u) {
        __global float* rp = res_hc + base;
        __global float* np = norm_out + base;
        __global const float* bp = block_out + b_base;
        __global const float* wp = norm_weight + w_base;
        float4 v0 = fma(w, vload4(lid, bp), vload4(lid, rp));
        float4 v1 = fma(w, vload4(lid + 128u, bp), vload4(lid + 128u, rp));
        float4 v2 = fma(w, vload4(lid + 256u, bp), vload4(lid + 256u, rp));
        float4 v3 = fma(w, vload4(lid + 384u, bp), vload4(lid + 384u, rp));
        vstore4(v0, lid, rp);
        vstore4(v1, lid + 128u, rp);
        vstore4(v2, lid + 256u, rp);
        vstore4(v3, lid + 384u, rp);
        float sum_sq = dot(v0, v0) + dot(v1, v1) + dot(v2, v2) + dot(v3, v3);
        partial[lid] = sum_sq;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint offset = 64u; offset > 0u; offset >>= 1) {
            if (lid < offset) {
                partial[lid] += partial[lid + offset];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        float inv = rsqrt(partial[0] * (1.0f / 2048.0f) + eps);
        vstore4(v0 * inv * vload4(lid, wp), lid, np);
        vstore4(v1 * inv * vload4(lid + 128u, wp), lid + 128u, np);
        vstore4(v2 * inv * vload4(lid + 256u, wp), lid + 256u, np);
        vstore4(v3 * inv * vload4(lid + 384u, wp), lid + 384u, np);
        return;
    }

    float sum_sq = 0.0f;
    for (uint i = lid; i < hidden_dim; i += 128u) {
        float v = fma(w, block_out[b_base + i], res_hc[base + i]);
        res_hc[base + i] = v;
        sum_sq = fma(v, v, sum_sq);
    }
    partial[lid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint offset = 64u; offset > 0u; offset >>= 1) {
        if (lid < offset) {
            partial[lid] += partial[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = rsqrt(partial[0] / (float)hidden_dim + eps);
    for (uint i = lid; i < hidden_dim; i += 128u) {
        norm_out[base + i] = res_hc[base + i] * inv * norm_weight[w_base + i];
    }
}

/// @brief Converts FP32 activations to IEEE-754 binary16 for bandwidth-halved All-Reduce (`REQ-008`, `REQ-019`, `OCL-002`).
/// @details Uses OpenCL C 1.2 §6.12.7 `vstore_half` so no `cl_khr_fp16` pragma is required.
/// @param[out] dst Output buffer of `count` packed `ushort` FP16 elements.
/// @param[in] src Input buffer of `count` FP32 floats.
/// @param[in] count Number of elements to convert.
__kernel void herald_f32_to_f16(
    __global ushort* dst,
    __global const float* src,
    uint count)
{
    uint idx = (uint)get_global_id(0);
    if (idx >= count) {
        return;
    }
    vstore_half(src[idx], idx, (__global half*)dst);
}

/// @brief Converts IEEE-754 binary16 activations back to FP32 after All-Reduce (`REQ-008`, `REQ-019`, `OCL-002`).
/// @details Uses OpenCL C 1.2 §6.12.7 `vload_half` so no `cl_khr_fp16` pragma is required.
/// @param[out] dst Output buffer of `count` FP32 floats.
/// @param[in] src Input buffer of `count` packed `ushort` FP16 elements.
/// @param[in] count Number of elements to convert.
__kernel void herald_f16_to_f32(
    __global float* dst,
    __global const ushort* src,
    uint count)
{
    uint idx = (uint)get_global_id(0);
    if (idx >= count) {
        return;
    }
    dst[idx] = vload_half(idx, (__global const half*)src);
}

/// @brief Softmax + top-K expert selection + renormalization on device (`REQ-019`, `OCL-002`).
/// @details Must be launched as `global = (256, batch), local = (256, 1)`.
///          Uses parallel 256-lane LDS argmax reductions for `num_experts <= 256` (matching
///          `Qwen4-35B-A3B`) with deterministic lower-index tie breaking.
/// @param[out] expert_ids Output `uint` indices `[batch, top_k]`.
/// @param[out] expert_weights Output normalized weights `[batch, top_k]`.
/// @param[in] router_logits Input router logits `[batch, num_experts]`.
/// @param[in] num_experts Total expert count.
/// @param[in] top_k Active experts selected (`1 <= top_k <= 16`).
__kernel void herald_moe_topk_router(
    __global uint* expert_ids,
    __global float* expert_weights,
    __global const float* router_logits,
    uint num_experts,
    uint top_k)
{
    uint lid = (uint)get_local_id(0);
    uint t = (uint)get_group_id(1);
    __global const float* r_in = router_logits + (size_t)t * (size_t)num_experts;
    __global uint* id_out = expert_ids + (size_t)t * (size_t)top_k;
    __global float* w_out = expert_weights + (size_t)t * (size_t)top_k;

    __local float lval[256];
    __local uint lidx[256];
    __local float probs[256];
    float my_max = -INFINITY;
    for (uint e = lid; e < num_experts; e += 256u) {
        float v = r_in[e];
        if (v > my_max) {
            my_max = v;
        }
    }
    lval[lid] = my_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 128u; off > 0u; off >>= 1) {
        if (lid < off && lval[lid + off] > lval[lid]) {
            lval[lid] = lval[lid + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float max_val = lval[0];

    float my_sum = 0.0f;
    for (uint e = lid; e < num_experts; e += 256u) {
        float ev = exp(r_in[e] - max_val);
        my_sum += ev;
        if (num_experts <= 256u) {
            probs[e] = ev;
        }
    }
    lval[lid] = my_sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint off = 128u; off > 0u; off >>= 1) {
        if (lid < off) {
            lval[lid] += lval[lid + off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_sum = (lval[0] > 0.0f) ? (1.0f / lval[0]) : 0.0f;

    if (num_experts <= 256u) {
        if (lid < num_experts) {
            probs[lid] *= inv_sum;
        } else {
            probs[lid] = -1.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0u; k < top_k; ++k) {
            lval[lid] = probs[lid];
            lidx[lid] = lid;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint off = 128u; off > 0u; off >>= 1) {
                if (lid < off) {
                    float rv = lval[lid + off];
                    uint ri = lidx[lid + off];
                    float lv = lval[lid];
                    uint li = lidx[lid];
                    if (rv > lv || (rv == lv && ri < li)) {
                        lval[lid] = rv;
                        lidx[lid] = ri;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (lid == 0u) {
                uint best_i = lidx[0];
                id_out[k] = best_i;
                w_out[k] = lval[0];
                probs[best_i] = -1.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0u) {
            float top_sum = 0.0f;
            for (uint k = 0u; k < top_k; ++k) {
                top_sum += w_out[k];
            }
            float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.0f;
            for (uint k = 0u; k < top_k; ++k) {
                w_out[k] *= inv_top;
            }
        }
        return;
    }

    if (lid == 0u) {
        float top_sum = 0.0f;
        for (uint k = 0u; k < top_k; ++k) {
            uint best_idx = 0u;
            float best_prob = -1.0f;
            for (uint e = 0u; e < num_experts; ++e) {
                uint used = 0u;
                for (uint p = 0u; p < k; ++p) {
                    if (id_out[p] == e) {
                        used = 1u;
                        break;
                    }
                }
                if (used != 0u) {
                    continue;
                }
                float prob = exp(r_in[e] - max_val) * inv_sum;
                if (prob > best_prob) {
                    best_prob = prob;
                    best_idx = e;
                }
            }
            id_out[k] = best_idx;
            w_out[k] = best_prob;
            top_sum += best_prob;
        }
        float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 0.0f;
        for (uint k = 0u; k < top_k; ++k) {
            w_out[k] *= inv_top;
        }
    }
}

/// @brief Combines weighted routed expert outputs with the sigmoid-gated shared expert across a batch (`REQ-019`, `OCL-002`).
/// @param[out] dst Output matrix `[batch, hidden_dim]` floats.
/// @param[in] expert_outs Stacked expert outputs `[batch * top_k, hidden_dim]` floats.
/// @param[in] expert_weights Normalized routing weights `[batch, top_k]` floats.
/// @param[in] shared_out Shared expert outputs `[batch, hidden_dim]` floats.
/// @param[in] shared_gate_logit Shared expert gate logits `[batch]` floats.
/// @param[in] hidden_dim Hidden dimension length.
/// @param[in] top_k Active expert count per token.
/// @param[in] batch Number of tokens.
__kernel void herald_moe_weighted_combine(
    __global float* dst,
    __global const float* expert_outs,
    __global const float* expert_weights,
    __global const float* shared_out,
    __global const float* shared_gate_logit,
    uint hidden_dim,
    uint top_k,
    uint batch)
{
    uint gid = (uint)get_global_id(0);
    uint total = batch * hidden_dim;
    if (gid >= total) {
        return;
    }
    uint t = gid / hidden_dim;
    uint d = gid - t * hidden_dim;
    float sh_scale = 1.0f / (1.0f + exp(-shared_gate_logit[t]));
    float acc = shared_out[gid] * sh_scale;
    uint w_base = t * top_k;
    for (uint k = 0u; k < top_k; ++k) {
        acc = fma(expert_outs[(w_base + k) * hidden_dim + d], expert_weights[w_base + k], acc);
    }
    dst[gid] = acc;
}

/// @brief Builds a CSR expert-to-slot schedule grouping active MoE slots by expert ID (`REQ-008`, `REQ-019`, `OCL-002`).
/// @details Must be launched as `global = 256, local = 256`. Uses a parallel LDS histogram,
///          exclusive prefix sum, and atomic scatter for `num_experts <= 256` (covering
///          `Qwen4-35B-A3B`), with a single-lane sequential fallback for larger expert counts.
/// @param[out] expert_offsets Output CSR offsets `[num_experts + 1]` uint.
/// @param[out] sorted_slots Output active slot permutation `[active_count]` uint.
/// @param[in] expert_ids Input expert IDs `[active_count]` uint in `[0, num_experts)`.
/// @param[in] active_count Total active slots (`batch * top_k`).
/// @param[in] num_experts Total number of experts in the layer.
__kernel void herald_moe_build_schedule(
    __global uint* expert_offsets,
    __global uint* sorted_slots,
    __global const uint* expert_ids,
    uint active_count,
    uint num_experts)
{
    uint lid = (uint)get_local_id(0);
    __local uint counts[256];
    __local uint offs[256];
    if (num_experts <= 256u) {
        counts[lid] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint k = lid; k < active_count; k += 256u) {
            uint e = expert_ids[k];
            if (e < num_experts) {
                atomic_inc(&counts[e]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Inclusive Hillis-Steele scan in LDS (double-barrier avoids RAW/WAR hazards).
        offs[lid] = (lid < num_experts) ? counts[lid] : 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint step = 1u; step < 256u; step <<= 1) {
            uint add_val = (lid >= step) ? offs[lid - step] : 0u;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid >= step) {
                offs[lid] += add_val;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        if (lid == 0u) {
            expert_offsets[0] = 0u;
        }
        if (lid < num_experts) {
            uint incl = offs[lid];
            expert_offsets[lid + 1u] = incl;
            counts[lid] = incl - counts[lid];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint k = lid; k < active_count; k += 256u) {
            uint e = expert_ids[k];
            if (e < num_experts) {
                uint pos = atomic_inc(&counts[e]);
                sorted_slots[pos] = k;
            }
        }
        return;
    }

    if (lid == 0u) {
        for (uint e = 0u; e <= num_experts; ++e) {
            expert_offsets[e] = 0u;
        }
        for (uint k = 0u; k < active_count; ++k) {
            uint e = expert_ids[k];
            if (e < num_experts) {
                expert_offsets[e + 1u] += 1u;
            }
        }
        for (uint e = 0u; e < num_experts; ++e) {
            expert_offsets[e + 1u] += expert_offsets[e];
        }
        for (uint e = 0u; e < num_experts; ++e) {
            uint start = expert_offsets[e];
            uint cur = start;
            for (uint k = 0u; k < active_count; ++k) {
                if (expert_ids[k] == e) {
                    sorted_slots[cur++] = k;
                }
            }
        }
    }
}
