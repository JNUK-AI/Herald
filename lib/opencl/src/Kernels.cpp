// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / OCL-002.
#include "opencl/Kernels.hpp"

namespace OpenCL {

namespace {

    /// @brief Portable OpenCL C 1.2 kernel program implementing all 24 `Compute::Backend` primitives.
    inline constexpr char kernelProgramSource[] = R"CL(
static inline void herald_unpack_scale_min_k4(int index, __global const uchar* scales, uchar* scale_out, uchar* min_out) {
    if (index < 4) {
        *scale_out = (uchar)(scales[index] & 63u);
        *min_out = (uchar)(scales[index + 4] & 63u);
    } else {
        *scale_out = (uchar)((scales[index + 4] & 0x0Fu) | ((scales[index - 4] >> 6) << 4));
        *min_out = (uchar)((scales[index + 4] >> 4) | ((scales[index] >> 6) << 4));
    }
}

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

__kernel void herald_rms_norm(
    __global float* dst,
    __global const float* x,
    __global const float* weight,
    uint count,
    float eps)
{
    uint lid = (uint)get_local_id(0);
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

    float inv_rms = 1.0f / sqrt(shared[0] / (float)count + eps);
    for (uint i = lid; i < count; i += 256u) {
        dst[i] = x[i] * inv_rms * weight[i];
    }
}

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
        uint d = rotary_dim + (idx - half_rot);
        dst[head_offset + d] = src[head_offset + d];
    }
}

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
    for (uint c = lid; c < cols; c += 32u) {
        acc += weights[row_offset + c] * vec[c];
    }
    __local float partial[32];
    partial[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        if (lid < offset) {
            partial[lid] += partial[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        dst[r] = partial[0];
    }
}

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
    uint blocks_per_row = cols / 256u;
    float acc = 0.0f;
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 144u);
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 144u;
        float d = vload_half(0, (__global const half*)blk);
        float dmin = vload_half(1, (__global const half*)blk);
        __global const uchar* scales = blk + 4u;
        __global const uchar* q = blk + 16u;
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
            uchar qv = q[j * 32 + l];
            acc = fma(fma(d1, (float)(qv & 0x0Fu), -m1f), vb[j * 64], acc);
            acc = fma(fma(d2, (float)(qv >> 4), -m2f), vb[j * 64 + 32], acc);
        }
    }
    __local float partial[32];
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
            float q1 = (float)((ql_val & 0x0Fu) | (((qh_val >> (j * 2)) & 1u) << 4));
            float q2 = (float)((ql_val >> 4) | (((qh_val >> (j * 2 + 1)) & 1u) << 4));
            acc = fma(fma(d1, q1, -m1f), vb[j * 64], acc);
            acc = fma(fma(d2, q2, -m2f), vb[j * 64 + 32], acc);
        }
    }
    __local float partial[32];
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
    uint is = l >> 4;
    uint blocks_per_row = cols / 256u;
    float acc = 0.0f;
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 210u);
    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 210u;
        __global const uchar* ql = blk;
        __global const uchar* qh = blk + 128u;
        __global const char* sc = (__global const char*)(blk + 192u);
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
    __local float partial[32];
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

        float4 q_reg = q4[q4_base + lid];
        float4 acc_reg = (float4)(0.0f);
        float running_max = -FLT_MAX;
        float running_denom = 0.0f;

        for (uint t = 0u; t < seq_len; ++t) {
            uint kv4_idx = t * stride4 + kvh_off4 + lid;
            shared_dot[lid] = dot(q_reg, k4[kv4_idx]);
            barrier(CLK_LOCAL_MEM_FENCE);

            if (lid < 32u) { shared_dot[lid] += shared_dot[lid + 32u]; }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid < 16u) { shared_dot[lid] += shared_dot[lid + 16u]; }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid < 8u) { shared_dot[lid] += shared_dot[lid + 8u]; }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid < 4u) { shared_dot[lid] += shared_dot[lid + 4u]; }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (lid < 2u) { shared_dot[lid] += shared_dot[lid + 2u]; }
            barrier(CLK_LOCAL_MEM_FENCE);

            float score = (shared_dot[0] + shared_dot[1]) * scale;
            float new_max = (t == 0u) ? score : fmax(running_max, score);
            float rescale = (t == 0u) ? 0.0f : exp(running_max - new_max);
            float w = exp(score - new_max);
            running_denom = fma(running_denom, rescale, w);
            running_max = new_max;

            acc_reg = fma(acc_reg, (float4)(rescale), (float4)(w) * v4[kv4_idx]);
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

    for (uint k = 0u; k + 1u < state_width; ++k) {
        conv_state[s_base + k] = conv_state[s_base + k + 1u];
    }
    conv_state[s_base + state_width - 1u] = x;

    out[c] = acc / (1.0f + exp(-acc));
}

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
        float softplus = (x > 20.0f) ? x : log1p(exp(x));
        decay_out[vh] = exp(ssm_a[vh] * softplus);
        beta_out[vh] = 1.0f / (1.0f + exp(-beta_raw[vh]));
    }
}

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
        float gd = vload_half(0, (__global const half*)gb);
        float gm = vload_half(1, (__global const half*)gb);
        float ud = vload_half(0, (__global const half*)ub);
        float um = vload_half(1, (__global const half*)ub);
        __global const float* vb = vec + b * 256u + l;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uchar sc0 = 0;
            uchar m0 = 0;
            uchar sc1 = 0;
            uchar m1 = 0;
            herald_unpack_scale_min_k4(j * 2, gb + 4u, &sc0, &m0);
            herald_unpack_scale_min_k4(j * 2 + 1, gb + 4u, &sc1, &m1);
            float gd1 = gd * (float)sc0;
            float gm1 = gm * (float)m0;
            float gd2 = gd * (float)sc1;
            float gm2 = gm * (float)m1;
            herald_unpack_scale_min_k4(j * 2, ub + 4u, &sc0, &m0);
            herald_unpack_scale_min_k4(j * 2 + 1, ub + 4u, &sc1, &m1);
            float ud1 = ud * (float)sc0;
            float um1 = um * (float)m0;
            float ud2 = ud * (float)sc1;
            float um2 = um * (float)m1;
            float v0 = vb[j * 64];
            float v1 = vb[j * 64 + 32];
            uchar gq = gb[16 + j * 32 + l];
            uchar uq = ub[16 + j * 32 + l];
            acc_g = fma(fma(gd1, (float)(gq & 0x0Fu), -gm1), v0, acc_g);
            acc_g = fma(fma(gd2, (float)(gq >> 4), -gm2), v1, acc_g);
            acc_u = fma(fma(ud1, (float)(uq & 0x0Fu), -um1), v0, acc_u);
            acc_u = fma(fma(ud2, (float)(uq >> 4), -um2), v1, acc_u);
        }
    }
    pg[l] = acc_g;
    pu[l] = acc_u;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        if (l < offset) {
            pg[l] += pg[l + offset];
            pu[l] += pu[l + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (l == 0u) {
        float g = pg[0];
        dst[r] = (g / (1.0f + exp(-g))) * pu[0];
    }
}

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
)CL";

} // namespace

std::string_view embeddedKernelSource() noexcept
{
    return kernelProgramSource;
}

} // namespace OpenCL
