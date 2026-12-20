// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / OCL-002.
#include "opencl/Kernels.hpp"

namespace OpenCL {

namespace {

    /// @brief Portable OpenCL C 1.2 kernel program implementing all 46 `Compute::Backend` primitives.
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
    uint chunk = l >> 3;
    uint sub = (l & 7u) * 4u;
    uint blocks_per_row = cols / 256u;
    float acc = 0.0f;
    __local float partial[32];
    __global const uchar* row_ptr = weights + ((size_t)r * (size_t)blocks_per_row * 144u);

    for (uint b = 0u; b < blocks_per_row; ++b) {
        __global const uchar* blk = row_ptr + (size_t)b * 144u;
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

        uint q4w = ((__global const uint*)(blk + 16u))[l];
        uint v_off = b * 256u + chunk * 64u + sub;
        float4 vlo = vload4(0, vec + v_off);
        float4 vhi = vload4(0, vec + v_off + 32u);
        float4 wlo = (float4)(
            (float)(q4w & 0x0Fu),
            (float)((q4w >> 8) & 0x0Fu),
            (float)((q4w >> 16) & 0x0Fu),
            (float)((q4w >> 24) & 0x0Fu));
        float4 whi = (float4)(
            (float)((q4w >> 4) & 0x0Fu),
            (float)((q4w >> 12) & 0x0Fu),
            (float)((q4w >> 20) & 0x0Fu),
            (float)((q4w >> 28) & 0x0Fu));

        float sum_lo = vlo.x + vlo.y + vlo.z + vlo.w;
        float sum_hi = vhi.x + vhi.y + vhi.z + vhi.w;
        acc = fma(d * (float)sc0, dot(wlo, vlo), fma(-(dmin * (float)m0), sum_lo, acc));
        acc = fma(d * (float)sc1, dot(whi, vhi), fma(-(dmin * (float)m1), sum_hi, acc));
    }
    partial[l] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 16u) { partial[l] += partial[l + 16u]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) { partial[l] += partial[l + 8u]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) { partial[l] += partial[l + 4u]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) { partial[l] += partial[l + 2u]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        dst[r] = partial[0] + partial[1];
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
                sc0 = (s0 >> sh0) & 63u; m0 = (s1 >> sh0) & 63u;
                sc1 = (s0 >> sh1) & 63u; m1 = (s1 >> sh1) & 63u;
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
                sc0 = (s0 >> sh0) & 63u; m0 = (s1 >> sh0) & 63u;
                sc1 = (s0 >> sh1) & 63u; m1 = (s1 >> sh1) & 63u;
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
    if (l < 16u) { pg[l] += pg[l + 16u]; pu[l] += pu[l + 16u]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 8u) { pg[l] += pg[l + 8u]; pu[l] += pu[l + 8u]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 4u) { pg[l] += pg[l + 4u]; pu[l] += pu[l + 4u]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l < 2u) { pg[l] += pg[l + 2u]; pu[l] += pu[l + 2u]; }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (l == 0u) {
        float g = pg[0] + pg[1];
        dst[r] = (g / (1.0f + exp(-g))) * (pu[0] + pu[1]);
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
        uint slot = atomic_inc(out_count);
        if (slot < max_out) {
            out_vals[slot] = v;
            out_ids[slot] = i;
        }
    }
}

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
            acc[0][0] = fma(a0, b0, acc[0][0]); acc[0][1] = fma(a0, b1, acc[0][1]); acc[0][2] = fma(a0, b2, acc[0][2]); acc[0][3] = fma(a0, b3, acc[0][3]);
            acc[1][0] = fma(a1, b0, acc[1][0]); acc[1][1] = fma(a1, b1, acc[1][1]); acc[1][2] = fma(a1, b2, acc[1][2]); acc[1][3] = fma(a1, b3, acc[1][3]);
            acc[2][0] = fma(a2, b0, acc[2][0]); acc[2][1] = fma(a2, b1, acc[2][1]); acc[2][2] = fma(a2, b2, acc[2][2]); acc[2][3] = fma(a2, b3, acc[2][3]);
            acc[3][0] = fma(a3, b0, acc[3][0]); acc[3][1] = fma(a3, b1, acc[3][1]); acc[3][2] = fma(a3, b2, acc[3][2]); acc[3][3] = fma(a3, b3, acc[3][3]);
        }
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
                Bs[bt][bc + 0u] = v0.x; Bs[bt][bc + 1u] = v0.y; Bs[bt][bc + 2u] = v0.z; Bs[bt][bc + 3u] = v0.w;
                Bs[bt][bc + 4u] = v1.x; Bs[bt][bc + 5u] = v1.y; Bs[bt][bc + 6u] = v1.z; Bs[bt][bc + 7u] = v1.w;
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
                acc[0][0] = fma(a0, b0, acc[0][0]); acc[0][1] = fma(a0, b1, acc[0][1]); acc[0][2] = fma(a0, b2, acc[0][2]); acc[0][3] = fma(a0, b3, acc[0][3]);
                acc[1][0] = fma(a1, b0, acc[1][0]); acc[1][1] = fma(a1, b1, acc[1][1]); acc[1][2] = fma(a1, b2, acc[1][2]); acc[1][3] = fma(a1, b3, acc[1][3]);
                acc[2][0] = fma(a2, b0, acc[2][0]); acc[2][1] = fma(a2, b1, acc[2][1]); acc[2][2] = fma(a2, b2, acc[2][2]); acc[2][3] = fma(a2, b3, acc[2][3]);
                acc[3][0] = fma(a3, b0, acc[3][0]); acc[3][1] = fma(a3, b1, acc[3][1]); acc[3][2] = fma(a3, b2, acc[3][2]); acc[3][3] = fma(a3, b3, acc[3][3]);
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
                Bs[bt][bc + 0u] = v0.x; Bs[bt][bc + 1u] = v0.y; Bs[bt][bc + 2u] = v0.z; Bs[bt][bc + 3u] = v0.w;
                Bs[bt][bc + 4u] = v1.x; Bs[bt][bc + 5u] = v1.y; Bs[bt][bc + 6u] = v1.z; Bs[bt][bc + 7u] = v1.w;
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
                acc[0][0] = fma(a0, b0, acc[0][0]); acc[0][1] = fma(a0, b1, acc[0][1]); acc[0][2] = fma(a0, b2, acc[0][2]); acc[0][3] = fma(a0, b3, acc[0][3]);
                acc[1][0] = fma(a1, b0, acc[1][0]); acc[1][1] = fma(a1, b1, acc[1][1]); acc[1][2] = fma(a1, b2, acc[1][2]); acc[1][3] = fma(a1, b3, acc[1][3]);
                acc[2][0] = fma(a2, b0, acc[2][0]); acc[2][1] = fma(a2, b1, acc[2][1]); acc[2][2] = fma(a2, b2, acc[2][2]); acc[2][3] = fma(a2, b3, acc[2][3]);
                acc[3][0] = fma(a3, b0, acc[3][0]); acc[3][1] = fma(a3, b1, acc[3][1]); acc[3][2] = fma(a3, b2, acc[3][2]); acc[3][3] = fma(a3, b3, acc[3][3]);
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
                Bs[bt][bc + 0u] = v0.x; Bs[bt][bc + 1u] = v0.y; Bs[bt][bc + 2u] = v0.z; Bs[bt][bc + 3u] = v0.w;
                Bs[bt][bc + 4u] = v1.x; Bs[bt][bc + 5u] = v1.y; Bs[bt][bc + 6u] = v1.z; Bs[bt][bc + 7u] = v1.w;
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
                acc[0][0] = fma(a0, b0, acc[0][0]); acc[0][1] = fma(a0, b1, acc[0][1]); acc[0][2] = fma(a0, b2, acc[0][2]); acc[0][3] = fma(a0, b3, acc[0][3]);
                acc[1][0] = fma(a1, b0, acc[1][0]); acc[1][1] = fma(a1, b1, acc[1][1]); acc[1][2] = fma(a1, b2, acc[1][2]); acc[1][3] = fma(a1, b3, acc[1][3]);
                acc[2][0] = fma(a2, b0, acc[2][0]); acc[2][1] = fma(a2, b1, acc[2][1]); acc[2][2] = fma(a2, b2, acc[2][2]); acc[2][3] = fma(a2, b3, acc[2][3]);
                acc[3][0] = fma(a3, b0, acc[3][0]); acc[3][1] = fma(a3, b1, acc[3][1]); acc[3][2] = fma(a3, b2, acc[3][2]); acc[3][3] = fma(a3, b3, acc[3][3]);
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
        float new_max = (t == t_start) ? score : fmax(running_max, score);
        float rescale = (t == t_start) ? 0.0f : exp(running_max - new_max);
        float w = exp(score - new_max);
        running_denom = fma(running_denom, rescale, w);
        running_max = new_max;
        acc_reg = fma(acc_reg, (float4)(rescale), (float4)(w) * v4[kv4_idx]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    ((__global float4*)partial_out)[meta_idx * 64u + lid] = acc_reg;
    if (lid == 0u) {
        partial_max[meta_idx] = running_max;
        partial_denom[meta_idx] = running_denom;
    }
}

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
        if (ds > 0.0f) {
            float scale = exp(partial_max[meta_base + s] - global_max);
            num = fma(p4[(meta_base + s) * 64u + lid], (float4)(scale), num);
            den = fma(ds, scale, den);
        }
    }
    ((__global float4*)out)[(size_t)qh * 64u + lid] = num * (1.0f / den);
}
)CL";

} // namespace

std::string_view embeddedKernelSource() noexcept
{
    return kernelProgramSource;
}

} // namespace OpenCL
