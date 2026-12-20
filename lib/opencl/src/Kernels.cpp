// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / OCL-002.
#include "opencl/Kernels.hpp"

namespace OpenCL {

namespace {

    /// @brief Portable OpenCL C 1.2 kernel program implementing all 18 `Compute::Backend` primitives.
    inline constexpr char kernelProgramSource[] = R"CL(
static float herald_fp16_to_f32(ushort bits) {
    uint sign = ((uint)(bits & 0x8000u)) << 16;
    uint exponent = (bits >> 10) & 0x1Fu;
    uint mantissa = bits & 0x03FFu;

    if (exponent == 0u) {
        if (mantissa == 0u) {
            return as_float(sign);
        }
        exponent = 1u;
        while ((mantissa & 0x0400u) == 0u) {
            mantissa <<= 1;
            exponent -= 1u;
        }
        mantissa &= 0x03FFu;
        return as_float(sign | ((exponent + 112u) << 23) | (mantissa << 13));
    }
    if (exponent == 31u) {
        return as_float(sign | 0x7F800000u | (mantissa << 13));
    }
    return as_float(sign | ((exponent + 112u) << 23) | (mantissa << 13));
}

static ushort herald_load_u16(__global const uchar* p) {
    return (ushort)((uint)p[0] | ((uint)p[1] << 8));
}

static void herald_unpack_scale_min_k4(int index, __global const uchar* scales, uchar* scale_out, uchar* min_out) {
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
    __local float shared[64];

    float sum_sq = 0.0f;
    for (uint i = lid; i < count; i += 64u) {
        float v = x[i];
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

    float inv_rms = 1.0f / sqrt(shared[0] / (float)count + eps);
    for (uint i = lid; i < count; i += 64u) {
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
    for (uint b = 0; b < blocks_per_row; ++b) {
        __global const uchar* blk = weights + (((size_t)r * (size_t)blocks_per_row + (size_t)b) * 144u);
        float d = herald_fp16_to_f32(herald_load_u16(blk));
        float dmin = herald_fp16_to_f32(herald_load_u16(blk + 2u));
        __global const uchar* scales = blk + 4u;
        __global const uchar* q = blk + 16u;
        uint col_base = b * 256u;
        uint out_offset = 0u;
        int sub_block = 0;
        for (int j = 0; j < 256; j += 64) {
            uchar sc = 0;
            uchar m = 0;
            herald_unpack_scale_min_k4(sub_block + 0, scales, &sc, &m);
            float d1 = d * (float)sc;
            float m1 = dmin * (float)m;
            herald_unpack_scale_min_k4(sub_block + 1, scales, &sc, &m);
            float d2 = d * (float)sc;
            float m2 = dmin * (float)m;
            uchar qv = q[l];
            acc += (d1 * (float)(qv & 0x0Fu) - m1) * vec[col_base + out_offset + l];
            acc += (d2 * (float)(qv >> 4) - m2) * vec[col_base + out_offset + 32u + l];
            q += 32u;
            out_offset += 64u;
            sub_block += 2;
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
    for (uint b = 0; b < blocks_per_row; ++b) {
        __global const uchar* blk = weights + (((size_t)r * (size_t)blocks_per_row + (size_t)b) * 176u);
        float d = herald_fp16_to_f32(herald_load_u16(blk));
        float dmin = herald_fp16_to_f32(herald_load_u16(blk + 2u));
        __global const uchar* scales = blk + 4u;
        __global const uchar* qh = blk + 16u;
        __global const uchar* ql = blk + 48u;
        uchar qh_val = qh[l];
        uint col_base = b * 256u;
        uint out_offset = 0u;
        int sub_block = 0;
        uchar u1 = 1u;
        uchar u2 = 2u;
        for (int j = 0; j < 256; j += 64) {
            uchar sc = 0;
            uchar m = 0;
            herald_unpack_scale_min_k4(sub_block + 0, scales, &sc, &m);
            float d1 = d * (float)sc;
            float m1 = dmin * (float)m;
            herald_unpack_scale_min_k4(sub_block + 1, scales, &sc, &m);
            float d2 = d * (float)sc;
            float m2 = dmin * (float)m;
            uchar ql_val = ql[l];
            float q1 = (float)((ql_val & 0x0Fu) + ((qh_val & u1) ? 16u : 0u));
            float q2 = (float)((ql_val >> 4) + ((qh_val & u2) ? 16u : 0u));
            acc += (d1 * q1 - m1) * vec[col_base + out_offset + l];
            acc += (d2 * q2 - m2) * vec[col_base + out_offset + 32u + l];
            ql += 32u;
            out_offset += 64u;
            sub_block += 2;
            u1 = (uchar)(u1 << 2);
            u2 = (uchar)(u2 << 2);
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
    uint is = l / 16u;
    uint blocks_per_row = cols / 256u;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        __global const uchar* blk = weights + (((size_t)r * (size_t)blocks_per_row + (size_t)b) * 210u);
        __global const uchar* ql = blk;
        __global const uchar* qh = blk + 128u;
        __global const char* sc = (__global const char*)(blk + 192u);
        float d = herald_fp16_to_f32(herald_load_u16(blk + 208u));
        uint col_base = b * 256u;
        for (uint n = 0u; n < 256u; n += 128u) {
            uchar ql0 = ql[l + 0u];
            uchar ql1 = ql[l + 32u];
            uchar qhv = qh[l];
            int q1 = (int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
            acc += (d * (float)sc[is + 0u] * (float)q1) * vec[col_base + n + l + 0u];
            acc += (d * (float)sc[is + 2u] * (float)q2) * vec[col_base + n + l + 32u];
            acc += (d * (float)sc[is + 4u] * (float)q3) * vec[col_base + n + l + 64u];
            acc += (d * (float)sc[is + 6u] * (float)q4) * vec[col_base + n + l + 96u];
            ql += 64u;
            qh += 32u;
            sc += 8u;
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

    if (head_dim <= 256u) {
        for (uint i = lid; i < head_dim; i += 64u) {
            k_loc[i] = k[vec_base + i];
            q_loc[i] = q[vec_base + i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint j = lid; j < head_dim; j += 64u) {
            float pred = 0.0f;
            for (uint i = 0u; i < head_dim; ++i) {
                pred += (state[s_base + i * head_dim + j] * g) * k_loc[i];
            }
            float b_err = b * (v[vec_base + j] - pred);
            float acc = 0.0f;
            for (uint i = 0u; i < head_dim; ++i) {
                uint s_idx = s_base + i * head_dim + j;
                float s_new = state[s_idx] * g + b_err * k_loc[i];
                state[s_idx] = s_new;
                acc += s_new * q_loc[i];
            }
            out[vec_base + j] = acc;
        }
        return;
    }

    // Fallback for head_dim > 256 reading k/q from global memory.
    for (uint j = lid; j < head_dim; j += 64u) {
        float pred = 0.0f;
        for (uint i = 0u; i < head_dim; ++i) {
            pred += (state[s_base + i * head_dim + j] * g) * k[vec_base + i];
        }
        float b_err = b * (v[vec_base + j] - pred);
        float acc = 0.0f;
        for (uint i = 0u; i < head_dim; ++i) {
            uint s_idx = s_base + i * head_dim + j;
            float s_new = state[s_idx] * g + b_err * k[vec_base + i];
            state[s_idx] = s_new;
            acc += s_new * q[vec_base + i];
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
)CL";

} // namespace

std::string_view embeddedKernelSource() noexcept
{
    return kernelProgramSource;
}

} // namespace OpenCL
