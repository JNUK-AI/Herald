// REQ-007, REQ-008, REQ-009, REQ-010, REQ-011 / OCL-002.
#include "opencl/Kernels.hpp"

namespace OpenCL {

namespace {

    /// @brief Portable OpenCL C 1.2 kernel program implementing all 10 `Compute::Backend` primitives.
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
    if (get_global_id(0) != 0) {
        return;
    }
    float sum_sq = 0.0f;
    for (uint i = 0; i < count; ++i) {
        float v = x[i];
        sum_sq += v * v;
    }
    float inv_rms = 1.0f / sqrt(sum_sq / (float)count + eps);
    for (uint i = 0; i < count; ++i) {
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
    if (get_global_id(0) != 0) {
        return;
    }
    float max_val = x[0];
    for (uint i = 1; i < count; ++i) {
        float v = x[i];
        if (v > max_val) {
            max_val = v;
        }
    }
    float sum = 0.0f;
    for (uint i = 0; i < count; ++i) {
        float e = exp(x[i] - max_val);
        dst[i] = e;
        sum += e;
    }
    float inv_sum = 1.0f / sum;
    for (uint i = 0; i < count; ++i) {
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
    uint r = (uint)get_global_id(0);
    if (r >= rows) {
        return;
    }
    uint row_offset = r * cols;
    float acc = 0.0f;
    for (uint c = 0; c < cols; ++c) {
        acc += weights[row_offset + c] * vec[c];
    }
    dst[r] = acc;
}

__kernel void herald_matvec_q4_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* vec,
    uint rows,
    uint cols)
{
    uint r = (uint)get_global_id(0);
    if (r >= rows) {
        return;
    }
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
            for (uint l = 0; l < 32u; ++l) {
                float w = d1 * (float)(q[l] & 0x0Fu) - m1;
                acc += w * vec[col_base + out_offset + l];
            }
            for (uint l = 0; l < 32u; ++l) {
                float w = d2 * (float)(q[l] >> 4) - m2;
                acc += w * vec[col_base + out_offset + 32u + l];
            }
            q += 32u;
            out_offset += 64u;
            sub_block += 2;
        }
    }
    dst[r] = acc;
}

__kernel void herald_matvec_q5_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* vec,
    uint rows,
    uint cols)
{
    uint r = (uint)get_global_id(0);
    if (r >= rows) {
        return;
    }
    uint blocks_per_row = cols / 256u;
    float acc = 0.0f;
    for (uint b = 0; b < blocks_per_row; ++b) {
        __global const uchar* blk = weights + (((size_t)r * (size_t)blocks_per_row + (size_t)b) * 176u);
        float d = herald_fp16_to_f32(herald_load_u16(blk));
        float dmin = herald_fp16_to_f32(herald_load_u16(blk + 2u));
        __global const uchar* scales = blk + 4u;
        __global const uchar* qh = blk + 16u;
        __global const uchar* ql = blk + 48u;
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
            for (uint l = 0; l < 32u; ++l) {
                float q = (float)((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u));
                acc += (d1 * q - m1) * vec[col_base + out_offset + l];
            }
            for (uint l = 0; l < 32u; ++l) {
                float q = (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16u : 0u));
                acc += (d2 * q - m2) * vec[col_base + out_offset + 32u + l];
            }
            ql += 32u;
            out_offset += 64u;
            sub_block += 2;
            u1 = (uchar)(u1 << 2);
            u2 = (uchar)(u2 << 2);
        }
    }
    dst[r] = acc;
}

__kernel void herald_matvec_q6_k(
    __global float* dst,
    __global const uchar* weights,
    __global const float* vec,
    uint rows,
    uint cols)
{
    uint r = (uint)get_global_id(0);
    if (r >= rows) {
        return;
    }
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
            for (uint l = 0u; l < 32u; ++l) {
                uint is = l / 16u;
                int q1 = (int)((ql[l + 0u] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32u] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l + 0u] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32u] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                acc += (d * (float)sc[is + 0u] * (float)q1) * vec[col_base + n + l + 0u];
                acc += (d * (float)sc[is + 2u] * (float)q2) * vec[col_base + n + l + 32u];
                acc += (d * (float)sc[is + 4u] * (float)q3) * vec[col_base + n + l + 64u];
                acc += (d * (float)sc[is + 6u] * (float)q4) * vec[col_base + n + l + 96u];
            }
            ql += 64u;
            qh += 32u;
            sc += 8u;
        }
    }
    dst[r] = acc;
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
    uint h = (uint)get_global_id(0);
    if (h >= num_heads) {
        return;
    }
    float g = decay[h];
    float b = beta[h];
    uint vec_base = h * head_dim;
    uint s_base = h * head_dim * head_dim;

    for (uint idx = 0u; idx < head_dim * head_dim; ++idx) {
        state[s_base + idx] *= g;
    }
    for (uint j = 0u; j < head_dim; ++j) {
        float pred = 0.0f;
        for (uint i = 0u; i < head_dim; ++i) {
            pred += state[s_base + i * head_dim + j] * k[vec_base + i];
        }
        float err = v[vec_base + j] - pred;
        for (uint i = 0u; i < head_dim; ++i) {
            uint s_idx = s_base + i * head_dim + j;
            state[s_idx] += b * k[vec_base + i] * err;
        }
    }
    for (uint j = 0u; j < head_dim; ++j) {
        float acc = 0.0f;
        for (uint i = 0u; i < head_dim; ++i) {
            acc += state[s_base + i * head_dim + j] * q[vec_base + i];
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
)CL";

} // namespace

std::string_view embeddedKernelSource() noexcept
{
    return kernelProgramSource;
}

} // namespace OpenCL
