/// @file
/// @brief Shared portable OpenCL C 1.2 quantization helpers (`REQ-007`, `REQ-008`, `REQ-009`, `REQ-010`, `REQ-011`, `OCL-002`, `OCL-005`).
/// @details Included first when compiling any OpenCL kernel profile.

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

/// @brief Computes the encoded byte length of `n_elems` in the active KV cache format (`REQ-009`, `OCL-002`).
/// @details `kv_type`: `0 = F32` (4 B/elem), `1 = F16` (2 B/elem), `2 = Q8_0` (34 B/32 elems),
///          `3 = Q4_0` (18 B/32 elems). Mirrors `Compute::kvCacheRowBytes`.
/// @param[in] kv_type Active KV cache storage format discriminant.
/// @param[in] n_elems Number of scalar elements (must be a multiple of `32` for `Q8_0`/`Q4_0`).
/// @return Encoded byte size of `n_elems`.
static inline size_t herald_kv_bytes(uint kv_type, size_t n_elems)
{
    if (kv_type == 1u) {
        return n_elems * 2u;
    }
    if (kv_type == 2u) {
        return (n_elems >> 5) * 34u;
    }
    if (kv_type == 3u) {
        return (n_elems >> 5) * 18u;
    }
    return n_elems * 4u;
}

/// @brief Loads and dequantizes one scalar element from a KV cache head row (`REQ-009`, `OCL-002`).
/// @details Uses strictly OpenCL C 1.2 core `vload_half` so no `cl_khr_fp16` extension is required.
/// @param[in] cache Base byte pointer to the KV cache buffer.
/// @param[in] head_byte_off Byte offset of the start of `(token, kv_head)` in `cache`.
/// @param[in] elem_idx Element index inside the head row (`[0, head_dim)`).
/// @param[in] kv_type Active KV cache storage format (`0 = F32, 1 = F16, 2 = Q8_0, 3 = Q4_0`).
/// @return Dequantized `float32` value.
static inline float herald_kv_load_elem(__global const uchar* cache, size_t head_byte_off, uint elem_idx, uint kv_type)
{
    if (kv_type == 0u) {
        return ((__global const float*)(cache + head_byte_off))[elem_idx];
    }
    if (kv_type == 1u) {
        return vload_half((size_t)elem_idx, (__global const half*)(cache + head_byte_off));
    }
    uint blk = elem_idx >> 5;
    uint in_blk = elem_idx & 31u;
    if (kv_type == 2u) {
        __global const uchar* bp = cache + head_byte_off + (size_t)blk * 34u;
        float d = vload_half(0, (__global const half*)bp);
        int q = (int)((char)bp[2u + in_blk]);
        return d * (float)q;
    }
    // Q4_0: 18 bytes per 32 elements (2-byte FP16 scale + 16 packed nibble bytes).
    __global const uchar* bp = cache + head_byte_off + (size_t)blk * 18u;
    float d = vload_half(0, (__global const half*)bp);
    uchar packed = bp[2u + (in_blk & 15u)];
    int q = (in_blk < 16u) ? (int)(packed & 0x0Fu) : (int)(packed >> 4);
    return d * (float)(q - 8);
}

/// @brief Loads and dequantizes 4 contiguous elements at `lane * 4` for `head_dim == 256` (`REQ-009`, `OCL-002`).
/// @details Because `32 % 4 == 0` and `16 % 4 == 0`, the 4 elements always reside inside a single
///          32-element block (and a single nibble half for `Q4_0`). Uses core OpenCL C 1.2 `vload_half4`.
/// @param[in] cache Base byte pointer to the KV cache buffer.
/// @param[in] head_byte_off Byte offset of the start of `(token, kv_head)` in `cache`.
/// @param[in] lane Workgroup lane index in `[0, 63]`.
/// @param[in] kv_type Active KV cache storage format (`0 = F32, 1 = F16, 2 = Q8_0, 3 = Q4_0`).
/// @return Dequantized `float4` vector for elements `[lane * 4, lane * 4 + 4)`.
static inline float4 herald_kv_load4_256(__global const uchar* cache, size_t head_byte_off, uint lane, uint kv_type)
{
    if (kv_type == 0u) {
        return ((__global const float4*)(cache + head_byte_off))[lane];
    }
    if (kv_type == 1u) {
        return vload_half4((size_t)lane, (__global const half*)(cache + head_byte_off));
    }
    uint blk = lane >> 3;
    uint in_blk = (lane & 7u) << 2;
    if (kv_type == 2u) {
        __global const uchar* bp = cache + head_byte_off + (size_t)blk * 34u;
        float d = vload_half(0, (__global const half*)bp);
        char4 q = vload4(0, (__global const char*)(bp + 2u + in_blk));
        return d * (float4)((float)q.x, (float)q.y, (float)q.z, (float)q.w);
    }
    // Q4_0: 4 consecutive elements lie in the same low- or high-nibble half of a 16-byte payload.
    __global const uchar* bp = cache + head_byte_off + (size_t)blk * 18u;
    float d = vload_half(0, (__global const half*)bp);
    uchar4 p = vload4(0, bp + 2u + (in_blk & 15u));
    if (in_blk < 16u) {
        return d * (float4)((float)((int)(p.x & 0x0Fu) - 8), (float)((int)(p.y & 0x0Fu) - 8), (float)((int)(p.z & 0x0Fu) - 8), (float)((int)(p.w & 0x0Fu) - 8));
    }
    return d * (float4)((float)((int)(p.x >> 4) - 8), (float)((int)(p.y >> 4) - 8), (float)((int)(p.z >> 4) - 8), (float)((int)(p.w >> 4) - 8));
}

// ============================================================================
// Section 1: Elementwise & Normalization Decode Primitives
