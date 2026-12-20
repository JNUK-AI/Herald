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

// ============================================================================
// Section 1: Elementwise & Normalization Decode Primitives
