#include "gguf/MappedFile.hpp"
#include "gguf/Quant.hpp"
#include "gguf/Reader.hpp"
#include "gguf/Types.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

/// @brief Minimal standalone test helpers for `lib/gguf` (`REQ-007`, `REQ-009`, `REQ-010`, `REQ-011`).
/// @details Uses only the C++23 standard library and POSIX file APIs with zero third-party frameworks.
namespace {

/// @brief Verifies a boolean test condition and aborts with diagnostics on failure.
/// @param[in] condition Predicate expected to evaluate to `true`.
/// @param[in] label Descriptive assertion label.
/// @throws None (terminates process on failure).
void expect(bool condition, std::string_view label)
{
    if (!condition) {
        std::cerr << "FAIL: " << label << '\n';
        std::exit(EXIT_FAILURE);
    }
}

/// @brief Appends a little-endian scalar value to a byte vector.
/// @tparam T Trivially copyable scalar type.
/// @param[in,out] buf Destination byte vector.
/// @param[in] value Value to encode.
/// @throws std::bad_alloc if vector growth fails.
template <typename T>
void appendScalar(std::vector<std::byte>& buf, T value)
{
    const std::size_t oldSize = buf.size();
    buf.resize(oldSize + sizeof(T));
    std::memcpy(buf.data() + oldSize, &value, sizeof(T));
}

/// @brief Appends a GGUF length-prefixed UTF-8 string to a byte vector.
/// @param[in,out] buf Destination byte vector.
/// @param[in] text String contents.
/// @throws std::bad_alloc if vector growth fails.
void appendString(std::vector<std::byte>& buf, std::string_view text)
{
    appendScalar<std::uint64_t>(buf, text.size());
    const std::size_t oldSize = buf.size();
    buf.resize(oldSize + text.size());
    std::memcpy(buf.data() + oldSize, text.data(), text.size());
}

/// @brief Builds a synthetic valid GGUF v3 binary image containing metadata and Q4_K/Q6_K tensors.
/// @param[in] alignment Tensor data alignment (must be power of two).
/// @return Byte vector containing a complete GGUF v3 file.
/// @throws std::bad_alloc if buffer growth fails.
std::vector<std::byte> buildSyntheticGguf(std::uint32_t alignment = 32)
{
    std::vector<std::byte> buf;
    for (const char c : Gguf::magicBytes)
        buf.push_back(static_cast<std::byte>(c));
    appendScalar<std::uint32_t>(buf, 3); // version
    appendScalar<std::uint64_t>(buf, 2); // tensor_count
    appendScalar<std::uint64_t>(buf, 3); // metadata_kv_count

    // Metadata 1: general.architecture = "qwen35"
    appendString(buf, "general.architecture");
    appendScalar<std::uint32_t>(buf, static_cast<std::uint32_t>(Gguf::MetadataType::String));
    appendString(buf, "qwen35");

    // Metadata 2: general.alignment = alignment
    appendString(buf, "general.alignment");
    appendScalar<std::uint32_t>(buf, static_cast<std::uint32_t>(Gguf::MetadataType::UInt32));
    appendScalar<std::uint32_t>(buf, alignment);

    // Metadata 3: bool flag
    appendString(buf, "test.flag");
    appendScalar<std::uint32_t>(buf, static_cast<std::uint32_t>(Gguf::MetadataType::Bool));
    appendScalar<std::uint8_t>(buf, 1);

    // Tensor 0: Q4_K [256] at offset 0 (144 bytes)
    appendString(buf, "blk.0.q4k");
    appendScalar<std::uint32_t>(buf, 1);
    appendScalar<std::uint64_t>(buf, 256);
    appendScalar<std::uint32_t>(buf, static_cast<std::uint32_t>(Gguf::TensorType::Q4_K));
    appendScalar<std::uint64_t>(buf, 0);

    // Tensor 1: Q6_K [256] at offset 160 (aligned to 32 after 144) (210 bytes)
    appendString(buf, "blk.0.q6k");
    appendScalar<std::uint32_t>(buf, 1);
    appendScalar<std::uint64_t>(buf, 256);
    appendScalar<std::uint32_t>(buf, static_cast<std::uint32_t>(Gguf::TensorType::Q6_K));
    appendScalar<std::uint64_t>(buf, 160);

    while ((buf.size() % alignment) != 0)
        buf.push_back(std::byte { 0 });

    // Append payload for both tensors (160 + 210 = 370 bytes).
    buf.resize(buf.size() + 370, std::byte { 0x55 });
    return buf;
}

/// @brief Tests parsing a valid synthetic GGUF v3 buffer and validating metadata/tensor access (`GGUF-001`, `GGUF-002`).
/// @throws None (aborts via `expect` on failure).
void testValidSyntheticGguf()
{
    const auto bytes = buildSyntheticGguf(32);
    const auto view = Gguf::FileView::parse(bytes);
    expect(view.has_value(), "parse valid synthetic GGUF v3");
    expect(view->version() == 3, "version is 3");
    expect(view->alignment() == 32, "alignment is 32");
    expect(view->getString("general.architecture") == "qwen35", "architecture metadata");
    expect(view->getUInt32("general.alignment") == 32U, "alignment metadata");
    expect(view->getBool("test.flag") == true, "bool metadata");
    expect(view->tensors().size() == 2, "two tensors parsed");

    const auto* q4 = view->findTensor("blk.0.q4k");
    const auto* q6 = view->findTensor("blk.0.q6k");
    expect(q4 != nullptr && q4->byteSize == 144 && q4->elementCount() == 256, "Q4_K tensor info");
    expect(q6 != nullptr && q6->byteSize == 210 && q6->elementCount() == 256, "Q6_K tensor info");
    expect(view->tensorData(*q4).size() == 144, "Q4_K tensorData span size");
    expect(view->tensorData(*q6).size() == 210, "Q6_K tensorData span size");
}

/// @brief Tests rejection of malformed headers, alignment, bounds, and overflow (`GGUF-001`, `GGUF-002`).
/// @throws None (aborts via `expect` on failure).
void testParseErrors()
{
    auto badMagic = buildSyntheticGguf();
    badMagic[0] = std::byte { 'X' };
    expect(Gguf::FileView::parse(badMagic).error() == Gguf::ErrorCode::InvalidMagic, "reject bad magic");

    auto badVer = buildSyntheticGguf();
    const std::uint32_t ver2 = 2;
    std::memcpy(badVer.data() + 4, &ver2, sizeof(ver2));
    expect(Gguf::FileView::parse(badVer).error() == Gguf::ErrorCode::UnsupportedVersion, "reject version 2");

    auto truncated = buildSyntheticGguf();
    truncated.pop_back();
    expect(Gguf::FileView::parse(truncated).error() == Gguf::ErrorCode::TensorOutOfBounds, "reject tensor out of bounds");

    const auto badAlign = buildSyntheticGguf(30);
    expect(Gguf::FileView::parse(badAlign).error() == Gguf::ErrorCode::InvalidAlignment, "reject non-power-of-two alignment");

    const std::array<std::uint64_t, 5> tooManyDims { 1, 2, 3, 4, 5 };
    expect(Gguf::computeTensorByteSize(Gguf::TensorType::F32, tooManyDims).error() == Gguf::ErrorCode::InvalidTensorDimensions,
        "reject >4 dims");

    const std::array<std::uint64_t, 1> unalignedQ4K { 100 };
    expect(Gguf::computeTensorByteSize(Gguf::TensorType::Q4_K, unalignedQ4K).error() == Gguf::ErrorCode::InvalidTensorDimensions,
        "reject Q4_K not divisible by 256");

    expect(!Gguf::describeError(Gguf::ErrorCode::TensorOutOfBounds).empty(), "describeError non-empty");
}

/// @brief Tests `fp16ToFloat32`, `dequantizeQ4K`, and `dequantizeQ6K` numerical correctness (`GGUF-003`).
/// @throws None (aborts via `expect` on failure).
void testQuantDequantization()
{
    expect(Gguf::fp16ToFloat32(0x0000U) == 0.0F, "fp16 +0");
    expect(Gguf::fp16ToFloat32(0x3C00U) == 1.0F, "fp16 1.0");
    expect(Gguf::fp16ToFloat32(0xC000U) == -2.0F, "fp16 -2.0");
    expect(std::isinf(Gguf::fp16ToFloat32(0x7C00U)), "fp16 +inf");
    expect(std::isnan(Gguf::fp16ToFloat32(0x7E00U)), "fp16 NaN");

    Gguf::BlockQ4K q4 { };
    q4.d = 0x3C00U; // 1.0
    q4.dmin = 0x3C00U; // 1.0
    q4.scales[0] = 2; // sub-block 0 scale = 2
    q4.scales[4] = 1; // sub-block 0 min = 1
    q4.qs[0] = 0x05U; // low nibble = 5
    std::array<float, Gguf::superBlockElements> outQ4 { };
    Gguf::dequantizeQ4K(q4, outQ4);
    expect(std::abs(outQ4[0] - 9.0F) < 1e-5F, "Q4_K element 0 = 1*2*5 - 1*1 = 9");

    Gguf::BlockQ5K q5 { };
    q5.d = 0x3C00U; // 1.0
    q5.dmin = 0x3C00U; // 1.0
    q5.scales[0] = 2; // sub-block 0 scale = 2
    q5.scales[1] = 3; // sub-block 1 scale = 3
    q5.scales[4] = 1; // sub-block 0 min = 1
    q5.scales[5] = 2; // sub-block 1 min = 2
    q5.qs[0] = 0x45U; // low = 5, high = 4
    q5.qh[0] = 0x03U; // u1 (bit 0) -> +16 on elem 0, u2 (bit 1) -> +16 on elem 32
    std::array<float, Gguf::superBlockElements> outQ5 { };
    Gguf::dequantizeQ5K(q5, outQ5);
    expect(std::abs(outQ5[0] - 41.0F) < 1e-5F, "Q5_K element 0 = 1*2*(5+16) - 1*1 = 41");
    expect(std::abs(outQ5[32] - 58.0F) < 1e-5F, "Q5_K element 32 = 1*3*(4+16) - 1*2 = 58");

    Gguf::BlockQ6K q6 { };
    q6.d = 0x3C00U; // 1.0
    q6.scales[0] = 2; // scale 0 = 2
    q6.ql[0] = 0x05U; // low 4 bits = 5
    q6.qh[0] = 0x02U; // high 2 bits = 2 -> (2<<4)|5 = 37 -> 37-32 = 5 -> 1*2*5 = 10
    std::array<float, Gguf::superBlockElements> outQ6 { };
    Gguf::dequantizeQ6K(q6, outQ6);
    expect(std::abs(outQ6[0] - 10.0F) < 1e-5F, "Q6_K element 0 = 1*2*(37-32) = 10");

    Gguf::BlockQ80 q8 { };
    q8.d = 0x3800U; // 0.5
    q8.qs[0] = 10;
    q8.qs[31] = -7;
    std::array<float, Gguf::q80BlockElements> outQ8 { };
    Gguf::dequantizeQ80(q8, outQ8);
    expect(std::abs(outQ8[0] - 5.0F) < 1e-5F, "Q8_0 element 0 = 0.5*10 = 5");
    expect(std::abs(outQ8[31] + 3.5F) < 1e-5F, "Q8_0 element 31 = 0.5*(-7) = -3.5");

    // float32ToFp16 round-trip checks (zero, signed zero, normal, subnormal, infinity, NaN).
    expect(Gguf::float32ToFp16(0.0F) == 0x0000U, "fp32->fp16 +0");
    expect(Gguf::float32ToFp16(-0.0F) == 0x8000U, "fp32->fp16 -0");
    expect(Gguf::fp16ToFloat32(Gguf::float32ToFp16(1.0F)) == 1.0F, "fp32->fp16->fp32 1.0");
    expect(Gguf::fp16ToFloat32(Gguf::float32ToFp16(-2.5F)) == -2.5F, "fp32->fp16->fp32 -2.5");
    expect(std::abs(Gguf::fp16ToFloat32(Gguf::float32ToFp16(1e-5F)) - 1e-5F) < 1e-6F, "fp32->fp16->fp32 subnormal");
    expect(std::isinf(Gguf::fp16ToFloat32(Gguf::float32ToFp16(100000.0F))), "fp32->fp16 overflow to inf");
    expect(std::isnan(Gguf::fp16ToFloat32(Gguf::float32ToFp16(std::numeric_limits<float>::quiet_NaN()))), "fp32->fp16 NaN");

    // quantizeQ80 / dequantizeQ80 round-trip on [-2, 2].
    std::array<float, Gguf::q80BlockElements> sample { };
    for (std::size_t i = 0; i < sample.size(); ++i)
        sample[i] = -2.0F + 4.0F * static_cast<float>(i) / 31.0F;
    Gguf::BlockQ80 q8rt { };
    Gguf::quantizeQ80(sample, q8rt);
    std::array<float, Gguf::q80BlockElements> outQ8rt { };
    Gguf::dequantizeQ80(q8rt, outQ8rt);
    for (std::size_t i = 0; i < sample.size(); ++i)
        expect(std::abs(outQ8rt[i] - sample[i]) < 0.02F, "Q8_0 round-trip accuracy < 0.02");

    // quantizeQ40 / dequantizeQ40 round-trip on [-2, 2] plus exact zero block.
    Gguf::BlockQ40 q40rt { };
    Gguf::quantizeQ40(sample, q40rt);
    std::array<float, Gguf::q40BlockElements> outQ40rt { };
    Gguf::dequantizeQ40(q40rt, outQ40rt);
    for (std::size_t i = 0; i < sample.size(); ++i)
        expect(std::abs(outQ40rt[i] - sample[i]) <= 0.26F, "Q4_0 round-trip accuracy <= 0.26 (max 1 step at +7*d)");

    const std::array<float, Gguf::q40BlockElements> zeros { };
    Gguf::BlockQ40 q40z { };
    Gguf::quantizeQ40(zeros, q40z);
    std::array<float, Gguf::q40BlockElements> outQ40z { };
    Gguf::dequantizeQ40(q40z, outQ40z);
    for (std::size_t i = 0; i < zeros.size(); ++i)
        expect(outQ40z[i] == 0.0F, "Q4_0 zero block exact");
}

/// @brief Tests `MappedFile::openReadOnly` round-trip using a temporary file (`GGUF-002`).
/// @throws None (aborts via `expect` on failure).
void testMappedFileRoundTrip()
{
    const std::string tmpPath = "/tmp/herald_gguf_test_" + std::to_string(::getpid()) + ".gguf";
    const auto bytes = buildSyntheticGguf(32);
    {
        std::ofstream out(tmpPath, std::ios::binary);
        expect(out.is_open(), "create temp GGUF file");
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }

    const auto mapped = Gguf::MappedFile::openReadOnly(tmpPath);
    expect(mapped.has_value(), "mmap temp GGUF file");
    expect(mapped->size() == bytes.size(), "mapped size matches");
    const auto view = Gguf::FileView::parse(mapped->bytes());
    expect(view.has_value() && view->tensors().size() == 2, "parse mapped GGUF v3");

    std::remove(tmpPath.c_str());
}

/// @brief Opportunistically smoke-tests the real pioneer model when accessible (`REQ-009`).
/// @details Skips cleanly if `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf` is not
///          mounted in the current execution environment.
/// @throws None (aborts via `expect` only if accessible file fails to parse).
void testPioneerModelSmokeIfPresent()
{
    constexpr std::string_view pioneerPath { "/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf" };
    if (::access(std::string(pioneerPath).c_str(), R_OK) != 0)
        return;

    const auto mapped = Gguf::MappedFile::openReadOnly(pioneerPath);
    expect(mapped.has_value(), "mmap pioneer Qwen3.5-4B-Q4_K_M.gguf");
    const auto view = Gguf::FileView::parse(mapped->bytes());
    expect(view.has_value(), "parse pioneer Qwen3.5-4B-Q4_K_M.gguf");
    expect(view->version() == 3, "pioneer model is GGUF v3");
    expect(!view->metadata().empty() && !view->tensors().empty(), "pioneer model has metadata and tensors");
}

} // namespace

/// @brief Entry point for standalone `lib/gguf` unit tests (`REQ-007`, `REQ-009`, `REQ-010`, `REQ-011`).
/// @return `EXIT_SUCCESS` when all assertions pass.
/// @throws None (aborts via `expect` on assertion failure).
int main()
{
    testValidSyntheticGguf();
    testParseErrors();
    testQuantDequantization();
    testMappedFileRoundTrip();
    testPioneerModelSmokeIfPresent();
    std::cout << "gguf_tests PASSED\n";
    return EXIT_SUCCESS;
}
