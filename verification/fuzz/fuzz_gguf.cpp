// REQ-007, REQ-009, REQ-010, REQ-011.
#include "../../lib/gguf/src/Quant.cpp"
#include "../../lib/gguf/src/Reader.cpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>

/// @brief Bounded `libFuzzer` entry point for `lib/gguf` binary parser and block dequantizers.
/// @details Exercises `Gguf::FileView::parse` and all four Herald quantization block decoders
///          (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) under `ASan`/`UBSan` to enforce version, power-of-two
///          alignment, and tensor bounds safety (`REQ-009`, `GGUF v3`, `GgufLoader.tla`).
/// @param[in] data Pointer to fuzzer-supplied byte buffer.
/// @param[in] size Number of bytes in `data`.
/// @return Always `0` per the `libFuzzer` contract.
/// @throws None (aborts on invariant violation).
extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size)
{
    const auto bytes = std::as_bytes(std::span<const std::uint8_t>(data, size));

    if (const auto view = Gguf::FileView::parse(bytes); view.has_value()) {
        if (view->version() != Gguf::supportedVersion)
            std::abort();
        const std::uint64_t align = view->alignment();
        if (align == 0 || (align & (align - 1)) != 0)
            std::abort();

        const std::byte* base = bytes.data();
        const std::byte* end = base + bytes.size();
        for (const auto& tensor : view->tensors()) {
            const auto slice = view->tensorData(tensor);
            if (!slice.empty()) {
                if (slice.data() < base || slice.data() > end
                    || slice.size() > static_cast<std::size_t>(end - slice.data())) {
                    std::abort();
                }
            }
        }
    }

    if (size >= sizeof(Gguf::BlockQ40)) {
        Gguf::BlockQ40 blk { };
        std::memcpy(&blk, data, sizeof(blk));
        std::array<float, Gguf::q40BlockElements> out { };
        Gguf::dequantizeQ40(blk, out);
        Gguf::BlockQ40 re { };
        Gguf::quantizeQ40(out, re);
        Gguf::dequantizeQ40(re, out);
    }
    if (size >= sizeof(Gguf::BlockQ80)) {
        Gguf::BlockQ80 blk { };
        std::memcpy(&blk, data, sizeof(blk));
        std::array<float, Gguf::q80BlockElements> out { };
        Gguf::dequantizeQ80(blk, out);
        Gguf::BlockQ80 re { };
        Gguf::quantizeQ80(out, re);
        Gguf::dequantizeQ80(re, out);
    }
    if (size >= sizeof(Gguf::BlockQ4K)) {
        Gguf::BlockQ4K blk { };
        std::memcpy(&blk, data, sizeof(blk));
        std::array<float, Gguf::superBlockElements> out { };
        Gguf::dequantizeQ4K(blk, out);
    }
    if (size >= sizeof(Gguf::BlockQ5K)) {
        Gguf::BlockQ5K blk { };
        std::memcpy(&blk, data, sizeof(blk));
        std::array<float, Gguf::superBlockElements> out { };
        Gguf::dequantizeQ5K(blk, out);
    }
    if (size >= sizeof(Gguf::BlockQ6K)) {
        Gguf::BlockQ6K blk { };
        std::memcpy(&blk, data, sizeof(blk));
        std::array<float, Gguf::superBlockElements> out { };
        Gguf::dequantizeQ6K(blk, out);
    }

    return 0;
}
