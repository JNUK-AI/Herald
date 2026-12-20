// REQ-007, REQ-009, REQ-010, REQ-011 / TOK-001, TOK-002, TOK-003.
#include "gguf/MappedFile.hpp"
#include "gguf/Reader.hpp"
#include "tokenizer/BpeTokenizer.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

/// @brief Standalone synthetic and live-model tests for `lib/tokenizer` (`REQ-007`..`REQ-011`).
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

/// @brief Tests synthetic GPT-2 BPE merges, special tokens, ChatML formatting, and error handling.
/// @throws None (aborts via `expect` on failure).
void testSyntheticBpe()
{
    const auto empty = Tokenizer::BpeTokenizer::fromVocabulary({ }, { }, { });
    expect(!empty.has_value() && empty.error() == Tokenizer::ErrorCode::EmptyVocabulary, "reject empty vocab");

    std::vector<std::string> vocab {
        "h", "e", "l", "o", "he", "ll", "hello",
        "\xC4\xA0", // GPT-2 space glyph 'Ġ'
        "\xC4\x8A", // GPT-2 newline glyph 'Ċ'
        "<|im_start|>", "<|im_end|>"
    };
    std::vector<std::int32_t> types { 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 3 };
    std::vector<std::string> merges {
        "h e",
        "l l",
        "he ll",
        "hell o" // unused pair; ensures unknown merges stay harmless
    };
    auto tok = Tokenizer::BpeTokenizer::fromVocabulary(vocab, types, merges, 10U);
    expect(tok.has_value(), "create synthetic tokenizer");
    expect(tok->isStopToken(10U), "EOS stop token recognized");
    expect(!tok->isStopToken(0U), "normal token is not stop token");
    expect(!Tokenizer::describeError(Tokenizer::ErrorCode::InvalidTokenId).empty(), "describeError non-empty");

    const std::string input = "<|im_start|>he llo\n<|im_end|>";
    const auto ids = tok->encode(input);
    expect(!ids.empty(), "encoded non-empty");
    expect(ids.front() == 9U && ids.back() == 10U, "special tokens preserved verbatim");

    const auto decoded = tok->decode(ids, false);
    expect(decoded.has_value() && *decoded == input, "round-trip lossless with specials");
    const auto bad = tok->decodeToken(999U);
    expect(!bad.has_value() && bad.error() == Tokenizer::ErrorCode::InvalidTokenId, "reject out-of-range ID");

    const std::array<Tokenizer::ChatTurn, 1> turns {
        Tokenizer::ChatTurn { .role = "user", .content = "hi" }
    };
    const std::string prompt = Tokenizer::BpeTokenizer::formatQwen35Chat(turns, false);
    expect(prompt == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "Qwen3.5 ChatML formatting matches template");

    const std::string q4NoThink = Tokenizer::BpeTokenizer::formatQwen4Chat(turns, false);
    expect(q4NoThink == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>",
        "Qwen4 non-thinking ChatML formatting matches template");
    const std::string q4Think = Tokenizer::BpeTokenizer::formatQwen4Chat(turns, true);
    expect(q4Think == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>",
        "Qwen4 thinking ChatML formatting matches template");
}

/// @brief Tests the real 248,320-token Qwen3.5-4B vocabulary when accessible (`REQ-009`).
/// @throws None (aborts via `expect` only if accessible model fails checks).
void testPioneerVocabularyIfPresent()
{
    constexpr std::string_view pioneerPath { "/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf" };
    if (::access(std::string(pioneerPath).c_str(), R_OK) != 0) {
        std::cout << "Pioneer model unavailable in this environment; skipping live tokenizer check\n";
        return;
    }

    const auto mapped = Gguf::MappedFile::openReadOnly(pioneerPath);
    expect(mapped.has_value(), "mmap pioneer model");
    const auto view = Gguf::FileView::parse(mapped->bytes());
    expect(view.has_value(), "parse pioneer model");

    const auto tok = Tokenizer::BpeTokenizer::fromGguf(*view);
    expect(tok.has_value(), "load Qwen3.5-4B tokenizer from GGUF");
    expect(tok->vocabSize() == 248320U, "vocab size == 248320");
    expect(tok->findTokenId("<|im_start|>") == 248045U, "<|im_start|> == 248045");
    expect(tok->findTokenId("<|im_end|>") == 248046U, "<|im_end|> == 248046");
    expect(tok->findTokenId("<think>") == 248068U, "<think> == 248068");
    expect(tok->findTokenId("</think>") == 248069U, "</think> == 248069");

    const std::array<Tokenizer::ChatTurn, 1> turns {
        Tokenizer::ChatTurn { .role = "user", .content = "What is the capital of France? Reply in one word." }
    };
    const std::string prompt = Tokenizer::BpeTokenizer::formatQwen35Chat(turns, false);
    const auto ids = tok->encode(prompt);
    expect(!ids.empty() && ids.front() == 248045U, "prompt begins with <|im_start|>");

    const auto roundTrip = tok->decode(ids, false);
    expect(roundTrip.has_value() && *roundTrip == prompt, "pioneer ChatML prompt round-trips losslessly");

    const std::string utf8Sample = "Hello, world! 12345\nIt's a test: 2+2=4.";
    const auto sIds = tok->encode(utf8Sample);
    const auto sOut = tok->decode(sIds, false);
    expect(sOut.has_value() && *sOut == utf8Sample, "pioneer ASCII/punctuation/newline round-trips losslessly");
    std::cout << "Live Qwen3.5-4B tokenizer verified (" << tok->vocabSize() << " tokens, prompt=" << ids.size() << " tok)\n";
}

} // namespace

/// @brief Entry point for standalone `lib/tokenizer` tests (`REQ-007`..`REQ-011`).
/// @return `EXIT_SUCCESS` when all assertions pass.
/// @throws None (aborts via `expect` on assertion failure).
int main()
{
    testSyntheticBpe();
    testPioneerVocabularyIfPresent();
    std::cout << "tokenizer_tests PASSED\n";
    return EXIT_SUCCESS;
}
