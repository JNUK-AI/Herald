// REQ-007, REQ-009, REQ-010, REQ-011 / TOK-001, TOK-002, TOK-003.
#include "tokenizer/BpeTokenizer.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>

namespace Tokenizer {

namespace {

    /// @brief Encodes a Unicode code point `[0, 0x10FFFF]` as UTF-8 (`RFC 3629`).
    /// @param[in] cp Unicode scalar value.
    /// @return UTF-8 encoded string.
    /// @throws std::bad_alloc if string allocation fails.
    [[nodiscard]] std::string encodeUtf8Codepoint(std::uint32_t cp)
    {
        std::string out;
        if (cp <= 0x7FU) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFU) {
            out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else if (cp <= 0xFFFFU) {
            out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        } else {
            out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
            out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
        }
        return out;
    }

    /// @brief Decodes one UTF-8 code point starting at `pos`, advancing `pos`.
    /// @param[in] text Input UTF-8 string view.
    /// @param[in,out] pos Current byte offset; incremented by consumed bytes.
    /// @param[out] outCp Decoded Unicode code point (or raw byte on invalid sequence).
    /// @return `true` if a byte sequence was consumed, `false` at end of input.
    /// @throws None (noexcept).
    [[nodiscard]] bool decodeUtf8Codepoint(std::string_view text, std::size_t& pos, std::uint32_t& outCp) noexcept
    {
        if (pos >= text.size())
            return false;

        const auto b0 = static_cast<unsigned char>(text[pos]);
        if (b0 < 0x80U) {
            outCp = b0;
            ++pos;
            return true;
        }
        if ((b0 & 0xE0U) == 0xC0U && pos + 1 < text.size()) {
            const auto b1 = static_cast<unsigned char>(text[pos + 1]);
            outCp = ((static_cast<std::uint32_t>(b0 & 0x1FU)) << 6) | (b1 & 0x3FU);
            pos += 2;
            return true;
        }
        if ((b0 & 0xF0U) == 0xE0U && pos + 2 < text.size()) {
            const auto b1 = static_cast<unsigned char>(text[pos + 1]);
            const auto b2 = static_cast<unsigned char>(text[pos + 2]);
            outCp = ((static_cast<std::uint32_t>(b0 & 0x0FU)) << 12)
                | ((static_cast<std::uint32_t>(b1 & 0x3FU)) << 6)
                | (b2 & 0x3FU);
            pos += 3;
            return true;
        }
        if ((b0 & 0xF8U) == 0xF0U && pos + 3 < text.size()) {
            const auto b1 = static_cast<unsigned char>(text[pos + 1]);
            const auto b2 = static_cast<unsigned char>(text[pos + 2]);
            const auto b3 = static_cast<unsigned char>(text[pos + 3]);
            outCp = ((static_cast<std::uint32_t>(b0 & 0x07U)) << 18)
                | ((static_cast<std::uint32_t>(b1 & 0x3FU)) << 12)
                | ((static_cast<std::uint32_t>(b2 & 0x3FU)) << 6)
                | (b3 & 0x3FU);
            pos += 4;
            return true;
        }

        outCp = b0;
        ++pos;
        return true;
    }

    /// @brief Builds the bijective GPT-2 byte-to-Unicode-codepoint lookup table.
    /// @return Table mapping every byte value `[0, 255]` to its GPT-2 printable code point.
    /// @throws None (noexcept).
    [[nodiscard]] const std::array<std::uint32_t, 256>& gpt2ByteToCodepoint() noexcept
    {
        static const std::array<std::uint32_t, 256> table = []() {
            std::array<std::uint32_t, 256> map { };
            std::array<bool, 256> present { };
            for (std::uint32_t b = 33; b <= 126; ++b)
                present[b] = true;
            for (std::uint32_t b = 161; b <= 172; ++b)
                present[b] = true;
            for (std::uint32_t b = 174; b <= 255; ++b)
                present[b] = true;

            std::uint32_t extra = 0;
            for (std::uint32_t b = 0; b < 256; ++b) {
                if (present[b]) {
                    map[b] = b;
                } else {
                    map[b] = 256U + extra;
                    ++extra;
                }
            }
            return map;
        }();
        return table;
    }

    /// @brief Builds the inverse GPT-2 Unicode-codepoint-to-byte map.
    /// @return Lookup map from GPT-2 printable code point back to raw byte value.
    /// @throws std::bad_alloc if map initialization fails.
    [[nodiscard]] const std::unordered_map<std::uint32_t, unsigned char>& gpt2CodepointToByte()
    {
        static const std::unordered_map<std::uint32_t, unsigned char> inverse = []() {
            std::unordered_map<std::uint32_t, unsigned char> inv;
            const auto& fwd = gpt2ByteToCodepoint();
            for (std::size_t b = 0; b < 256; ++b)
                inv.emplace(fwd[b], static_cast<unsigned char>(b));
            return inv;
        }();
        return inverse;
    }

    /// @brief Returns `true` if `cp` is an ASCII/Unicode letter for GPT-2/Qwen3.5 pre-tokenization.
    /// @param[in] cp Unicode code point.
    /// @return `true` for ASCII letters and non-ASCII non-punctuation/non-space code points.
    /// @throws None (noexcept).
    [[nodiscard]] bool isWordLetter(std::uint32_t cp) noexcept
    {
        if (cp < 0x80U)
            return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
        return true;
    }

    /// @brief Returns `true` if `cp` is an ASCII decimal digit.
    /// @param[in] cp Unicode code point.
    /// @return `true` for `'0'`..`'9'`.
    /// @throws None (noexcept).
    [[nodiscard]] bool isAsciiDigit(std::uint32_t cp) noexcept
    {
        return cp >= '0' && cp <= '9';
    }

    /// @brief Returns `true` if `cp` is ASCII whitespace.
    /// @param[in] cp Unicode code point.
    /// @return `true` for space, tab, CR, LF, VT, FF.
    /// @throws None (noexcept).
    [[nodiscard]] bool isWhitespace(std::uint32_t cp) noexcept
    {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
    }

    /// @brief Splits a normal text segment into Qwen3.5/GPT-2-style pre-tokenized slices.
    /// @details Preserves exact byte coverage so concatenation of all slices equals `text`.
    /// @param[in] text Input segment containing no special-token substrings.
    /// @return Ordered vector of non-empty slices covering `text`.
    /// @throws std::bad_alloc if vector growth fails.
    [[nodiscard]] std::vector<std::string_view> preTokenize(std::string_view text)
    {
        std::vector<std::string_view> pieces;
        std::size_t pos = 0;

        auto peek = [&](std::size_t offset, std::uint32_t& cp, std::size_t& next) -> bool {
            next = offset;
            return decodeUtf8Codepoint(text, next, cp);
        };

        while (pos < text.size()) {
            const std::size_t start = pos;
            std::uint32_t cp = 0;
            std::size_t next = pos;
            if (!peek(pos, cp, next))
                break;

            // Match common English contractions case-insensitively ('s, 't, 're, 've, 'm, 'll, 'd).
            if (cp == '\'' && next < text.size()) {
                const auto c1 = static_cast<unsigned char>(text[next]);
                const auto lower1 = static_cast<char>((c1 >= 'A' && c1 <= 'Z') ? (c1 + 32) : c1);
                if (lower1 == 's' || lower1 == 't' || lower1 == 'm' || lower1 == 'd') {
                    pos = next + 1;
                    pieces.push_back(text.substr(start, pos - start));
                    continue;
                }
                if (next + 1 < text.size()) {
                    const auto c2 = static_cast<unsigned char>(text[next + 1]);
                    const auto lower2 = static_cast<char>((c2 >= 'A' && c2 <= 'Z') ? (c2 + 32) : c2);
                    if ((lower1 == 'r' && lower2 == 'e') || (lower1 == 'v' && lower2 == 'e') || (lower1 == 'l' && lower2 == 'l')) {
                        pos = next + 2;
                        pieces.push_back(text.substr(start, pos - start));
                        continue;
                    }
                }
            }

            // Single digit rule used by Qwen3.5 tokenizer (`\p{N}`).
            if (isAsciiDigit(cp)) {
                pos = next;
                pieces.push_back(text.substr(start, pos - start));
                continue;
            }

            // Optional leading space + word letters.
            if (cp == ' ' && next < text.size()) {
                std::uint32_t cp2 = 0;
                std::size_t next2 = next;
                if (peek(next, cp2, next2) && isWordLetter(cp2)) {
                    pos = next2;
                    while (peek(pos, cp2, next2) && isWordLetter(cp2))
                        pos = next2;
                    pieces.push_back(text.substr(start, pos - start));
                    continue;
                }
            }

            if (isWordLetter(cp)) {
                pos = next;
                std::uint32_t cp2 = 0;
                std::size_t next2 = pos;
                while (peek(pos, cp2, next2) && isWordLetter(cp2))
                    pos = next2;
                pieces.push_back(text.substr(start, pos - start));
                continue;
            }

            // Whitespace / newline runs.
            if (isWhitespace(cp)) {
                if (cp == '\n' || cp == '\r') {
                    pos = next;
                    std::uint32_t cp2 = 0;
                    std::size_t next2 = pos;
                    while (peek(pos, cp2, next2) && (cp2 == '\n' || cp2 == '\r'))
                        pos = next2;
                    pieces.push_back(text.substr(start, pos - start));
                    continue;
                }
                pos = next;
                std::uint32_t cp2 = 0;
                std::size_t next2 = pos;
                while (peek(pos, cp2, next2) && cp2 == ' ')
                    pos = next2;
                pieces.push_back(text.substr(start, pos - start));
                continue;
            }

            // Punctuation run (keep leading space attached if not followed by letter/digit/space).
            pos = next;
            std::uint32_t cp2 = 0;
            std::size_t next2 = pos;
            while (peek(pos, cp2, next2) && !isWordLetter(cp2) && !isAsciiDigit(cp2) && !isWhitespace(cp2))
                pos = next2;
            pieces.push_back(text.substr(start, pos - start));
        }

        return pieces;
    }

} // namespace

std::string_view describeError(ErrorCode code) noexcept
{
    switch (code) {
    case ErrorCode::MissingVocabulary:
        return "GGUF metadata is missing tokenizer.ggml.tokens";
    case ErrorCode::InvalidMetadata:
        return "GGUF tokenizer metadata has invalid type or length";
    case ErrorCode::InvalidTokenId:
        return "Token ID is out of vocabulary bounds";
    case ErrorCode::EmptyVocabulary:
        return "Tokenizer vocabulary is empty";
    }
    return "Unknown tokenizer error";
}

std::expected<BpeTokenizer, ErrorCode> BpeTokenizer::fromGguf(const Gguf::FileView& view)
{
    const auto* tokensVal = view.findMetadata("tokenizer.ggml.tokens");
    if (!tokensVal)
        return std::unexpected(ErrorCode::MissingVocabulary);
    const auto* tokensVec = std::get_if<std::vector<std::string>>(&tokensVal->storage);
    if (!tokensVec)
        return std::unexpected(ErrorCode::InvalidMetadata);

    std::vector<std::int32_t> tokenTypes;
    if (const auto* typesVal = view.findMetadata("tokenizer.ggml.token_type")) {
        const auto* typesVec = std::get_if<std::vector<std::int32_t>>(&typesVal->storage);
        if (!typesVec)
            return std::unexpected(ErrorCode::InvalidMetadata);
        tokenTypes = *typesVec;
    }

    std::vector<std::string> merges;
    if (const auto* mergesVal = view.findMetadata("tokenizer.ggml.merges")) {
        const auto* mergesVec = std::get_if<std::vector<std::string>>(&mergesVal->storage);
        if (!mergesVec)
            return std::unexpected(ErrorCode::InvalidMetadata);
        merges = *mergesVec;
    }

    std::optional<std::uint32_t> eos = view.getUInt32("tokenizer.ggml.eos_token_id");
    return fromVocabulary(*tokensVec, std::move(tokenTypes), std::move(merges), eos);
}

std::expected<BpeTokenizer, ErrorCode> BpeTokenizer::fromVocabulary(
    std::vector<std::string> tokens,
    std::vector<std::int32_t> tokenTypes,
    std::vector<std::string> merges,
    std::optional<std::uint32_t> eosTokenId)
{
    if (tokens.empty())
        return std::unexpected(ErrorCode::EmptyVocabulary);
    if (!tokenTypes.empty() && tokenTypes.size() != tokens.size())
        return std::unexpected(ErrorCode::InvalidMetadata);

    BpeTokenizer tok;
    tok.m_tokens = std::move(tokens);
    tok.m_tokenTypes = std::move(tokenTypes);
    tok.m_eosTokenId = eosTokenId;

    tok.m_tokenToId.reserve(tok.m_tokens.size());
    for (std::size_t i = 0; i < tok.m_tokens.size(); ++i) {
        const auto id = static_cast<std::uint32_t>(i);
        tok.m_tokenToId.emplace(tok.m_tokens[i], id);

        if (!tok.m_tokenTypes.empty()) {
            const std::int32_t kind = tok.m_tokenTypes[i];
            // GGUF v3 token types: 3 = CONTROL, 4 = USER_DEFINED.
            if ((kind == 3 || kind == 4) && !tok.m_tokens[i].empty())
                tok.m_specialTokens.push_back(SpecialToken { .text = tok.m_tokens[i], .id = id });
        }
    }

    // Longest-match-first prevents shorter prefixes from shadowing longer special tokens.
    std::sort(tok.m_specialTokens.begin(), tok.m_specialTokens.end(), [](const SpecialToken& a, const SpecialToken& b) {
        return a.text.size() > b.text.size();
    });

    tok.m_mergeRanks.reserve(merges.size());
    for (std::size_t rank = 0; rank < merges.size(); ++rank) {
        const std::string& line = merges[rank];
        const std::size_t sep = line.find(' ');
        if (sep == std::string::npos || sep == 0 || sep + 1 >= line.size())
            continue;
        std::string key;
        key.reserve(line.size());
        key.append(line.data(), sep);
        key.push_back('\n');
        key.append(line.data() + sep + 1, line.size() - sep - 1);
        tok.m_mergeRanks.emplace(std::move(key), static_cast<std::uint32_t>(rank));
    }

    if (tok.m_eosTokenId && *tok.m_eosTokenId < tok.m_tokens.size())
        tok.m_stopTokenIds.insert(*tok.m_eosTokenId);
    for (const std::string_view stopStr : { "<|endoftext|>", "<|im_end|>" }) {
        if (const auto id = tok.findTokenId(stopStr))
            tok.m_stopTokenIds.insert(*id);
    }

    return tok;
}

std::vector<std::uint32_t> BpeTokenizer::encode(std::string_view text) const
{
    std::vector<std::uint32_t> out;
    std::size_t pos = 0;
    std::size_t normalStart = 0;

    while (pos < text.size()) {
        bool matched = false;
        const std::string_view rest = text.substr(pos);
        for (const auto& sp : m_specialTokens) {
            if (rest.starts_with(sp.text)) {
                if (pos > normalStart)
                    encodeSegment(text.substr(normalStart, pos - normalStart), out);
                out.push_back(sp.id);
                pos += sp.text.size();
                normalStart = pos;
                matched = true;
                break;
            }
        }
        if (!matched)
            ++pos;
    }

    if (normalStart < text.size())
        encodeSegment(text.substr(normalStart), out);

    return out;
}

void BpeTokenizer::encodeSegment(std::string_view segment, std::vector<std::uint32_t>& out) const
{
    const auto pieces = preTokenize(segment);
    for (const auto piece : pieces)
        encodePiece(piece, out);
}

void BpeTokenizer::encodePiece(std::string_view piece, std::vector<std::uint32_t>& out) const
{
    const auto& byteMap = gpt2ByteToCodepoint();
    std::vector<std::string> symbols;
    symbols.reserve(piece.size());
    for (const char ch : piece) {
        const auto byte = static_cast<unsigned char>(ch);
        symbols.push_back(encodeUtf8Codepoint(byteMap[byte]));
    }

    // Iteratively merge the lowest-rank adjacent pair until no valid merge remains.
    // Strictly decreases symbols.size() by 1 per iteration, guaranteeing termination (MergeTerminationProp).
    while (symbols.size() > 1) {
        std::uint32_t bestRank = std::numeric_limits<std::uint32_t>::max();
        std::size_t bestIdx = symbols.size();
        std::string key;

        for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
            key.clear();
            key.reserve(symbols[i].size() + 1 + symbols[i + 1].size());
            key.append(symbols[i]);
            key.push_back('\n');
            key.append(symbols[i + 1]);
            if (const auto it = m_mergeRanks.find(key); it != m_mergeRanks.end()) {
                if (it->second < bestRank) {
                    bestRank = it->second;
                    bestIdx = i;
                }
            }
        }

        if (bestIdx >= symbols.size())
            break;

        symbols[bestIdx].append(symbols[bestIdx + 1]);
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(bestIdx + 1));
    }

    for (const auto& sym : symbols) {
        if (const auto it = m_tokenToId.find(sym); it != m_tokenToId.end()) {
            out.push_back(it->second);
            continue;
        }
        // Fallback: emit single-byte GPT-2 symbols if a merged string was absent from the table.
        std::size_t p = 0;
        std::uint32_t cp = 0;
        while (decodeUtf8Codepoint(sym, p, cp)) {
            const std::string single = encodeUtf8Codepoint(cp);
            if (const auto itSingle = m_tokenToId.find(single); itSingle != m_tokenToId.end())
                out.push_back(itSingle->second);
        }
    }
}

std::expected<std::string, ErrorCode> BpeTokenizer::decodeToken(std::uint32_t tokenId, bool skipSpecial) const
{
    if (tokenId >= m_tokens.size())
        return std::unexpected(ErrorCode::InvalidTokenId);

    const std::int32_t kind = m_tokenTypes.empty() ? 1 : m_tokenTypes[tokenId];
    if (kind == 3) {
        if (skipSpecial)
            return std::string { };
        return m_tokens[tokenId];
    }

    const auto& inv = gpt2CodepointToByte();
    const std::string& raw = m_tokens[tokenId];
    std::string out;
    out.reserve(raw.size());

    std::size_t pos = 0;
    std::uint32_t cp = 0;
    while (decodeUtf8Codepoint(raw, pos, cp)) {
        if (const auto it = inv.find(cp); it != inv.end())
            out.push_back(static_cast<char>(it->second));
        else
            out.append(encodeUtf8Codepoint(cp));
    }
    return out;
}

std::expected<std::string, ErrorCode> BpeTokenizer::decode(
    std::span<const std::uint32_t> tokenIds,
    bool skipSpecial) const
{
    std::string out;
    for (const std::uint32_t id : tokenIds) {
        auto piece = decodeToken(id, skipSpecial);
        if (!piece)
            return std::unexpected(piece.error());
        out.append(*piece);
    }
    return out;
}

std::optional<std::uint32_t> BpeTokenizer::findTokenId(std::string_view token) const noexcept
{
    if (const auto it = m_tokenToId.find(std::string(token)); it != m_tokenToId.end())
        return it->second;
    return std::nullopt;
}

bool BpeTokenizer::isStopToken(std::uint32_t tokenId) const noexcept
{
    return m_stopTokenIds.contains(tokenId);
}

std::string BpeTokenizer::formatQwen35Chat(std::span<const ChatTurn> turns, bool enableThinking)
{
    std::string out;
    for (const auto& turn : turns) {
        out.append("<|im_start|>");
        out.append(turn.role);
        out.push_back('\n');
        out.append(turn.content);
        out.append("<|im_end|>\n");
    }
    out.append("<|im_start|>assistant\n");
    if (enableThinking)
        out.append("<think>\n");
    else
        out.append("<think>\n\n</think>\n\n");
    return out;
}

std::string BpeTokenizer::formatQwen4Chat(std::span<const ChatTurn> turns, bool enableThinking)
{
    std::string out;
    for (const auto& turn : turns) {
        const std::string_view role = (turn.role == "developer") ? std::string_view { "system" } : turn.role;
        out.append("<|im_start|>");
        out.append(role);
        out.push_back('\n');
        out.append(turn.content);
        if (role == "tool")
            out.push_back('\n');
        out.append("<|im_end|>\n");
    }
    out.append("<|im_start|>assistant\n<think>");
    if (!enableThinking)
        out.append("</think>");
    return out;
}

} // namespace Tokenizer
