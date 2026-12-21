// REQ-007, REQ-010, REQ-011, REQ-020, SPEC-001, SPEC-002, SPEC-003.
#include "speculative/NgramProposer.hpp"

#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

/// @brief Fails immediately with a diagnostic when `condition` is false.
/// @param[in] condition Predicate to check.
/// @param[in] message Failure description.
/// @throws None (exits with `EXIT_FAILURE` on violation).
void expect(bool condition, std::string_view message)
{
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(EXIT_FAILURE);
    }
}

/// @brief Helper constructing a validated `Speculative::NgramConfig`.
/// @param[in] kind Strategy enumerator.
/// @param[in] n Key length or minimum suffix match length.
/// @param[in] m Maximum continuation length.
/// @return `Speculative::NgramConfig` with `minHits = 1`.
/// @throws None (noexcept).
[[nodiscard]] Speculative::NgramConfig makeCfg(Speculative::NgramKind kind, std::size_t n, std::size_t m) noexcept
{
    return Speculative::NgramConfig { .kind = kind, .n = n, .m = m, .minHits = 1, .specK = 4 };
}

} // namespace

/// @brief Standalone test runner for `lib/speculative` (`REQ-020`, `SPEC-001`..`SPEC-003`).
/// @return `EXIT_SUCCESS` when all assertions pass.
/// @throws None (exits with `EXIT_FAILURE` on assertion failure).
int main()
{
    using Speculative::defaultKeyLength;
    using Speculative::hashNgramKey;
    using Speculative::NgramConfig;
    using Speculative::NgramKind;
    using Speculative::ngramKindName;
    using Speculative::NgramProposer;
    using Speculative::parseNgramKind;
    using Speculative::ProposerStats;
    using Speculative::supportsDraftless;

    // 1. CLI strategy parsing and canonical names.
    expect(parseNgramKind("off") == NgramKind::Off, "parse off");
    expect(parseNgramKind(" none ") == NgramKind::Off, "parse trimmed none");
    expect(parseNgramKind("ngram-simple") == NgramKind::Simple, "parse ngram-simple");
    expect(parseNgramKind("simple") == NgramKind::Simple, "parse simple");
    expect(parseNgramKind("ngram-map-k") == NgramKind::MapK, "parse ngram-map-k");
    expect(parseNgramKind("mapk") == NgramKind::MapK, "parse mapk");
    expect(parseNgramKind("pld") == NgramKind::Sam, "parse pld");
    expect(parseNgramKind("prompt-lookup") == NgramKind::Sam, "parse prompt-lookup");
    expect(parseNgramKind("SAM") == NgramKind::Sam, "parse uppercase SAM");
    expect(parseNgramKind("suffix") == NgramKind::Sam, "parse suffix");
    expect(!parseNgramKind("nonsense").has_value(), "reject unknown strategy");
    expect(ngramKindName(NgramKind::MapK) == "ngram-map-k", "canonical MapK name");
    expect(ngramKindName(NgramKind::Sam) == "pld", "canonical SAM name");
    expect(defaultKeyLength(NgramKind::Sam) == 3, "default SAM min_n is 3");
    expect(defaultKeyLength(NgramKind::MapK) == 12, "default MapK n is 12");

    // 2. Config validation clamps unsafe bounds.
    const NgramConfig clamped = NgramConfig { .kind = NgramKind::Simple, .n = 0, .m = 0, .minHits = 0, .specK = 99 }.validated();
    expect(clamped.n == 2, "n clamped to >= 2");
    expect(clamped.m == 1, "m clamped to >= 1");
    expect(clamped.minHits == 1, "minHits clamped to >= 1");
    expect(clamped.specK == 4, "specK clamped to <= 4");

    // 3. Repeated phrase is proposed back identically across all three strategies.
    const std::vector<std::uint32_t> repeated { 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6 };
    const std::vector<std::uint32_t> expectedRepeat { 1, 2, 3, 4, 5, 6 };
    for (const NgramKind kind : { NgramKind::Simple, NgramKind::MapK, NgramKind::Sam }) {
        auto proposer = NgramProposer::seeded(makeCfg(kind, 4, 8), repeated);
        expect(proposer.propose(8) == expectedRepeat, "repeated phrase proposed back");
    }

    // 4. No match and short history propose nothing.
    {
        auto p = NgramProposer::seeded(makeCfg(NgramKind::Simple, 4, 8), std::vector<std::uint32_t> { 1, 2, 3, 4, 5, 6 });
        expect(p.propose(8).empty(), "no match proposes empty");
        expect(p.propose(0).empty(), "k=0 proposes empty");
        auto shortP = NgramProposer::seeded(makeCfg(NgramKind::Simple, 8, 8), std::vector<std::uint32_t> { 1, 2, 3 });
        expect(shortP.propose(4).empty(), "short history proposes empty");
    }

    // 5. Most recent occurrence wins and tail occurrence without follower is skipped.
    {
        auto pSimple = NgramProposer::seeded(makeCfg(NgramKind::Simple, 2, 4), std::vector<std::uint32_t> { 7, 8, 100, 7, 8, 200, 7, 8 });
        expect(pSimple.propose(4) == (std::vector<std::uint32_t> { 200, 7, 8 }), "most recent occurrence wins");

        auto pMap = NgramProposer::seeded(makeCfg(NgramKind::MapK, 2, 2), std::vector<std::uint32_t> { 4, 5, 9, 10, 4, 5 });
        expect(pMap.propose(2) == (std::vector<std::uint32_t> { 9, 10 }), "tail occurrence skipped for earlier");
    }

    // 6. Proposals are capped by both m and k.
    {
        std::vector<std::uint32_t> loopSeq;
        for (int i = 0; i < 15; ++i) {
            loopSeq.push_back(1);
            loopSeq.push_back(2);
            loopSeq.push_back(3);
            loopSeq.push_back(4);
        }
        auto p = NgramProposer::seeded(makeCfg(NgramKind::Simple, 4, 3), loopSeq);
        expect(p.propose(16) == (std::vector<std::uint32_t> { 1, 2, 3 }), "capped by m");
        expect(p.propose(1).size() == 1, "capped by k");
    }

    // 7. Incremental observation matches bulk observation for MapK and SAM.
    {
        std::vector<std::uint32_t> seq;
        for (std::uint32_t i = 0; i < 80; ++i)
            seq.push_back((i % 11U) + 1U);
        for (const NgramKind kind : { NgramKind::MapK, NgramKind::Sam }) {
            auto bulk = NgramProposer::seeded(makeCfg(kind, 3, 6), seq);
            NgramProposer inc(makeCfg(kind, 3, 6));
            for (const std::uint32_t tok : seq)
                inc.observe(std::span(&tok, 1));
            expect(bulk.propose(6) == inc.propose(6), "incremental matches bulk observation");
        }
    }

    // 8. minHits withholds single-hit MapK entries until seen twice.
    {
        NgramProposer p(NgramConfig { .kind = NgramKind::MapK, .n = 3, .m = 1, .minHits = 2, .specK = 4 });
        p.observe(std::vector<std::uint32_t> { 1, 2, 3, 9, 1, 2, 3 });
        expect(p.propose(1).empty(), "single hit withheld at minHits=2");
        p.observe(std::vector<std::uint32_t> { 9, 1, 2, 3 });
        expect(p.propose(1) == (std::vector<std::uint32_t> { 9 }), "second hit enables proposal");
    }

    // 9. Off mode, stats tracking, supportsDraftless, and hash order sensitivity.
    {
        auto offP = NgramProposer::seeded(makeCfg(NgramKind::Off, 3, 4), std::vector<std::uint32_t> { 1, 2, 3, 4, 1, 2, 3, 4 });
        expect(offP.propose(4).empty(), "off proposes nothing");
        offP.recordAccept(2, 3);
        const ProposerStats st = offP.stats();
        expect(st.accepted == 2 && st.examined == 3, "stats record accepted and examined");
        expect(supportsDraftless(0.0F, false), "greedy unconstrained supports draftless");
        expect(!supportsDraftless(0.7F, false), "non-greedy disables draftless");
        expect(!supportsDraftless(0.0F, true), "structured constraint disables draftless");
        expect(hashNgramKey(std::vector<std::uint32_t> { 1, 2, 3 }) != hashNgramKey(std::vector<std::uint32_t> { 3, 2, 1 }), "hash is order sensitive");
    }

    // 10. Index caps bound both MapK and SAM memory.
    {
        NgramProposer pMap(makeCfg(NgramKind::MapK, 2, 2));
        pMap.setMaxEntries(4);
        for (std::uint32_t i = 0; i < 100; ++i)
            pMap.observe(std::vector<std::uint32_t> { i, i + 1, i + 2 });
        expect(pMap.mapEntryCount() <= 4, "MapK index respects maxEntries cap");

        NgramProposer pSam(makeCfg(NgramKind::Sam, 3, 4));
        pSam.setMaxStates(8);
        for (std::uint32_t i = 10; i < 60; ++i)
            pSam.observe(std::span(&i, 1));
        expect(pSam.samStateCount() <= 8, "SAM respects maxStates cap");
    }

    // 11. SAM prefers longest suffix match over shorter recent match, and most recent on ties.
    {
        auto pLongest = NgramProposer::seeded(
            makeCfg(NgramKind::Sam, 2, 4),
            std::vector<std::uint32_t> { 10, 20, 30, 99, 98, 55, 20, 30, 77, 76, 10, 20, 30 });
        expect(pLongest.propose(2) == (std::vector<std::uint32_t> { 99, 98 }), "SAM prefers longest suffix match");

        auto pRecent = NgramProposer::seeded(
            makeCfg(NgramKind::Sam, 3, 2),
            std::vector<std::uint32_t> { 7, 8, 9, 100, 101, 7, 8, 9, 200, 201, 7, 8, 9 });
        expect(pRecent.propose(2) == (std::vector<std::uint32_t> { 200, 201 }), "SAM prefers most recent on equal length");

        auto pMinN = NgramProposer::seeded(
            makeCfg(NgramKind::Sam, 3, 4),
            std::vector<std::uint32_t> { 1, 2, 99, 1, 2 });
        expect(pMinN.propose(4).empty(), "SAM respects min_n");
    }

    std::cout << "speculative_tests passed.\n";
    return EXIT_SUCCESS;
}
