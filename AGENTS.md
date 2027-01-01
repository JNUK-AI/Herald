# Herald Agent & Contributor Guidelines

> **Note:** The 8 reusable libraries (`sse`, `json`, `http`, `gguf`, `tokenizer`, `speculative`, `compute`, `opencl`) were migrated to `../victorios/userspace/libs/` and are consumed via `VICTORIOS_LIBS_DIR` (`-DVICTORIOS_LIBS_BUILD_TESTS=OFF`).

This document defines the mandatory engineering, modelling, documentation, style, and Git rules for contributors working on **Herald**.

---

## 1. Model-First Law

The formal artefacts under `model/` are the **normative source of truth**:

1. `model/sysml/` defines OMG SysML v2.0 types, requirements (`REQ-001`..`REQ-021-03`), standards catalogue, composition, state machine, and verification objectives.
2. `model/schemas/` defines OpenAI Chat Completions JSON Schemas (Draft-07, `draft-handrews-json-schema-01`).
3. `model/tla/` defines TLA+ formal specifications (`HeraldServer.tla`, `ToolCallParser.tla`, `PrefixCacheSync.tla`) verified with Python BFS/SCC and TLC.

**Workflow rule:** Update SysML v2, JSON Schema, and TLA+ artefacts before editing protocol code. Pass `python3 tools/verify_all.py` after every model change.

**Requirement-Derived Implementation Law (Zero Unallocated Features):** Every feature in `lib/`, `include/`, and `src/` derives from a declared `requirement def <'REQ-XXX'>` in `model/sysml/HeraldRequirements.sysml`. Do not add unallocated features directly to implementation code. Before adding C++23 code for a new capability:

1. Add any governing standard item to `model/sysml/HeraldStandards.sysml`.
2. Add `requirement def <'REQ-XXX'>` with `@NormativeRef` and `dependency` in `model/sysml/HeraldRequirements.sysml`.
3. Add matching `satisfy` binding in `model/sysml/HeraldBlocks.sysml` and `verify` objective in `model/sysml/HeraldVerification.sysml`.
4. Pass `python3 tools/verify_all.py`.
5. Implement in C++23 citing the leaf `REQ-XXX-NN` ID in Doxygen `@details` and inline comments.

`tools/check_sysml.py` (`check_cpp_feature_traceability`) rejects any C++ file lacking a `REQ-XXX` citation or citing an undeclared ID.

**Normative Grounding Rule:** Every `requirement def` in `model/sysml/HeraldRequirements.sysml` links to `NormativeSpecification` items in `model/sysml/HeraldStandards.sysml` via both:

1. At least one `@NormativeRef { spec_name = "..."; clause = "..."; uri = "https://..."; }` annotation inside the requirement body.
2. A SysML v2 `dependency <name> from <RequirementDef> to <StandardItem>, ...;` statement linking to the catalogue.

`tools/check_sysml.py` and `tools/tests/test_model_traceability.py` reject unlinked requirements and unreferenced catalogue entries.

**Zero SysML v2 Problems Law:** Every `.sysml` model in `model/sysml/` and `lib/<name>/model/` must report **0 errors and 0 warnings**:

1. Zero `syster --stdlib-path .tools/sysml.library` diagnostics on any project `.sysml` file.
2. Match metaclass typing strictly: type `item` with `item def`, and `attribute` with `attribute def`, `enum def`, or scalar types.
3. Avoid bare SysML v2 reserved keywords (`state`, `frame`, `standard`, `message`, `done`) as feature or subject names.
4. Remove unused `private import` statements (for example, `ScalarValues::*` when unreferenced).
5. Link every `requirement def` via `@NormativeRef` and `dependency` to a `NormativeSpecification` item.

`tools/check_sysml.py` (`check_sysml_hygiene`) and `tools/tests/test_model_traceability.py` enforce these checks across top-level and library SysML models.

---

## 2. Repository Map & Verification Gate

```text
model/sysml/      # OMG SysML v2.0 model (6 files, 6 packages, incl. HeraldStandards.sysml)
model/schemas/    # JSON Schema Draft-07 contracts (6 files)
model/tla/        # TLA+ specifications & TLC configs (6 files: HeraldServer, ToolCallParser, PrefixCacheSync)
verification/     # Vanguard toolchain.lock, TCB.md, and bounded libFuzzer harnesses
vanguard.toml     # Vanguard formal verification & quality-gate manifest
tools/vanguard/   # Vanguard Git submodule (https://github.com/JNUK-AI/Vanguard.git)
tools/            # provision_vanguard_tools.py, vanguard_hooks.py, check_sysml.py, check_tla.py, verify_all.py, pytest tests
.clang-format     # WebKit C++23 formatting configuration
.clang-tidy       # Vanguard MISRA C++:2023-aligned clang-tidy configuration
Doxyfile          # Strict Doxygen configuration (HTML + XML, WARN_AS_ERROR = FAIL_ON_WARNINGS)
Doxyfile.in       # CMake out-of-source Doxygen template for Vanguard CTest gates
ARCHITECTURE.md   # System, behavioral, invariant, and citation architecture
AGENTS.md         # This file
```

Required verification commands (run inside the repository root):

```bash
# Provision local Vanguard tool cache (.cache/verify-tools/) and lock file
python3 tools/provision_vanguard_tools.py --write-lock

# Install Git hooks (pre-commit runs format, dag, ste100, code-standards, doxygen, sysml-verify; commit-msg runs commit-report)
python3 tools/install_hooks.py

# Full Vanguard verification gate (via verify_all.py or directly)
python3 tools/verify_all.py
python3 tools/vanguard/vanguard.py sysml-verify . build

# Quality gates & CTest (11/11 targets: herald_tests + 10 Vanguard gates)
python3 tools/vanguard/vanguard.py format .
python3 tools/vanguard/vanguard.py dag .
python3 tools/vanguard/vanguard.py ste100 .
python3 tools/vanguard/vanguard.py code-standards . build
python3 tools/vanguard/vanguard.py test-matrix . build
python3 tools/vanguard/vanguard.py commit-report . --staged --commit-msg-file .git/COMMIT_EDITMSG
python3 tools/vanguard/vanguard.py doxygen . build
python3 tools/vanguard/vanguard.py coverage . build
python3 tools/vanguard/vanguard.py sanitisers . build
cmake -S . -B build -G Ninja && cmake --build build && ctest --test-dir build --output-on-failure

# Standalone Doxygen gate (must exit 0 with zero warnings)
doxygen Doxyfile
```

### Vanguard `8501c54` Strict Adherence Rules

- **Requirement Granularity (`[granularity]`):** Decompose `REQ-001`..`REQ-021` into atomic leaves (`REQ-XXX-NN`). Keep each leaf to one active `shall` sentence (`<= 25` words). Use leaf-only inline citations.
- **Clean Code & MISRA C++:2023 (`[code_standards]`):** Follow `tools/vanguard/rules/CODING_STANDARDS.md` across all Herald C++23 files (`include/herald/<mod>/`, `src/herald/<mod>/`) and Python tools. Limit functions to `<= 50` lines, `<= 5` parameters, `<= 4` nesting levels, and `<= 12` cyclomatic complexity with zero `clean-allow` waivers.
- **Module DAG & Namespace Conformance (`[dag]`, `MISRA-M23-022`):** Organise Herald into six acyclic modules (`types`, `protocol`, `runner`, `server`, `app`, `bench`) under `include/herald/<mod>/` and `src/herald/<mod>/`. Match directory names to `namespace herald::<mod>` (`enforce_namespace_matches_directory = true`, `namespace_strip_prefix = "herald"`).
- **Full-Spectrum Test Matrix (`[testing]`, `profile = "service"`):** Satisfy all nine service disciplines. Bind `testCategories` and `testTargets` inside `model/sysml/HeraldVerification.sysml`.
- **Sanitiser Completeness & Per-File Coverage (`[sanitisers]`, `[coverage]`):** List every Herald source translation unit (`src/herald/*/*.cpp`) in `herald_asan_tests`. Keep `verification/fuzz/fuzz_request_handler.cpp` green and hold per-file `gcov` floors.
- **British English & SI Units (`[ste100]`):** Write normative prose, SysML docs, and commit reports in British English with SI units. Register domain acronyms in `verification/acronym-allowlist.json`.
- **Commit Engineering Reports (`[commit_report]`):** Add `docs/reports/commits/YYYY-MM-DD-<slug>.md` for every substantive commit. Include an Executive Summary, diagrams or charts, and LaTeX math. Use `Report-Exempt` only with a rationale.

---

## 3. Git & Commit Conventions

Herald follows **Conventional Commits 1.0.0** (<https://www.conventionalcommits.org/en/v1.0.0/>).

### Commit Message Format

```text
<type>(<scope>): <imperative summary>

[optional body explaining why, trade-offs, and normative citations]

[optional trailers: Refs: REQ-00X, Verified-By: ...]
```

- **Header length:** ≤ 72 characters, lowercase `<type>` and `<scope>`, imperative mood, no trailing period.
- **Allowed types:**
  - `feat` — New user-facing or server capability
  - `fix` — Bug fix or contract conformance fix
  - `model` — Changes to SysML v2 or TLA+ formal models
  - `verify` — Changes to model checkers, invariants, or verification gates
  - `docs` — Documentation, `ARCHITECTURE.md`, `AGENTS.md`, `README.md`, Doxygen fixes
  - `refactor` — Behavior-preserving structural change
  - `style` — Formatting only (such as `clang-format` WebKit compliance)
  - `test` — Unit, schema, SSE, or traceability tests
  - `build` — CMake/Ninja/Doxygen/toolchain build configuration
  - `chore` — Repository maintenance, `.gitignore`, dependencies
  - `ci` — Continuous integration workflows
- **Allowed scopes:** `sysml`, `tla`, `schema`, `http`, `auth`, `runner`, `gguf`, `serializer`, `sse`, `tools`, `docs`, `repo` (`runner` and `gguf` cover AMD `gfx1200` kernels and `Qwen3.5-4B-Q4_K_M.gguf` support).
- **Trailers:**
  - `Refs: REQ-00X` is **mandatory** whenever a commit touches requirements, models, schemas, or protocol behavior.
  - `Verified-By:` is optional (for example, `Verified-By: tools/verify_all.py`).

### Examples

```text
model(tla): forbid SendError after SSE headers are committed

Enforce NoErrorAfterSSECommitInv per RFC 9112 §6 and WHATWG HTML §9.2 so
committed text/event-stream responses cannot revert to HTTP 500.

Refs: REQ-003, REQ-004
Verified-By: tools/verify_all.py
```

### Branching & Repository Hygiene

- Make atomic, single-concern commits. Do not mix formatting-only sweeps with behavioural changes.
- Never force-push or rewrite history on `main`.
- Never commit generated or downloaded artefacts: `.tools/`, `build/`, `states/`, `__pycache__/`, `.pytest_cache/`, `*.pyc`, `*.out`.

---

## 4. C++23 Development & WebKit Code Style

### Implementation & Platform Constraints

- **C++23 & Standard Library Exclusively (`ISO/IEC 14882:2024`):** Use zero third-party C/C++ libraries. Implement HTTP, JSON, Draft-07 validation, SSE, GGUF loading, tokenisation, dequantisation, and inference in-tree using C++23 and direct OS/hardware interfaces.
- **Target Platform (`REQ-008`):** Target POSIX.1-2024 hosts through a pluggable compute HAL. Backends cover C++23 CPU, `dlopen` OpenCL (`gfx1200`, Polaris, Kepler, Maxwell), and Apple Metal (M1).
- **Reference / Pioneer Model:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (GGUF v3, `Q4_K_M`, hybrid Gated DeltaNet + full GQA attention + MTP).
- **Reusable Library Isolation (`lib/`, `REQ-010`):** Put shared libraries (`lib/json/`, `lib/http/`, `lib/sse/`, `lib/gguf/`) under `lib/<name>/`. Keep dependencies one-way: `include/` and `src/` include `lib/*`, never the reverse. `tools/check_sysml.py` enforces this rule.
- **Scoped Per-Library Formal Verification (`lib/<name>/model/`, `REQ-011`):** Verify each library with its own formal model and test suite. Scope each model strictly to Herald's declared `REQ-XXX` IDs. `tools/check_sysml.py` enforces this rule.

Target **ISO/IEC 14882:2024 (C++23)** for C++ code and OpenCL C 1.2 for `*.cl` kernels. Format both with **WebKit Code Style** via [.clang-format](file:///home/jon/Documents/Code/JNUKAi/Herald/.clang-format).

| Rule | Herald / WebKit Standard |
|---|---|
| Indentation | 4 spaces, never tabs (`IndentWidth: 4`, `UseTab: Never`) |
| Line length | No hard column limit (`ColumnLimit: 0`), wrap for readability |
| Braces | New line for functions, classes, structs, enums, and namespaces; same line for `if`/`else`/`for`/`while`/`switch` (`BreakBeforeBraces: WebKit`) |
| `switch` / `case` | `case` labels align with `switch` (`IndentCaseLabels: false`); omit `default:` on exhaustive `enum class` switches |
| Pointers & references | Left-aligned with type (`const char*`, `const ChatMessage&`; `PointerAlignment: Left`) |
| Namespaces | Indented inner body (`NamespaceIndentation: Inner`) |
| Types & enums | `PascalCase` (`ChatCompletionResponse`, `FinishReason`, `RequestState`) |
| Functions, methods, locals | `camelCase` (`parseRequest`, `promptTokens`, `serializeResponse`) |
| Public constants | `camelCase` `inline constexpr` / `static constexpr` (e.g., `maxTemperature`) |
| Data members | `m_` prefix (`m_modelRunner`, `m_headersSent`); static members `s_` prefix |
| Headers & includes | `#pragma once`; order: own header → project headers → C++ stdlib (`SortIncludes: CaseSensitive`) |
| Error handling | Return `std::expected<T, APIError>` for recoverable protocol/validation errors; reserve exceptions for truly exceptional unrecoverable failures and document them with `@throws` |
| `noexcept` | Mark non-throwing functions and move operations `noexcept` |

---

## 5. Mandatory Doxygen Documentation Standard

Add strict Doxygen comments to every C++ header, source file, and OpenCL `*.cl` kernel. `Doxyfile` fails on any warning (`WARN_AS_ERROR = FAIL_ON_WARNINGS`). Document all:

1. **Data types:** `class`, `struct`, `enum class`, `using` type aliases, and `concept` definitions (plus each enumerator and field).
2. **Public constants:** `inline constexpr`, `static constexpr`, and `extern const` constants (including units and normative source).
3. **Method and function implementations** (and public declarations): Every tag below is required where applicable:
   - `@brief` — One-sentence imperative summary.
   - `@details` — Behavior, invariants, edge cases, originating `REQ-XXX` requirement(s), and normative specification citations.
   - `@tparam` — Every template parameter and its concept/semantic requirement.
   - `@param[in]`, `@param[out]`, `@param[in,out]` — Every function parameter with directionality.
   - `@return` — Return value semantics (omit only for `void` functions).
   - `@throws` — Every exception that propagates, or `@throws None (noexcept).`.

### Reference C++23 Example (WebKit Style + Doxygen + Inline Citations)

```cpp
#pragma once

#include <concepts>
#include <cstdint>
#include <expected>
#include <string_view>

namespace Herald {

/// @brief Minimum permitted sampling temperature per the OpenAI Chat Completions API.
/// @details Lower bound of the closed interval `[0.0, 2.0]` enforced by `REQ-004` and
///          `model/schemas/chat_completion_request.schema.json`.
inline constexpr double minTemperature = 0.0;

/// @brief Maximum permitted sampling temperature per the OpenAI Chat Completions API.
/// @details Upper bound of the closed interval `[0.0, 2.0]` enforced by `REQ-004` and
///          `model/schemas/chat_completion_request.schema.json`.
inline constexpr double maxTemperature = 2.0;

/// @brief Token accounting summary attached to non-streaming responses (`REQ-005`).
/// @details Satisfies the invariant `totalTokens == promptTokens + completionTokens`
///          formalized in `HeraldRequirements.sysml` (`UsageAccountingRequirement`) and
///          `HeraldServer.tla` (`REQ005_UsageAccountingInv`).
struct TokenUsage {
    std::uint64_t promptTokens { 0 };     ///< Number of tokens in the formatted prompt.
    std::uint64_t completionTokens { 0 }; ///< Number of tokens generated by the model.
    std::uint64_t totalTokens { 0 };      ///< Sum of promptTokens and completionTokens.
};

/// @brief Error categories returned on non-2xx HTTP responses (`REQ-004`).
/// @details Maps directly to HTTP status codes specified in RFC 9110 §15 and RFC 6585 §4.
enum class ErrorCode : std::uint16_t {
    BadRequest = 400,         ///< RFC 9110 §15.5.1: malformed HTTP, JSON, schema, or params.
    Unauthorized = 401,       ///< RFC 6750 §3.1: missing or invalid Bearer token.
    NotFound = 404,           ///< RFC 9110 §15.5.5: unknown request target path.
    MethodNotAllowed = 405,   ///< RFC 9110 §15.5.6: non-POST verb on /v1/chat/completions.
    TooManyRequests = 429,    ///< RFC 6585 §4: server capacity or rate limit exhausted.
    InternalServerError = 500 ///< RFC 9110 §15.6.1: pre-commit model execution failure.
};

/// @brief Constructs a validated TokenUsage record satisfying `REQ-005`.
/// @details Computes `totalTokens` directly from the inputs so callers cannot produce an
///          inconsistent sum. Uses unsigned checked arithmetic to guard against overflow
///          (ISO/IEC 14882:2024 [basic.fundamental]).
/// @tparam Count Unsigned integral type representing token counts.
/// @param[in] prompt Count of input prompt tokens.
/// @param[in] completion Count of generated completion tokens.
/// @return Validated TokenUsage on success, or ErrorCode::InternalServerError on overflow.
/// @throws None (noexcept).
template<std::unsigned_integral Count>
[[nodiscard]] inline std::expected<TokenUsage, ErrorCode> makeTokenUsage(Count prompt, Count completion) noexcept
{
    const auto promptVal = static_cast<std::uint64_t>(prompt);
    const auto completionVal = static_cast<std::uint64_t>(completion);

    // Reject wraparound rather than silently violating REQ005_UsageAccountingInv.
    if (promptVal > UINT64_MAX - completionVal)
        return std::unexpected(ErrorCode::InternalServerError);

    return TokenUsage {
        .promptTokens = promptVal,
        .completionTokens = completionVal,
        .totalTokens = promptVal + completionVal
    };
}

} // namespace Herald
```

---

## 6. High-Value Inline Commenting & Normative Citations

Inline comments must explain **why**, **invariants**, **protocol boundaries**, and **failure semantics**—never restate what the code literally does.

Cite exact specifications, clauses, and model identifiers inline wherever a rule is enforced:

| Domain | Required Citation Format |
|---|---|
| Requirements | `REQ-001`..`REQ-020` (and any declared `REQ-XXX`) |
| HTTP semantics & status codes | `RFC 9110 §9.3.3`, `§15.3.1`, `§15.5.1`, `§15.5.2`, `§15.5.5`, `§15.5.6`, `§15.6.1`; `RFC 6585 §4` |
| HTTP/1.1 framing & header commit | `RFC 9112 §6` |
| Bearer authentication | `RFC 6750 §2.1`, `§3.1` |
| JSON syntax | `RFC 8259` |
| JSON Schema rules | `JSON Schema Draft-07` / `model/schemas/<name>.schema.json` |
| SSE streaming wire format | `WHATWG HTML §9.2` (`text/event-stream`, `data: [DONE]\n\n`) |
| Model / invariants | `HeraldBehavior.sysml`, `HeraldServer.tla` (`NoErrorAfterSSECommitInv`, etc.) |
| C++ language guarantees | `ISO/IEC 14882:2024` (with clause when relevant, e.g., `[basic.fundamental]`) |
| AMD `gfx1200` / RDNA 4 | `AMD "RDNA4" ISA Reference Guide` (Wave32, 16×16×16 WMMA fragment lane mapping) |
| Host ABI & OS interfaces | `POSIX.1-2024` (`sockets`, `mmap`, `dlopen`), `System V AMD64 ABI` |
| GGUF weights / metadata | `GGUF v3 specification`, `Q4_K`/`Q6_K` super-blocks, `Qwen3.5-4B` hybrid Gated DeltaNet + GQA + MTP |

### Good vs. Bad Inline Comments

- **Good:** `// RFC 9112 §6 / NoErrorAfterSSECommitInv: status 200 is already flushed; abort stream rather than emitting HTTP 500.`
- **Bad:** `// Check if headersSent is true.`
- **Good:** `// RFC 6585 §4 / Dispatch_RateLimit: reject before model allocation so KV cache stays bounded.`
- **Bad:** `// Return 429.`
- **Good:** `// WHATWG HTML §9.2 / REQ-003: double LF terminates the event block; trailing space after 'data:' is canonical for OpenAI SSE clients.`
- **Bad:** `// Append newlines.`

---

## 7. Definition of Done

Before concluding any task or creating a commit:

1. Update `model/sysml/`, `model/schemas/`, and `model/tla/`. Link every requirement to `HeraldStandards.sysml`.
2. Trace every feature in `include/` and `src/` to a leaf `REQ-XXX-NN` ID. Keep `lib/<name>/` isolated (`REQ-010`, `REQ-011`).
3. Pass `python3 tools/verify_all.py` with zero SysML, TLC, BFS, pytest, test-matrix, or `code-standards` errors.
4. Use C++23 and the standard library only. Pass `clang-format --dry-run --Werror` and `doxygen Doxyfile` with zero warnings.
5. Add complete Doxygen tags and inline spec citations to all public APIs.
6. Follow Conventional Commits 1.0.0 with `Refs:` trailers. Leave `git status` clean of stray artefacts.
