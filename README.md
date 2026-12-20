# Herald: Formal SysML v2 & TLA+ Model for a GGUF Inference Server

Model-driven design and formal verification suite for an OpenAI-compatible `POST /v1/chat/completions` inference server over GGUF models, intended to drive a C++23 implementation.

## Repository Layout

```text
Herald/
├── AGENTS.md                          # Contributor/agent rules, WebKit/Doxygen, commits
├── ARCHITECTURE.md                    # System/behavioral architecture & spec citations
├── .clang-format                      # WebKit C++23 formatting configuration
├── Doxyfile                           # Strict Doxygen configuration
├── model/
│   ├── sysml/
│   │   ├── HeraldTypes.sysml          # Enums, value attributes, and message/SSE items
│   │   ├── HeraldStandards.sysml      # Normative specifications catalog & citation metadata
│   │   ├── HeraldRequirements.sysml   # REQ-001..REQ-006 with constraints & standard links
│   │   ├── HeraldBlocks.sysml         # Ports, parts, flows, and satisfy bindings
│   │   ├── HeraldBehavior.sysml       # HandleChatCompletion state machine (13 states)
│   │   └── HeraldVerification.sysml   # verification def objectives for REQ-001..REQ-006
│   ├── schemas/
│   │   ├── chat_completion_request.schema.json
│   │   ├── chat_completion_response.schema.json
│   │   ├── chat_completion_chunk.schema.json
│   │   └── api_error.schema.json
│   └── tla/
│       ├── HeraldServer.tla           # TLA+ formal model, invariants, and liveness
│       └── HeraldServer.cfg           # TLC model-checking configuration
└── tools/
    ├── check_sysml.py                 # Static SysML v2 structure & traceability checker
    ├── check_tla.py                   # Exhaustive Python BFS/SCC checker + TLC runner
    ├── verify_all.py                  # Runs the full verification pipeline
    ├── install_hooks.py               # Installs tracked Git pre-commit hook
    ├── hooks/
    │   └── pre-commit                 # Runs verify_all.py, clang-format, and Doxygen
    └── tests/
        ├── test_schemas.py            # Draft-07 schema, usage, and SSE wire tests
        └── test_model_traceability.py # Cross-artifact consistency checks
```

## Documentation & Conventions

- **[ARCHITECTURE.md](file:///home/jon/Documents/Code/JNUKAi/Herald/ARCHITECTURE.md)**, Structural/behavioral diagrams, normative standards table (RFC 9110/9112/6750/6585/8259, WHATWG HTML §9.2, OpenAI API, OMG SysML v2.0, GGUF v3, AMD RDNA 4 ISA, ISO/IEC 14882:2024), formal invariants, and C++23 derivation rules.
- **[AGENTS.md](file:///home/jon/Documents/Code/JNUKAi/Herald/AGENTS.md)**, Model-first & **Requirement-Derived Implementation** laws (every feature traces to a declared `REQ-XXX`), Conventional Commits 1.0.0 rules, WebKit C++23 style, mandatory Doxygen tag rules (`@brief`, `@details`, `@param`, `@tparam`, `@return`, `@throws`), and inline specification citation standards.

## Target Implementation & Platform

- **Language & Dependencies:** C++23 (`ISO/IEC 14882:2024`) and the C++ standard library **exclusively**, with zero third-party C/C++ libraries.
- **Target Hardware:** `x86-64` (Linux, System V AMD64 ABI) + **AMD `gfx1200` (RDNA 4)** (Wave32, 16×16×16 WMMA).
- **Reference / Pioneer Model:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (GGUF v3, `Q4_K_M`, hybrid Gated DeltaNet + full GQA attention + MTP).
- **Reusable Libraries (`REQ-010`, `REQ-011`):** Project-agnostic components (e.g., `lib/json/`, `lib/http/`, `lib/sse/`, `lib/gguf/`) live in self-contained sub-libraries under `lib/` with zero back-dependencies on Herald-specific code, and each carries its own formal model under `lib/<name>/model/` scoped strictly to Herald's requirements.

## Requirements Traceability

| ID | Summary | Normative Standard(s) | SysML v2 | TLA+ / Model Checker | JSON Schema / Tests |
|---|---|---|---|---|---|
| REQ-001 | Accept `POST /v1/chat/completions` | OpenAI API, RFC 9110 §9.3.3, RFC 9112 §3, RFC 8259 §2 | `AcceptPostRequirement` | Reachability: `POST /v1/chat/completions` → `Dispatch` | `test_model_traceability.py` |
| REQ-002 | Non-streaming 200 matches schema | OpenAI API, RFC 9110 §15.3.1, RFC 8259 §4, JSON Schema Draft-07 | `ResponseSchemaRequirement` | `REQ002_ResponseSchemaInv` | `chat_completion_response.schema.json` |
| REQ-003 | SSE frames `data: {json}\n\n` + `[DONE]` | WHATWG HTML §9.2.6, OpenAI API, RFC 9112 §6, JSON Schema Draft-07 | `StreamSSERequirement` | `REQ003_SSESyntaxInv`, `NoErrorAfterSSECommitInv`, `REQ003_StreamCommitLiveness` | `chat_completion_chunk.schema.json`, `parse_and_verify_sse` |
| REQ-004 | OpenAI error envelope + HTTP status | OpenAI API, RFC 9110 §15, RFC 6750 §2.1/§3.1, RFC 6585 §4, JSON Schema Draft-07 | `ErrorSchemaRequirement` | `REQ004_ErrorSchemaInv` (statuses `400/401/404/405/429/500`) | `api_error.schema.json` |
| REQ-005 | `total_tokens = prompt + completion` | OpenAI API, JSON Schema Draft-07 | `UsageAccountingRequirement` | `REQ005_UsageAccountingInv` | `test_response_schema_and_req005_req006` |
| REQ-006 | `finish_reason` enum constraint | OpenAI API, JSON Schema Draft-07 | `FinishReasonsRequirement` | `REQ006_FinishReasonInv` | `test_finish_reasons_aligned_across_all_artifacts` |
| REQ-007 | C++23 + stdlib exclusively (0 third-party C/C++ deps) | ISO/IEC 14882:2024, POSIX.1-2017, System V AMD64 ABI | `StdlibOnlyCpp23Requirement` | Build/link audit | `check_cpp_feature_traceability` |
| REQ-008 | Target `x86-64` host + AMD `gfx1200` (Wave32/WMMA) | AMD RDNA 4 ISA, System V AMD64 ABI, POSIX.1-2017 | `TargetPlatformGfx1200Requirement` | Target build & kernel tests | `VerifyREQ008_TargetPlatformGfx1200` |
| REQ-009 | Pioneer model `Qwen3.5-4B-Q4_K_M.gguf` (GGUF v3, hybrid + MTP) | GGUF v3, Qwen3.5-4B | `PioneerModelQwen35GGUFRequirement` | Loader & smoke tests | `VerifyREQ009_PioneerModelQwen35GGUF` |
| REQ-010 | Reusable components isolated under `lib/` (zero Herald back-deps) | ISO/IEC 25010:2023, ISO/IEC 14882:2024 | `ReusableLibraryIsolationRequirement` | Include boundary audit | `check_library_isolation` |
| REQ-011 | Each `lib/<name>/` individually formally verified (Herald scope only) | IEEE Std 1012-2016, OMG SysML v2.0, TLA+ / TLC | `ScopedLibraryFormalVerificationRequirement` | Per-library `model/*.tla` + `.cfg` | `check_library_formal_verification` |

## Key Refinements Over the Initial Sketch

- **Spec-compliant SysML v2.0**: Replaces sketch pseudocode (`struct`, `block`, `state machine`) with OMG SysML v2.0 constructs (`enum def`, `attribute def`, `item def`, `port def`, `part def`, `flow of`, `requirement def <'REQ-xxx'>`, `require constraint`, `satisfy`, `state def`, `verification def`).
- **Closed `TokenUsage` dataflow**: Adds `ModelRunner.usage_out : TokenUsagePort` connected to `ResponseSerializer.usage_in`.
- **Typed SSE streaming**: Adds `ChoiceDelta`, `ChatCompletionChunk`, `TokenEvent`, and `SSEFrame` types.
- **Refined `HandleChatCompletion` semantics** (preserving all 13 states):
  - `ParseHTTP` separates `400` (malformed HTTP), `404` (wrong path), and `405` (wrong method).
  - `Dispatch` models `429` rate-limiting/capacity rejection.
  - `Generate` distinguishes pre-commit failures (`~headers_sent -> SendError` with `500`) from post-commit SSE streaming: once `headers_sent = TRUE`, `SendError` is unreachable (`NoErrorAfterSSECommitInv`) and the stream is guaranteed to terminate with `data: [DONE]\n\n` and close (`REQ003_StreamCommitLiveness`).

## Running Verification

Install the Git pre-commit hook (enforces `verify_all.py`, `clang-format`, and strict `doxygen` on every commit):

```bash
python3 tools/install_hooks.py
```

Run the suite manually:

```bash
python3 tools/verify_all.py
```

Individual steps:

```bash
python3 tools/check_sysml.py
python3 tools/check_tla.py
python3 -m pytest -v tools/tests
```

To also run the official TLA+ TLC model checker, place `tla2tools.jar` at `.tools/tla2tools.jar` (or pass `--tlc-jar <path>`), and place the SysML v2 standard library at `.tools/sysml.library` (or set `SYSTER_STDLIB_PATH`):

```bash
mkdir -p .tools
curl -fL -o .tools/tla2tools.jar https://github.com/tlaplus/tlaplus/releases/latest/download/tla2tools.jar
curl -fL -o .tools/syster-base.tar.gz https://github.com/jade-codes/syster-base/archive/refs/heads/main.tar.gz
tar -xzf .tools/syster-base.tar.gz -C .tools --strip-components=1 syster-base-main/sysml.library
rm -f .tools/syster-base.tar.gz
python3 tools/verify_all.py
```

## Why Herald?

The name continues the Royal Navy ship naming theme across the other projects and refers to HMS *Herald*, a name carried by five Royal Navy ships. ([HMS Herald](https://en.wikipedia.org/wiki/HMS_Herald)) It also fits the server's role: a herald brings back news, while Herald accepts a conversation and returns the model's answer.