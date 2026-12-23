# Herald: Formal SysML v2 & TLA+ Model for a GGUF Inference Server

> **Note:** The 8 standalone reusable libraries (`sse`, `json`, `http`, `gguf`, `tokenizer`, `speculative`, `compute`, `opencl`) and their 4 fuzz targets now live in `../victorios/userspace/libs/`. CMake consumes them via `VICTORIOS_LIBS_DIR`.

Model-driven design and formal verification suite for an OpenAI-compatible `POST /v1/chat/completions` inference server over GGUF models, intended to drive a C++23 implementation.

## Repository Layout

```text
Herald/
├── AGENTS.md                          # Contributor/agent rules, WebKit/Doxygen, commits
├── ARCHITECTURE.md                    # System/behavioral architecture & spec citations
├── .clang-format                      # WebKit C++23 formatting configuration
├── CMakeLists.txt                     # Root C++23 CMake/CTest build (zero third-party deps)
├── Doxyfile                           # Strict Doxygen configuration (scans lib, include, src)
├── lib/                               # Reusable, isolated C++23 sub-libraries (REQ-010, REQ-011)
│   ├── sse/                           # Outbound SSE frame encoder + SSEModel.sysml / SSEEncoder.tla
│   ├── json/                          # RFC 8259 codec + 13-keyword Draft-07 + JsonModel.sysml / JsonCodec.tla
│   ├── http/                          # HTTP/1.1 subset + Bearer + commit writer + HttpModel.sysml / .tla
│   ├── gguf/                          # GGUF v3 reader + mmap + Q4_K/Q5_K/Q6_K/Q8_0 + GgufModel.sysml / GgufLoader.tla
│   ├── compute/                       # Compute::Backend HAL + kernels/{generic,x86_64/generic,amd/zen3} + qwen/qwen35 + ComputeModel.sysml / .tla
│   ├── opencl/                        # dlopen OpenCL 1.2/3.0 + kernels/{generic,amd/gfx1200} + qwen/qwen35 (127 kernels: 82 generic + 45 amd/gfx1200) + OpenCLModel.sysml / .tla
│   ├── speculative/                   # Draftless SAM/PLD, ngram-simple, ngram-map-k + SpeculativeModel.sysml / NgramProposer.tla
│   └── tokenizer/                     # BPE tokenizer & chat template + TokenizerModel.sysml / BpeTokenizer.tla
├── include/herald/                    # Herald core headers (Types, Schemas, Handler, Serializer, ToolCalling, Runner, Qwen35Runner, Qwen4ExpRunner, Server)
├── src/                               # Herald core implementation, POSIX TCP main.cpp, bench/HeraldBench.cpp (herald_bench), and herald_tests
├── benchmarks/                        # Baseline, optimization HTTP, and HAL roofline reports (gfx1200, incl. ROOFLINE_GFX1200.md)
├── model/
│   ├── sysml/
│   │   ├── HeraldTypes.sysml          # Enums, value attributes, message/SSE items, VerificationRecord
│   │   ├── HeraldStandards.sysml      # Normative specifications catalog & citation metadata
│   │   ├── HeraldRequirements.sysml   # REQ-001..REQ-020 with constraints & standard links
│   │   ├── HeraldBlocks.sysml         # Ports, parts, flows, realized bindings, assert satisfy
│   │   ├── HeraldBehavior.sysml       # HandleChatCompletion state machine (13 states)
│   │   └── HeraldVerification.sysml   # verification def objectives & verdicts for REQ-001..REQ-020
│   ├── schemas/
│   │   ├── chat_completion_request.schema.json
│   │   ├── chat_completion_response.schema.json
│   │   ├── chat_completion_chunk.schema.json
│   │   ├── api_error.schema.json
│   │   ├── models_list_response.schema.json
│   │   └── health_response.schema.json
│   └── tla/
│       ├── HeraldServer.tla           # TLA+ formal model, invariants, and liveness
│       ├── HeraldServer.cfg           # TLC model-checking configuration
│       ├── ToolCallParser.tla         # Streaming <tool_call> parser safety model
│       ├── ToolCallParser.cfg         # TLC configuration for ToolCallParser
│       ├── PrefixCacheSync.tla        # Decode/prefix-cache live token sync model
│       └── PrefixCacheSync.cfg        # TLC configuration for PrefixCacheSync
└── tools/
    ├── check_sysml.py                 # Static SysML v2 structure & traceability checker
    ├── check_tla.py                   # Exhaustive Python BFS/SCC checker + TLC runner
    ├── verify_all.py                  # Runs the full verification pipeline
    ├── bench_herald.py                # HTTP benchmark harness for Qwen3.5-4B and Qwen4-35B-A3B on live OpenCL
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
- **Target Hardware (`REQ-008`):** Portable **POSIX.1-2024** hosts via a pluggable compute-backend HAL: C++23 CPU reference backend → `dlopen` **OpenCL 1.2/3.0** (**AMD `gfx1200`** primary host, **Polaris**, **NVIDIA Kepler**, **NVIDIA Maxwell**) → **Apple Metal** (**Apple M1**) and optional native `gfx1200` Wave32 / 16×16×16 WMMA fast path.
- **Reference / Pioneer Model:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (GGUF v3, `Q4_K_M`, hybrid Gated DeltaNet + full GQA attention + MTP).
- **Reusable Libraries (`REQ-010`, `REQ-011`):** Project-agnostic components (e.g., `lib/json/`, `lib/http/`, `lib/sse/`, `lib/gguf/`) live in self-contained sub-libraries under `lib/` with zero back-dependencies on Herald-specific code, and each carries its own formal model under `lib/<name>/model/` scoped strictly to Herald's requirements.

## Requirements Traceability

| ID | Summary | Status | Normative Standard(s) | SysML v2 | TLA+ / Model Checker | JSON Schema / Tests |
|---|---|---|---|---|---|---|
| REQ-001 | Accept `POST /v1/chat/completions` | **PASS** | OpenAI API, RFC 9110 §9.3.3, RFC 9112 §3, RFC 8259 §2 | `AcceptPostRequirement` | Reachability: `POST /v1/chat/completions` → `Dispatch`; `HttpResponseCommit.tla` | `test_model_traceability.py`, `http_tests`, `json_tests`, `herald_tests` |
| REQ-002 | Non-streaming 200 matches schema | **PASS** | OpenAI API, RFC 9110 §15.3.1, RFC 8259 §4, JSON Schema Draft-07 | `ResponseSchemaRequirement` | `REQ002_ResponseSchemaInv` | `chat_completion_response.schema.json`, `json_tests`, `herald_tests` |
| REQ-003 | SSE frames `data: {json}\n\n` + `[DONE]` | **PASS** | WHATWG HTML §9.2.6, OpenAI API, RFC 9112 §6, JSON Schema Draft-07 | `StreamSSERequirement` | `REQ003_SSESyntaxInv`, `NoErrorAfterSSECommitInv`, `REQ003_StreamCommitLiveness`, `SSEEncoder.tla` | `chat_completion_chunk.schema.json`, incremental streaming (`generateStreaming`/`WireSink`), `sse_tests`, `herald_tests` |
| REQ-004 | OpenAI error envelope + HTTP status | **PASS** | OpenAI API, RFC 9110 §15, RFC 6750 §2.1/§3.1, RFC 6585 §4, JSON Schema Draft-07 | `ErrorSchemaRequirement` | `REQ004_ErrorSchemaInv` (statuses `400/401/404/405/429/500`) | `api_error.schema.json`, `http_tests`, `json_tests`, `herald_tests` |
| REQ-005 | `total_tokens = prompt + completion` | **PASS** | OpenAI API, JSON Schema Draft-07 | `UsageAccountingRequirement` | `REQ005_UsageAccountingInv` | `test_response_schema_and_req005_req006`, `herald_tests` |
| REQ-006 | `finish_reason` enum constraint | **PASS** | OpenAI API, JSON Schema Draft-07 | `FinishReasonsRequirement` | `REQ006_FinishReasonInv` | `test_finish_reasons_aligned_across_all_artifacts`, `herald_tests` |
| REQ-007 | C++23 + stdlib exclusively (0 third-party C/C++ deps) | **PASS** | ISO/IEC 14882:2024, POSIX.1-2024, System V AMD64 ABI | `StdlibOnlyCpp23Requirement` | Build/link audit | `CMakeLists.txt`, `clang-format` (incl. `*.cl`), `doxygen` (incl. `*.cl`), 16/16 CTest (9 C++23 suites + 7 Vanguard gates) |
| REQ-008 | Portable POSIX.1-2024 compute HAL (`generic/` + `<manufacturer>/<model>/`: `x86_64/generic`, `amd/zen3`, `amd/gfx1200` WMMA, `qwen/qwen35`, Metal M1) | **PARTIAL** | POSIX.1-2024, OpenCL 1.2/3.0, AMD RDNA 4 ISA, AMD Zen 3 ISA, System V AMD64 ABI, Apple Metal | `PortableComputePlatformRequirement` | `ComputeBackend.tla`, `OpenCLBackend.tla` (`transfer_queue_live`, `live_events`) | `lib/compute` (`x86_64/generic` SSE2, `amd/zen3` AVX2+FMA3+F16C, `copyBufferAsyncOnTransferQueue` test) + `lib/opencl` (`generic` + `amd/gfx1200` **148 kernels**: 94 generic + 54 `amd/gfx1200`, `CL_DEVICE_TOPOLOGY_AMD`/sysfs VRAM+PCIe walk, `O(1)` buffer/fence tables, `PinnedHostZeroCopy`, dual-queue `m_transferQueue`, native `F16` matVec/matMat, on-device PLE, `hcUpCombine`, 7 tiered MoE remap kernels, VGPR-resident 13-arg `gated_deltanet_batch_snap`) verified live in `opencl_tests`; Apple Metal M1 pending |
| REQ-009 | Pioneer model `Qwen3.5-4B-Q4_K_M.gguf` (GGUF v3, hybrid + MTP + KV/prefix cache + model-card controls) | **PASS** | GGUF v3, Qwen3.5-4B | `PioneerModelQwen35GGUFRequirement` | `GgufLoader.tla` (57 states), `BpeTokenizer.tla` (16 states) | `gguf_tests` (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q4_0`, `fp32↔fp16`), `tokenizer_tests`, hybrid DeltaNet + GQA + Split-K + `blk.32` MTP + quantized active KV cache (`--kv-cache-type f16\|q8_0\|q4_0\|f32`) + zero-copy/parallel prefix state cache (`--prefix-cache-type f16\|q8_0\|q4_0\|f32`) + `top_k`/`presence_penalty`/`enable_thinking` + `--max-context` verified on live `gfx1200` |
| REQ-010 | Reusable components isolated under `lib/` (zero Herald back-deps) | **PASS** | ISO/IEC 25010:2023, ISO/IEC 14882:2024 | `ReusableLibraryIsolationRequirement` | Include boundary audit | `check_library_isolation` (across 8 isolated sub-libraries) |
| REQ-011 | Each `lib/<name>/` individually formally verified (Herald scope only) | **PASS** | IEEE Std 1012-2016, OMG SysML v2.0, TLA+ / TLC | `ScopedLibraryFormalVerificationRequirement` | 9 per-library `model/*.tla` + `.cfg` across 8 libraries | `check_library_formal_verification`, `syster` & `sysml-v2-lsp` (0 problems) |
| REQ-012 | OpenAI drop-in client compatibility (`GET /v1/models`, `GET /health`, `stream_options.include_usage`, `max_completion_tokens`, `seed`, `n=1`, `user`) | **PASS** | OpenAI API, RFC 9110 §9.3.1/§15, RFC 6750 §2.1, RFC 8259 §4, JSON Schema Draft-07 | `ClientCompatibilityEndpointsRequirement` | `HeraldServer.tla` (10,080 states, `ParseHTTP_Health`, `ValidateAuth_AcceptModels`, `usage_chunk`) | `models_list_response.schema.json`, `health_response.schema.json`, `--model-id` CLI, `testClientCompatibilityEndpoints`, `test_schemas.py` |
| REQ-013 | Native OpenAI tool calling (`tools`, `tool_choice`, `tool_calls`, `role: "tool"`, Qwen3.5/Qwen4 XML) | **PASS** | OpenAI API, Qwen3.5-4B, Qwen4-35B-A3B, JSON Schema Draft-07, RFC 8259 §4 | `ToolCallingRequirement` | `ToolCallParser.tla` (120 states), `HeraldServer.tla` (`FinishReasons` includes `"tool_calls"`) | `include/herald/ToolCalling.hpp`, `src/ToolCalling.cpp` (verbatim `formatQwen4ChatPrompt` system/user/tool whitespace), unique per-turn IDs, truncated/restarted markup suppression, `test_tool_calling_schemas_req013`, `testToolCallingEndToEnd`, live `gfx1200` multi-turn `edit_file` |
| REQ-014 | Bounded FIFO request admission queue (`--max-queued`, `--queue-timeout-ms`, `429`, shutdown wakeup) | **PASS** | RFC 6585 §4, POSIX.1-2024, ISO/IEC 14882:2024 | `BoundedAdmissionQueueRequirement` | `HeraldServer.tla` (`Dispatch_RateLimit`) | `AdmissionQueue` (`src/ModelRunner.cpp`), `testBoundedAdmissionQueue`, live `gfx1200` concurrent multi-client test |
| REQ-015 | Structured outputs (`response_format`: `text`, `json_object`, `json_schema`) with token-level constrained decoding | **PASS** | OpenAI API, RFC 8259 §2, JSON Schema Draft-07 | `StructuredOutputsRequirement` | `JsonConstraint.tla` (34 states) | `lib/json/include/json/Constraint.hpp`, `lib/json/src/Constraint.cpp`, `test_response_format_schemas_req015`, `testStructuredOutputs`, live `gfx1200` test |
| REQ-016 | Structured reasoning extraction (`reasoning_content` from Qwen3.5/Qwen4 `<think>...</think>`) | **PASS** | OpenAI API, Qwen3.5-4B, Qwen4-35B-A3B, JSON Schema Draft-07 | `ReasoningContentExtractionRequirement` | `HeraldServer.tla` | `StreamingThinkingParser` (`src/ToolCalling.cpp`), `reasoning_effort` / `startsInThinking` parser phase sync, `test_reasoning_content_schemas_req016`, `testReasoningContentExtraction`, live `gfx1200` thinking + `json_schema` test |
| REQ-017 | Browser & proxy HTTP/1.1 ergonomics (CORS `OPTIONS` 204 preflight, `Transfer-Encoding: chunked` decoding, keep-alive) | **PASS** | RFC 9112 §6.3/§7.1/§9.3, RFC 9110 §9.3.7/§15.3.5 | `HttpTransportErgonomicsRequirement` | `HttpResponseCommit.tla` (17 states) | `lib/http` (`Parser`, `ResponseWriter`, `wantsKeepAlive`), `fuzz_http`, `--cors-origin` / `--keep-alive-*`, `testHttpTransportErgonomics`, live `gfx1200` test |
| REQ-018 | Operational telemetry (`GET /metrics` Prometheus exposition + `--log-requests` JSON access logging) | **PASS** | RFC 9110 §9.3.1/§15.3.1/§15.5.6, RFC 8259 §4 | `OperationalTelemetryRequirement` | `HeraldServer.tla` | `renderPrometheusMetrics()`, `RunnerTelemetry`, `--log-requests`, `testOperationalTelemetry`, live `gfx1200` test |
| REQ-019 | Multi-architecture sharded GGUF v3 support (`qwen35` + `qwen4exp`, Hyper-Connections, PLE, Sparse MoE, `IQ4_NL`/`IQ4_XS`) | **PASS** | GGUF v3, Qwen3.5-4B, Qwen4-35B-A3B | `MultiArchitectureGGUFRequirement` | `PrefixCacheSync.tla` (incl. `pending_snapshot`), `GgufLoader.tla` (57 states), `BpeTokenizer.tla` (incl. `DirectVocabHit`) | `Qwen4ExpModelRunner`, `tokenizer_tests` (Qwen3.5/Qwen4 pre-tokenizer & `ignore_merges`), Release default build, topology-aware `--gpus auto` ordering, `--kv-grow`/`--no-kv-grow` (`kvGrowStep=4` test) + `--kv-streaming`, on-GPU `f32ToF16` prefix snapshots, `--ubatch <64..2048>` (default `512`) + 2-slot cold-expert staging ring, native device `F16` 2D projections, `blk.40` MTP (`DeviceLocal` preferred, `PinnedHostZeroCopy` fallback), `--moe-profile`/`--moe-profile-out`/`--pcie-frac`/`--mtp-p-min`/`--pipeline-windows`, QSA sparse FlashAttention, live dual `gfx1200` |
| REQ-020 | Draftless SAM/PLD & n-gram speculative decoding (`lib/speculative/`, `--spec-type`, zero-refeed rollback) | **PASS** | SAM-Decoding / PLD, ISO/IEC 14882:2024, Qwen3.5-4B, Qwen4-35B-A3B | `DraftlessSpeculativeDecodingRequirement` | `NgramProposer.tla` (35 states) | `lib/speculative`, `speculative_tests`, `herald_tests` (`testDraftlessSpeculativeQwen35`, `qwen4exp` PP & TP=2 parity), `GET /metrics` `herald_spec_drafts_*`, `benchmarks/QWEN4_OPT6_SAM_PLD.md` |

## Key Refinements Over the Initial Sketch

- **Spec-compliant SysML v2.0**: Replaces sketch pseudocode (`struct`, `block`, `state machine`) with OMG SysML v2.0 constructs (`enum def`, `attribute def`, `item def`, `port def`, `part def`, `flow of`, `requirement def <'REQ-xxx'>`, `require constraint`, `satisfy`, `state def`, `verification def`).
- **Closed `TokenUsage` dataflow**: Adds `ModelRunner.usage_out : TokenUsagePort` connected to `ResponseSerializer.usage_in`.
- **Typed SSE streaming**: Adds `ChoiceDelta`, `ChatCompletionChunk`, `TokenEvent`, and `SSEFrame` types.
- **Refined `HandleChatCompletion` semantics** (preserving all 13 states):
  - `ParseHTTP` separates `400` (malformed HTTP), `404` (wrong path), and `405` (wrong method).
  - `Dispatch` models `429` rate-limiting/capacity rejection.
  - `Generate` distinguishes pre-commit failures (`~headers_sent -> SendError` with `500`) from post-commit SSE streaming: once `headers_sent = TRUE`, `SendError` is unreachable (`NoErrorAfterSSECommitInv`) and the stream is guaranteed to terminate with `data: [DONE]\n\n` and close (`REQ003_StreamCommitLiveness`).

## Running Verification

Herald is formally verified using the **Vanguard** submodule (`tools/vanguard/`, `https://github.com/JNUK-AI/Vanguard.git`), configured in [vanguard.toml](vanguard.toml), pinned by `verification/toolchain.lock`, and bounded by `verification/TCB.md`.

Provision local tool links and install the Git pre-commit hook (enforces Vanguard `format`, `dag`, `ste100`, `doxygen`, and `sysml-verify` on every commit):

```bash
python3 tools/provision_vanguard_tools.py --write-lock
python3 tools/install_hooks.py
```

Run the suite manually:

```bash
python3 tools/verify_all.py
cmake -S . -B build -G Ninja && cmake --build build && ctest --test-dir build --output-on-failure
```

Individual Vanguard gates:

```bash
python3 tools/vanguard/vanguard.py sysml-verify . build
python3 tools/vanguard/vanguard.py format .
python3 tools/vanguard/vanguard.py dag .
python3 tools/vanguard/vanguard.py ste100 .
python3 tools/vanguard/vanguard.py doxygen . build
python3 tools/vanguard/vanguard.py coverage . build
python3 tools/vanguard/vanguard.py sanitizers . build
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