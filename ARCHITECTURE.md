# Herald Architecture

> **Note:** The 8 reusable libraries (`sse`, `json`, `http`, `gguf`, `tokenizer`, `speculative`, `compute`, `opencl`) were migrated to `../victorios/userspace/libs/` and are linked via `VICTORIOS_LIBS_DIR` in `CMakeLists.txt`.

Herald is a model-driven, formally verified OpenAI-compatible `POST /v1/chat/completions` inference server over GGUF models. Its normative contracts live in OMG SysML v2.0, TLA+, and JSON Schema Draft-07 artifacts; the target C++23 server (ISO/IEC 14882:2024) is derived from and verified against those models.

---

## 1. System Overview & Model-Driven Assurance Pipeline

```mermaid
flowchart LR
    Specs["Normative Specs\n(OpenAI, RFC 9110/9112/6750/6585/8259,\nWHATWG SSE, GGUF v3)"]
    SysML["model/sysml/*.sysml\n(OMG SysML v2.0)"]
    Schemas["model/schemas/*.json\n(JSON Schema Draft-07)"]
    TLA["model/tla/HeraldServer.tla\n(TLA+ / TLC)"]
    Verify["Vanguard (tools/vanguard)\n(toolchain.lock + SysML + ABI + Traceability +\nTLC + BFS/SCC + pytest + AST Doxygen + ASan/Fuzz)"]
    Cpp["C++23 Server & OpenCL 1.2\n(stdlib only, POSIX.1-2024 + gfx1200,\nQwen3.5-4B-Q4_K_M.gguf)"]

    Specs --> SysML
    Specs --> Schemas
    SysML --> TLA
    SysML --> Verify
    Schemas --> Verify
    TLA --> Verify
    SysML --> Cpp
    Schemas --> Cpp
    TLA -. "invariants & transitions" .-> Cpp
```

The model artifacts are the **single source of truth**:

- **Requirements, Standards & Structural Contracts**: `model/sysml/` defines types, 22 normative standard catalog items (`HeraldStandards.sysml`), requirements (`REQ-001`..`REQ-020`) linked to those standards via `@NormativeRef` and `dependency`, ports, part composition, internal flows, `satisfy` bindings, the `HandleChatCompletion` state machine, and verification objectives. **Every feature in the C++23 implementation must derive from a declared `REQ-XXX` requirement** (zero unallocated features; enforced by `tools/check_sysml.py`).
- **Wire-Level Payload Contracts**: `model/schemas/` encodes the exact OpenAI JSON shapes using JSON Schema Draft-07 (`draft-handrews-json-schema-01`), compatible with `fastjsonschema` 2.21.2.
- **Behavioral Proofs**: `model/tla/` (`HeraldServer.tla`, `ToolCallParser.tla`, `PrefixCacheSync.tla`) exhaustively checks safety invariants, deadlock freedom, and temporal liveness properties under both the Python BFS/SCC checker and official TLA+ TLC (`tla2tools.jar`).
- **Implementation**: C++23 code in `lib/`, `include/herald/`, and `src/` uses **exclusively C++23 + the C++ standard library** (zero third-party C/C++ libraries), targeting portable **POSIX.1-2024** hosts via a pluggable compute-backend HAL (`lib/compute` CPU reference, `lib/opencl` 127-kernel `dlopen` OpenCL 1.2 [`82 generic + 45 amd/gfx1200` Wave32/WMMA] verified on **AMD `gfx1200`**, with Apple Metal M1 remaining pending) supporting pioneer `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (`REQ-009`) and multi-architecture `Qwen4-35B-A3B` (`REQ-019`) with native `blk.40` MTP speculative decoding and QSA sparse FlashAttention (`--no-qsa`). It derives its types, exhaustive state transitions, and boundary checks directly from the verified model, formatted with `.clang-format` (WebKit) and documented with `Doxyfile` (including `*.cl` via `EXTENSION_MAPPING = cl=C`).

---

## 2. Normative Specifications & Standards Reference

| Standard / Specification | Clauses / Sections Cited | Where Applied in Herald |
|---|---|---|
| OMG SysML v2.0 Specification (2025) & KerML `ScalarValues` | `package`, `enum def`, `attribute def`, `item def`, `port def`, `part def`, `flow of`, `requirement def`, `satisfy`, `state def`, `verification def` | `model/sysml/*.sysml`, `tools/check_sysml.py` |
| Leslie Lamport, *Specifying Systems* (TLA+ & TLC) | Safety invariants (`[]I`), weak fairness (`WF_vars(Next)`), liveness (`[](P => <>Q)`), deadlock freedom | `model/tla/HeraldServer.tla`, `model/tla/HeraldServer.cfg` |
| OpenAI Chat Completions API Specification | `POST /v1/chat/completions`, request/response/chunk/error payloads, `finish_reason` enum, `usage` accounting | `REQ-001`..`REQ-006`, `model/schemas/*.json` |
| RFC 9110 (HTTP Semantics) | §9.3.3 (`POST`), §15.3.1 (`200`), §15.5.1 (`400`), §15.5.2 (`401`), §15.5.5 (`404`), §15.5.6 (`405`), §15.6.1 (`500`) | `ParseHTTP`, `ValidateAuth`, `SendResponse`, `SendError`, `REQ-004` |
| RFC 6585 (Additional HTTP Status Codes) | §4 (`429 Too Many Requests`) | `Dispatch` capacity rejection (`Dispatch_RateLimit`) |
| RFC 9112 (HTTP/1.1 Message Syntax and Routing) | §6 (Message Body Length / irreversible response header commitment) | `headers_sent` boundary and `NoErrorAfterSSECommitInv` |
| RFC 6750 (OAuth 2.0 Bearer Token Usage) | §2.1 (`Authorization: Bearer <token>`), §3.1 (error codes / `401 Unauthorized`) | `ValidateAuth` state and `RequestHandler` |
| RFC 8259 (JSON Data Interchange Format) | Complete JSON value syntax and UTF-8 encoding | `ParseJSON` state (`400 Bad Request` on failure) |
| JSON Schema Draft-07 (`draft-handrews-json-schema-01`) | `type`, `required`, `additionalProperties`, `const`, `enum`, `anyOf`, `minimum`, `maximum` | `model/schemas/*.schema.json`, `tools/tests/test_schemas.py` |
| WHATWG HTML Living Standard | §9.2 (Server-Sent Events: `text/event-stream`, `data: <payload>\n\n` framing) | `SSEEncoder`, `REQ-003`, `REQ003_SSESyntaxInv`, `parse_and_verify_sse` |
| ISO/IEC 14882:2024 (C++23) | `std::expected`, `enum class`, `std::variant`, `std::span`, `constexpr`, `noexcept`, concepts (sole language/library dependency) | Target C++23 implementation (`lib/`, `include/`, `src/`) |
| ISO/IEC 25010:2023 (SQuaRE) | Maintainability: Modularity & Reusability | `lib/` reusable sub-library isolation (`REQ-010`) |
| IEEE Std 1012-2016 | System, Software, and Hardware Verification and Validation | Scoped per-library formal verification (`REQ-011`) |
| AMD "RDNA4" Instruction Set Architecture Reference Guide | Optional native `gfx1200` Wave32 execution, 16×16×16 WMMA column-distributed fragment layout | `ModelRunner` optional native fast path |
| Khronos OpenCL 1.2 / 3.0 Specification | Dynamic `dlopen` OpenCL kernels for `gfx1200`, Polaris, NVIDIA Kepler, and Maxwell | `ModelRunner` portable GPU backend (`REQ-008`) |
| Apple Metal Programming Guide & Shading Language | Native Apple Silicon (M1) GPU compute backend | `ModelRunner` macOS M1 backend (`REQ-008`) |
| IEEE Std 1003.1-2024 (`POSIX.1-2024`) & System V AMD64 ABI | Portable host OS interfaces (`sockets`, `mmap`, `dlopen`) | HTTP transport, GGUF loader & compute backend loader (`REQ-007`, `REQ-008`) |
| GGUF v3 Binary Format Specification (`ggml-org/ggml`) | Model header, metadata KV pairs, `Q4_K`/`Q6_K` super-blocks, Qwen3.5-4B hybrid Gated DeltaNet + GQA + MTP weights | `ModelRunner` (`/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf`) |
| WebKit Code Style Guidelines | https://webkit.org/code-style-guidelines/ | `.clang-format`, `AGENTS.md` |
| Conventional Commits 1.0.0 | https://www.conventionalcommits.org/en/v1.0.0/ | Git history and `AGENTS.md` |

### Requirement-to-Standard Linkage Matrix (`HeraldStandards.sysml` ↔ `HeraldRequirements.sysml`)

Every requirement in `model/sysml/HeraldRequirements.sysml` carries clause-level `@NormativeRef` metadata and explicit SysML v2 `dependency` links to `model/sysml/HeraldStandards.sysml` (enforced by `tools/check_sysml.py` and `tools/tests/test_model_traceability.py`):

| Requirement | `HeraldStandards.sysml` Items | Governing Clauses |
|---|---|---|
| `REQ-001` (`AcceptPostRequirement`) | `OpenAIChatCompletionsSpec`, `RFC9110_HTTPSemantics`, `RFC9112_HTTP11`, `RFC8259_JSON` | `POST /v1/chat/completions`; RFC 9110 §9.3.3; RFC 9112 §3; RFC 8259 §2 |
| `REQ-002` (`ResponseSchemaRequirement`) | `OpenAIChatCompletionsSpec`, `RFC9110_HTTPSemantics`, `RFC8259_JSON`, `JSONSchemaDraft07` | ChatCompletion object; RFC 9110 §15.3.1; RFC 8259 §4; `chat_completion_response.schema.json` |
| `REQ-003` (`StreamSSERequirement`) | `WHATWG_HTML_SSE`, `OpenAIChatCompletionsSpec`, `RFC9112_HTTP11`, `JSONSchemaDraft07` | WHATWG HTML §9.2.6; ChatCompletionChunk & `[DONE]`; RFC 9112 §6; `chat_completion_chunk.schema.json` |
| `REQ-004` (`ErrorSchemaRequirement`) | `OpenAIChatCompletionsSpec`, `RFC9110_HTTPSemantics`, `RFC6750_BearerToken`, `RFC6585_HTTPStatusCodes`, `JSONSchemaDraft07` | Error envelope; RFC 9110 §15.5.1/§15.5.2/§15.5.5/§15.5.6/§15.6.1; RFC 6750 §2.1/§3.1; RFC 6585 §4; `api_error.schema.json` |
| `REQ-005` (`UsageAccountingRequirement`) | `OpenAIChatCompletionsSpec`, `JSONSchemaDraft07` | `usage.{prompt,completion,total}_tokens`; `chat_completion_response.schema.json` |
| `REQ-006` (`FinishReasonsRequirement`) | `OpenAIChatCompletionsSpec`, `JSONSchemaDraft07` | `choices[].finish_reason` enum; `chat_completion_response.schema.json`, `chat_completion_chunk.schema.json` |
| `REQ-007` (`StdlibOnlyCpp23Requirement`) | `ISO_IEC_14882_2024_Cpp23`, `POSIX_2024_Interface`, `SysV_AMD64_ABI` | C++23 + stdlib exclusively (zero third-party C/C++ deps); direct OS/ABI calls (`sockets`, `mmap`, `dlopen`) |
| `REQ-008` (`PortableComputePlatformRequirement`) | `POSIX_2024_Interface`, `Khronos_OpenCL_Spec`, `AMD_RDNA4_ISA`, `Apple_Metal_Spec` | Portable POSIX.1-2024 HAL: CPU reference, `dlopen` OpenCL 1.2/3.0 (`gfx1200`/Polaris/Kepler/Maxwell), Metal M1, opt. `gfx1200` WMMA |
| `REQ-009` (`PioneerModelQwen35GGUFRequirement`) | `GGUF_v3_Spec`, `Qwen35_ModelSpec` | `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (GGUF v3, `Q4_K_M`, hybrid Gated DeltaNet + GQA + MTP) |
| `REQ-010` (`ReusableLibraryIsolationRequirement`) | `ISO_IEC_25010_2023_SQuaRE`, `ISO_IEC_14882_2024_Cpp23` | Maintainability (Modularity & Reusability); reusable components isolated under `lib/` with zero back-dependencies |
| `REQ-011` (`ScopedLibraryFormalVerificationRequirement`) | `IEEE_1012_2016_VV`, `OMG_SysML_v2_0`, `TLAPlus_SpecifyingSystems` | Each `lib/<name>/` individually formally verified under `lib/<name>/model/`, scoped strictly to Herald's requirements |
| `REQ-012` (`ClientCompatibilityEndpointsRequirement`) | `OpenAIChatCompletionsSpec`, `RFC9110_HTTPSemantics`, `RFC6750_BearerToken`, `RFC8259_JSON`, `JSONSchemaDraft07` | `GET /v1/models`, `GET /health`, `stream_options.include_usage`, `max_completion_tokens`, `seed`, `n=1`, `user` |
| `REQ-013` (`ToolCallingRequirement`) | `OpenAIChatCompletionsSpec`, `Qwen35_ModelSpec`, `Qwen4_35B_A3B_Model`, `JSONSchemaDraft07`, `RFC8259_JSON` | OpenAI `tools`/`tool_choice`/`tool_calls`, Qwen3.5/Qwen4 XML parsing, unique IDs, truncated markup suppression |
| `REQ-014` (`BoundedAdmissionQueueRequirement`) | `RFC6585_HTTPStatusCodes`, `POSIX_2024_Interface`, `ISO_IEC_14882_2024_Cpp23` | Bounded FIFO admission queue with depth/timeout limits (`429`) and shutdown wakeup |
| `REQ-015` (`StructuredOutputsRequirement`) | `OpenAIChatCompletionsSpec`, `RFC8259_JSON`, `JSONSchemaDraft07` | `response_format` (`text`, `json_object`, `json_schema`) with token-level constrained decoding |
| `REQ-016` (`ReasoningContentExtractionRequirement`) | `OpenAIChatCompletionsSpec`, `Qwen35_ModelSpec`, `Qwen4_35B_A3B_Model`, `JSONSchemaDraft07` | `<think>...</think>` extraction into `reasoning_content` and `reasoning_effort` parser sync |
| `REQ-017` (`HttpTransportErgonomicsRequirement`) | `RFC9112_HTTP11`, `RFC9110_HTTPSemantics` | CORS `OPTIONS 204` preflight, bounded `Transfer-Encoding: chunked` decoding, HTTP/1.1 keep-alive |
| `REQ-018` (`OperationalTelemetryRequirement`) | `RFC9110_HTTPSemantics`, `RFC8259_JSON` | `GET /metrics` Prometheus exposition (0.0.4) and structured JSON access logs (`--log-requests`) |
| `REQ-019` (`MultiArchitectureGGUFRequirement`) | `GGUF_v3_Spec`, `Qwen35_ModelSpec`, `Qwen4_35B_A3B_Model` | Multi-arch sharded GGUF v3 (`qwen35` + `qwen4exp`), HC, PLE, Sparse MoE, batched prefill, prefix cache, `BF16`/`IQ4_NL`/`IQ4_XS` |
| `REQ-020` (`DraftlessSpeculativeDecodingRequirement`) | `SAM_Decoding_Spec`, `ISO_IEC_14882_2024_Cpp23`, `Qwen35_ModelSpec`, `Qwen4_35B_A3B_Model` | Draftless SAM/PLD, `ngram-simple`, `ngram-map-k` (`lib/speculative/`), bounded index memory, zero-refeed rollback, exact greedy equivalence |

---

## 3. Structural Architecture (`HeraldBlocks.sysml`)

```mermaid
flowchart LR
    Client["HTTP Client"]
    Server["InferenceServer\n(part def)"]

    subgraph Server
        RH["RequestHandler\n(http_in, request_out, error_out)"]
        MR["ModelRunner\n(request_in, tokens_out, usage_out, error_out)"]
        SER["ResponseSerializer\n(result_in, usage_in, response_out, error_out)"]
        SSE["SSEEncoder\n(tokens_in, events_out)"]
    end

    Client -- "HttpPort\n(HttpRequest)" --> RH
    RH -- "RequestPort\n(ChatCompletionRequest)" --> MR
    MR -- "TokenStreamPort\n(TokenEvent)" --> SER
    MR -- "TokenUsagePort\n(TokenUsage)" --> SER
    MR -- "TokenStreamPort\n(TokenEvent)" --> SSE
    SER -. "ResponsePort\n(ChatCompletionResponse)" .-> Client
    SSE -. "EventStreamPort\n(SSEFrame)" .-> Client
    RH -. "ErrorPort\n(APIError)" .-> Client
    MR -. "ErrorPort\n(APIError)" .-> Client
```

### Component Responsibilities & Requirement Satisfaction

| Part (`part def`) | Ports | Core Responsibilities | Satisfied Requirements |
|---|---|---|---|
| `RequestHandler` | `http_in : HttpPort`, `request_out : RequestPort`, `error_out : ErrorPort` | HTTP/1.1 routing (RFC 9110 §9.3.3), Bearer auth (RFC 6750 §2.1), JSON parsing (RFC 8259), Draft-07 schema validation, parameter bounds (`temperature ∈ [0, 2]`, `top_p ∈ [0, 1]`, `max_tokens ≥ 1`, `|stop| ≤ 4`) | `REQ-001`, `REQ-004` |
| `ModelRunner` | `request_in : ~RequestPort`, `tokens_out : TokenStreamPort`, `usage_out : TokenUsagePort`, `error_out : ErrorPort` | Owns GGUF v3 model execution via the C++23 stdlib-only runtime / Linux & `gfx1200` interfaces, token sampling, stop-sequence matching, `finish_reason` selection, and `TokenUsage` emission | `REQ-006`, `REQ-008`, `REQ-009` |
| `InferenceServer` | `http : HttpPort` | Top-level composition enforcing the stdlib-only C++23 implementation budget (`ImplementationProfile`), `lib/` isolation (`LibraryIsolationProfile`), and scoped per-library formal verification (`LibraryVerificationProfile`) | `REQ-007`, `REQ-010`, `REQ-011` |
| `ResponseSerializer` | `result_in : ~TokenStreamPort`, `usage_in : ~TokenUsagePort`, `response_out : ResponsePort`, `error_out : ErrorPort` | Non-streaming path (`stream == false`): assembles `ChatCompletionResponse`, enforces `total_tokens == prompt_tokens + completion_tokens`, validates schema conformance before returning HTTP `200` | `REQ-002`, `REQ-005` |
| `SSEEncoder` | `tokens_in : ~TokenStreamPort`, `events_out : EventStreamPort` | Streaming path (`stream == true`): emits `data: {json}\n\n` chunk frames (WHATWG HTML §9.2), final chunk carrying `finish_reason`, and terminal `data: [DONE]\n\n` marker | `REQ-003` |

> **Design Note — Closed `TokenUsage` Dataflow:** The initial sketch declared `ResponseSerializer.usage_in` with no producer. Herald explicitly exposes `ModelRunner.usage_out : TokenUsagePort` and connects it via `flow of TokenUsage from model_runner.usage_out.usage to serializer.usage_in.usage;`.

---

## 4. Behavioral Architecture (`HandleChatCompletion`)

The request lifecycle state machine in `model/sysml/HeraldBehavior.sysml` and `model/tla/HeraldServer.tla` comprises exactly **13 states** and **24 transitions** (verified for 1:1 state-set equality by `tools/tests/test_model_traceability.py`).

```mermaid
stateDiagram-v2
    [*] --> Init
    Init --> ParseHTTP
    ParseHTTP --> ValidateAuth : "POST /v1/chat/completions"
    ParseHTTP --> SendError : "400 / 404 / 405"
    ValidateAuth --> ParseJSON : "auth_valid"
    ValidateAuth --> SendError : "401"
    ParseJSON --> ValidateSchema : "json_valid"
    ParseJSON --> SendError : "400"
    ValidateSchema --> ValidateParams : "schema_valid"
    ValidateSchema --> SendError : "400"
    ValidateParams --> Dispatch : "params_valid"
    ValidateParams --> SendError : "400"
    Dispatch --> Generate : "capacity_ok"
    Dispatch --> SendError : "429"
    Generate --> SendError : "500 (not headers_sent)"
    Generate --> Generate : "non-stream token step"
    Generate --> Serialize : "non-stream complete"
    Generate --> EncodeSSE : "stream=true (commits 200)"
    EncodeSSE --> Generate : "chunk emitted"
    EncodeSSE --> SendResponse : "final_chunk + [DONE]"
    Serialize --> SendResponse : "200 JSON valid"
    SendResponse --> Done
    SendError --> Done
    Done --> [*]
```

### Phase-by-Phase Error & Status Semantics

| State | Success Transition | Error Transition & HTTP Status | Normative Citation |
|---|---|---|---|
| `ParseHTTP` | `ValidateAuth` (`POST /v1/chat/completions`) | `SendError`: `400` (malformed HTTP), `404` (unknown path), `405` (non-`POST`) | RFC 9110 §9.3.3, §15.5.1, §15.5.5, §15.5.6; RFC 9112 |
| `ValidateAuth` | `ParseJSON` (`auth_valid`) | `SendError`: `401` (missing/invalid Bearer token) | RFC 6750 §2.1, §3.1; RFC 9110 §15.5.2 |
| `ParseJSON` | `ValidateSchema` (`json_valid`) | `SendError`: `400` (syntax error) | RFC 8259; RFC 9110 §15.5.1 |
| `ValidateSchema` | `ValidateParams` (`schema_valid`) | `SendError`: `400` (Draft-07 violation) | JSON Schema Draft-07; OpenAI API |
| `ValidateParams` | `Dispatch` (`params_valid`) | `SendError`: `400` (out-of-range `temperature`, `top_p`, `max_tokens`, `stop`) | OpenAI Chat Completions API |
| `Dispatch` | `Generate` (`capacity_ok`) | `SendError`: `429` (rate limit / capacity exhausted) | RFC 6585 §4 |
| `Generate` | `Serialize` (`~stream`) or `EncodeSSE` (`stream`) | `SendError`: `500` **only while `~headers_sent`** | RFC 9110 §15.6.1; RFC 9112 §6 |
| `EncodeSSE` | `Generate` (delta) or `SendResponse` (`final_chunk` + `[DONE]`) | None (`SendError` unreachable after `headers_sent = TRUE`) | WHATWG HTML §9.2; `NoErrorAfterSSECommitInv` |
| `Serialize` | `SendResponse` (`200`, `total = prompt + completion`) | None | `REQ-002`, `REQ-005` |

### Formal Invariants & Liveness Properties (`HeraldServer.tla`)

#### Safety Invariants (8)
1. `TypeOK`: Every state variable remains within its declared finite domain.
2. `REQ002_ResponseSchemaInv`: Any state in `{SendResponse, Done}` with `http_status = 200` has `response_valid = TRUE`.
3. `REQ003_SSESyntaxInv`: `done` only appears as the final frame, `final_chunk` immediately precedes `done`, `done_emitted` implies `[..., final_chunk, done]`, and no committed SSE stream reaches `{SendResponse, Done}` without `done_emitted = TRUE`.
4. `REQ004_ErrorSchemaInv`: Reaching `SendError` (or `Done` via error) guarantees `error_valid = TRUE` and `http_status ∈ {400, 401, 404, 405, 429, 500}`.
5. `REQ005_UsageAccountingInv`: `response_valid => total_tokens = prompt_tokens + completion_tokens`.
6. `REQ006_FinishReasonInv`: `response_valid => finish_reason ∈ {"stop", "length", "content_filter", "tool_calls", "function_call"}`.
7. `NoErrorAfterSSECommitInv`: `headers_sent => pc ≠ "SendError"`. Once HTTP `200 text/event-stream` headers are flushed on the wire (RFC 9112 §6), the status code cannot retroactively change to `500`.
8. `TerminalCleanInv`: At `pc = "Done"`, the connection is closed (`response_closed = TRUE`) and exactly one of `response_valid` or `error_valid` is true (`XOR`).

#### Temporal / Liveness Properties (3, under `WF_vars(Next)`)
1. `AlwaysTerminates`: `<>(pc = "Done" /\ response_closed)`.
2. `REQ003_StreamCommitLiveness`: `[](headers_sent => <>(done_emitted /\ response_closed))`.
3. `REQ003_DispatchedStreamLiveness`: `[]((pc = "Generate" /\ stream) => <>((done_emitted \/ error_valid) /\ response_closed))`.

---

## 5. Data Model & Wire-Contract Mapping

| SysML v2 (`HeraldTypes.sysml`) | JSON Schema (`model/schemas/`) | Target C++23 Type (ISO/IEC 14882:2024) |
|---|---|---|
| `enum def MessageRole` | `enum: ["system","user","assistant","tool"]` | `enum class MessageRole` |
| `enum def FinishReason` | `enum: ["stop","length","content_filter","tool_calls","function_call"]` | `enum class FinishReason` |
| `enum def HttpMethod` | HTTP request line verb | `enum class HttpMethod` |
| `enum def SSEFrameKind` | `chunk` / `final_chunk` / `done` | `enum class SSEFrameKind` |
| `attribute def TokenUsage` | `usage` object (`prompt_tokens`, `completion_tokens`, `total_tokens`) | `struct TokenUsage` |
| `item def ChatMessage` | `messages[]` / `choices[].message` | `struct ChatMessage` |
| `item def Choice` | `choices[]` in `chat_completion_response.schema.json` | `struct Choice` |
| `item def ChoiceDelta` | `choices[].delta` in `chat_completion_chunk.schema.json` | `struct ChoiceDelta` |
| `item def ChatCompletionRequest` | `chat_completion_request.schema.json` | `struct ChatCompletionRequest` |
| `item def ChatCompletionResponse` | `chat_completion_response.schema.json` | `struct ChatCompletionResponse` |
| `item def ChatCompletionChunk` | `chat_completion_chunk.schema.json` | `struct ChatCompletionChunk` |
| `item def APIError` | `api_error.schema.json` | `struct APIError` |
| Optional `[0..1]` field | `anyOf: [T, null]` or omitted property | `std::optional<T>` |
| Bounded `[1..*]` / `[0..4]` field | `array` with `minItems` / `maxItems` | `std::vector<T>` (validated at boundary) |
| `TokenEvent` / `SSEFrame` | Internal streaming pipeline items | `struct TokenEvent`, `struct SSEFrame` |

---

## 6. C++23 Model-to-Code Derivation Rules

When deriving the C++23 server from the formal model:

1. **`part def` → Cohesive Classes**: Each SysML `part def` maps to a WebKit-styled class in namespace `Herald` with explicit constructor injection for its ports.
2. **`port def` → Concepts / Typed Interfaces**: Model ports become `concept` constraints or pure abstract interfaces returning `std::expected<T, APIError>` (ISO/IEC 14882:2024) for recoverable protocol/validation errors.
3. **`state def HandleChatCompletion` → Exhaustive State Machine**: Encode all 13 states as `enum class RequestState` and handle every transition in an exhaustive `switch` with no catch-all `default:` so compilers flag missing states under `-Werror=switch`.
4. **Invariants → Checked Boundaries**:
   - `REQ-005` (`total_tokens == prompt_tokens + completion_tokens`) is computed inside a single factory helper returning `TokenUsage`, never assembled ad-hoc by callers.
   - `NoErrorAfterSSECommitInv` is enforced structurally by transitioning ownership from a pre-commit response builder to a post-commit `SSEStreamWriter` that exposes no error-status API.
5. **GGUF & Syscall Isolation**: `ModelRunner` isolates GGUF v3 loading, hybrid state/KV-cache management, and micro-kernel syscalls behind a narrow boundary so HTTP/JSON/SSE logic remains unit-testable without model weights.

### 6.1 Exclusive C++23 & Standard Library Policy

The implementation uses **C++23 (`ISO/IEC 14882:2024`) and the C++ standard library exclusively**—no third-party C/C++ libraries (`llama.cpp`, `nlohmann/json`, `Boost`, `cpp-httplib`, `fmt`, `Eigen`, etc.). All HTTP/1.1 framing, JSON parsing/serialization (RFC 8259), Draft-07 schema checks, SSE encoding, GGUF v3 parsing, tokenization, `Q4_K_M` dequantization, and tensor execution are implemented in-tree over standard C++23 plus direct OS/hardware ABIs.

### 6.2 Target Hardware Platform (`POSIX.1-2024` + Pluggable Compute HAL)

- **Host (`POSIX.1-2024`, System V AMD64 ABI on primary host):** Network I/O, request lifecycle orchestration, JSON/SSE handling, `mmap`-backed GGUF weight ingestion, and `dlopen` compute runtime loading.
- **Verified Backends (`--backend auto|opencl|cpu`, `--kernel-profile auto|generic|x86_64/generic|amd/zen3|amd/gfx1200`):**
  1. `lib/compute/` — 3-tier CPU kernel hierarchy under `kernels/`: `generic/` (portable C++23 scalar oracle) + `generic/qwen/qwen35/`, `x86_64/generic/` (baseline x86-64 using fused SSE2 + 4-token register tiling + hybrid spin/sleep `ThreadPool`, `6.33 tok/s` ctx-32 decode vs `4.49 tok/s` unfused `BASELINE_X86_64.md`), and `amd/zen3/` (runtime CPUID+XGETBV-dispatched AVX2+FMA3+F16C compiled per-file with `-mavx2 -mfma -mf16c`, `10.08 tok/s` ctx-32 decode, `21.24 tok/s` prefill slope `32→64`, `benchmarks/OPT10_CPU_ZEN3.md`).
  2. `lib/opencl/` — `dlopen` **OpenCL 1.2/3.0** backend embedding 148 modular OpenCL C 1.2 kernels (`94` under `kernels/generic/` + `kernels/generic/qwen/qwen35/` [`Core.cl`: 42, `Quant.cl`: 35, `Qwen35.cl`: 17] incl. native `F16` `matVecF16`/`matMatF16`, on-device PLE `pleNormGate`/`pleCircularConv1dAdd`, fused `hcUpCombine`, 7 tiered VRAM+`PinnedHostZeroCopy` MoE remap kernels, fused `headRmsNormRope` / `kNormRopeKvStore`, Qwen4 MTP `mtpConcatHc`, QSA pooling/scoring/radix top-K/sparse GQA, and on-device `applyTokenPenalties` / 2-stage bitonic `topKSelect`, and `54` under `kernels/amd/gfx1200/RDNA4.cl` incl. Wave32 `ds_bpermute` GEMV/SwiGLU/`matvec_f16`/tiered-MoE overrides, VGPR-resident 13-arg `gated_deltanet_batch_snap`, half-warp small-K `Q5_K` MoE GEMV, 7 4-wave multi-row CSR dedup small-batch MoE kernels, QSA WMMA prefill & Wave32 decode scorers, `matmat_small_q8_0` & `64 KiB` pinned PCIe staging, Wave32 GQA-grouped Split-K decode [dense & QSA sparse], Wave32 batched sparse GQA, dense & grouped MoE 16×16×16 WMMA prefill, chunkwise WY `BC=16` WMMA DeltaNet, and tiled `BQ=32, BK=16` WMMA FlashAttention-2). Supports `CL_DEVICE_TOPOLOGY_AMD` + Linux `sysfs` free-VRAM and upstream root-port PCIe link discovery, `O(1)` generation-tagged buffer and fence slot tables, `MemoryTier::PinnedHostZeroCopy`, and dual-queue `m_transferQueue` + `FenceId` async transfers. Verified live on dual **AMD `gfx1200`**.
- **HAL Roofline Microbenchmark:** `herald_bench` (`src/bench/HeraldBench.cpp`) links only `lib/compute`, `lib/opencl`, and `lib/gguf` with zero `herald_core` dependency to isolate `Compute::Backend` bandwidth and kernel efficiency (`benchmarks/ROOFLINE_GFX1200.md`: `gfx1200` `bw_max = 300.4 GB/s`, ranking `amd/gfx1200` vs `generic` bottlenecks).
- **Pending Backends (`REQ-008`):** Only the **Apple Metal** backend for **Apple M1** remains pending (native AMD `gfx1200` Wave32 & 16×16×16 WMMA acceleration is implemented).

### 6.3 Reference / Pioneer Model (`Qwen3.5-4B-Q4_K_M.gguf`)

- **Path:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf`
- **Format & Quantization:** GGUF v3, `Q4_K_M` (~2.8 GB weights; `Q4_K`/`Q5_K`/`Q6_K` 256-element super-blocks and `Q8_0` 32-element blocks for MTP `nextn.eh_proj.weight`).
- **Architecture Implications for `ModelRunner`:** Qwen3.5-4B uses a **hybrid 3:1 Gated DeltaNet + full GQA attention** architecture alongside **MTP (Multi-Token Prediction)** auxiliary heads (`blk.32.*`). Consequently, `ModelRunner` manages:
  1. Fixed-size recurrent state matrices for Gated DeltaNet linear-attention layers, with zero-copy snapshot kernels (`herald_causal_conv1d_silu_batch_snap`, `herald_gated_deltanet_batch_snap`) for speculative rollback.
  2. Standard KV caches for interleaved full-attention layers.
  3. Implemented native MTP speculative draft/verify (`--no-mtp`, `--mtp-drafts <1..3>` default `2`) for both `Qwen3.5-4B` (`blk.32.*`, `benchmarks/OPT9_MTP.md`) and `Qwen4-35B-A3B` (`blk.40.*`, `benchmarks/QWEN4_OPT7_MTP_QSA_RDNA4.md`) using exact greedy and Leviathan et al. stochastic rejection sampling.

### 6.4 Reusable Library Layout & Herald-Scoped Formal Verification (`lib/`, `REQ-010`, `REQ-011`)

Project-agnostic components that could be reused in other projects must be placed in self-contained sub-libraries under `lib/`, each with its own standalone formal model under `lib/<name>/model/` scoped strictly to what Herald requires:

```text
lib/
├── json/       # RFC 8259 JSON parser/serializer & Draft-07 subset validator
│   └── model/  # Standalone .tla/.cfg + .sysml scoped to REQ-001, REQ-002, REQ-004, REQ-005, REQ-006
├── http/       # RFC 9110 / RFC 9112 HTTP/1.1 subset parser & response writer
│   └── model/  # Standalone .tla/.cfg + .sysml scoped to REQ-001, REQ-003, REQ-004
├── sse/        # WHATWG HTML §9.2 text/event-stream frame encoder
│   └── model/  # Standalone .tla/.cfg + .sysml scoped to REQ-003
├── gguf/       # GGUF v3 binary reader & Q4_K/Q5_K/Q6_K/Q8_0 block helpers
│   └── model/  # Standalone .tla/.cfg + .sysml scoped to REQ-009
├── compute/    # Compute::Backend HAL, kernels/{generic,x86_64/generic,amd/zen3} + qwen/qwen35
│   └── model/  # Standalone .tla/.cfg + .sysml scoped to REQ-008, REQ-009
├── opencl/     # dlopen OpenCL 1.2/3.0 backend & kernels/{generic,amd/gfx1200} + qwen/qwen35 (148 kernels: 94 generic + 54 amd/gfx1200)
│   └── model/  # Standalone .tla/.cfg + .sysml scoped to REQ-008, REQ-009
├── speculative/ # Draftless SAM/PLD, ngram-simple, ngram-map-k proposer (zero sibling deps)
│   └── model/  # Standalone .tla/.cfg + .sysml scoped to REQ-007, REQ-010, REQ-011, REQ-020
└── tokenizer/  # BPE tokenizer & chat template formatter
    └── model/  # Standalone .tla/.cfg + .sysml scoped to REQ-009
include/herald/ # Herald-specific OpenAI API contracts, state machine, ToolCalling, ModelRunner, Qwen35Runner, Qwen4ExpRunner
src/            # Herald server executable, bench/HeraldBench.cpp (herald_bench), and OpenAI route orchestration
```

**Per-Library Verification Scope Boundary (`REQ-011`):**

| Sub-Library | Governing Herald Req(s) | Formally Verified Scope (In Scope) | Explicitly Out of Scope |
|---|---|---|---|
| `lib/json/` | `REQ-001`, `REQ-002`, `REQ-004`, `REQ-005`, `REQ-006` | RFC 8259 parsing/escaping and Draft-07 keywords used by `model/schemas/*.json` (`type`, `required`, `additionalProperties`, `const`, `enum`, `anyOf`, `minimum`, `maximum`, `minLength`, `minItems`, `maxItems`) | Full Draft-07 `$ref` remote resolution, JSON Pointer/Patch, JSON5/comments |
| `lib/http/` | `REQ-001`, `REQ-003`, `REQ-004` | HTTP/1.1 request line (`POST` / routing / `400`/`404`/`405`), `Authorization: Bearer` header extraction (`RFC 6750 §2.1`), `Content-Length`, irreversible header commit (`RFC 9112 §6`) | HTTP/2, HTTP/3, chunked trailers, TLS termination, proxies, caching |
| `lib/sse/` | `REQ-003` | Outbound `data: {json}\n\n` framing, final chunk, and `data: [DONE]\n\n` termination (`WHATWG HTML §9.2`) | Client-side SSE parsing, `Last-Event-ID` reconnection, `event:`/`retry:` fields |
| `lib/gguf/` | `REQ-009` | GGUF v3 header, KV metadata parsing, `mmap` bounds safety, `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` blocks required by `Qwen3.5-4B-Q4_K_M.gguf` | GGUF v1/v2, GGUF writing, non-`Q4_K_M` quant formats |
| `lib/compute/` | `REQ-008`, `REQ-009`, `REQ-019` | `Compute::Backend` lifecycle, buffer handle validity, deterministic cleanup (`ComputeBackend.tla` 116 states), `generic/` scalar oracle + `x86_64/generic` SSE2 baseline + `amd/zen3` AVX2/FMA3/F16C `HostQuant`, Hyper-Connections, Sparse MoE, and batched prefill ops (`COMP-002`, `COMP-003`, `COMP-005`) | Vendor GPU drivers, distributed multi-node scheduling |
| `lib/opencl/` | `REQ-008`, `REQ-009`, `REQ-019` | Runtime `dlopen` ICD loading, multi-device enumeration & VRAM queries, non-blocking `flush()` for multi-GPU tensor/pipeline parallelism, OpenCL C 1.2 core portability (127 kernels: 82 `generic/` + `qwen/qwen35/` incl. fused `headRmsNormRope`/`kNormRopeKvStore`, Qwen4 MTP `mtpConcatHc`, QSA pooling/scoring/radix top-K/sparse GQA, on-device `applyTokenPenalties` / `topKSelect`, and 45 `amd/gfx1200/` overrides incl. Wave32 `ds_bpermute`, small-K `Q5_K` MoE, 7 4-wave multi-row CSR dedup small-batch MoE (density-aware crossover), QSA WMMA/Wave32 scorers, `matmat_small_q8_0` & `64 KiB` pinned PCIe staging, Wave32 GQA-grouped Split-K decode [dense & sparse], Wave32 batched sparse GQA, chunkwise WY `BC=16` WMMA DeltaNet, tiled `BQ=32, BK=16` FlashAttention-2 WMMA, and 7 grouped MoE WMMA), deterministic handle release (`OpenCLBackend.tla` 18 states), CPU-oracle parity (`OCL-001`, `OCL-002`, `OCL-005`) | Link-time OpenCL SDKs, OpenCL 2.0/3.0 optional extensions, vendor-specific pragmas |
| `lib/tokenizer/` | `REQ-009`, `REQ-019` | BPE vocabulary/merge loading, Qwen3.5/Qwen4 regex pre-tokenization, `qwen4` `ignore_merges` direct whole-piece lookup, special/stop token handling, chat template rendering (`BpeTokenizer.tla` incl. `DirectVocabHit`) | Tokenizer training, non-GGUF tokenizer formats |
| `lib/speculative/` | `REQ-007`, `REQ-010`, `REQ-011`, `REQ-020` | Bounded SAM/PLD online Suffix Automaton, `ngram-simple`, `ngram-map-k`, follower-guaranteed indexing, exact greedy verify/rollback (`NgramProposer.tla` 35 states) | Learned draft models, stochastic n-gram rejection sampling |

**Strict one-way dependency rule:** `include/herald/` and `src/` may include `lib/*`; sub-libraries under `lib/` may depend only on the C++23 standard library, direct OS/hardware ABIs, or sibling `lib/*` packages — never on Herald-specific headers (`include/`, `src/`). Enforced automatically by `check_library_isolation()` and `check_library_formal_verification()` in `tools/check_sysml.py`.

---

## 7. Verification & Traceability Architecture

| Layer | Tool / Script | What It Proves |
|---|---|---|
| SysML v2 & feature traceability check | `tools/check_sysml.py` | Balanced delimiters, no sketch keywords, resolved imports, full `REQ-001`..`REQ-020` definition/`satisfy`/`verify` traceability, `@NormativeRef` + `dependency` linkage to all 22 standards in `HeraldStandards.sysml`, valid 13-state / 24-transition graph, `syster` & `sysml-v2-lsp` zero-problems gate (14 `.sysml` files), `check_cpp_feature_traceability()`, `check_library_isolation()` (`REQ-010`), and `check_library_formal_verification()` (`REQ-011`) |
| Exhaustive model checker (offline) | `tools/check_tla.py` (Python BFS + Tarjan SCC) | 8,352 distinct states, 10,440 transitions, 8/8 safety invariants, 3/3 liveness properties, 13/13 states and 7/7 HTTP statuses (`200/400/401/404/405/429/500`) reachable |
| Official TLC model checker | `tools/check_tla.py` + `.tools/tla2tools.jar` | Independent formal proof of `HeraldServer.tla` (10,080 distinct states), `ToolCallParser.tla` (120 states), and `PrefixCacheSync.tla` (124 states), plus all 9 library models (`SSEEncoder.tla` 12, `JsonCodec.tla` 172, `JsonConstraint.tla` 34, `HttpResponseCommit.tla` 17, `GgufLoader.tla` 57, `ComputeBackend.tla` 116, `OpenCLBackend.tla` 18, `BpeTokenizer.tla` 16, `NgramProposer.tla` 35 states): 0 errors, 0 deadlocks |
| Wire & cross-artifact tests | `tools/tests/` (`pytest` + `fastjsonschema`) | Draft-07 request/response/chunk/error validation, SSE `[DONE]` wire framing, `REQ-005` usage sum, `check_sysml_hygiene`, `sysml-v2-lsp` zero-problems gate, `.cl` traceability/isolation, and exact alignment across SysML v2, TLA+, and JSON Schemas (42/42) |
| C++23 build & unit tests | `CMakeLists.txt` / Ninja / CTest | Strict `-std=c++23 -Wall -Wextra -Wpedantic -Werror -Werror=switch` build of `lib/{sse,json,http,gguf,compute,opencl,speculative,tokenizer}`, `herald_core`, `herald`, `herald_bench`, and 16/16 CTest targets (9 C++23 suites + 7 Vanguard gates) |
| C++23 & OpenCL style & docs | `.clang-format` (WebKit), `Doxyfile` | Active pre-commit enforcement of WebKit formatting and zero-warning Doxygen documentation across C++23 and OpenCL C 1.2 `*.cl` kernels in `lib/`, `include/`, and `src/` |
