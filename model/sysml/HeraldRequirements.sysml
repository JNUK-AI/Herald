package HeraldRequirements {
    doc /* Top-level normative requirements REQ-001..REQ-011 for the Herald inference server. */
    private import ScalarValues::*;
    private import HeraldTypes::*;
    private import HeraldStandards::*;

    requirement def <'REQ-001'> AcceptPostRequirement {
        doc /* The server shall accept HTTP POST at /v1/chat/completions with a JSON body. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "POST /v1/chat/completions";
            uri = "https://platform.openai.com/docs/api-reference/chat";
        }
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§9.3.3 POST";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-9.3.3";
        }
        @NormativeRef {
            spec_name = "RFC 9112";
            clause = "§3 Message Format";
            uri = "https://www.rfc-editor.org/rfc/rfc9112#section-3";
        }
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§2 JSON Grammar";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-2";
        }
        subject req : HttpRequest;
        require constraint {
            req.is_post and req.path == "/v1/chat/completions"
        }
    }

    requirement def <'REQ-002'> ResponseSchemaRequirement {
        doc /* Every non-streaming 200 response shall validate against the OpenAI ChatCompletion JSON schema. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "The chat completion object";
            uri = "https://platform.openai.com/docs/api-reference/chat/object";
        }
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§15.3.1 200 OK";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-15.3.1";
        }
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§4 Objects";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-4";
        }
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (chat_completion_response.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject resp : HttpResponse;
        require constraint {
            resp.status == 200 implies resp.schema_valid
        }
    }

    requirement def <'REQ-003'> StreamSSERequirement {
        doc /* When stream=true, the response shall be text/event-stream: each chunk as 'data: {json}\n\n', terminated by 'data: [DONE]\n\n'. */
        @NormativeRef {
            spec_name = "WHATWG HTML Living Standard §9.2";
            clause = "§9.2.6 Interpreting an event stream";
            uri = "https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation";
        }
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "The chat completion chunk object & data: [DONE] terminator";
            uri = "https://platform.openai.com/docs/api-reference/chat/streaming";
        }
        @NormativeRef {
            spec_name = "RFC 9112";
            clause = "§6 Message Body Length (header commit boundary)";
            uri = "https://www.rfc-editor.org/rfc/rfc9112#section-6";
        }
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (chat_completion_chunk.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject resp : HttpResponse;
        attribute done_emitted : Boolean;
        attribute all_frames_well_formed : Boolean;
        require constraint {
            resp.content_type == "text/event-stream" implies (all_frames_well_formed and done_emitted)
        }
    }

    requirement def <'REQ-004'> ErrorSchemaRequirement {
        doc /* Errors shall return JSON {'error': {'message': string, 'type': string, 'code': string?}} with HTTP status 400/401/404/405/429/500 as appropriate. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "Error response envelope";
            uri = "https://platform.openai.com/docs/api-reference/chat";
        }
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§15.5.1, §15.5.2, §15.5.5, §15.5.6, §15.6.1";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-15";
        }
        @NormativeRef {
            spec_name = "RFC 6750";
            clause = "§2.1 Authorization Request Header Field, §3.1 Error Codes";
            uri = "https://www.rfc-editor.org/rfc/rfc6750#section-3.1";
        }
        @NormativeRef {
            spec_name = "RFC 6585";
            clause = "§4 429 Too Many Requests";
            uri = "https://www.rfc-editor.org/rfc/rfc6585#section-4";
        }
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (api_error.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject err : APIError;
        require constraint {
            err.http_status == 400
            or err.http_status == 401
            or err.http_status == 404
            or err.http_status == 405
            or err.http_status == 429
            or err.http_status == 500
        }
    }

    requirement def <'REQ-005'> UsageAccountingRequirement {
        doc /* Non-streaming responses and streaming responses (unless stream_options.include_usage is explicitly false) shall include usage{prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details{cached_tokens}} with total = prompt + completion and cached_tokens <= prompt_tokens. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "usage (prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details.cached_tokens)";
            uri = "https://platform.openai.com/docs/api-reference/chat/object";
        }
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (chat_completion_response.schema.json, chat_completion_chunk.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject usage : TokenUsage;
        require constraint {
            usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
            and usage.cached_tokens <= usage.prompt_tokens
        }
    }

    requirement def <'REQ-006'> FinishReasonsRequirement {
        doc /* choices[].finish_reason shall be one of 'stop', 'length', 'content_filter', 'tool_calls', or 'function_call'. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "choices[].finish_reason enumeration";
            uri = "https://platform.openai.com/docs/api-reference/chat/object";
        }
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (chat_completion_response.schema.json, chat_completion_chunk.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject choice : Choice;
        require constraint {
            choice.is_valid_finish_reason
        }
    }

    requirement def <'REQ-007'> StdlibOnlyCpp23Requirement {
        doc /* The implementation shall use C++23 (ISO/IEC 14882:2024) and the C++ standard library exclusively, with zero third-party C/C++ libraries. */
        @NormativeRef {
            spec_name = "ISO/IEC 14882:2024";
            clause = "C++23 language & standard library";
            uri = "https://www.iso.org/standard/83626.html";
        }
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "Direct OS interfaces (sockets, mmap, dlopen)";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
        }
        @NormativeRef {
            spec_name = "System V AMD64 ABI";
            clause = "Host calling convention and binary interface";
            uri = "https://gitlab.com/x86-psABIs/x86-64-ABI";
        }
        subject impl : ImplementationProfile;
        require constraint {
            impl.language_standard == "ISO/IEC 14882:2024" and impl.third_party_dep_count == 0
        }
    }

    requirement def <'REQ-008'> PortableComputePlatformRequirement {
        doc /* The implementation shall target POSIX.1-2024 systems via a pluggable compute-backend HAL separating portable generic/ kernels from hardware/model-specific optimizations organized under <manufacturer>/<model>/ (including a generic x86_64/generic CPU baseline and amd/gfx1200 OpenCL overrides), covering portable C++23 CPU reference, dlopen OpenCL 1.2/3.0 (AMD gfx1200 primary host, Polaris, NVIDIA Kepler, Maxwell) with free-VRAM/PCIe-topology-aware multi-GPU pipeline-parallel and tensor-parallel offload and exact VRAM budgeting (--gpus, --gpu-moe-layers, --tensor-parallel, --split-mode), Apple Metal (Apple M1), and optional native gfx1200 Wave32/WMMA fast path. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "Portable system interfaces (sockets, mmap, dlopen)";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
        }
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "Portable compute kernels (gfx1200, Polaris, Kepler, Maxwell) via dlopen";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        @NormativeRef {
            spec_name = "AMD RDNA4 ISA";
            clause = "Optional native gfx1200 Wave32 & 16x16x16 WMMA acceleration";
            uri = "https://gpuopen.com/amd-gpu-architecture-programming-documentation/";
        }
        @NormativeRef {
            spec_name = "Apple Metal";
            clause = "Native Apple Silicon (M1) compute backend";
            uri = "https://developer.apple.com/metal/";
        }
        subject platform : TargetPlatformProfile;
        require constraint {
            platform.posix_standard == "POSIX.1-2024"
            and platform.supports_cpu_reference
            and platform.supports_opencl_dlopen
            and platform.primary_gpu_target == "gfx1200"
            and platform.supports_x86_64_baseline
            and platform.supports_manufacturer_model_kernels
            and platform.supports_multi_gpu_offload
        }
    }

    requirement def <'REQ-009'> PioneerModelQwen35GGUFRequirement {
        doc /* The reference/pioneer model shall be /models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf (GGUF v3, Q4_K_M, hybrid Gated DeltaNet + full GQA + MTP), supporting model-card sampling controls (top_k, presence_penalty, per-request enable_thinking) and configurable context length (--max-context). */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "GGUF v3 header, KV metadata, and Q4_K_M super-blocks";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "Hybrid 3:1 Gated DeltaNet + full GQA attention + MTP heads";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject artifact : ModelArtifactProfile;
        require constraint {
            artifact.gguf_version == 3
            and artifact.quantization == "Q4_K_M"
            and artifact.supports_gated_deltanet
            and artifact.supports_full_gqa
            and artifact.supports_mtp
        }
    }

    requirement def <'REQ-010'> ReusableLibraryIsolationRequirement {
        doc /* Reusable, project-agnostic C++23 components (e.g., JSON parser, HTTP/1.1 framing, SSE encoder, GGUF reader) shall reside in self-contained sub-libraries under lib/ with zero dependencies on Herald-specific headers or sources. */
        @NormativeRef {
            spec_name = "ISO/IEC 25010:2023";
            clause = "Maintainability: Modularity & Reusability";
            uri = "https://www.iso.org/standard/78176.html";
        }
        @NormativeRef {
            spec_name = "ISO/IEC 14882:2024";
            clause = "Translation unit, header, and namespace isolation";
            uri = "https://www.iso.org/standard/83626.html";
        }
        subject libs : LibraryIsolationProfile;
        require constraint {
            libs.library_root == "../victorios/userspace/libs/" and not libs.allows_herald_back_dependencies
        }
    }

    requirement def <'REQ-011'> ScopedLibraryFormalVerificationRequirement {
        doc /* Every reusable sub-library under lib/<name>/ shall be individually formally verified via its own formal model and test suite, scoped strictly to the properties and protocol subsets required by Herald's declared requirements. */
        @NormativeRef {
            spec_name = "IEEE Std 1012-2016";
            clause = "Scoped component verification and validation";
            uri = "https://standards.ieee.org/ieee/1012/5609/";
        }
        @NormativeRef {
            spec_name = "OMG SysML v2.0";
            clause = "Per-library structural and requirement models";
            uri = "https://www.omg.org/spec/SysML/2.0/";
        }
        @NormativeRef {
            spec_name = "TLA+ / TLC";
            clause = "Per-library formal specification and model checking";
            uri = "https://lamport.azurewebsites.net/tla/book.html";
        }
        subject lib_verif : LibraryVerificationProfile;
        require constraint {
            lib_verif.individually_formally_verified
            and lib_verif.scoped_strictly_to_herald_reqs
            and not lib_verif.allows_unrequired_spec_surface
        }
    }

    requirement def <'REQ-012'> ClientCompatibilityEndpointsRequirement {
        doc /* The server shall provide GET /v1/models (authenticated when Bearer auth is configured), unauthenticated GET /health, SSE trailing choices: [] usage chunks by default (honoring explicit stream_options.include_usage true/false), and standard request fields (max_completion_tokens, seed, n=1, user). */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "GET /v1/models, stream_options.include_usage, seed, max_completion_tokens, n, user";
            uri = "https://platform.openai.com/docs/api-reference/chat";
        }
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§9.3.1 GET, §15.3.1 200 OK, §15.5.6 405 Method Not Allowed";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-9.3.1";
        }
        @NormativeRef {
            spec_name = "RFC 6750";
            clause = "§2.1 Authorization Request Header Field";
            uri = "https://www.rfc-editor.org/rfc/rfc6750#section-2.1";
        }
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§4 Objects";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-4";
        }
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (models_list_response.schema.json, health_response.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject compat : ClientCompatibilityProfile;
        require constraint {
            compat.supports_models_endpoint
            and compat.supports_health_endpoint
            and compat.supports_stream_include_usage
            and compat.supports_standard_request_fields
        }
    }

    requirement def <'REQ-013'> ToolCallingRequirement {
        doc /* The server shall accept OpenAI tool definitions and tool_choice policies, inject Qwen3.5/Qwen4 XML tool schemas into the ChatML prompt, parse streaming and non-streaming <tool_call> blocks into structured tool_calls with unique per-turn IDs and finish_reason="tool_calls", recover complete unclosed <function=...>...</function> blocks, suppress truncated or restarted <tool_call> markup from content, and support multi-turn role="tool" responses. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "tools, tool_choice, choices[].message.tool_calls, finish_reason=tool_calls";
            uri = "https://platform.openai.com/docs/api-reference/chat";
        }
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "<tools> system injection, <tool_call><function=...><parameter=...> XML format, <tool_response>";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "<|im_start|>tool native tool-result turn and <tool_call> control token handling";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (request/response/chunk tool_calls schemas)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§4 Objects (tool function arguments JSON serialization)";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-4";
        }
        subject tc : ToolCallingProfile;
        require constraint {
            tc.supports_tool_definitions
            and tc.supports_tool_choice
            and tc.supports_qwen35_xml_tool_calls
            and tc.supports_streaming_tool_calls
            and tc.suppresses_truncated_tool_markup
            and tc.emits_unique_tool_call_ids
        }
    }

    requirement def <'REQ-014'> BoundedAdmissionQueueRequirement {
        doc /* The server shall arbitrate concurrent generation slots through a bounded FIFO admission queue with configurable depth and timeout, returning HTTP 429 on overflow/timeout and waking all queued waiters promptly on shutdown. */
        @NormativeRef {
            spec_name = "RFC 6585";
            clause = "§4 429 Too Many Requests";
            uri = "https://www.rfc-editor.org/rfc/rfc6585#section-4";
        }
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "SIGINT/SIGTERM graceful shutdown";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
        }
        @NormativeRef {
            spec_name = "ISO/IEC 14882:2024";
            clause = "[thread.condition] std::condition_variable";
            uri = "https://www.iso.org/standard/83626.html";
        }
        subject aq : AdmissionQueueProfile;
        require constraint {
            aq.enforces_fifo_order
            and aq.enforces_bounded_depth
            and aq.enforces_wait_timeout
            and aq.wakes_waiters_on_shutdown
        }
    }

    requirement def <'REQ-015'> StructuredOutputsRequirement {
        doc /* The server shall accept OpenAI response_format (text, json_object, json_schema), validate supplied schemas before dispatch, and enforce token-level constrained decoding so generated outputs conform to RFC 8259 and the requested JSON Schema Draft-07 contract. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "response_format (text, json_object, json_schema)";
            uri = "https://platform.openai.com/docs/api-reference/chat";
        }
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§2 JSON Grammar";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-2";
        }
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (schema-constrained decoding)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject structured : StructuredOutputProfile;
        require constraint {
            structured.supports_text_format
            and structured.supports_json_object
            and structured.supports_json_schema
            and structured.enforces_token_level_constraints
        }
    }

    requirement def <'REQ-016'> ReasoningContentExtractionRequirement {
        doc /* The server shall parse Qwen3.5/Qwen4 <think>...</think> reasoning blocks into separate reasoning_content fields on non-streaming messages and streaming SSE deltas, synchronize parser phase with resolved reasoning_effort, and keep content clean for plain text, tool calls, and structured JSON outputs. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "choices[].message.reasoning_content, choices[].delta.reasoning_content";
            uri = "https://platform.openai.com/docs/api-reference/chat";
        }
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "<think>...</think> reasoning section delineation";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "reasoning_effort (off/low/high/xhigh) and <think>...</think> prompt synchronization";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (request/response/chunk reasoning_content fields)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject reasoning : ReasoningExtractionProfile;
        require constraint {
            reasoning.extracts_think_blocks
            and reasoning.emits_message_reasoning_content
            and reasoning.emits_streaming_reasoning_delta
            and reasoning.preserves_clean_content_for_tools_and_json
            and reasoning.syncs_parser_with_reasoning_effort
        }
    }

    requirement def <'REQ-017'> HttpTransportErgonomicsRequirement {
        doc /* The server shall support configurable CORS preflight (OPTIONS 204 No Content and Access-Control-Allow-* headers), bounded Transfer-Encoding: chunked request decoding with TE+CL smuggling rejection, and bounded HTTP/1.1 persistent keep-alive connections. */
        @NormativeRef {
            spec_name = "RFC 9112";
            clause = "§6.3 Message Body Length, §7.1 Chunked Transfer Coding, §9.3 Persistence";
            uri = "https://www.rfc-editor.org/rfc/rfc9112#section-7.1";
        }
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§9.3.7 OPTIONS, §15.3.5 204 No Content";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-9.3.7";
        }
        subject http_erg : HttpTransportErgonomicsProfile;
        require constraint {
            http_erg.supports_cors_preflight
            and http_erg.supports_chunked_request_decoding
            and http_erg.supports_http11_keep_alive
            and http_erg.rejects_te_cl_smuggling
        }
    }

    requirement def <'REQ-018'> OperationalTelemetryRequirement {
        doc /* The server shall expose unauthenticated GET /metrics in Prometheus text exposition format (0.0.4) with lock-free request, status, token, latency, admission, prefix-cache, and MTP counters, and optionally emit structured compact RFC 8259 JSON access logs reporting runner-measured prefill_ms and decode_ms, computing prefill_tokens_per_sec over uncached prompt tokens (prompt_tokens - cached_tokens), and computing decode_tokens_per_sec over runner-measured decode duration unaffected by streaming tool_call or think parser buffering. */
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§9.3.1 GET, §15.3.1 200 OK, §15.5.6 405 Method Not Allowed";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-9.3.1";
        }
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§4 Objects (structured JSON access log records)";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-4";
        }
        subject telemetry : OperationalTelemetryProfile;
        require constraint {
            telemetry.exposes_prometheus_metrics
            and telemetry.reports_admission_and_cache_stats
            and telemetry.reports_token_and_latency_counters
            and telemetry.emits_structured_json_access_logs
            and telemetry.reports_split_prefill_decode_tps
            and telemetry.prefill_tps_excludes_cached_tokens
            and telemetry.decode_tps_excludes_parser_buffering
        }
    }

    requirement def <'REQ-019'> MultiArchitectureGGUFRequirement {
        doc /* The server shall dispatch across multiple GGUF v3 model architectures (qwen35 and qwen4exp) including multi-shard GGUF files, Hyper-Connections (with fused hcUpCombine), Per-Layer Embedding (PLE) n-gram tables (with on-device norm/gate/circular-conv1d), native F16 projection storage/dispatch, hybrid Gated DeltaNet (with RDNA4 VGPR-resident snap) + QSA sparse FlashAttention (--no-qsa, top_k, compress_ratio), native blk.40 NextN/MTP speculative decoding (--no-mtp, --mtp-drafts, --mtp-p-min), Sparse MoE routing with per-expert frequency-tiered VRAM+PinnedHostZeroCopy offload (--moe-profile, --moe-profile-out), batched prefill (--ubatch up to 2048) with dual-queue async H2D staging overlap, grow-on-demand KV cache (--kv-grow) with pinned-host sparse Q4_0 KV streaming (--kv-streaming), async GPU-FP16 prefix state caching, multi-GPU VRAM MoE offload (--pipeline-windows), and BF16/IQ4_NL/IQ4_XS tensors. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "Sharded split.* metadata, BF16, IQ4_NL (32 elems/18 B), and IQ4_XS (256 elems/136 B)";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "Dense hybrid 3:1 Gated DeltaNet + full GQA architecture (qwen35)";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Sharded qwen4exp hybrid Hyper-Connections + PLE + DeltaNet + QSA sparse FlashAttention (--no-qsa, top_k, compress_ratio) + native blk.40 NextN/MTP speculative decoding (--no-mtp, --mtp-drafts) + 256-expert Sparse MoE";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
        require constraint {
            multi_arch.supports_qwen35
            and multi_arch.supports_qwen4exp
            and multi_arch.supports_sharded_gguf
            and multi_arch.supports_sparse_moe
            and multi_arch.supports_hyper_connections
            and multi_arch.supports_ple_ngram
            and multi_arch.supports_batched_prefill
            and multi_arch.supports_prefix_caching
            and multi_arch.supports_multi_gpu_moe_offload
            and multi_arch.synchronizes_live_tokens_across_decode
        }
    }

    requirement def <'REQ-020'> DraftlessSpeculativeDecodingRequirement {
        doc /* The server shall provide draftless speculative decoding (SAM/PLD online Suffix Automaton, ngram-simple, and ngram-map-k) in a reusable stdlib-only library (lib/speculative/) with bounded index memory, batched target verification, zero-refeed recurrent/PLE rollback, and bit-exact greedy equivalence. */
        @NormativeRef {
            spec_name = "SAM-Decoding / Prompt Lookup Decoding";
            clause = "Online Suffix Automaton longest-suffix prompt lookup and draftless n-gram speculation";
            uri = "https://arxiv.org/abs/2411.10666";
        }
        @NormativeRef {
            spec_name = "ISO/IEC 14882:2024";
            clause = "C++23 standard library exclusive implementation";
            uri = "https://www.iso.org/standard/83626.html";
        }
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "Zero-refeed Gated DeltaNet and conv1d snapshot rollback verification";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Zero-refeed PP/TP Gated DeltaNet, conv1d, and PLE rollback verification";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject spec : DraftlessSpeculationProfile;
        require constraint {
            spec.supports_sam_pld
            and spec.supports_ngram_simple_and_mapk
            and spec.preserves_exact_greedy_output
            and spec.enforces_zero_refeed_rollback
            and spec.enforces_bounded_index_memory
        }
    }

    requirement def <'REQ-021'> DFlash2BlockSpeculativeRequirement {
        doc /* The server shall optionally load a DFlash2 parallel block-diffusion draft GGUF v3 model (--dflash-model), tap configured target trunk layers via stream-mean pooling, execute grouped dynamic causal convolutions and low-rank candidate path selection, verify drafted blocks against the target model with exact rollback, and preserve bit-exact greedy equivalence. */
        @NormativeRef {
            spec_name = "DFlash2";
            clause = "Parallel block-diffusion drafting, dynamic grouped conv, and low-rank path selector";
            uri = "https://huggingface.co/RadixArk";
        }
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "dflash architecture metadata and Q8_0 tensor loading";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Target layer hidden-state tapping and shared LM head drafting";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        @NormativeRef {
            spec_name = "ISO/IEC 14882:2024";
            clause = "C++23 standard library exclusive implementation";
            uri = "https://www.iso.org/standard/83626.html";
        }
        subject dflash : DFlash2SpeculationProfile;
        require constraint {
            dflash.supports_dflash2_gguf
            and dflash.supports_target_layer_tapping
            and dflash.supports_dynamic_grouped_conv
            and dflash.supports_low_rank_path_selector
            and dflash.preserves_exact_greedy_output
        }
    }

    dependency req001_standards from AcceptPostRequirement to OpenAIChatCompletionsSpec, RFC9110_HTTPSemantics, RFC9112_HTTP11, RFC8259_JSON;
    dependency req002_standards from ResponseSchemaRequirement to OpenAIChatCompletionsSpec, RFC9110_HTTPSemantics, RFC8259_JSON, JSONSchemaDraft07;
    dependency req003_standards from StreamSSERequirement to WHATWG_HTML_SSE, OpenAIChatCompletionsSpec, RFC9112_HTTP11, JSONSchemaDraft07;
    dependency req004_standards from ErrorSchemaRequirement to OpenAIChatCompletionsSpec, RFC9110_HTTPSemantics, RFC6750_BearerToken, RFC6585_HTTPStatusCodes, JSONSchemaDraft07;
    dependency req005_standards from UsageAccountingRequirement to OpenAIChatCompletionsSpec, JSONSchemaDraft07;
    dependency req006_standards from FinishReasonsRequirement to OpenAIChatCompletionsSpec, JSONSchemaDraft07;
    dependency req007_standards from StdlibOnlyCpp23Requirement to ISO_IEC_14882_2024_Cpp23, POSIX_2024_Interface, SysV_AMD64_ABI;
    dependency req008_standards from PortableComputePlatformRequirement to POSIX_2024_Interface, Khronos_OpenCL_Spec, AMD_RDNA4_ISA, Apple_Metal_Spec;
    dependency req009_standards from PioneerModelQwen35GGUFRequirement to GGUF_v3_Spec, Qwen35_ModelSpec;
    dependency req010_standards from ReusableLibraryIsolationRequirement to ISO_IEC_25010_2023_SQuaRE, ISO_IEC_14882_2024_Cpp23;
    dependency req011_standards from ScopedLibraryFormalVerificationRequirement to IEEE_1012_2016_VV, OMG_SysML_v2_0, TLAPlus_SpecifyingSystems;
    dependency req012_standards from ClientCompatibilityEndpointsRequirement to OpenAIChatCompletionsSpec, RFC9110_HTTPSemantics, RFC6750_BearerToken, RFC8259_JSON, JSONSchemaDraft07;
    dependency req013_standards from ToolCallingRequirement to OpenAIChatCompletionsSpec, Qwen35_ModelSpec, Qwen4_35B_A3B_Model, JSONSchemaDraft07, RFC8259_JSON;
    dependency req014_standards from BoundedAdmissionQueueRequirement to RFC6585_HTTPStatusCodes, POSIX_2024_Interface, ISO_IEC_14882_2024_Cpp23;
    dependency req015_standards from StructuredOutputsRequirement to OpenAIChatCompletionsSpec, RFC8259_JSON, JSONSchemaDraft07;
    dependency req016_standards from ReasoningContentExtractionRequirement to OpenAIChatCompletionsSpec, Qwen35_ModelSpec, Qwen4_35B_A3B_Model, JSONSchemaDraft07;
    dependency req017_standards from HttpTransportErgonomicsRequirement to RFC9112_HTTP11, RFC9110_HTTPSemantics;
    dependency req018_standards from OperationalTelemetryRequirement to RFC9110_HTTPSemantics, RFC8259_JSON;
    dependency req019_standards from MultiArchitectureGGUFRequirement to GGUF_v3_Spec, Qwen35_ModelSpec, Qwen4_35B_A3B_Model;
    dependency req020_standards from DraftlessSpeculativeDecodingRequirement to SAM_Decoding_Spec, ISO_IEC_14882_2024_Cpp23, Qwen35_ModelSpec, Qwen4_35B_A3B_Model;
    dependency req021_standards from DFlash2BlockSpeculativeRequirement to DFlash2_Spec, GGUF_v3_Spec, Qwen4_35B_A3B_Model, ISO_IEC_14882_2024_Cpp23;
}
