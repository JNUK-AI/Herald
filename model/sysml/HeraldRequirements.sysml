package HeraldRequirements {
    doc /* Normative parent and atomic leaf requirements REQ-001..REQ-024 for the Herald inference server. */
    private import ScalarValues::*;
    private import HeraldTypes::*;
    private import HeraldStandards::*;

    requirement def <'REQ-001'> AcceptPostRequirement {
        doc /* The server shall accept HTTP POST requests at /v1/chat/completions with a JSON body. */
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

    requirement def <'REQ-001-01'> AcceptPostRequestHandler :> AcceptPostRequirement {
        doc /* The request handler shall route POST /v1/chat/completions and parse its JSON body. */
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§9.3.3 POST";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-9.3.3";
        }
        subject req : HttpRequest;
    }

    requirement def <'REQ-001-02'> AcceptPostServerDispatch :> AcceptPostRequirement {
        doc /* The inference server shall dispatch validated chat completion requests to the model runner. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "POST /v1/chat/completions";
            uri = "https://platform.openai.com/docs/api-reference/chat";
        }
        subject req : HttpRequest;
    }

    requirement def <'REQ-001-03'> AcceptPostTcpTransport :> AcceptPostRequirement {
        doc /* The TCP server shall read HTTP/1.1 POST request frames bounded by configured limits. */
        @NormativeRef {
            spec_name = "RFC 9112";
            clause = "§3 Message Format";
            uri = "https://www.rfc-editor.org/rfc/rfc9112#section-3";
        }
        subject req : HttpRequest;
    }

    requirement def <'REQ-002'> ResponseSchemaRequirement {
        doc /* Every non-streaming HTTP 200 response shall validate against the ChatCompletion JSON schema. */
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

    requirement def <'REQ-002-01'> ResponseSchemaDefinition :> ResponseSchemaRequirement {
        doc /* The schema module shall define the Draft-07 contract for ChatCompletion response objects. */
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (chat_completion_response.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject resp : HttpResponse;
    }

    requirement def <'REQ-002-02'> ResponseSchemaSerialisation :> ResponseSchemaRequirement {
        doc /* The response serialiser shall validate every non-streaming ChatCompletion payload before emission. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "The chat completion object";
            uri = "https://platform.openai.com/docs/api-reference/chat/object";
        }
        subject resp : HttpResponse;
    }

    requirement def <'REQ-003'> StreamSSERequirement {
        doc /* Streaming requests shall emit text/event-stream data frames terminated by a DONE marker. */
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

    requirement def <'REQ-003-01'> StreamSSEChunkSerialisation :> StreamSSERequirement {
        doc /* The response serialiser shall validate every streaming chunk against the chunk JSON schema. */
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (chat_completion_chunk.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject resp : HttpResponse;
    }

    requirement def <'REQ-003-02'> StreamSSEWireEmission :> StreamSSERequirement {
        doc /* The inference server shall emit incremental SSE frames terminated by the DONE marker. */
        @NormativeRef {
            spec_name = "WHATWG HTML Living Standard §9.2";
            clause = "§9.2.6 Interpreting an event stream";
            uri = "https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation";
        }
        subject resp : HttpResponse;
    }

    requirement def <'REQ-003-03'> StreamSSEHeaderCommitBoundary :> StreamSSERequirement {
        doc /* The TCP server shall flush committed SSE headers without reverting to HTTP 500. */
        @NormativeRef {
            spec_name = "RFC 9112";
            clause = "§6 Message Body Length (header commit boundary)";
            uri = "https://www.rfc-editor.org/rfc/rfc9112#section-6";
        }
        subject resp : HttpResponse;
    }

    requirement def <'REQ-004'> ErrorSchemaRequirement {
        doc /* Error responses shall return structured JSON error envelopes with RFC-defined HTTP status codes. */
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
            clause = "§2.1 Authorisation Request Header Field, §3.1 Error Codes";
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

    requirement def <'REQ-004-01'> ErrorSchemaTypes :> ErrorSchemaRequirement {
        doc /* The types module shall construct typed APIError records with valid HTTP error statuses. */
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§15.5.1, §15.5.2, §15.5.5, §15.5.6, §15.6.1";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-15";
        }
        subject err : APIError;
    }

    requirement def <'REQ-004-02'> ErrorSchemaRequestValidation :> ErrorSchemaRequirement {
        doc /* The request handler shall return APIError on invalid HTTP, auth, JSON, or parameters. */
        @NormativeRef {
            spec_name = "RFC 6750";
            clause = "§2.1 Authorisation Request Header Field, §3.1 Error Codes";
            uri = "https://www.rfc-editor.org/rfc/rfc6750#section-3.1";
        }
        subject err : APIError;
    }

    requirement def <'REQ-004-03'> ErrorSchemaContract :> ErrorSchemaRequirement {
        doc /* The schema module shall define the Draft-07 contract for APIError JSON envelopes. */
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (api_error.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject err : APIError;
    }

    requirement def <'REQ-005'> UsageAccountingRequirement {
        doc /* Responses shall report usage token counts satisfying total equals prompt plus completion. */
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

    requirement def <'REQ-005-01'> UsageAccountingCheckedMath :> UsageAccountingRequirement {
        doc /* The types module shall reject overflow and cached token counts exceeding prompt tokens. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "usage (prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details.cached_tokens)";
            uri = "https://platform.openai.com/docs/api-reference/chat/object";
        }
        subject usage : TokenUsage;
    }

    requirement def <'REQ-005-02'> UsageAccountingSerialisation :> UsageAccountingRequirement {
        doc /* The response serialiser shall check usage invariants before emitting responses or trailing chunks. */
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (chat_completion_response.schema.json, chat_completion_chunk.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject usage : TokenUsage;
    }

    requirement def <'REQ-005-03'> UsageAccountingQwen35Runner :> UsageAccountingRequirement {
        doc /* The Qwen3.5 runner shall report exact prompt, completion, and cached token counts. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "usage (prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details.cached_tokens)";
            uri = "https://platform.openai.com/docs/api-reference/chat/object";
        }
        subject usage : TokenUsage;
    }

    requirement def <'REQ-005-04'> UsageAccountingQwen4ExpRunner :> UsageAccountingRequirement {
        doc /* The Qwen4Exp runner shall report exact prompt, completion, and cached token counts. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "usage (prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details.cached_tokens)";
            uri = "https://platform.openai.com/docs/api-reference/chat/object";
        }
        subject usage : TokenUsage;
    }

    requirement def <'REQ-006'> FinishReasonsRequirement {
        doc /* Choice finish_reason values shall match the five OpenAI finish reason enumerators. */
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

    requirement def <'REQ-006-01'> FinishReasonsEnumMapping :> FinishReasonsRequirement {
        doc /* The types module shall map each FinishReason enumerator to its canonical string. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "choices[].finish_reason enumeration";
            uri = "https://platform.openai.com/docs/api-reference/chat/object";
        }
        subject choice : Choice;
    }

    requirement def <'REQ-006-02'> FinishReasonsRunnerEmission :> FinishReasonsRequirement {
        doc /* The model runner interface shall report finish reasons using the FinishReason enum. */
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (chat_completion_response.schema.json, chat_completion_chunk.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject choice : Choice;
    }

    requirement def <'REQ-007'> StdlibOnlyCpp23Requirement {
        doc /* The implementation shall use ISO C++23 and standard libraries without third-party dependencies. */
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

    requirement def <'REQ-007-01'> StdlibOnlyBuildConfig :> StdlibOnlyCpp23Requirement {
        doc /* The CMake build shall enforce strict ISO C++23 compilation with zero external dependencies. */
        @NormativeRef {
            spec_name = "ISO/IEC 14882:2024";
            clause = "C++23 language & standard library";
            uri = "https://www.iso.org/standard/83626.html";
        }
        subject impl : ImplementationProfile;
    }

    requirement def <'REQ-007-02'> StdlibOnlyServerTests :> StdlibOnlyCpp23Requirement {
        doc /* The server test suite shall verify Herald runtime invariants using standard C++23 only. */
        @NormativeRef {
            spec_name = "ISO/IEC 14882:2024";
            clause = "C++23 language & standard library";
            uri = "https://www.iso.org/standard/83626.html";
        }
        subject impl : ImplementationProfile;
    }

    requirement def <'REQ-007-03'> StdlibOnlyCoverageTests :> StdlibOnlyCpp23Requirement {
        doc /* The coverage test suite shall exercise core types without third-party test frameworks. */
        @NormativeRef {
            spec_name = "ISO/IEC 14882:2024";
            clause = "C++23 language & standard library";
            uri = "https://www.iso.org/standard/83626.html";
        }
        subject impl : ImplementationProfile;
    }

    requirement def <'REQ-008'> PortableComputePlatformRequirement {
        doc /* The runtime shall target POSIX.1-2024 hosts using pluggable CPU, OpenCL, and Metal compute backends. */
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
        doc /* The Qwen3.5 runner shall execute Qwen3.5-4B GGUF v3 Q4_K_M hybrid DeltaNet and MTP models. */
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
        subject model_artefact : ModelArtifactProfile;
        require constraint {
            model_artefact.gguf_version == 3
            and model_artefact.quantization == "Q4_K_M"
            and model_artefact.supports_gated_deltanet
            and model_artefact.supports_full_gqa
            and model_artefact.supports_mtp
        }
    }

    requirement def <'REQ-010'> ReusableLibraryIsolationRequirement {
        doc /* Reusable C++23 sub-libraries shall reside outside Herald with zero back-dependencies on application headers. */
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
        doc /* Each reusable sub-library shall carry formal models scoped strictly to Herald requirements. */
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
        doc /* The server shall provide /v1/models, /health, streaming usage options, and standard request fields. */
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
            clause = "§2.1 Authorisation Request Header Field";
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

    requirement def <'REQ-012-01'> ClientCompatRouting :> ClientCompatibilityEndpointsRequirement {
        doc /* The request handler shall route GET /v1/models and unauthenticated GET /health requests. */
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§9.3.1 GET, §15.3.1 200 OK, §15.5.6 405 Method Not Allowed";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-9.3.1";
        }
        subject compat : ClientCompatibilityProfile;
    }

    requirement def <'REQ-012-02'> ClientCompatStreamUsage :> ClientCompatibilityEndpointsRequirement {
        doc /* The inference server shall honour stream_options.include_usage and dispatch compatibility endpoints. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "GET /v1/models, stream_options.include_usage, seed, max_completion_tokens, n, user";
            uri = "https://platform.openai.com/docs/api-reference/chat";
        }
        subject compat : ClientCompatibilityProfile;
    }

    requirement def <'REQ-012-03'> ClientCompatSerialisation :> ClientCompatibilityEndpointsRequirement {
        doc /* The response serialiser shall validate and emit models list and health JSON responses. */
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (models_list_response.schema.json, health_response.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject compat : ClientCompatibilityProfile;
    }

    requirement def <'REQ-013'> ToolCallingRequirement {
        doc /* The server shall parse and emit structured OpenAI tool calls across multi-turn prompts. */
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
            clause = "§4 Objects (tool function arguments JSON serialisation)";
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

    requirement def <'REQ-013-01'> ToolCallingParserAndTemplates :> ToolCallingRequirement {
        doc /* The tool module shall format XML prompts and suppress truncated tool markup during streaming. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "<tools> system injection, <tool_call><function=...><parameter=...> XML format, <tool_response>";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject tc : ToolCallingProfile;
    }

    requirement def <'REQ-013-02'> ToolCallingRequestValidation :> ToolCallingRequirement {
        doc /* The request handler shall validate OpenAI tools definitions and tool_choice policies. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "tools, tool_choice, choices[].message.tool_calls, finish_reason=tool_calls";
            uri = "https://platform.openai.com/docs/api-reference/chat";
        }
        subject tc : ToolCallingProfile;
    }

    requirement def <'REQ-013-03'> ToolCallingSerialisation :> ToolCallingRequirement {
        doc /* The response serialiser shall emit validated tool_calls objects in responses and SSE deltas. */
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§4 Objects (tool function arguments JSON serialisation)";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-4";
        }
        subject tc : ToolCallingProfile;
    }

    requirement def <'REQ-013-04'> ToolCallingQwen35Runner :> ToolCallingRequirement {
        doc /* The Qwen3.5 runner shall stream parsed XML tool calls with unique identifiers. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "<tools> system injection, <tool_call><function=...><parameter=...> XML format, <tool_response>";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject tc : ToolCallingProfile;
    }

    requirement def <'REQ-013-05'> ToolCallingQwen4ExpRunner :> ToolCallingRequirement {
        doc /* The Qwen4Exp runner shall stream parsed XML tool calls and preserve tool whitespace. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "<|im_start|>tool native tool-result turn and <tool_call> control token handling";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject tc : ToolCallingProfile;
    }

    requirement def <'REQ-014'> BoundedAdmissionQueueRequirement {
        doc /* The server shall arbitrate concurrent generation through a bounded FIFO admission queue. */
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

    requirement def <'REQ-014-01'> BoundedAdmissionQueueLogic :> BoundedAdmissionQueueRequirement {
        doc /* The admission queue shall enforce FIFO ordering, bounded depth, and wait timeouts. */
        @NormativeRef {
            spec_name = "RFC 6585";
            clause = "§4 429 Too Many Requests";
            uri = "https://www.rfc-editor.org/rfc/rfc6585#section-4";
        }
        subject aq : AdmissionQueueProfile;
    }

    requirement def <'REQ-014-02'> BoundedAdmissionQueueRunner :> BoundedAdmissionQueueRequirement {
        doc /* The Qwen3.5 runner shall acquire admission slots before generation and release on exit. */
        @NormativeRef {
            spec_name = "ISO/IEC 14882:2024";
            clause = "[thread.condition] std::condition_variable";
            uri = "https://www.iso.org/standard/83626.html";
        }
        subject aq : AdmissionQueueProfile;
    }

    requirement def <'REQ-014-03'> BoundedAdmissionQueueShutdown :> BoundedAdmissionQueueRequirement {
        doc /* The TCP server shall wake queued admission waiters promptly during graceful shutdown. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "SIGINT/SIGTERM graceful shutdown";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
        }
        subject aq : AdmissionQueueProfile;
    }

    requirement def <'REQ-015'> StructuredOutputsRequirement {
        doc /* The server shall enforce response_format constraints using token-level JSON schema decoding. */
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

    requirement def <'REQ-015-01'> StructuredOutputValidation :> StructuredOutputsRequirement {
        doc /* The request handler shall reject invalid or unsupported strict response schemas before model dispatch. */
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (schema-constrained decoding)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject structured : StructuredOutputProfile;
    }

    requirement def <'REQ-015-02'> StructuredOutputDecoding :> StructuredOutputsRequirement {
        doc /* The Qwen3.5 and Qwen4 runners shall constrain each strict response token to the requested schema. */
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§2 JSON Grammar";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-2";
        }
        subject structured : StructuredOutputProfile;
    }

    requirement def <'REQ-015-03'> StructuredOutputCompletion :> StructuredOutputsRequirement {
        doc /* The runners shall report normal completion of a strict response only after a complete schema match. */
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§2 JSON Grammar";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-2";
        }
        subject structured : StructuredOutputProfile;
    }

    requirement def <'REQ-016'> ReasoningContentExtractionRequirement {
        doc /* The server shall separate model think blocks into dedicated reasoning_content response fields. */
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
            clause = "reasoning_effort (off/low/high/xhigh) and <think>...</think> prompt synchronisation";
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

    requirement def <'REQ-016-01'> ReasoningThinkingParser :> ReasoningContentExtractionRequirement {
        doc /* The thinking parser shall split think tags into separate reasoning and content events. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "<think>...</think> reasoning section delineation";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject reasoning : ReasoningExtractionProfile;
    }

    requirement def <'REQ-016-02'> ReasoningSerialisation :> ReasoningContentExtractionRequirement {
        doc /* The response serialiser shall emit reasoning_content in messages and SSE deltas. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "choices[].message.reasoning_content, choices[].delta.reasoning_content";
            uri = "https://platform.openai.com/docs/api-reference/chat";
        }
        subject reasoning : ReasoningExtractionProfile;
    }

    requirement def <'REQ-016-03'> ReasoningServerAccumulation :> ReasoningContentExtractionRequirement {
        doc /* The inference server shall forward reasoning deltas and accumulate final reasoning_content. */
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (request/response/chunk reasoning_content fields)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject reasoning : ReasoningExtractionProfile;
    }

    requirement def <'REQ-016-04'> ReasoningQwen35Integration :> ReasoningContentExtractionRequirement {
        doc /* The Qwen3.5 runner shall synchronise thinking parser phase with resolved thinking mode. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "<think>...</think> reasoning section delineation";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject reasoning : ReasoningExtractionProfile;
    }

    requirement def <'REQ-016-05'> ReasoningQwen4ExpIntegration :> ReasoningContentExtractionRequirement {
        doc /* The Qwen4Exp runner shall synchronise thinking parser phase with reasoning_effort settings. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "reasoning_effort (off/low/high/xhigh) and <think>...</think> prompt synchronisation";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject reasoning : ReasoningExtractionProfile;
    }

    requirement def <'REQ-016-06'> ReasoningToolCallBoundary :> ReasoningContentExtractionRequirement {
        doc /* The thinking parser shall end active think blocks at confirmed tool-call headers. */
        @NormativeRef {
            spec_name = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
            clause = "<think> reasoning delineation before <tool_call><function=...> invocation";
            uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
        }
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "messages[].reasoning_content, choices[].message.tool_calls";
            uri = "https://platform.openai.com/docs/api-reference/chat";
        }
        subject reasoning : ReasoningExtractionProfile;
    }

    requirement def <'REQ-017'> HttpTransportErgonomicsRequirement {
        doc /* The server shall support CORS preflight, chunked request decoding, and persistent keep-alive. */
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
        subject http_transport : HttpTransportErgonomicsProfile;
        require constraint {
            http_transport.supports_cors_preflight
            and http_transport.supports_chunked_request_decoding
            and http_transport.supports_http11_keep_alive
            and http_transport.rejects_te_cl_smuggling
        }
    }

    requirement def <'REQ-017-01'> HttpTransportTcpFraming :> HttpTransportErgonomicsRequirement {
        doc /* The TCP server shall decode chunked bodies, reject TE+CL smuggling, and reuse connections. */
        @NormativeRef {
            spec_name = "RFC 9112";
            clause = "§6.3 Message Body Length, §7.1 Chunked Transfer Coding, §9.3 Persistence";
            uri = "https://www.rfc-editor.org/rfc/rfc9112#section-7.1";
        }
        subject http_transport : HttpTransportErgonomicsProfile;
    }

    requirement def <'REQ-017-02'> HttpTransportCorsHeaders :> HttpTransportErgonomicsRequirement {
        doc /* The inference server shall reply to CORS preflight requests with configured allow headers. */
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§9.3.7 OPTIONS, §15.3.5 204 No Content";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-9.3.7";
        }
        subject http_transport : HttpTransportErgonomicsProfile;
    }

    requirement def <'REQ-018'> OperationalTelemetryRequirement {
        doc /* The server shall expose Prometheus metrics and optional structured JSON access logs. */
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

    requirement def <'REQ-018-01'> TelemetryDataTypes :> OperationalTelemetryRequirement {
        doc /* The types module shall define optional prefill and decode timing fields in TokenUsage. */
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§4 Objects (structured JSON access log records)";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-4";
        }
        subject telemetry : OperationalTelemetryProfile;
    }

    requirement def <'REQ-018-02'> TelemetryRunnerSnapshot :> OperationalTelemetryRequirement {
        doc /* The model runner interface shall expose lock-free RunnerTelemetry snapshot counters. */
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§9.3.1 GET, §15.3.1 200 OK, §15.5.6 405 Method Not Allowed";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-9.3.1";
        }
        subject telemetry : OperationalTelemetryProfile;
    }

    requirement def <'REQ-018-03'> TelemetryMetricsAndLogs :> OperationalTelemetryRequirement {
        doc /* The inference server shall render Prometheus metrics and compact JSON request access logs. */
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§4 Objects (structured JSON access log records)";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-4";
        }
        subject telemetry : OperationalTelemetryProfile;
    }

    requirement def <'REQ-018-04'> TelemetryQwen35Timings :> OperationalTelemetryRequirement {
        doc /* The Qwen3.5 runner shall record separate prefill and decode durations excluding parser buffering. */
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§4 Objects (structured JSON access log records)";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-4";
        }
        subject telemetry : OperationalTelemetryProfile;
    }

    requirement def <'REQ-018-05'> TelemetryQwen4ExpTimings :> OperationalTelemetryRequirement {
        doc /* The Qwen4Exp runner shall record separate prefill and decode durations excluding parser buffering. */
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§4 Objects (structured JSON access log records)";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-4";
        }
        subject telemetry : OperationalTelemetryProfile;
    }

    requirement def <'REQ-018-06'> TelemetryMetricsRouting :> OperationalTelemetryRequirement {
        doc /* The request handler shall route unauthenticated GET /metrics requests to the telemetry handler. */
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§9.3.1 GET, §15.3.1 200 OK, §15.5.6 405 Method Not Allowed";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-9.3.1";
        }
        subject telemetry : OperationalTelemetryProfile;
    }

    requirement def <'REQ-018-07'> TelemetryCliFlags :> OperationalTelemetryRequirement {
        doc /* The CLI bootstrap shall parse request access logging flags for server configuration. */
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§4 Objects (structured JSON access log records)";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-4";
        }
        subject telemetry : OperationalTelemetryProfile;
    }

    requirement def <'REQ-019'> MultiArchitectureGGUFRequirement {
        doc /* The server shall execute sharded qwen35 and qwen4exp GGUF v3 models with prefix caching. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "Sharded split.* metadata, BF16, IQ4_NL (32 elems/18 B), IQ4_XS (256 elems/136 B), and sub-4-bit IQ1_M..IQ3_S";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "Dense hybrid 3:1 Gated DeltaNet + full GQA architecture (qwen35)";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Sharded qwen4exp hybrid Hyper-Connections + PLE + DeltaNet + QSA sparse FlashAttention + MTP + 256-expert Sparse MoE + VRAM-aware KV tiering + delta prefix cache";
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

    requirement def <'REQ-019-01'> Qwen4ExpExecutionAndPrefixCache :> MultiArchitectureGGUFRequirement {
        doc /* The Qwen4Exp runner shall execute sharded hybrid MoE models with VRAM-aware KV and delta caching. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Hyper-Connections (hcUpCombine), PLE (hoisted parallel batch pre-upload), DeltaNet, QSA sparse FlashAttention, blk.40 MTP, Sparse MoE, free-VRAM-aware geometric KV cache growth, live post-decode prefix continuation, append-only KV skip on partial rollback, delta/in-place snapshot extension, on-GPU FP16/FP32 state pack/unpack, and adaptive 2-GPU micro-chunking";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-02'> Qwen4ExpCliOptions :> MultiArchitectureGGUFRequirement {
        doc /* The CLI bootstrap shall parse Qwen4Exp offload, QSA, MTP, KV growth, and streaming flags. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "--kv-grow/--no-kv-grow, --kv-streaming/--no-kv-streaming, --ple-io, --split-mode, --ubatch, --moe-profile, --no-qsa, --no-mtp, --pipeline-windows";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-03'> Qwen4ExpStateAndPrefixCache :> MultiArchitectureGGUFRequirement {
        doc /* The Qwen4Exp state module shall manage KV capacity, prefix snapshots, and DFlash layer taps. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "VRAM-aware geometric KV growth, delta prefix cache, and DFlash tap buffers";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-04'> Qwen4ExpSingleTokenForward :> MultiArchitectureGGUFRequirement {
        doc /* The Qwen4Exp forward module shall execute single-token Hyper-Connections, PLE, and sparse MoE layers. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Single-token Hyper-Connections, PLE n-gram lookup, DeltaNet, QSA, and sparse MoE";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-05'> Qwen4ExpBatchedPrefill :> MultiArchitectureGGUFRequirement {
        doc /* The Qwen4Exp batch module shall execute batched prefill across Hyper-Connections, PLE, and MoE layers. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Batched prefill matMat, hoisted PLE ring sync, and adaptive micro-batching";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-06'> Qwen4ExpTensorParallel :> MultiArchitectureGGUFRequirement {
        doc /* The Qwen4Exp tensor-parallel module shall shard MoE forward passes and reduce outputs across devices. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Multi-device tensor-parallel MoE sharding, fused layer output all-reduce, and rank-pinned DFlash2 speculation";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-07'> Qwen4ExpSamplingAndDecode :> MultiArchitectureGGUFRequirement {
        doc /* The Qwen4Exp decode module shall build sampling distributions and generate streaming token outputs. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Sampling distribution construction, token selection, and streaming decode loop";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-08'> Qwen4ExpStartupPlacement :> MultiArchitectureGGUFRequirement {
        doc /* Herald shall report Qwen4Exp device layer counts, available memory, expert residency, prefill batch limit and pipeline eligibility at startup. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Trunk layer placement and routed experts";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-020'> DraftlessSpeculativeDecodingRequirement {
        doc /* The server shall provide draftless n-gram speculative decoding with exact greedy equivalence. */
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
            clause = "Zero-refeed PP/TP Gated DeltaNet, conv1d, and PLE rollback verification (greedy and Leviathan stochastic)";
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

    requirement def <'REQ-020-01'> DraftlessSpecQwen35Runner :> DraftlessSpeculativeDecodingRequirement {
        doc /* The Qwen3.5 runner shall verify draftless n-gram proposals using exact recurrent rollback. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "Zero-refeed Gated DeltaNet and conv1d snapshot rollback verification";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject spec : DraftlessSpeculationProfile;
    }

    requirement def <'REQ-020-02'> DraftlessSpecQwen4ExpRunner :> DraftlessSpeculativeDecodingRequirement {
        doc /* The Qwen4Exp runner shall verify draftless n-gram proposals using exact PP and TP rollback. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Zero-refeed PP/TP Gated DeltaNet, conv1d, and PLE rollback verification (greedy and Leviathan stochastic)";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject spec : DraftlessSpeculationProfile;
    }

    requirement def <'REQ-020-03'> DraftlessSpecCliOptions :> DraftlessSpeculativeDecodingRequirement {
        doc /* The CLI bootstrap shall parse draftless speculation mode, depth, and threshold flags. */
        @NormativeRef {
            spec_name = "SAM-Decoding / Prompt Lookup Decoding";
            clause = "Online Suffix Automaton longest-suffix prompt lookup and draftless n-gram speculation";
            uri = "https://arxiv.org/abs/2411.10666";
        }
        subject spec : DraftlessSpeculationProfile;
    }

    requirement def <'REQ-021'> DFlash2BlockSpeculativeRequirement {
        doc /* The server shall optionally draft speculative token blocks using DFlash2 diffusion models. */
        @NormativeRef {
            spec_name = "DFlash2";
            clause = "Parallel non-causal block-diffusion drafting, dynamic grouped conv, on-demand KV growth, and greedy/stochastic low-rank path selector";
            uri = "https://huggingface.co/RadixArk";
        }
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "dflash architecture metadata and Q8_0 tensor loading";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Target layer hidden-state tapping, shared or dedicated TP LM head drafting, sliding-window prefix caching, and greedy/stochastic rollback verification";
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

    requirement def <'REQ-021-01'> DFlash2DrafterModule :> DFlash2BlockSpeculativeRequirement {
        doc /* The DFlash2 drafter shall load GGUF weights and execute dynamic convolution block drafting. */
        @NormativeRef {
            spec_name = "DFlash2";
            clause = "Parallel non-causal block-diffusion drafting, dynamic grouped conv, on-demand KV growth, and greedy/stochastic low-rank path selector";
            uri = "https://huggingface.co/RadixArk";
        }
        subject dflash : DFlash2SpeculationProfile;
    }

    requirement def <'REQ-021-02'> DFlash2RunnerIntegration :> DFlash2BlockSpeculativeRequirement {
        doc /* The Qwen4Exp runner shall tap target layers and verify DFlash2 blocks with exact rollback. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Target layer hidden-state tapping, shared or dedicated TP LM head drafting, sliding-window prefix caching, and greedy/stochastic rollback verification";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject dflash : DFlash2SpeculationProfile;
    }

    requirement def <'REQ-021-03'> DFlash2CliOption :> DFlash2BlockSpeculativeRequirement {
        doc /* The CLI bootstrap shall parse the optional DFlash2 draft model path flag. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "dflash architecture metadata and Q8_0 tensor loading";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        subject dflash : DFlash2SpeculationProfile;
    }

    requirement def <'REQ-022'> ComputeBenchmark {
        doc /* The benchmark shall measure the selected compute backend. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "Host API, memory objects and command queues";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-022-01'> BenchmarkOptions :> ComputeBenchmark {
        doc /* The benchmark shall validate backend and suite options. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "Host API, memory objects and command queues";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-022-02'> BenchmarkStorage :> ComputeBenchmark {
        doc /* The benchmark shall release device buffers after each measurement. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "Host API, memory objects and command queues";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-022-03'> BenchmarkTiming :> ComputeBenchmark {
        doc /* The benchmark shall time repeated kernel dispatches after warm-up. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "Host API, memory objects and command queues";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-022-04'> BenchmarkDense :> ComputeBenchmark {
        doc /* The benchmark shall measure dense matrix operations for selected shapes. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "Host API, memory objects and command queues";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-022-05'> BenchmarkExperts :> ComputeBenchmark {
        doc /* The benchmark shall measure routed expert workloads. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "Host API, memory objects and command queues";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-022-06'> BenchmarkAttention :> ComputeBenchmark {
        doc /* The benchmark shall measure attention during prefill and decode. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "Host API, memory objects and command queues";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-022-07'> BenchmarkRecurrent :> ComputeBenchmark {
        doc /* The benchmark shall measure recurrent and normalisation operations. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "Host API, memory objects and command queues";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-022-08'> BenchmarkTransfers :> ComputeBenchmark {
        doc /* The benchmark shall measure device memory and host transfer bandwidth. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "Host API, memory objects and command queues";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-022-09'> BenchmarkReport :> ComputeBenchmark {
        doc /* The benchmark shall report results for each selected suite. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "Host API, memory objects and command queues";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-023'> ServerStartup {
        doc /* The command line shall configure the inference service. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "Utility conventions and process control";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-023-01'> StartupArguments :> ServerStartup {
        doc /* The server shall reject invalid command line arguments. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "Utility conventions and process control";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-023-02'> StartupLimits :> ServerStartup {
        doc /* The server shall enforce bounds on numeric command line values. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "Utility conventions and process control";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-023-03'> StartupBackends :> ServerStartup {
        doc /* The server shall initialise the selected compute backend. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "Utility conventions and process control";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-023-04'> StartupLifecycle :> ServerStartup {
        doc /* The server shall install signal handlers before serving requests. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "Utility conventions and process control";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-024'> Qwen35Inference {
        doc /* The runner shall maintain Qwen3.5 inference state across prompt and token processing. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "maintain Qwen3.5 inference state across prompt and token processing";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject model_artefact : ModelArtifactProfile;
    }

    requirement def <'REQ-024-01'> Qwen35PrefixPacking :> Qwen35Inference {
        doc /* The runner shall encode Qwen3.5 prefix snapshots at the configured precision. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "encode Qwen3.5 prefix snapshots at the configured precision";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject model_artefact : ModelArtifactProfile;
    }

    requirement def <'REQ-024-02'> Qwen35PrefixRestore :> Qwen35Inference {
        doc /* The runner shall restore Qwen3.5 snapshots only for matching prefixes. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "restore Qwen3.5 snapshots only for matching prefixes";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject model_artefact : ModelArtifactProfile;
    }

    requirement def <'REQ-024-03'> Qwen35Sampling :> Qwen35Inference {
        doc /* The runner shall apply sampling limits to Qwen3.5 candidate probabilities. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "apply sampling limits to Qwen3.5 candidate probabilities";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject model_artefact : ModelArtifactProfile;
    }

    requirement def <'REQ-024-04'> Qwen35Penalties :> Qwen35Inference {
        doc /* The runner shall apply configured penalties to previous Qwen3.5 tokens. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "apply configured penalties to previous Qwen3.5 tokens";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject model_artefact : ModelArtifactProfile;
    }

    requirement def <'REQ-024-05'> Qwen35DraftVerification :> Qwen35Inference {
        doc /* The runner shall verify Qwen3.5 proposals before emission. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "verify Qwen3.5 proposals before emission";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject model_artefact : ModelArtifactProfile;
    }

    requirement def <'REQ-024-06'> Qwen35Prefill :> Qwen35Inference {
        doc /* The runner shall normalise bounded batches of Qwen3.5 prompt tokens. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "normalise bounded batches of Qwen3.5 prompt tokens";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject model_artefact : ModelArtifactProfile;
    }

    requirement def <'REQ-024-07'> Qwen35DecodeControl :> Qwen35Inference {
        doc /* The runner shall select Qwen3.5 decode mode within the available token budget. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "select Qwen3.5 decode mode within the available token budget";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject model_artefact : ModelArtifactProfile;
    }

    requirement def <'REQ-024-08'> Qwen35ModelInput :> Qwen35Inference {
        doc /* The runner shall validate Qwen3.5 weight formats and metadata before execution. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "validate Qwen3.5 weight formats and metadata before execution";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject model_artefact : ModelArtifactProfile;
    }

    requirement def <'REQ-019-09'> Qwen4KvTransfer :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall transfer Qwen4 key and value pairs within allocated capacity. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "transfer Qwen4 key and value pairs within allocated capacity";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-10'> Qwen4ExpertRouting :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall select and evaluate the highest scoring Qwen4 experts. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "select and evaluate the highest scoring Qwen4 experts";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-11'> Qwen4Projection :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall dispatch Qwen4 projections according to the weight encoding. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "dispatch Qwen4 projections according to the weight encoding";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-12'> Qwen4TokenDistribution :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall normalise and truncate Qwen4 sampling probabilities. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "normalise and truncate Qwen4 sampling probabilities";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-13'> Qwen4MemoryBudget :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall estimate available host memory for Qwen4 placement. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "estimate available host memory for Qwen4 placement";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-14'> Qwen4SnapshotTransfer :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall retain Qwen4 snapshot boundaries and rollback buffers for active proposals. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "retain Qwen4 snapshot boundaries and rollback buffers for active proposals";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }
    requirement def <'REQ-019-15'> Qwen4VocabularyProjection :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall preserve the global token index of every vocabulary logit across partitions before sampling. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "preserve the global token index of every vocabulary logit across partitions before sampling";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }
    requirement def <'REQ-019-16'> Qwen4ExpertStaging :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall dispatch staged experts only after all three weight copies fit their selected buffers and enqueue successfully. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "dispatch staged experts only after all three weight copies fit their selected buffers and enqueue successfully";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }
    requirement def <'REQ-019-17'> Qwen4PartitionWinner :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall select the lowest global token index with the maximum logit for unpenalised greedy sampling across vocabulary partitions. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "select the lowest global token index with the maximum logit for unpenalised greedy sampling across vocabulary partitions";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }
    requirement def <'REQ-019-18'> Qwen4PartitionGather :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall gather partitioned logits in token order for active penalties, grammar filtering or full vocabulary sampling. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "gather partitioned logits in token order for active penalties, grammar filtering or full vocabulary sampling";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }
    requirement def <'REQ-019-19'> Qwen4DecodeUpload :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall preserve decode input bytes until the device consumes them even when the caller reuses host storage. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "clEnqueueWriteBuffer, host memory lifetime and queue order";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject multi_arch : MultiArchModelProfile;
    }
    requirement def <'REQ-019-20'> Qwen4PartitionCandidates :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall merge unpenalised partition candidates by descending raw logit and ascending global token index before temperature scaling. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "merge unpenalised partition candidates by descending raw logit and ascending global token index before temperature scaling";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }
    requirement def <'REQ-019-21'> Qwen4PenaltyHistory :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall track unique generated tokens only when sampling penalties require them. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "track unique generated tokens only when sampling penalties require them";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }
    requirement def <'REQ-019-22'> Qwen4CandidateBudget :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall reserve peer candidate storage within the existing device budget before splitting the vocabulary. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "reserve peer candidate storage within the existing device budget before splitting the vocabulary";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }
    requirement def <'REQ-019-23'> Qwen4VocabularyBalance :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall prefer equal vocabulary partitions for the profiled 248320 by 2048 quantised output when the reserved peer budget permits. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "prefer equal vocabulary partitions for the profiled 248320 by 2048 quantised output when the reserved peer budget permits";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }
    requirement def <'REQ-019-24'> Qwen4BoundarySubmission :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall omit a scheduled queue flush immediately before a blocking residual handoff on the same queue. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "OpenCL 1.2 section 5.13, implicit queue flush on a blocking read";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-31'> Qwen4EmbeddingOverlap :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall stage deferred embedding reads after the independent first layer and before the consuming projection. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "OpenCL 1.2 sections 5.2.2 and 5.13, in-order writes and queue submission";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-32'> Qwen4EmbeddingReuse :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall reuse completed prefill embedding rows only for identical token contexts within the current batch. */
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Per-layer embedding lookup by token history and head";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-33'> Qwen4UnfusedProjections :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall load unfused Qwen4 Hyper-Connection, recurrent, and gate tensors when fused matrices are absent. */
        @NormativeRef {
            spec_name = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
            clause = "Unfused Hyper-Connection and recurrent projection tensors";
            uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-34'> Qwen4SplitRecurrentExecution :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall execute separate Qwen4 recurrent query-key-value and gate projections across decode, prefill, and verification. */
        @NormativeRef {
            spec_name = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
            clause = "Separate mixed-quantisation DeltaNet query-key-value and gate projections";
            uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-35'> Qwen4SmallBlockExperts :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall evaluate Qwen4 routed expert projections encoded in small-block GGUF quantisation formats. */
        @NormativeRef {
            spec_name = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
            clause = "Q2_0 and IQ4_NL routed expert down projections";
            uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-36'> Qwen4AsymmetricPciePlacement :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall place spilled host-pinned expert layers on higher-bandwidth PCIe stages when asymmetric links exist. */
        @NormativeRef {
            spec_name = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
            clause = "Asymmetric multi-GPU PCIe expert spill placement and dynamic KV budget";
            uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-37'> Qwen4TieredGroupedPrefill :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall execute CSR-grouped prefill projections across host-pinned and tiered Qwen4 routed experts. */
        @NormativeRef {
            spec_name = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
            clause = "CSR-grouped prefill over host-pinned and tiered Sparse MoE layers";
            uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-38'> Qwen4AsyncColdExpertPrefetch :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall stage cold host-pinned Qwen4 expert layers into device memory across pipelined prefill batches. */
        @NormativeRef {
            spec_name = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
            clause = "Asynchronous SDMA staging for host-pinned Sparse MoE prefill";
            uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-39'> Qwen4HalfPrecisionDenseFallback :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall convert non-native two-dimensional Qwen4 dense matrices to half precision on device backends. */
        @NormativeRef {
            spec_name = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
            clause = "Half-precision dense matrix conversion for FP16 WMMA execution";
            uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-40'> Qwen4HalfPrecisionHyperCombine :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall dispatch fused half-precision hyper-connection stream combination when supported by the backend. */
        @NormativeRef {
            spec_name = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
            clause = "Fused FP16 hyper-connection up-projection and stream combination";
            uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
        }
        @NormativeRef {
            spec_name = "Khronos OpenCL Specification";
            clause = "OpenCL 1.2 §5.8 Executing Kernels";
            uri = "https://registry.khronos.org/OpenCL/specs/3.0-unified/html/OpenCL_API.html";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-41'> Qwen4StageZeroSpillPeerReserve :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall preserve stage-zero cold-staging, speculative-snapshot, and KV-growth headroom during pipeline budgeting and peer-vocabulary partitioning. */
        @NormativeRef {
            spec_name = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
            clause = "Stage-zero cold-expert staging, speculative-snapshot, and KV-growth reserve during pipeline budgeting and peer vocabulary partitioning";
            uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
        }
        @NormativeRef {
            spec_name = "Khronos OpenCL Specification";
            clause = "OpenCL 1.2 §5.8 Executing Kernels";
            uri = "https://registry.khronos.org/OpenCL/specs/3.0-unified/html/OpenCL_API.html";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-42'> Qwen4TemplateSelection :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall select the Qwen3.8 ChatML prompt format whenever model metadata declares user-wrapped tool responses. */
        @NormativeRef {
            spec_name = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
            clause = "tokenizer.chat_template (<tool_response>, xhigh reasoning instructions, <think>\\n generation prompt)";
            uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-43'> Qwen4TurnBoundaryCheckpoints :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall capture prefix snapshots at ChatML turn boundaries preceding the trailing assistant generation prompt. */
        @NormativeRef {
            spec_name = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
            clause = "ChatML <im_start> turn boundary prefix snapshot retention across multi-turn prompts";
            uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-023-05'> StartupModelDirectory :> ServerStartup {
        doc /* The server shall resolve a model directory path to its primary GGUF shard while excluding projector sidecars. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "Directory traversal and pathname resolution";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
        }
        subject platform : TargetPlatformProfile;
    }

    requirement def <'REQ-019-25'> Qwen4TokenEmbeddingResidency :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall preserve encoded token rows when copying eligible ZFS embeddings to available host memory or retaining mapped storage. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "GGUF tensor data and quantised row layout";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-26'> Qwen4PipelinePageAdvice :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall request ordinary pages where supported for resident per-layer embeddings on two pipelined gfx1200 devices. */
        @NormativeRef {
            spec_name = "Linux madvise";
            clause = "MADV_NOHUGEPAGE";
            uri = "https://man7.org/linux/man-pages/man2/madvise.2.html";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-27'> Qwen4WeightStaging :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall preserve encoded expert weights during bounded ZFS reads by using the original mapping whenever staging fails. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "pread";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/functions/pread.html";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-28'> Qwen4WeightStripes :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall complete disjoint weight stripes with at most eight readers before publishing the destination. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "pread";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/functions/pread.html";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-29'> Qwen4HostBudget :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall budget automatic ZFS embedding residency after weight upload for both copies and a reserve of 8589934592 bytes. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "pread";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/functions/pread.html";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-019-30'> Qwen4EmbeddingReadAhead :> MultiArchitectureGGUFRequirement {
        doc /* The runner shall bound automatic ZFS embedding read-ahead with reusable storage and check host headroom before each block. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "pread";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/functions/pread.html";
        }
        subject multi_arch : MultiArchModelProfile;
    }

    requirement def <'REQ-021-04'> DFlashWeightAccess :> DFlash2BlockSpeculativeRequirement {
        doc /* The runner shall validate DFlash2 tensor layout before accessing weights. */
        @NormativeRef {
            spec_name = "DFlash2";
            clause = "validate DFlash2 tensor layout before accessing weights";
            uri = "https://huggingface.co/RadixArk";
        }
        subject dflash : DFlash2SpeculationProfile;
    }

    requirement def <'REQ-021-05'> DFlashCandidateSelection :> DFlash2BlockSpeculativeRequirement {
        doc /* The runner shall score DFlash2 candidates and retain their proposal distributions. */
        @NormativeRef {
            spec_name = "DFlash2";
            clause = "score DFlash2 candidates and retain their proposal distributions";
            uri = "https://huggingface.co/RadixArk";
        }
        subject dflash : DFlash2SpeculationProfile;
    }

    requirement def <'REQ-021-06'> DFlashProjection :> DFlash2BlockSpeculativeRequirement {
        doc /* The runner shall dispatch DFlash2 projections with compatible buffers and weights. */
        @NormativeRef {
            spec_name = "DFlash2";
            clause = "dispatch DFlash2 projections with compatible buffers and weights";
            uri = "https://huggingface.co/RadixArk";
        }
        subject dflash : DFlash2SpeculationProfile;
    }

    requirement def <'REQ-025'> EmbeddingsEndpointRequirement {
        doc /* The server shall serve OpenAI-compatible POST /v1/embeddings requests for GGUF embedding models. */
        @NormativeRef {
            spec_name = "OpenAI Embeddings API";
            clause = "POST /v1/embeddings";
            uri = "https://platform.openai.com/docs/api-reference/embeddings";
        }
        @NormativeRef {
            spec_name = "Qwen3-Embedding-0.6B";
            clause = "Last-token pooling and L2 normalisation";
            uri = "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF";
        }
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§9.3.3 POST";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-9.3.3";
        }
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (embedding_request.schema.json, embedding_response.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "GGUF v3 metadata and Q8_0 tensor layout";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        subject embeddings : EmbeddingsEndpointProfile;
    }

    requirement def <'REQ-025-01'> EmbeddingsSchemaAndTypes :> EmbeddingsEndpointRequirement {
        doc /* The types module shall define typed embedding contracts and Draft-07 JSON schemas. */
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (embedding_request.schema.json, embedding_response.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject embeddings : EmbeddingsEndpointProfile;
    }

    requirement def <'REQ-025-02'> EmbeddingsRequestValidation :> EmbeddingsEndpointRequirement {
        doc /* The request handler shall route POST /v1/embeddings and validate request inputs, dimensions, and encoding formats. */
        @NormativeRef {
            spec_name = "OpenAI Embeddings API";
            clause = "POST /v1/embeddings request parameters";
            uri = "https://platform.openai.com/docs/api-reference/embeddings/create";
        }
        subject embeddings : EmbeddingsEndpointProfile;
    }

    requirement def <'REQ-025-03'> EmbeddingsResponseSerialisation :> EmbeddingsEndpointRequirement {
        doc /* The response serialiser shall emit schema-validated float or base64 embedding lists with exact usage counts. */
        @NormativeRef {
            spec_name = "OpenAI Embeddings API";
            clause = "The embedding object and list response";
            uri = "https://platform.openai.com/docs/api-reference/embeddings/object";
        }
        subject embeddings : EmbeddingsEndpointProfile;
    }

    requirement def <'REQ-025-04'> EmbeddingsServerLifecycle :> EmbeddingsEndpointRequirement {
        doc /* The inference server shall authenticate, admit, execute, and meter embedding requests alongside chat completions. */
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§9.3.3 POST, §15.3.1 200 OK";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-9.3.3";
        }
        subject embeddings : EmbeddingsEndpointProfile;
    }

    requirement def <'REQ-025-05'> Qwen3EmbeddingRunnerExecution :> EmbeddingsEndpointRequirement {
        doc /* The Qwen3 embedding runner shall execute causal GQA layers, last-token pooling, truncation, and L2 normalisation. */
        @NormativeRef {
            spec_name = "Qwen3-Embedding-0.6B";
            clause = "Causal GQA, split-half RoPE, last-token pooling, MRL truncation, and L2 normalisation";
            uri = "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF";
        }
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "qwen3.* metadata, tokenizer.ggml.add_eos_token, and Q8_0 weights";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        subject embeddings : EmbeddingsEndpointProfile;
    }

    requirement def <'REQ-025-06'> EmbeddingsCliConfiguration :> EmbeddingsEndpointRequirement {
        doc /* The application startup shall load standalone or co-hosted Qwen3 embedding GGUF models. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "general.architecture dispatch for qwen3 embedding models";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        subject embeddings : EmbeddingsEndpointProfile;
    }

    dependency req001_standards from AcceptPostRequirement to OpenAIChatCompletionsSpec, RFC9110_HTTPSemantics, RFC9112_HTTP11, RFC8259_JSON;
    dependency req001_01_standards from AcceptPostRequestHandler to RFC9110_HTTPSemantics;
    dependency req001_02_standards from AcceptPostServerDispatch to OpenAIChatCompletionsSpec;
    dependency req001_03_standards from AcceptPostTcpTransport to RFC9112_HTTP11;

    dependency req002_standards from ResponseSchemaRequirement to OpenAIChatCompletionsSpec, RFC9110_HTTPSemantics, RFC8259_JSON, JSONSchemaDraft07;
    dependency req002_01_standards from ResponseSchemaDefinition to JSONSchemaDraft07;
    dependency req002_02_standards from ResponseSchemaSerialisation to OpenAIChatCompletionsSpec;

    dependency req003_standards from StreamSSERequirement to WHATWG_HTML_SSE, OpenAIChatCompletionsSpec, RFC9112_HTTP11, JSONSchemaDraft07;
    dependency req003_01_standards from StreamSSEChunkSerialisation to JSONSchemaDraft07;
    dependency req003_02_standards from StreamSSEWireEmission to WHATWG_HTML_SSE;
    dependency req003_03_standards from StreamSSEHeaderCommitBoundary to RFC9112_HTTP11;

    dependency req004_standards from ErrorSchemaRequirement to OpenAIChatCompletionsSpec, RFC9110_HTTPSemantics, RFC6750_BearerToken, RFC6585_HTTPStatusCodes, JSONSchemaDraft07;
    dependency req004_01_standards from ErrorSchemaTypes to RFC9110_HTTPSemantics;
    dependency req004_02_standards from ErrorSchemaRequestValidation to RFC6750_BearerToken;
    dependency req004_03_standards from ErrorSchemaContract to JSONSchemaDraft07;

    dependency req005_standards from UsageAccountingRequirement to OpenAIChatCompletionsSpec, JSONSchemaDraft07;
    dependency req005_01_standards from UsageAccountingCheckedMath to OpenAIChatCompletionsSpec;
    dependency req005_02_standards from UsageAccountingSerialisation to JSONSchemaDraft07;
    dependency req005_03_standards from UsageAccountingQwen35Runner to OpenAIChatCompletionsSpec;
    dependency req005_04_standards from UsageAccountingQwen4ExpRunner to OpenAIChatCompletionsSpec;

    dependency req006_standards from FinishReasonsRequirement to OpenAIChatCompletionsSpec, JSONSchemaDraft07;
    dependency req006_01_standards from FinishReasonsEnumMapping to OpenAIChatCompletionsSpec;
    dependency req006_02_standards from FinishReasonsRunnerEmission to JSONSchemaDraft07;

    dependency req007_standards from StdlibOnlyCpp23Requirement to ISO_IEC_14882_2024_Cpp23, POSIX_2024_Interface, SysV_AMD64_ABI;
    dependency req007_01_standards from StdlibOnlyBuildConfig to ISO_IEC_14882_2024_Cpp23;
    dependency req007_02_standards from StdlibOnlyServerTests to ISO_IEC_14882_2024_Cpp23;
    dependency req007_03_standards from StdlibOnlyCoverageTests to ISO_IEC_14882_2024_Cpp23;

    dependency req008_standards from PortableComputePlatformRequirement to POSIX_2024_Interface, Khronos_OpenCL_Spec, AMD_RDNA4_ISA, Apple_Metal_Spec;
    dependency req009_standards from PioneerModelQwen35GGUFRequirement to GGUF_v3_Spec, Qwen35_ModelSpec;
    dependency req010_standards from ReusableLibraryIsolationRequirement to ISO_IEC_25010_2023_SQuaRE, ISO_IEC_14882_2024_Cpp23;
    dependency req011_standards from ScopedLibraryFormalVerificationRequirement to IEEE_1012_2016_VV, OMG_SysML_v2_0, TLAPlus_SpecifyingSystems;

    dependency req012_standards from ClientCompatibilityEndpointsRequirement to OpenAIChatCompletionsSpec, RFC9110_HTTPSemantics, RFC6750_BearerToken, RFC8259_JSON, JSONSchemaDraft07;
    dependency req012_01_standards from ClientCompatRouting to RFC9110_HTTPSemantics;
    dependency req012_02_standards from ClientCompatStreamUsage to OpenAIChatCompletionsSpec;
    dependency req012_03_standards from ClientCompatSerialisation to JSONSchemaDraft07;

    dependency req013_standards from ToolCallingRequirement to OpenAIChatCompletionsSpec, Qwen35_ModelSpec, Qwen4_35B_A3B_Model, JSONSchemaDraft07, RFC8259_JSON;
    dependency req013_01_standards from ToolCallingParserAndTemplates to Qwen35_ModelSpec;
    dependency req013_02_standards from ToolCallingRequestValidation to OpenAIChatCompletionsSpec;
    dependency req013_03_standards from ToolCallingSerialisation to RFC8259_JSON;
    dependency req013_04_standards from ToolCallingQwen35Runner to Qwen35_ModelSpec;
    dependency req013_05_standards from ToolCallingQwen4ExpRunner to Qwen4_35B_A3B_Model;

    dependency req014_standards from BoundedAdmissionQueueRequirement to RFC6585_HTTPStatusCodes, POSIX_2024_Interface, ISO_IEC_14882_2024_Cpp23;
    dependency req014_01_standards from BoundedAdmissionQueueLogic to RFC6585_HTTPStatusCodes;
    dependency req014_02_standards from BoundedAdmissionQueueRunner to ISO_IEC_14882_2024_Cpp23;
    dependency req014_03_standards from BoundedAdmissionQueueShutdown to POSIX_2024_Interface;

    dependency req015_standards from StructuredOutputsRequirement to OpenAIChatCompletionsSpec, RFC8259_JSON, JSONSchemaDraft07;
    dependency req015_01_standards from StructuredOutputValidation to JSONSchemaDraft07;
    dependency req015_02_standards from StructuredOutputDecoding to RFC8259_JSON;
    dependency req015_03_standards from StructuredOutputCompletion to RFC8259_JSON;

    dependency req016_standards from ReasoningContentExtractionRequirement to OpenAIChatCompletionsSpec, Qwen35_ModelSpec, Qwen4_35B_A3B_Model, JSONSchemaDraft07, Qwen38_Flash_Next_GSQ_RCO_Model;
    dependency req016_01_standards from ReasoningThinkingParser to Qwen35_ModelSpec;
    dependency req016_02_standards from ReasoningSerialisation to OpenAIChatCompletionsSpec;
    dependency req016_03_standards from ReasoningServerAccumulation to JSONSchemaDraft07;
    dependency req016_04_standards from ReasoningQwen35Integration to Qwen35_ModelSpec;
    dependency req016_05_standards from ReasoningQwen4ExpIntegration to Qwen4_35B_A3B_Model;
    dependency req016_06_standards from ReasoningToolCallBoundary to Qwen38_Flash_Next_GSQ_RCO_Model, OpenAIChatCompletionsSpec;

    dependency req017_standards from HttpTransportErgonomicsRequirement to RFC9112_HTTP11, RFC9110_HTTPSemantics;
    dependency req017_01_standards from HttpTransportTcpFraming to RFC9112_HTTP11;
    dependency req017_02_standards from HttpTransportCorsHeaders to RFC9110_HTTPSemantics;

    dependency req018_standards from OperationalTelemetryRequirement to RFC9110_HTTPSemantics, RFC8259_JSON;
    dependency req018_01_standards from TelemetryDataTypes to RFC8259_JSON;
    dependency req018_02_standards from TelemetryRunnerSnapshot to RFC9110_HTTPSemantics;
    dependency req018_03_standards from TelemetryMetricsAndLogs to RFC8259_JSON;
    dependency req018_04_standards from TelemetryQwen35Timings to RFC8259_JSON;
    dependency req018_05_standards from TelemetryQwen4ExpTimings to RFC8259_JSON;
    dependency req018_06_standards from TelemetryMetricsRouting to RFC9110_HTTPSemantics;
    dependency req018_07_standards from TelemetryCliFlags to RFC8259_JSON;

    dependency req019_standards from MultiArchitectureGGUFRequirement to GGUF_v3_Spec, Qwen35_ModelSpec, Qwen4_35B_A3B_Model;
    dependency req019_01_standards from Qwen4ExpExecutionAndPrefixCache to Qwen4_35B_A3B_Model;
    dependency req019_02_standards from Qwen4ExpCliOptions to GGUF_v3_Spec;
    dependency req019_03_standards from Qwen4ExpStateAndPrefixCache to Qwen4_35B_A3B_Model;
    dependency req019_04_standards from Qwen4ExpSingleTokenForward to Qwen4_35B_A3B_Model;
    dependency req019_05_standards from Qwen4ExpBatchedPrefill to Qwen4_35B_A3B_Model;
    dependency req019_06_standards from Qwen4ExpTensorParallel to Qwen4_35B_A3B_Model;
    dependency req019_08_standards from Qwen4ExpStartupPlacement to Qwen4_35B_A3B_Model;
    dependency req019_07_standards from Qwen4ExpSamplingAndDecode to Qwen4_35B_A3B_Model;

    dependency req020_standards from DraftlessSpeculativeDecodingRequirement to SAM_Decoding_Spec, ISO_IEC_14882_2024_Cpp23, Qwen35_ModelSpec, Qwen4_35B_A3B_Model;
    dependency req020_01_standards from DraftlessSpecQwen35Runner to Qwen35_ModelSpec;
    dependency req020_02_standards from DraftlessSpecQwen4ExpRunner to Qwen4_35B_A3B_Model;
    dependency req020_03_standards from DraftlessSpecCliOptions to SAM_Decoding_Spec;

    dependency req021_standards from DFlash2BlockSpeculativeRequirement to DFlash2_Spec, GGUF_v3_Spec, Qwen4_35B_A3B_Model, ISO_IEC_14882_2024_Cpp23;
    dependency req021_01_standards from DFlash2DrafterModule to DFlash2_Spec;
    dependency req021_02_standards from DFlash2RunnerIntegration to Qwen4_35B_A3B_Model;
    dependency req021_03_standards from DFlash2CliOption to GGUF_v3_Spec;
    dependency req022_standards from ComputeBenchmark to Khronos_OpenCL_Spec;
    dependency req022_01_standards from BenchmarkOptions to Khronos_OpenCL_Spec;
    dependency req022_02_standards from BenchmarkStorage to Khronos_OpenCL_Spec;
    dependency req022_03_standards from BenchmarkTiming to Khronos_OpenCL_Spec;
    dependency req022_04_standards from BenchmarkDense to Khronos_OpenCL_Spec;
    dependency req022_05_standards from BenchmarkExperts to Khronos_OpenCL_Spec;
    dependency req022_06_standards from BenchmarkAttention to Khronos_OpenCL_Spec;
    dependency req022_07_standards from BenchmarkRecurrent to Khronos_OpenCL_Spec;
    dependency req022_08_standards from BenchmarkTransfers to Khronos_OpenCL_Spec;
    dependency req022_09_standards from BenchmarkReport to Khronos_OpenCL_Spec;
    dependency req023_standards from ServerStartup to POSIX_2024_Interface;
    dependency req023_01_standards from StartupArguments to POSIX_2024_Interface;
    dependency req023_01_standards from StartupArguments to POSIX_2024_Interface;
    dependency req023_01_standards from StartupArguments to POSIX_2024_Interface;
    dependency req023_02_standards from StartupLimits to POSIX_2024_Interface;
    dependency req023_03_standards from StartupBackends to POSIX_2024_Interface;
    dependency req023_04_standards from StartupLifecycle to POSIX_2024_Interface;
    dependency req024_standards from Qwen35Inference to Qwen35_ModelSpec;
    dependency req024_01_standards from Qwen35PrefixPacking to Qwen35_ModelSpec;
    dependency req024_02_standards from Qwen35PrefixRestore to Qwen35_ModelSpec;
    dependency req024_03_standards from Qwen35Sampling to Qwen35_ModelSpec;
    dependency req024_04_standards from Qwen35Penalties to Qwen35_ModelSpec;
    dependency req024_05_standards from Qwen35DraftVerification to Qwen35_ModelSpec;
    dependency req024_06_standards from Qwen35Prefill to Qwen35_ModelSpec;
    dependency req024_07_standards from Qwen35DecodeControl to Qwen35_ModelSpec;
    dependency req024_08_standards from Qwen35ModelInput to Qwen35_ModelSpec;
    dependency req019_09_standards from Qwen4KvTransfer to Qwen4_35B_A3B_Model;
    dependency req019_10_standards from Qwen4ExpertRouting to Qwen4_35B_A3B_Model;
    dependency req019_11_standards from Qwen4Projection to Qwen4_35B_A3B_Model;
    dependency req019_12_standards from Qwen4TokenDistribution to Qwen4_35B_A3B_Model;
    dependency req019_13_standards from Qwen4MemoryBudget to Qwen4_35B_A3B_Model;
    dependency req019_15_standards from Qwen4VocabularyProjection to Qwen4_35B_A3B_Model;
    dependency req019_16_standards from Qwen4ExpertStaging to Qwen4_35B_A3B_Model;
    dependency req019_17_standards from Qwen4PartitionWinner to Qwen4_35B_A3B_Model;
    dependency req019_18_standards from Qwen4PartitionGather to Qwen4_35B_A3B_Model;
    dependency req019_19_standards from Qwen4DecodeUpload to Khronos_OpenCL_Spec;
    dependency req019_20_standards from Qwen4PartitionCandidates to Qwen4_35B_A3B_Model;
    dependency req019_21_standards from Qwen4PenaltyHistory to Qwen4_35B_A3B_Model;
    dependency req019_22_standards from Qwen4CandidateBudget to Qwen4_35B_A3B_Model;
    dependency req019_23_standards from Qwen4VocabularyBalance to Qwen4_35B_A3B_Model;
    dependency req019_24_standards from Qwen4BoundarySubmission to Khronos_OpenCL_Spec;
    dependency req019_31_standards from Qwen4EmbeddingOverlap to Khronos_OpenCL_Spec;
    dependency req019_32_standards from Qwen4EmbeddingReuse to Qwen4_35B_A3B_Model;
    dependency req019_33_standards from Qwen4UnfusedProjections to Qwen38_Flash_Next_GSQ_RCO_Model;
    dependency req019_34_standards from Qwen4SplitRecurrentExecution to Qwen38_Flash_Next_GSQ_RCO_Model;
    dependency req019_35_standards from Qwen4SmallBlockExperts to Qwen38_Flash_Next_GSQ_RCO_Model, GGUF_v3_Spec;
    dependency req019_36_standards from Qwen4AsymmetricPciePlacement to Qwen38_Flash_Next_GSQ_RCO_Model, Khronos_OpenCL_Spec;
    dependency req019_37_standards from Qwen4TieredGroupedPrefill to Qwen38_Flash_Next_GSQ_RCO_Model, Khronos_OpenCL_Spec;
    dependency req019_38_standards from Qwen4AsyncColdExpertPrefetch to Qwen38_Flash_Next_GSQ_RCO_Model, Khronos_OpenCL_Spec;
    dependency req019_39_standards from Qwen4HalfPrecisionDenseFallback to Qwen38_Flash_Next_GSQ_RCO_Model, GGUF_v3_Spec;
    dependency req019_40_standards from Qwen4HalfPrecisionHyperCombine to Qwen38_Flash_Next_GSQ_RCO_Model, Khronos_OpenCL_Spec;
    dependency req019_41_standards from Qwen4StageZeroSpillPeerReserve to Qwen38_Flash_Next_GSQ_RCO_Model, Khronos_OpenCL_Spec;
    dependency req019_42_standards from Qwen4TemplateSelection to Qwen38_Flash_Next_GSQ_RCO_Model;
    dependency req019_43_standards from Qwen4TurnBoundaryCheckpoints to Qwen38_Flash_Next_GSQ_RCO_Model;
    dependency req023_05_standards from StartupModelDirectory to POSIX_2024_Interface, GGUF_v3_Spec;
    dependency req019_25_standards from Qwen4TokenEmbeddingResidency to GGUF_v3_Spec;
    dependency req019_26_standards from Qwen4PipelinePageAdvice to LinuxPageAdvice;
    dependency req019_27_standards from Qwen4WeightStaging to POSIX_2024_Interface, GGUF_v3_Spec;
    dependency req019_28_standards from Qwen4WeightStripes to POSIX_2024_Interface, GGUF_v3_Spec;
    dependency req019_29_standards from Qwen4HostBudget to POSIX_2024_Interface, GGUF_v3_Spec;
    dependency req019_30_standards from Qwen4EmbeddingReadAhead to POSIX_2024_Interface, GGUF_v3_Spec;
    dependency req019_14_standards from Qwen4SnapshotTransfer to Qwen4_35B_A3B_Model;
    dependency req021_04_standards from DFlashWeightAccess to DFlash2_Spec;
    dependency req021_05_standards from DFlashCandidateSelection to DFlash2_Spec;
    dependency req021_06_standards from DFlashProjection to DFlash2_Spec;
    dependency req025_standards from EmbeddingsEndpointRequirement to OpenAIEmbeddingsSpec, Qwen3Embedding_ModelSpec, RFC9110_HTTPSemantics, JSONSchemaDraft07, GGUF_v3_Spec;
    dependency req025_01_standards from EmbeddingsSchemaAndTypes to JSONSchemaDraft07;
    dependency req025_02_standards from EmbeddingsRequestValidation to OpenAIEmbeddingsSpec;
    dependency req025_03_standards from EmbeddingsResponseSerialisation to OpenAIEmbeddingsSpec;
    dependency req025_04_standards from EmbeddingsServerLifecycle to RFC9110_HTTPSemantics;
    dependency req025_05_standards from Qwen3EmbeddingRunnerExecution to Qwen3Embedding_ModelSpec, GGUF_v3_Spec;
    dependency req025_06_standards from EmbeddingsCliConfiguration to GGUF_v3_Spec;
}
