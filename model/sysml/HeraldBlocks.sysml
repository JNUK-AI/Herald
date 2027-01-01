package HeraldBlocks {
    doc /* Structural composition, ports, flows, and requirement satisfaction bindings for Herald. */
    private import ScalarValues::*;
    private import HeraldTypes::*;
    private import HeraldRequirements::*;

    port def HttpPort {
        doc /* Bidirectional HTTP request/response port. */
        in item request : HttpRequest;
        out item response : HttpResponse;
    }

    port def RequestPort {
        doc /* Outbound parsed ChatCompletionRequest port. */
        out item chat_request : ChatCompletionRequest;
    }

    port def TokenStreamPort {
        doc /* Outbound token event stream port. */
        out item token_event : TokenEvent;
    }

    port def TokenUsagePort {
        doc /* Outbound token accounting summary port. */
        out attribute usage : TokenUsage;
    }

    port def ResponsePort {
        doc /* Outbound non-streaming ChatCompletionResponse port. */
        out item chat_response : ChatCompletionResponse;
    }

    port def EventStreamPort {
        doc /* Outbound Server-Sent Events frame stream port. */
        out item sse_frame : SSEFrame;
    }

    port def ErrorPort {
        doc /* Outbound APIError envelope port. */
        out item error : APIError;
    }

    part def RequestHandler {
        doc /* Responsibilities: HTTP routing, Bearer token authentication, JSON parsing, schema validation, and parameter range validation. */
        port http_in : HttpPort;
        port request_out : RequestPort;
        port error_out : ErrorPort;
    }

    part def ModelRunner {
        doc /* Wraps the GGUF model via the C++23 stdlib-only runtime and pluggable compute-backend HAL (CPU reference, dlopen OpenCL 1.2/3.0 for gfx1200/Polaris/Kepler/Maxwell, Metal M1, optional gfx1200 WMMA). Owns sampling and token usage accounting. */
        attribute platform : TargetPlatformProfile {
            :>> posix_standard = "POSIX.1-2024";
            :>> supports_cpu_reference = true;
            :>> supports_opencl_dlopen = true;
            :>> primary_gpu_target = "gfx1200";
            :>> supports_metal_m1 = false;
            :>> supports_x86_64_baseline = true;
            :>> supports_manufacturer_model_kernels = true;
            :>> supports_multi_gpu_offload = true;
        }
        attribute pioneer_model : ModelArtifactProfile {
            :>> gguf_version = 3;
            :>> quantization = "Q4_K_M";
            :>> reference_model_path = "/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf";
            :>> supports_gated_deltanet = true;
            :>> supports_full_gqa = true;
            :>> supports_mtp = true;
        }
        port request_in : ~RequestPort;
        port tokens_out : TokenStreamPort;
        port usage_out : TokenUsagePort;
        port error_out : ErrorPort;
    }

    part def ResponseSerializer {
        doc /* Non-streaming path: assemble full ChatCompletionResponse and enforce usage accounting invariant. */
        port result_in : ~TokenStreamPort;
        port usage_in : ~TokenUsagePort;
        port response_out : ResponsePort;
        port error_out : ErrorPort;
    }

    part def SSEEncoder {
        doc /* Streaming path: encode token deltas as SSE frames and emit the terminal [DONE] marker. */
        port tokens_in : ~TokenStreamPort;
        port events_out : EventStreamPort;
    }

    part def ModuleDagSpec {
        doc /* Declares allowed module folders and dependency edges for DAG and namespace checks. */
        attribute typesDeps : String = "";
        attribute protocolDeps : String = "types";
        attribute runnerDeps : String = "types";
        attribute serverDeps : String = "types, protocol, runner";
        attribute appDeps : String = "types, protocol, runner, server";
        attribute benchDeps : String = "";
    }

    part def TypesModule {
        doc /* Shared domain types, schema definitions, and tool calling helpers. */
    }

    part def ProtocolModule {
        doc /* HTTP request handling and non-streaming or streaming response serialisation. */
    }

    part def RunnerModule {
        doc /* Inference runners, speculative drafters, and compute backend orchestration. */
    }

    part def ServerModule {
        doc /* Asynchronous HTTP/1.1 inference server and POSIX TCP socket transport. */
    }

    part def AppModule {
        doc /* Thin executable CLI bootstrap and signal handling entry point. */
    }

    part def BenchModule {
        doc /* Standalone compute HAL microbenchmark executable module. */
    }

    part def InferenceServer {
        doc /* Top-level Herald GGUF inference server composing request handling, generation, serialisation, and SSE encoding. */
        attribute implementation : ImplementationProfile {
            :>> language_standard = "ISO/IEC 14882:2024";
            :>> third_party_dep_count = 0;
        }
        attribute reusable_libraries : LibraryIsolationProfile {
            :>> library_root = "../victorios/userspace/libs/";
            :>> allows_herald_back_dependencies = false;
        }
        attribute library_verification : LibraryVerificationProfile {
            :>> individually_formally_verified = true;
            :>> scoped_strictly_to_herald_reqs = true;
            :>> allows_unrequired_spec_surface = false;
        }
        attribute client_compatibility : ClientCompatibilityProfile {
            :>> supports_models_endpoint = true;
            :>> supports_health_endpoint = true;
            :>> supports_stream_include_usage = true;
            :>> supports_standard_request_fields = true;
        }
        attribute tool_calling : ToolCallingProfile {
            :>> supports_tool_definitions = true;
            :>> supports_tool_choice = true;
            :>> supports_qwen35_xml_tool_calls = true;
            :>> supports_streaming_tool_calls = true;
            :>> suppresses_truncated_tool_markup = true;
            :>> emits_unique_tool_call_ids = true;
        }
        attribute admission_queue : AdmissionQueueProfile {
            :>> enforces_fifo_order = true;
            :>> enforces_bounded_depth = true;
            :>> enforces_wait_timeout = true;
            :>> wakes_waiters_on_shutdown = true;
        }
        attribute structured_outputs : StructuredOutputProfile {
            :>> supports_text_format = true;
            :>> supports_json_object = true;
            :>> supports_json_schema = true;
            :>> enforces_token_level_constraints = true;
        }
        attribute reasoning_extraction : ReasoningExtractionProfile {
            :>> extracts_think_blocks = true;
            :>> emits_message_reasoning_content = true;
            :>> emits_streaming_reasoning_delta = true;
            :>> preserves_clean_content_for_tools_and_json = true;
            :>> syncs_parser_with_reasoning_effort = true;
        }
        attribute http_transport : HttpTransportErgonomicsProfile {
            :>> supports_cors_preflight = true;
            :>> supports_chunked_request_decoding = true;
            :>> supports_http11_keep_alive = true;
            :>> rejects_te_cl_smuggling = true;
        }
        attribute operational_telemetry : OperationalTelemetryProfile {
            :>> exposes_prometheus_metrics = true;
            :>> reports_admission_and_cache_stats = true;
            :>> reports_token_and_latency_counters = true;
            :>> emits_structured_json_access_logs = true;
            :>> reports_split_prefill_decode_tps = true;
            :>> prefill_tps_excludes_cached_tokens = true;
            :>> decode_tps_excludes_parser_buffering = true;
        }
        attribute multi_arch_model : MultiArchModelProfile {
            :>> supports_qwen35 = true;
            :>> supports_qwen4exp = true;
            :>> supports_sharded_gguf = true;
            :>> supports_sparse_moe = true;
            :>> supports_hyper_connections = true;
            :>> supports_ple_ngram = true;
            :>> supports_batched_prefill = true;
            :>> supports_prefix_caching = true;
            :>> supports_multi_gpu_moe_offload = true;
            :>> synchronizes_live_tokens_across_decode = true;
        }
        attribute draftless_speculation : DraftlessSpeculationProfile {
            :>> supports_sam_pld = true;
            :>> supports_ngram_simple_and_mapk = true;
            :>> preserves_exact_greedy_output = true;
            :>> enforces_zero_refeed_rollback = true;
            :>> enforces_bounded_index_memory = true;
        }
        attribute dflash2_speculation : DFlash2SpeculationProfile {
            :>> supports_dflash2_gguf = true;
            :>> supports_target_layer_tapping = true;
            :>> supports_dynamic_grouped_conv = true;
            :>> supports_low_rank_path_selector = true;
            :>> preserves_exact_greedy_output = true;
        }
        attribute embeddings_endpoint : EmbeddingsEndpointProfile {
            :>> supports_embeddings_route = true;
            :>> supports_batch_and_token_inputs = true;
            :>> supports_mrl_dimensions = true;
            :>> supports_base64_encoding = true;
            :>> supports_qwen3_embedding_gguf = true;
            :>> supports_cohosted_models = true;
        }
        part dagSpec : ModuleDagSpec;
        part types : TypesModule;
        part protocol : ProtocolModule;
        part runner : RunnerModule;
        part server : ServerModule;
        part app : AppModule;
        part bench : BenchModule;
        port http : HttpPort;

        part req_handler : RequestHandler;
        part model_runner : ModelRunner;
        part serializer : ResponseSerializer;
        part sse_encoder : SSEEncoder;

        flow of HttpRequest from http.request to req_handler.http_in.request;
        flow of ChatCompletionRequest from req_handler.request_out.chat_request to model_runner.request_in.chat_request;
        flow of TokenEvent from model_runner.tokens_out.token_event to serializer.result_in.token_event;
        flow of TokenUsage from model_runner.usage_out.usage to serializer.usage_in.usage;
        flow of TokenEvent from model_runner.tokens_out.token_event to sse_encoder.tokens_in.token_event;

        assert satisfy requirement req001 : AcceptPostRequirement by req_handler.http_in.request;
        assert satisfy requirement req002 : ResponseSchemaRequirement by http.response;
        assert satisfy requirement req003 : StreamSSERequirement by http.response;
        assert satisfy requirement req004 : ErrorSchemaRequirement by req_handler.error_out.error;
        assert satisfy requirement req005 : UsageAccountingRequirement by model_runner.usage_out.usage;
        assert satisfy requirement req006 : FinishReasonsRequirement by serializer.response_out.chat_response.choices;
        assert satisfy requirement req007 : StdlibOnlyCpp23Requirement by implementation;
        assert satisfy requirement req008 : PortableComputePlatformRequirement by model_runner.platform;
        assert satisfy requirement req009 : PioneerModelQwen35GGUFRequirement by model_runner.pioneer_model;
        assert satisfy requirement req010 : ReusableLibraryIsolationRequirement by reusable_libraries;
        assert satisfy requirement req011 : ScopedLibraryFormalVerificationRequirement by library_verification;
        assert satisfy requirement req012 : ClientCompatibilityEndpointsRequirement by client_compatibility;
        assert satisfy requirement req013 : ToolCallingRequirement by tool_calling;
        assert satisfy requirement req014 : BoundedAdmissionQueueRequirement by admission_queue;
        assert satisfy requirement req015 : StructuredOutputsRequirement by structured_outputs;
        assert satisfy requirement req015_01 : StructuredOutputValidation by structured_outputs;
        assert satisfy requirement req015_02 : StructuredOutputDecoding by structured_outputs;
        assert satisfy requirement req015_03 : StructuredOutputCompletion by structured_outputs;
        assert satisfy requirement req016 : ReasoningContentExtractionRequirement by reasoning_extraction;
        assert satisfy requirement req016_06 : ReasoningToolCallBoundary by reasoning_extraction;
        assert satisfy requirement req017 : HttpTransportErgonomicsRequirement by http_transport;
        assert satisfy requirement req018 : OperationalTelemetryRequirement by operational_telemetry;
        assert satisfy requirement req019_08 : Qwen4ExpStartupPlacement by multi_arch_model;
        assert satisfy requirement req019 : MultiArchitectureGGUFRequirement by multi_arch_model;
        assert satisfy requirement req020 : DraftlessSpeculativeDecodingRequirement by draftless_speculation;
        assert satisfy requirement req022 : ComputeBenchmark by model_runner.platform;
        assert satisfy requirement req022_01 : BenchmarkOptions by model_runner.platform;
        assert satisfy requirement req022_02 : BenchmarkStorage by model_runner.platform;
        assert satisfy requirement req022_03 : BenchmarkTiming by model_runner.platform;
        assert satisfy requirement req022_04 : BenchmarkDense by model_runner.platform;
        assert satisfy requirement req022_05 : BenchmarkExperts by model_runner.platform;
        assert satisfy requirement req022_06 : BenchmarkAttention by model_runner.platform;
        assert satisfy requirement req022_07 : BenchmarkRecurrent by model_runner.platform;
        assert satisfy requirement req022_08 : BenchmarkTransfers by model_runner.platform;
        assert satisfy requirement req022_09 : BenchmarkReport by model_runner.platform;
        assert satisfy requirement req023 : ServerStartup by model_runner.platform;
        assert satisfy requirement req023_01 : StartupArguments by model_runner.platform;
        assert satisfy requirement req023_02 : StartupLimits by model_runner.platform;
        assert satisfy requirement req023_03 : StartupBackends by model_runner.platform;
        assert satisfy requirement req023_04 : StartupLifecycle by model_runner.platform;
        assert satisfy requirement req024 : Qwen35Inference by model_runner.pioneer_model;
        assert satisfy requirement req024_01 : Qwen35PrefixPacking by model_runner.pioneer_model;
        assert satisfy requirement req024_02 : Qwen35PrefixRestore by model_runner.pioneer_model;
        assert satisfy requirement req024_03 : Qwen35Sampling by model_runner.pioneer_model;
        assert satisfy requirement req024_04 : Qwen35Penalties by model_runner.pioneer_model;
        assert satisfy requirement req024_05 : Qwen35DraftVerification by model_runner.pioneer_model;
        assert satisfy requirement req024_06 : Qwen35Prefill by model_runner.pioneer_model;
        assert satisfy requirement req024_07 : Qwen35DecodeControl by model_runner.pioneer_model;
        assert satisfy requirement req024_08 : Qwen35ModelInput by model_runner.pioneer_model;
        assert satisfy requirement req019_09 : Qwen4KvTransfer by multi_arch_model;
        assert satisfy requirement req019_10 : Qwen4ExpertRouting by multi_arch_model;
        assert satisfy requirement req019_11 : Qwen4Projection by multi_arch_model;
        assert satisfy requirement req019_12 : Qwen4TokenDistribution by multi_arch_model;
        assert satisfy requirement req019_13 : Qwen4MemoryBudget by multi_arch_model;
        assert satisfy requirement req019_14 : Qwen4SnapshotTransfer by multi_arch_model;
        assert satisfy requirement req019_15 : Qwen4VocabularyProjection by multi_arch_model;
        assert satisfy requirement req019_16 : Qwen4ExpertStaging by multi_arch_model;
        assert satisfy requirement req019_17 : Qwen4PartitionWinner by multi_arch_model;
        assert satisfy requirement req019_18 : Qwen4PartitionGather by multi_arch_model;
        assert satisfy requirement req019_19 : Qwen4DecodeUpload by multi_arch_model;
        assert satisfy requirement req019_20 : Qwen4PartitionCandidates by multi_arch_model;
        assert satisfy requirement req019_21 : Qwen4PenaltyHistory by multi_arch_model;
        assert satisfy requirement req019_22 : Qwen4CandidateBudget by multi_arch_model;
        assert satisfy requirement req019_23 : Qwen4VocabularyBalance by multi_arch_model;
        assert satisfy requirement req019_24 : Qwen4BoundarySubmission by multi_arch_model;
        assert satisfy requirement req019_31 : Qwen4EmbeddingOverlap by multi_arch_model;
        assert satisfy requirement req019_32 : Qwen4EmbeddingReuse by multi_arch_model;
        assert satisfy requirement req019_33 : Qwen4UnfusedProjections by multi_arch_model;
        assert satisfy requirement req019_34 : Qwen4SplitRecurrentExecution by multi_arch_model;
        assert satisfy requirement req019_35 : Qwen4SmallBlockExperts by multi_arch_model;
        assert satisfy requirement req019_36 : Qwen4AsymmetricPciePlacement by multi_arch_model;
        assert satisfy requirement req019_37 : Qwen4TieredGroupedPrefill by multi_arch_model;
        assert satisfy requirement req019_38 : Qwen4AsyncColdExpertPrefetch by multi_arch_model;
        assert satisfy requirement req019_39 : Qwen4HalfPrecisionDenseFallback by multi_arch_model;
        assert satisfy requirement req019_40 : Qwen4HalfPrecisionHyperCombine by multi_arch_model;
        assert satisfy requirement req019_41 : Qwen4StageZeroSpillPeerReserve by multi_arch_model;
        assert satisfy requirement req019_42 : Qwen4TemplateSelection by multi_arch_model;
        assert satisfy requirement req019_43 : Qwen4TurnBoundaryCheckpoints by multi_arch_model;
        assert satisfy requirement req023_05 : StartupModelDirectory by model_runner.platform;
        assert satisfy requirement req019_25 : Qwen4TokenEmbeddingResidency by multi_arch_model;
        assert satisfy requirement req019_26 : Qwen4PipelinePageAdvice by multi_arch_model;
        assert satisfy requirement req019_27 : Qwen4WeightStaging by multi_arch_model;
        assert satisfy requirement req019_28 : Qwen4WeightStripes by multi_arch_model;
        assert satisfy requirement req019_29 : Qwen4HostBudget by multi_arch_model;
        assert satisfy requirement req019_30 : Qwen4EmbeddingReadAhead by multi_arch_model;
        assert satisfy requirement req021_04 : DFlashWeightAccess by dflash2_speculation;
        assert satisfy requirement req021_05 : DFlashCandidateSelection by dflash2_speculation;
        assert satisfy requirement req021_06 : DFlashProjection by dflash2_speculation;
        assert satisfy requirement req021 : DFlash2BlockSpeculativeRequirement by dflash2_speculation;
        assert satisfy requirement req025 : EmbeddingsEndpointRequirement by embeddings_endpoint;
        assert satisfy requirement req025_01 : EmbeddingsSchemaAndTypes by embeddings_endpoint;
        assert satisfy requirement req025_02 : EmbeddingsRequestValidation by embeddings_endpoint;
        assert satisfy requirement req025_03 : EmbeddingsResponseSerialisation by embeddings_endpoint;
        assert satisfy requirement req025_04 : EmbeddingsServerLifecycle by embeddings_endpoint;
        assert satisfy requirement req025_05 : Qwen3EmbeddingRunnerExecution by embeddings_endpoint;
        assert satisfy requirement req025_06 : EmbeddingsCliConfiguration by embeddings_endpoint;
    }
}
