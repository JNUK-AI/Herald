package HeraldTypes {
    doc /* Core value types, enumerations, and message items for the Herald OpenAI-compatible inference server. */
    private import ScalarValues::*;

    enum def MessageRole {
        doc /* Role assigned to a chat message in OpenAI Chat Completions requests and responses. */
        enum system;
        enum user;
        enum assistant;
        enum tool;
    }

    enum def FinishReason {
        doc /* Terminal reason why generation stopped for a completion choice (REQ-006). */
        enum stop;
        enum length;
        enum content_filter;
        enum tool_calls;
        enum function_call;
    }

    enum def HttpMethod {
        doc /* HTTP request method parsed from the HTTP/1.1 request line (REQ-001). */
        enum GET;
        enum POST;
        enum PUT;
        enum DELETE;
        enum OTHER;
    }

    enum def SSEFrameKind {
        doc /* Classification of outbound Server-Sent Events frames (REQ-003). */
        enum chunk;
        enum final_chunk;
        enum done_marker;
    }

    enum def ToolChoiceMode {
        doc /* Policy controlling whether the model may or must emit tool calls (REQ-013). */
        enum none;
        enum auto;
        enum required;
        enum specific_function;
    }

    item def ToolFunctionSpec {
        doc /* Function metadata declared inside an OpenAI tool definition (REQ-013). */
        attribute name : String;
        attribute description : String[0..1];
        attribute parameters_json : String[0..1];
    }

    item def ToolDefinition {
        doc /* OpenAI tool definition passed on POST /v1/chat/completions (REQ-013). */
        attribute kind : String = "function";
        item function_spec : ToolFunctionSpec;
    }

    item def ToolCall {
        doc /* Structured tool invocation emitted by the assistant or replayed in history (REQ-013). */
        attribute id : String;
        attribute kind : String = "function";
        attribute name : String;
        attribute arguments : String;
    }

    item def ToolCallDelta {
        doc /* Incremental streaming tool call delta carried in SSE chunks (REQ-003, REQ-013). */
        attribute index : Natural;
        attribute id : String[0..1];
        attribute name : String[0..1];
        attribute arguments : String[0..1];
    }

    attribute def TokenUsage {
        doc /* Token accounting record for non-streaming and streaming responses (REQ-005). */
        attribute prompt_tokens : Natural;
        attribute completion_tokens : Natural;
        attribute total_tokens : Natural;
        attribute cached_tokens : Natural = 0;
        attribute prefill_us : Natural[0..1];
        attribute decode_us : Natural[0..1];
    }

    item def ChatMessage {
        doc /* Single role-attributed message entry in a chat conversation. */
        attribute role : MessageRole;
        attribute content : String;
        attribute reasoning_content : String[0..1];
        attribute tool_call_id : String[0..1];
        item tool_calls : ToolCall[0..*];
    }

    item def Choice {
        doc /* Single completion choice item in a non-streaming response. Maps child 'chat_message' to JSON field "message". */
        attribute index : Natural;
        doc /* Maps to JSON field "message". */
        item chat_message : ChatMessage;
        attribute finish_reason : FinishReason;
        attribute is_valid_finish_reason : Boolean;
    }

    item def ChoiceDelta {
        doc /* Incremental choice delta payload carried by an SSE streaming chunk (REQ-003). */
        attribute index : Natural;
        attribute role : MessageRole[0..1];
        attribute content : String[0..1];
        attribute reasoning_content : String[0..1];
        item tool_calls : ToolCallDelta[0..*];
        attribute finish_reason : FinishReason[0..1];
    }

    item def ChatCompletionRequest {
        doc /* Validated request payload accepted on POST /v1/chat/completions (REQ-001). */
        attribute model : String;
        item messages : ChatMessage[1..*];
        attribute stream : Boolean = false;
        attribute max_tokens : Positive[0..1];
        attribute max_completion_tokens : Positive[0..1];
        attribute seed : Integer[0..1];
        attribute n : Positive[0..1];
        attribute user : String[0..1];
        attribute stream_include_usage : Boolean = true;
        attribute temperature : Real[0..1];
        attribute top_p : Real[0..1];
        attribute min_p : Real[0..1];
        attribute top_k : Positive[0..1];
        attribute presence_penalty : Real[0..1];
        attribute repetition_penalty : Real[0..1];
        attribute enable_thinking : Boolean[0..1];
        attribute reasoning_effort : String[0..1];
        item tools : ToolDefinition[0..*];
        attribute tool_choice_mode : ToolChoiceMode[0..1];
        attribute stop : String[0..4];
    }

    item def ChatCompletionResponse {
        doc /* Non-streaming HTTP 200 Chat Completions response object (REQ-002). */
        attribute id : String;
        attribute object : String = "chat.completion";
        attribute created : Natural;
        attribute model : String;
        item choices : Choice[1..*];
        attribute usage : TokenUsage;
    }

    item def ChatCompletionChunk {
        doc /* Streaming Chat Completions chunk object carried inside SSE data frames (REQ-003). */
        attribute id : String;
        attribute object : String = "chat.completion.chunk";
        attribute created : Natural;
        attribute model : String;
        item choices : ChoiceDelta[0..*];
        attribute usage : TokenUsage[0..1];
    }

    item def TokenEvent {
        doc /* Internal token event emitted by ModelRunner to serializers and SSEEncoder. */
        attribute text : String;
        attribute is_final : Boolean;
        attribute finish_reason : FinishReason[0..1];
    }

    item def SSEFrame {
        doc /* Internal representation of an encoded outbound SSE frame (REQ-003). */
        attribute kind : SSEFrameKind;
        attribute raw_payload : String;
    }

    item def APIError {
        doc /* OpenAI-compatible error envelope mapped to HTTP 400/401/404/405/429/500 (REQ-004). Maps child 'error_message' to JSON field "error.message". */
        attribute error_message : String;
        attribute error_type : String;
        attribute code : String[0..1];
        attribute http_status : Natural;
    }

    item def HttpRequest {
        doc /* Parsed inbound HTTP/1.1 request passed to RequestHandler (REQ-001). */
        attribute method : HttpMethod;
        attribute is_post : Boolean;
        attribute path : String;
        attribute auth_header : String[0..1];
        attribute raw_body : String;
    }

    item def HttpResponse {
        doc /* Outbound HTTP/1.1 response carrying status, media type, body, and schema flag. */
        attribute status : Natural;
        attribute content_type : String;
        attribute raw_body : String;
        attribute schema_valid : Boolean;
    }

    attribute def ImplementationProfile {
        doc /* Language standard and external dependency budget for the Herald implementation. */
        attribute language_standard : String;
        attribute third_party_dep_count : Natural;
    }

    attribute def TargetPlatformProfile {
        doc /* Portable POSIX.1-2024 host and pluggable compute-backend target profile (REQ-008). */
        attribute posix_standard : String;
        attribute supports_cpu_reference : Boolean;
        attribute supports_opencl_dlopen : Boolean;
        attribute primary_gpu_target : String;
        attribute supports_metal_m1 : Boolean;
        attribute supports_x86_64_baseline : Boolean;
        attribute supports_manufacturer_model_kernels : Boolean;
        attribute supports_multi_gpu_offload : Boolean;
    }

    attribute def ModelArtifactProfile {
        doc /* Reference/pioneer GGUF model artefact characteristics. */
        attribute gguf_version : Positive;
        attribute quantization : String;
        attribute reference_model_path : String;
        attribute supports_gated_deltanet : Boolean;
        attribute supports_full_gqa : Boolean;
        attribute supports_mtp : Boolean;
    }

    attribute def LibraryIsolationProfile {
        doc /* Modularity and dependency-direction boundary for reusable sub-libraries. */
        attribute library_root : String;
        attribute allows_herald_back_dependencies : Boolean;
    }

    attribute def LibraryVerificationProfile {
        doc /* Per-library formal verification scope bounded strictly to Herald requirements. */
        attribute individually_formally_verified : Boolean;
        attribute scoped_strictly_to_herald_reqs : Boolean;
        attribute allows_unrequired_spec_surface : Boolean;
    }

    item def ModelCard {
        doc /* Single model descriptor entry returned by GET /v1/models (REQ-012). */
        attribute id : String;
        attribute object : String = "model";
        attribute created : Natural;
        attribute owned_by : String;
    }

    item def ModelsListResponse {
        doc /* OpenAI-compatible GET /v1/models list response payload (REQ-012). */
        attribute object : String = "list";
        item data : ModelCard[1..*];
    }

    item def HealthResponse {
        doc /* Unauthenticated liveness response payload for GET /health (REQ-012). */
        attribute status : String = "ok";
    }

    attribute def ClientCompatibilityProfile {
        doc /* OpenAI drop-in client compatibility feature profile (REQ-012). */
        attribute supports_models_endpoint : Boolean;
        attribute supports_health_endpoint : Boolean;
        attribute supports_stream_include_usage : Boolean;
        attribute supports_standard_request_fields : Boolean;
    }

    attribute def ToolCallingProfile {
        doc /* Native OpenAI tool calling and Qwen3.5/Qwen4 XML parsing profile (REQ-013). */
        attribute supports_tool_definitions : Boolean;
        attribute supports_tool_choice : Boolean;
        attribute supports_qwen35_xml_tool_calls : Boolean;
        attribute supports_streaming_tool_calls : Boolean;
        attribute suppresses_truncated_tool_markup : Boolean;
        attribute emits_unique_tool_call_ids : Boolean;
    }

    attribute def AdmissionQueueProfile {
        doc /* Bounded FIFO request admission queue and shutdown-wakeup profile (REQ-014). */
        attribute enforces_fifo_order : Boolean;
        attribute enforces_bounded_depth : Boolean;
        attribute enforces_wait_timeout : Boolean;
        attribute wakes_waiters_on_shutdown : Boolean;
    }

    attribute def StructuredOutputProfile {
        doc /* OpenAI response_format structured output and token-level constrained decoding profile (REQ-015). */
        attribute supports_text_format : Boolean;
        attribute supports_json_object : Boolean;
        attribute supports_json_schema : Boolean;
        attribute enforces_token_level_constraints : Boolean;
    }

    attribute def ReasoningExtractionProfile {
        doc /* Structured reasoning_content extraction profile for Qwen3.5/Qwen4 thinking mode (REQ-016). */
        attribute extracts_think_blocks : Boolean;
        attribute emits_message_reasoning_content : Boolean;
        attribute emits_streaming_reasoning_delta : Boolean;
        attribute preserves_clean_content_for_tools_and_json : Boolean;
        attribute syncs_parser_with_reasoning_effort : Boolean;
    }

    attribute def HttpTransportErgonomicsProfile {
        doc /* Browser and proxy HTTP/1.1 ergonomics profile covering CORS, chunked decoding, and keep-alive (REQ-017). */
        attribute supports_cors_preflight : Boolean;
        attribute supports_chunked_request_decoding : Boolean;
        attribute supports_http11_keep_alive : Boolean;
        attribute rejects_te_cl_smuggling : Boolean;
    }

    attribute def OperationalTelemetryProfile {
        doc /* Prometheus text exposition metrics and structured JSON access logging profile (REQ-018). */
        attribute exposes_prometheus_metrics : Boolean;
        attribute reports_admission_and_cache_stats : Boolean;
        attribute reports_token_and_latency_counters : Boolean;
        attribute emits_structured_json_access_logs : Boolean;
        attribute reports_split_prefill_decode_tps : Boolean;
        attribute prefill_tps_excludes_cached_tokens : Boolean;
        attribute decode_tps_excludes_parser_buffering : Boolean;
    }

    attribute def MultiArchModelProfile {
        doc /* Multi-architecture sharded GGUF v3 model support profile covering qwen35 and qwen4exp (REQ-019). */
        attribute supports_qwen35 : Boolean;
        attribute supports_qwen4exp : Boolean;
        attribute supports_sharded_gguf : Boolean;
        attribute supports_sparse_moe : Boolean;
        attribute supports_hyper_connections : Boolean;
        attribute supports_ple_ngram : Boolean;
        attribute supports_batched_prefill : Boolean;
        attribute supports_prefix_caching : Boolean;
        attribute supports_multi_gpu_moe_offload : Boolean;
        attribute synchronizes_live_tokens_across_decode : Boolean;
    }

    attribute def DraftlessSpeculationProfile {
        doc /* Draftless SAM/PLD and n-gram speculative decoding guarantees profile (REQ-020). */
        attribute supports_sam_pld : Boolean;
        attribute supports_ngram_simple_and_mapk : Boolean;
        attribute preserves_exact_greedy_output : Boolean;
        attribute enforces_zero_refeed_rollback : Boolean;
        attribute enforces_bounded_index_memory : Boolean;
    }

    attribute def DFlash2SpeculationProfile {
        doc /* DFlash2 parallel block-diffusion speculative decoding guarantees profile (REQ-021). */
        attribute supports_dflash2_gguf : Boolean;
        attribute supports_target_layer_tapping : Boolean;
        attribute supports_dynamic_grouped_conv : Boolean;
        attribute supports_low_rank_path_selector : Boolean;
        attribute preserves_exact_greedy_output : Boolean;
    }

    attribute def VerificationRecord {
        doc /* Structured verification status and evidence record attached to each verification def. */
        attribute verdict : String;
        attribute evidence : String;
    }

    enum def EmbeddingEncodingFormat {
        doc /* Output encoding format requested on POST /v1/embeddings (REQ-025). */
        enum float_array;
        enum base64;
    }

    attribute def EmbeddingUsage {
        doc /* Token accounting record returned on POST /v1/embeddings responses (REQ-025). */
        attribute prompt_tokens : Natural;
        attribute total_tokens : Natural;
    }

    item def EmbeddingRequest {
        doc /* Validated request payload accepted on POST /v1/embeddings (REQ-025). */
        attribute model : String;
        attribute encoding_format : EmbeddingEncodingFormat[0..1];
        attribute dimensions : Positive[0..1];
        attribute user : String[0..1];
    }

    item def EmbeddingDatum {
        doc /* Single indexed embedding vector entry inside an EmbeddingResponse (REQ-025). */
        attribute object : String = "embedding";
        attribute index : Natural;
    }

    item def EmbeddingResponse {
        doc /* OpenAI-compatible HTTP 200 POST /v1/embeddings response payload (REQ-025). */
        attribute object : String = "list";
        item data : EmbeddingDatum[1..*];
        attribute model : String;
        attribute usage : EmbeddingUsage;
    }

    attribute def EmbeddingsEndpointProfile {
        doc /* OpenAI-compatible POST /v1/embeddings and Qwen3-Embedding GGUF support profile (REQ-025). */
        attribute supports_embeddings_route : Boolean;
        attribute supports_batch_and_token_inputs : Boolean;
        attribute supports_mrl_dimensions : Boolean;
        attribute supports_base64_encoding : Boolean;
        attribute supports_qwen3_embedding_gguf : Boolean;
        attribute supports_cohosted_models : Boolean;
    }
}
