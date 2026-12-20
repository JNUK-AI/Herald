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

    attribute def TokenUsage {
        doc /* Token accounting record for non-streaming responses (REQ-005). */
        attribute prompt_tokens : Natural;
        attribute completion_tokens : Natural;
        attribute total_tokens : Natural;
    }

    item def ChatMessage {
        doc /* Single role-attributed message entry in a chat conversation. */
        attribute role : MessageRole;
        attribute content : String;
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
        attribute finish_reason : FinishReason[0..1];
    }

    item def ChatCompletionRequest {
        doc /* Validated request payload accepted on POST /v1/chat/completions (REQ-001). */
        attribute model : String;
        item messages : ChatMessage[1..*];
        attribute stream : Boolean = false;
        attribute max_tokens : Positive[0..1];
        attribute temperature : Real[0..1];
        attribute top_p : Real[0..1];
        attribute top_k : Positive[0..1];
        attribute presence_penalty : Real[0..1];
        attribute enable_thinking : Boolean[0..1];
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
        item choices : ChoiceDelta[1..*];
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
    }

    attribute def ModelArtifactProfile {
        doc /* Reference/pioneer GGUF model artifact characteristics. */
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

    attribute def VerificationRecord {
        doc /* Structured verification status and evidence record attached to each verification def. */
        attribute verdict : String;
        attribute evidence : String;
    }
}
