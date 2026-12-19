package HeraldTypes {
    private import ScalarValues::*;

    enum def MessageRole {
        enum system;
        enum user;
        enum assistant;
        enum tool;
    }

    enum def FinishReason {
        enum stop;
        enum length;
        enum content_filter;
        enum tool_calls;
        enum function_call;
    }

    enum def HttpMethod {
        enum GET;
        enum POST;
        enum PUT;
        enum DELETE;
        enum OTHER;
    }

    enum def SSEFrameKind {
        enum chunk;
        enum final_chunk;
        enum done_marker;
    }

    attribute def TokenUsage {
        attribute prompt_tokens : Natural;
        attribute completion_tokens : Natural;
        attribute total_tokens : Natural;
    }

    item def ChatMessage {
        attribute role : MessageRole;
        attribute content : String;
    }

    item def Choice {
        attribute index : Natural;
        doc /* Maps to JSON field "message". */
        item chat_message : ChatMessage;
        attribute finish_reason : FinishReason;
    }

    item def ChoiceDelta {
        attribute index : Natural;
        attribute role : MessageRole[0..1];
        attribute content : String[0..1];
        attribute finish_reason : FinishReason[0..1];
    }

    item def ChatCompletionRequest {
        attribute model : String;
        item messages : ChatMessage[1..*];
        attribute stream : Boolean = false;
        attribute max_tokens : Positive[0..1];
        attribute temperature : Real[0..1];
        attribute top_p : Real[0..1];
        attribute stop : String[0..4];
    }

    item def ChatCompletionResponse {
        attribute id : String;
        attribute object : String = "chat.completion";
        attribute created : Natural;
        attribute model : String;
        item choices : Choice[1..*];
        attribute usage : TokenUsage;
    }

    item def ChatCompletionChunk {
        attribute id : String;
        attribute object : String = "chat.completion.chunk";
        attribute created : Natural;
        attribute model : String;
        item choices : ChoiceDelta[1..*];
    }

    item def TokenEvent {
        attribute text : String;
        attribute is_final : Boolean;
        attribute finish_reason : FinishReason[0..1];
    }

    item def SSEFrame {
        attribute kind : SSEFrameKind;
        attribute raw_payload : String;
    }

    item def APIError {
        doc /* Maps to JSON field "error.message". */
        attribute error_message : String;
        attribute error_type : String;
        attribute code : String[0..1];
        attribute http_status : Natural;
    }

    item def HttpRequest {
        attribute method : HttpMethod;
        attribute path : String;
        attribute auth_header : String[0..1];
        attribute raw_body : String;
    }

    item def HttpResponse {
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
        doc /* Host and accelerator execution target profile. */
        attribute host_arch : String;
        attribute gpu_target : String;
        attribute wavefront_size : Positive;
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
}
