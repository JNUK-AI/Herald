package HeraldBlocks {
    private import ScalarValues::*;
    private import HeraldTypes::*;
    private import HeraldRequirements::*;

    port def HttpPort {
        in item request : HttpRequest;
        out item response : HttpResponse;
    }

    port def RequestPort {
        out item chat_request : ChatCompletionRequest;
    }

    port def TokenStreamPort {
        out item token_event : TokenEvent;
    }

    port def TokenUsagePort {
        out item usage : TokenUsage;
    }

    port def ResponsePort {
        out item chat_response : ChatCompletionResponse;
    }

    port def EventStreamPort {
        out item sse_frame : SSEFrame;
    }

    port def ErrorPort {
        out item error : APIError;
    }

    part def RequestHandler {
        doc /* Responsibilities: HTTP routing, Bearer token authentication, JSON parsing, schema validation, and parameter range validation. */
        port http_in : HttpPort;
        port request_out : RequestPort;
        port error_out : ErrorPort;
    }

    part def ModelRunner {
        doc /* Wraps the GGUF model via the verified C++23 compiler toolchain / micro-kernel syscalls. Owns sampling and token usage accounting. */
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

    part def InferenceServer {
        doc /* Top-level Herald GGUF inference server composing request handling, generation, serialization, and SSE encoding. */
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

        requirement req001 : AcceptPostRequirement;
        requirement req002 : ResponseSchemaRequirement;
        requirement req003 : StreamSSERequirement;
        requirement req004 : ErrorSchemaRequirement;
        requirement req005 : UsageAccountingRequirement;
        requirement req006 : FinishReasonsRequirement;

        satisfy requirement req001 by req_handler;
        satisfy requirement req002 by serializer;
        satisfy requirement req003 by sse_encoder;
        satisfy requirement req004 by req_handler;
        satisfy requirement req005 by serializer;
        satisfy requirement req006 by model_runner;
    }
}
