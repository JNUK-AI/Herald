package HeraldBehavior {
    doc /* Behavioural request-lifecycle state machine for the Herald /v1/chat/completions endpoint. */
    private import ScalarValues::*;

    state def HandleChatCompletion {
        doc /* Request lifecycle state machine for /v1/chat/completions, covering both non-streaming and SSE streaming paths. */

        attribute http_valid : Boolean;
        attribute path_valid : Boolean;
        attribute is_health_route : Boolean;
        attribute is_models_route : Boolean;
        attribute method_valid : Boolean;
        attribute auth_valid : Boolean;
        attribute json_valid : Boolean;
        attribute schema_valid : Boolean;
        attribute params_valid : Boolean;
        attribute capacity_ok : Boolean;
        attribute stream : Boolean;
        attribute headers_sent : Boolean;
        attribute model_failed : Boolean;
        attribute completion_tokens : Natural;
        attribute max_tokens : Positive;
        attribute generation_complete : Boolean;
        attribute done_emitted : Boolean;
        attribute http_status : Natural;

        entry; then Init;

        state Init;
        state ParseHTTP;
        state ValidateAuth;
        state ParseJSON;
        state ValidateSchema;
        state ValidateParams;
        state Dispatch;
        state Generate;
        state Serialize;
        state EncodeSSE;
        state SendResponse;
        state SendError;
        state Done;

        transition start_parse
            first Init
            then ParseHTTP;

        transition http_accepted
            first ParseHTTP
            if http_valid and path_valid and method_valid and not is_health_route
            then ValidateAuth;

        transition health_ok
            first ParseHTTP
            if http_valid and is_health_route and method_valid
            then SendResponse;

        transition http_malformed
            first ParseHTTP
            if not http_valid
            then SendError;

        transition path_not_found
            first ParseHTTP
            if http_valid and not path_valid
            then SendError;

        transition method_not_allowed
            first ParseHTTP
            if http_valid and path_valid and not method_valid
            then SendError;

        transition auth_accepted
            first ValidateAuth
            if auth_valid and not is_models_route
            then ParseJSON;

        transition models_auth_accepted
            first ValidateAuth
            if auth_valid and is_models_route
            then SendResponse;

        transition auth_rejected
            first ValidateAuth
            if not auth_valid
            then SendError;

        transition json_accepted
            first ParseJSON
            if json_valid
            then ValidateSchema;

        transition json_rejected
            first ParseJSON
            if not json_valid
            then SendError;

        transition schema_accepted
            first ValidateSchema
            if schema_valid
            then ValidateParams;

        transition schema_rejected
            first ValidateSchema
            if not schema_valid
            then SendError;

        transition params_accepted
            first ValidateParams
            if params_valid
            then Dispatch;

        transition params_rejected
            first ValidateParams
            if not params_valid
            then SendError;

        transition dispatch_accepted
            first Dispatch
            if capacity_ok
            then Generate;

        transition dispatch_rate_limited
            first Dispatch
            if not capacity_ok
            then SendError;

        transition generate_precommit_error
            first Generate
            if not headers_sent and model_failed
            then SendError;

        transition generate_nonstream_step
            first Generate
            if not stream and not model_failed and completion_tokens < max_tokens and not generation_complete
            then Generate;

        transition generate_nonstream_done
            first Generate
            if not stream and not model_failed and generation_complete
            then Serialize;

        transition generate_stream_emit
            first Generate
            if stream and not model_failed
            then EncodeSSE;

        transition sse_continue
            first EncodeSSE
            if not done_emitted
            then Generate;

        transition sse_complete
            first EncodeSSE
            if done_emitted
            then SendResponse;

        transition serialize_complete
            first Serialize
            then SendResponse;

        transition response_sent
            first SendResponse
            then Done;

        transition error_sent
            first SendError
            then Done;
    }
}
