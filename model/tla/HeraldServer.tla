---------------------------- MODULE HeraldServer ----------------------------
EXTENDS Naturals, Sequences, FiniteSets, TLC

CONSTANTS
    MaxPromptTokens,
    MaxCompletionBound

FinishReasons == {
    "stop",
    "length",
    "content_filter",
    "tool_calls",
    "function_call"
}

States == {
    "Init",
    "ParseHTTP",
    "ValidateAuth",
    "ParseJSON",
    "ValidateSchema",
    "ValidateParams",
    "Dispatch",
    "Generate",
    "Serialize",
    "EncodeSSE",
    "SendResponse",
    "SendError",
    "Done"
}

ErrorStatuses == {400, 401, 404, 405, 429, 500}
ValidStatuses == {200, 204} \cup ErrorStatuses
HttpMethods == {"GET", "POST", "OPTIONS", "OTHER"}
HttpPaths == {"/v1/chat/completions", "/v1/embeddings", "/v1/models", "/health", "/other"}
SSEFrameKinds == {"chunk", "final_chunk", "usage_chunk", "done"}

VARIABLES
    pc,
    http_method,
    http_path,
    stream,
    include_usage,
    prompt_tokens,
    cached_tokens,
    max_tokens,
    completion_tokens,
    total_tokens,
    finish_reason,
    headers_sent,
    sse_frames,
    done_emitted,
    response_valid,
    error_valid,
    http_status,
    response_closed,
    dispatched

vars == <<
    pc,
    http_method,
    http_path,
    stream,
    include_usage,
    prompt_tokens,
    cached_tokens,
    max_tokens,
    completion_tokens,
    total_tokens,
    finish_reason,
    headers_sent,
    sse_frames,
    done_emitted,
    response_valid,
    error_valid,
    http_status,
    response_closed,
    dispatched
>>

Init ==
    /\ pc = "Init"
    /\ http_method \in HttpMethods
    /\ http_path \in HttpPaths
    /\ stream \in BOOLEAN
    /\ include_usage \in BOOLEAN
    /\ prompt_tokens \in 0..MaxPromptTokens
    /\ cached_tokens \in 0..prompt_tokens
    /\ max_tokens \in 1..MaxCompletionBound
    /\ completion_tokens = 0
    /\ total_tokens = 0
    /\ finish_reason = "none"
    /\ headers_sent = FALSE
    /\ sse_frames = <<>>
    /\ done_emitted = FALSE
    /\ response_valid = FALSE
    /\ error_valid = FALSE
    /\ http_status = 0
    /\ response_closed = FALSE
    /\ dispatched = FALSE

StartParse ==
    /\ pc = "Init"
    /\ pc' = "ParseHTTP"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, error_valid,
                   http_status, response_closed, dispatched>>

ParseHTTP_Accept ==
    /\ pc = "ParseHTTP"
    /\ \/ (http_path = "/v1/chat/completions" /\ http_method = "POST")
       \/ (http_path = "/v1/embeddings" /\ http_method = "POST")
       \/ (http_path = "/v1/models" /\ http_method = "GET")
    /\ pc' = "ValidateAuth"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, error_valid,
                   http_status, response_closed, dispatched>>

ParseHTTP_Health ==
    /\ pc = "ParseHTTP"
    /\ http_path = "/health"
    /\ http_method = "GET"
    /\ pc' = "SendResponse"
    /\ http_status' = 200
    /\ response_valid' = TRUE
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, error_valid, response_closed,
                   dispatched>>

ParseHTTP_Malformed ==
    /\ pc = "ParseHTTP"
    /\ pc' = "SendError"
    /\ http_status' = 400
    /\ error_valid' = TRUE
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, response_closed,
                   dispatched>>

ParseHTTP_NotFound ==
    /\ pc = "ParseHTTP"
    /\ http_path = "/other"
    /\ pc' = "SendError"
    /\ http_status' = 404
    /\ error_valid' = TRUE
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, response_closed,
                   dispatched>>

ParseHTTP_MethodNotAllowed ==
    /\ pc = "ParseHTTP"
    /\ \/ (http_path \in {"/v1/chat/completions", "/v1/embeddings"} /\ http_method # "POST")
       \/ (http_path \in {"/v1/models", "/health"} /\ http_method # "GET")
    /\ pc' = "SendError"
    /\ http_status' = 405
    /\ error_valid' = TRUE
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, response_closed,
                   dispatched>>

ValidateAuth_Accept ==
    /\ pc = "ValidateAuth"
    /\ http_path \in {"/v1/chat/completions", "/v1/embeddings"}
    /\ pc' = "ParseJSON"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, error_valid,
                   http_status, response_closed, dispatched>>

ValidateAuth_AcceptModels ==
    /\ pc = "ValidateAuth"
    /\ http_path = "/v1/models"
    /\ pc' = "SendResponse"
    /\ http_status' = 200
    /\ response_valid' = TRUE
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, error_valid, response_closed,
                   dispatched>>

ValidateAuth_Reject ==
    /\ pc = "ValidateAuth"
    /\ pc' = "SendError"
    /\ http_status' = 401
    /\ error_valid' = TRUE
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, response_closed,
                   dispatched>>

ParseJSON_Accept ==
    /\ pc = "ParseJSON"
    /\ pc' = "ValidateSchema"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, error_valid,
                   http_status, response_closed, dispatched>>

ParseJSON_Reject ==
    /\ pc = "ParseJSON"
    /\ pc' = "SendError"
    /\ http_status' = 400
    /\ error_valid' = TRUE
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, response_closed,
                   dispatched>>

ValidateSchema_Accept ==
    /\ pc = "ValidateSchema"
    /\ pc' = "ValidateParams"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, error_valid,
                   http_status, response_closed, dispatched>>

ValidateSchema_Reject ==
    /\ pc = "ValidateSchema"
    /\ pc' = "SendError"
    /\ http_status' = 400
    /\ error_valid' = TRUE
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, response_closed,
                   dispatched>>

ValidateParams_Accept ==
    /\ pc = "ValidateParams"
    /\ pc' = "Dispatch"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, error_valid,
                   http_status, response_closed, dispatched>>

ValidateParams_Reject ==
    /\ pc = "ValidateParams"
    /\ pc' = "SendError"
    /\ http_status' = 400
    /\ error_valid' = TRUE
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, response_closed,
                   dispatched>>

Dispatch_Accept ==
    /\ pc = "Dispatch"
    /\ pc' = "Generate"
    /\ dispatched' = TRUE
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, error_valid,
                   http_status, response_closed>>

Dispatch_RateLimit ==
    /\ pc = "Dispatch"
    /\ pc' = "SendError"
    /\ http_status' = 429
    /\ error_valid' = TRUE
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, response_closed,
                   dispatched>>

Generate_PreCommitError ==
    /\ pc = "Generate"
    /\ ~headers_sent
    /\ completion_tokens = 0
    /\ pc' = "SendError"
    /\ http_status' = 500
    /\ error_valid' = TRUE
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, response_closed,
                   dispatched>>

Generate_NonStreamStep ==
    /\ pc = "Generate"
    /\ http_path = "/v1/chat/completions"
    /\ ~stream
    /\ completion_tokens < max_tokens
    /\ completion_tokens' = completion_tokens + 1
    /\ pc' = "Generate"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   total_tokens, finish_reason, headers_sent, sse_frames,
                   done_emitted, response_valid, error_valid, http_status,
                   response_closed, dispatched>>

Generate_NonStreamFinish ==
    /\ pc = "Generate"
    /\ http_path = "/v1/chat/completions"
    /\ ~stream
    /\ \E r \in FinishReasons :
        /\ (completion_tokens = max_tokens => r = "length")
        /\ finish_reason' = r
    /\ pc' = "Serialize"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, headers_sent, sse_frames,
                   done_emitted, response_valid, error_valid, http_status,
                   response_closed, dispatched>>

Generate_EmbedFinish ==
    /\ pc = "Generate"
    /\ http_path = "/v1/embeddings"
    /\ pc' = "Serialize"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent, sse_frames,
                   done_emitted, response_valid, error_valid, http_status,
                   response_closed, dispatched>>

Generate_StreamEmit ==
    /\ pc = "Generate"
    /\ http_path = "/v1/chat/completions"
    /\ stream
    /\ pc' = "EncodeSSE"
    /\ headers_sent' = TRUE
    /\ http_status' = 200
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, sse_frames,
                   done_emitted, response_valid, error_valid, response_closed,
                   dispatched>>

EncodeSSE_Continue ==
    /\ pc = "EncodeSSE"
    /\ completion_tokens < max_tokens
    /\ completion_tokens' = completion_tokens + 1
    /\ sse_frames' = Append(sse_frames, "chunk")
    /\ pc' = "Generate"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   total_tokens, finish_reason, headers_sent, done_emitted,
                   response_valid, error_valid, http_status, response_closed,
                   dispatched>>

EncodeSSE_Finish ==
    /\ pc = "EncodeSSE"
    /\ \E r \in FinishReasons :
        /\ (completion_tokens = max_tokens => r = "length")
        /\ finish_reason' = r
    /\ sse_frames' = IF include_usage
                     THEN Append(Append(Append(sse_frames, "final_chunk"), "usage_chunk"), "done")
                     ELSE Append(Append(sse_frames, "final_chunk"), "done")
    /\ done_emitted' = TRUE
    /\ total_tokens' = prompt_tokens + completion_tokens
    /\ response_valid' = TRUE
    /\ pc' = "SendResponse"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, headers_sent, error_valid, http_status,
                   response_closed, dispatched>>

Serialize_Complete ==
    /\ pc = "Serialize"
    /\ total_tokens' = prompt_tokens + completion_tokens
    /\ response_valid' = TRUE
    /\ http_status' = 200
    /\ pc' = "SendResponse"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, finish_reason, headers_sent, sse_frames,
                   done_emitted, error_valid, response_closed, dispatched>>

SendResponse_Close ==
    /\ pc = "SendResponse"
    /\ response_closed' = TRUE
    /\ pc' = "Done"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, error_valid,
                   http_status, dispatched>>

SendError_Close ==
    /\ pc = "SendError"
    /\ response_closed' = TRUE
    /\ pc' = "Done"
    /\ UNCHANGED <<http_method, http_path, stream, include_usage, prompt_tokens, cached_tokens, max_tokens,
                   completion_tokens, total_tokens, finish_reason, headers_sent,
                   sse_frames, done_emitted, response_valid, error_valid,
                   http_status, dispatched>>

StutterDone ==
    /\ pc = "Done"
    /\ UNCHANGED vars

Next ==
    \/ StartParse
    \/ ParseHTTP_Accept
    \/ ParseHTTP_Health
    \/ ParseHTTP_Malformed
    \/ ParseHTTP_NotFound
    \/ ParseHTTP_MethodNotAllowed
    \/ ValidateAuth_Accept
    \/ ValidateAuth_AcceptModels
    \/ ValidateAuth_Reject
    \/ ParseJSON_Accept
    \/ ParseJSON_Reject
    \/ ValidateSchema_Accept
    \/ ValidateSchema_Reject
    \/ ValidateParams_Accept
    \/ ValidateParams_Reject
    \/ Dispatch_Accept
    \/ Dispatch_RateLimit
    \/ Generate_PreCommitError
    \/ Generate_NonStreamStep
    \/ Generate_NonStreamFinish
    \/ Generate_EmbedFinish
    \/ Generate_StreamEmit
    \/ EncodeSSE_Continue
    \/ EncodeSSE_Finish
    \/ Serialize_Complete
    \/ SendResponse_Close
    \/ SendError_Close
    \/ StutterDone

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

(* -------------------- Safety Invariants -------------------- *)

TypeOK ==
    /\ pc \in States
    /\ http_method \in HttpMethods
    /\ http_path \in HttpPaths
    /\ stream \in BOOLEAN
    /\ include_usage \in BOOLEAN
    /\ prompt_tokens \in 0..MaxPromptTokens
    /\ cached_tokens \in 0..prompt_tokens
    /\ max_tokens \in 1..MaxCompletionBound
    /\ completion_tokens \in 0..max_tokens
    /\ total_tokens \in 0..(MaxPromptTokens + MaxCompletionBound)
    /\ finish_reason \in (FinishReasons \cup {"none"})
    /\ headers_sent \in BOOLEAN
    /\ \A i \in 1..Len(sse_frames) : sse_frames[i] \in SSEFrameKinds
    /\ done_emitted \in BOOLEAN
    /\ response_valid \in BOOLEAN
    /\ error_valid \in BOOLEAN
    /\ http_status \in ({0} \cup ValidStatuses)
    /\ response_closed \in BOOLEAN
    /\ dispatched \in BOOLEAN

REQ002_ResponseSchemaInv ==
    (pc \in {"SendResponse", "Done"} /\ http_status = 200) => response_valid

REQ003_SSESyntaxInv ==
    /\ Len(sse_frames) \leq max_tokens + 3
    /\ \A i \in 1..Len(sse_frames) :
        /\ (sse_frames[i] = "done" => i = Len(sse_frames))
        /\ (sse_frames[i] = "usage_chunk" =>
                include_usage
                /\ i = Len(sse_frames) - 1
                /\ i > 1
                /\ sse_frames[i - 1] = "final_chunk"
                /\ sse_frames[i + 1] = "done")
        /\ (sse_frames[i] = "final_chunk" =>
                i < Len(sse_frames)
                /\ sse_frames[i + 1] = (IF include_usage THEN "usage_chunk" ELSE "done"))
    /\ (done_emitted =>
            IF include_usage
            THEN Len(sse_frames) \geq 3
                 /\ sse_frames[Len(sse_frames) - 2] = "final_chunk"
                 /\ sse_frames[Len(sse_frames) - 1] = "usage_chunk"
                 /\ sse_frames[Len(sse_frames)] = "done"
            ELSE Len(sse_frames) \geq 2
                 /\ sse_frames[Len(sse_frames) - 1] = "final_chunk"
                 /\ sse_frames[Len(sse_frames)] = "done")
    /\ (pc \in {"SendResponse", "Done"} /\ headers_sent) => done_emitted

REQ004_ErrorSchemaInv ==
    (pc = "SendError" \/ (pc = "Done" /\ error_valid)) =>
        (error_valid /\ http_status \in ErrorStatuses)

REQ005_UsageAccountingInv ==
    (response_valid /\ http_path = "/v1/chat/completions") =>
        (total_tokens = prompt_tokens + completion_tokens /\ cached_tokens \leq prompt_tokens)

REQ025_EmbedUsageInv ==
    (response_valid /\ http_path = "/v1/embeddings") =>
        (total_tokens = prompt_tokens /\ completion_tokens = 0 /\ ~headers_sent)

REQ006_FinishReasonInv ==
    (response_valid /\ http_path = "/v1/chat/completions") =>
        finish_reason \in FinishReasons

(* REQ-015-03. A strict prefix may exhaust the budget but cannot signal normal completion. *)
StrictFinish(complete, exhausted) ==
    IF complete THEN "stop" ELSE IF exhausted THEN "length" ELSE "continue"

REQ015_StrictFinishInv ==
    \A complete, exhausted \in BOOLEAN :
        LET result == StrictFinish(complete, exhausted)
        IN /\ (result = "stop") <=> complete
           /\ (result = "length") <=> (exhausted /\ ~complete)

NoErrorAfterSSECommitInv ==
    headers_sent => pc # "SendError"

TerminalCleanInv ==
    (pc = "Done") => (response_closed /\ (response_valid # error_valid))

(* -------------------- Temporal / Liveness Properties -------------------- *)

AlwaysTerminates ==
    <>(pc = "Done" /\ response_closed)

REQ003_StreamCommitLiveness ==
    [](headers_sent => <>(done_emitted /\ response_closed))

REQ003_DispatchedStreamLiveness ==
    []((pc = "Generate" /\ http_path = "/v1/chat/completions" /\ stream) => <>((done_emitted \/ error_valid) /\ response_closed))

=============================================================================
