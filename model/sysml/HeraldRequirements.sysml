package HeraldRequirements {
    private import ScalarValues::*;
    private import HeraldTypes::*;

    requirement def <'REQ-001'> AcceptPostRequirement {
        doc /* The server shall accept HTTP POST at /v1/chat/completions with a JSON body. */
        subject req : HttpRequest;
        require constraint {
            req.method == HttpMethod::POST and req.path == "/v1/chat/completions"
        }
    }

    requirement def <'REQ-002'> ResponseSchemaRequirement {
        doc /* Every non-streaming 200 response shall validate against the OpenAI ChatCompletion JSON schema. */
        subject resp : HttpResponse;
        require constraint {
            resp.status == 200 implies resp.schema_valid
        }
    }

    requirement def <'REQ-003'> StreamSSERequirement {
        doc /* When stream=true, the response shall be text/event-stream: each chunk as 'data: {json}\n\n', terminated by 'data: [DONE]\n\n'. */
        subject resp : HttpResponse;
        attribute done_emitted : Boolean;
        attribute all_frames_well_formed : Boolean;
        require constraint {
            resp.content_type == "text/event-stream" implies (all_frames_well_formed and done_emitted)
        }
    }

    requirement def <'REQ-004'> ErrorSchemaRequirement {
        doc /* Errors shall return JSON {'error': {'message': string, 'type': string, 'code': string?}} with HTTP status 400/401/404/405/429/500 as appropriate. */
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
        doc /* Non-streaming responses shall include usage{prompt_tokens, completion_tokens, total_tokens} with total = prompt + completion. */
        subject usage : TokenUsage;
        require constraint {
            usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
        }
    }

    requirement def <'REQ-006'> FinishReasonsRequirement {
        doc /* choices[].finish_reason shall be one of 'stop', 'length', 'content_filter', 'tool_calls', or 'function_call'. */
        subject choice : Choice;
        require constraint {
            choice.finish_reason == FinishReason::stop
            or choice.finish_reason == FinishReason::length
            or choice.finish_reason == FinishReason::content_filter
            or choice.finish_reason == FinishReason::tool_calls
            or choice.finish_reason == FinishReason::function_call
        }
    }

    requirement def HeraldServerContract {
        doc /* Composite OpenAI Chat Completions contract for the Herald GGUF inference server. */
        requirement req001 : AcceptPostRequirement;
        requirement req002 : ResponseSchemaRequirement;
        requirement req003 : StreamSSERequirement;
        requirement req004 : ErrorSchemaRequirement;
        requirement req005 : UsageAccountingRequirement;
        requirement req006 : FinishReasonsRequirement;
    }
}
