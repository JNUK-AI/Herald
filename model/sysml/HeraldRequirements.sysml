package HeraldRequirements {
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
            req.method == HttpMethod::POST and req.path == "/v1/chat/completions"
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
        doc /* Non-streaming responses shall include usage{prompt_tokens, completion_tokens, total_tokens} with total = prompt + completion. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "usage (prompt_tokens, completion_tokens, total_tokens)";
            uri = "https://platform.openai.com/docs/api-reference/chat/object";
        }
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (chat_completion_response.schema.json)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject usage : TokenUsage;
        require constraint {
            usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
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

    dependency req001_standards from AcceptPostRequirement to OpenAIChatCompletionsSpec, RFC9110_HTTPSemantics, RFC9112_HTTP11, RFC8259_JSON;
    dependency req002_standards from ResponseSchemaRequirement to OpenAIChatCompletionsSpec, RFC9110_HTTPSemantics, RFC8259_JSON, JSONSchemaDraft07;
    dependency req003_standards from StreamSSERequirement to WHATWG_HTML_SSE, OpenAIChatCompletionsSpec, RFC9112_HTTP11, JSONSchemaDraft07;
    dependency req004_standards from ErrorSchemaRequirement to OpenAIChatCompletionsSpec, RFC9110_HTTPSemantics, RFC6750_BearerToken, RFC6585_HTTPStatusCodes, JSONSchemaDraft07;
    dependency req005_standards from UsageAccountingRequirement to OpenAIChatCompletionsSpec, JSONSchemaDraft07;
    dependency req006_standards from FinishReasonsRequirement to OpenAIChatCompletionsSpec, JSONSchemaDraft07;
}
