package HeraldStandards {
    private import ScalarValues::*;

    item def NormativeSpecification {
        doc /* Metadata item describing an external normative standard or specification governing Herald requirements. */
        attribute identifier : String;
        attribute title : String;
        attribute version : String;
        attribute uri : String;
    }

    metadata def NormativeRef {
        doc /* Clause-level citation annotation applied directly to requirement definitions. */
        attribute spec_name : String;
        attribute clause : String;
        attribute uri : String;
    }

    item OpenAIChatCompletionsSpec : NormativeSpecification {
        doc /* OpenAI Chat Completions REST and SSE streaming API contract. */
        :>> identifier = "OpenAI Chat Completions API";
        :>> title = "Chat Completions API Reference";
        :>> version = "v1";
        :>> uri = "https://platform.openai.com/docs/api-reference/chat";
    }

    item RFC9110_HTTPSemantics : NormativeSpecification {
        doc /* IETF HTTP Semantics covering methods, status codes, and header semantics. */
        :>> identifier = "RFC 9110";
        :>> title = "HTTP Semantics";
        :>> version = "June 2022";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc9110";
    }

    item RFC9112_HTTP11 : NormativeSpecification {
        doc /* IETF HTTP/1.1 message syntax, framing, and response commitment rules. */
        :>> identifier = "RFC 9112";
        :>> title = "HTTP/1.1";
        :>> version = "June 2022";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc9112";
    }

    item RFC6750_BearerToken : NormativeSpecification {
        doc /* OAuth 2.0 Bearer Token Usage defining Authorization header and 401 responses. */
        :>> identifier = "RFC 6750";
        :>> title = "The OAuth 2.0 Authorization Framework: Bearer Token Usage";
        :>> version = "October 2012";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc6750";
    }

    item RFC6585_HTTPStatusCodes : NormativeSpecification {
        doc /* Additional HTTP Status Codes including 429 Too Many Requests. */
        :>> identifier = "RFC 6585";
        :>> title = "Additional HTTP Status Codes";
        :>> version = "April 2012";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc6585";
    }

    item RFC8259_JSON : NormativeSpecification {
        doc /* The JavaScript Object Notation (JSON) Data Interchange Format. */
        :>> identifier = "RFC 8259";
        :>> title = "The JavaScript Object Notation (JSON) Data Interchange Format";
        :>> version = "December 2017";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc8259";
    }

    item JSONSchemaDraft07 : NormativeSpecification {
        doc /* JSON Schema Draft-07 validation specification used for payload contracts. */
        :>> identifier = "JSON Schema Draft-07";
        :>> title = "JSON Schema Validation (draft-handrews-json-schema-01)";
        :>> version = "Draft-07";
        :>> uri = "https://json-schema.org/draft-07/json-schema-release-notes";
    }

    item WHATWG_HTML_SSE : NormativeSpecification {
        doc /* WHATWG HTML Living Standard section 9.2 defining text/event-stream framing. */
        :>> identifier = "WHATWG HTML Living Standard §9.2";
        :>> title = "Server-Sent Events";
        :>> version = "Living Standard";
        :>> uri = "https://html.spec.whatwg.org/multipage/server-sent-events.html";
    }
}
