package HeraldVerification {
    private import HeraldRequirements::*;
    private import HeraldBlocks::*;

    verification def VerifyREQ001_RouteReachability {
        doc /* Discharged by TLA+ / Python BFS reachability: POST /v1/chat/completions reaches Dispatch. */
        subject server : InferenceServer;
        objective {
            verify req001 : AcceptPostRequirement;
        }
    }

    verification def VerifyREQ002_ResponseSchema {
        doc /* Discharged by TLA+ invariant REQ002_ResponseSchemaInv and fastjsonschema Draft-07 validation of chat_completion_response.schema.json. */
        subject server : InferenceServer;
        objective {
            verify req002 : ResponseSchemaRequirement;
        }
    }

    verification def VerifyREQ003_StreamSSE {
        doc /* Discharged by TLA+ REQ003_SSESyntaxInv, NoErrorAfterSSECommitInv, REQ003_StreamCommitLiveness, and SSE wire-format parser tests against chat_completion_chunk.schema.json. */
        subject server : InferenceServer;
        objective {
            verify req003 : StreamSSERequirement;
        }
    }

    verification def VerifyREQ004_ErrorSchema {
        doc /* Discharged by TLA+ invariant REQ004_ErrorSchemaInv and Draft-07 validation of api_error.schema.json across statuses 400/401/404/405/429/500. */
        subject server : InferenceServer;
        objective {
            verify req004 : ErrorSchemaRequirement;
        }
    }

    verification def VerifyREQ005_UsageAccounting {
        doc /* Discharged by TLA+ invariant REQ005_UsageAccountingInv (total_tokens = prompt_tokens + completion_tokens) and schema unit tests. */
        subject server : InferenceServer;
        objective {
            verify req005 : UsageAccountingRequirement;
        }
    }

    verification def VerifyREQ006_FinishReasons {
        doc /* Discharged by TLA+ invariant REQ006_FinishReasonInv and enum alignment tests across SysML v2, TLA+, and JSON Schemas. */
        subject server : InferenceServer;
        objective {
            verify req006 : FinishReasonsRequirement;
        }
    }
}
