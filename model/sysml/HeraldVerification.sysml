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

    verification def VerifyREQ007_StdlibOnlyCpp23 {
        doc /* Discharged by build/link audit confirming ISO/IEC 14882:2024 C++23 + standard library exclusively with zero third-party C/C++ dependencies. */
        subject server : InferenceServer;
        objective {
            verify req007 : StdlibOnlyCpp23Requirement;
        }
    }

    verification def VerifyREQ008_TargetPlatformGfx1200 {
        doc /* Discharged by x86-64 host and AMD gfx1200 (RDNA 4 Wave32 / 16x16x16 WMMA) target build and kernel validation tests. */
        subject server : InferenceServer;
        objective {
            verify req008 : TargetPlatformGfx1200Requirement;
        }
    }

    verification def VerifyREQ009_PioneerModelQwen35GGUF {
        doc /* Discharged by GGUF v3 Q4_K_M loader and inference smoke tests against /models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf. */
        subject server : InferenceServer;
        objective {
            verify req009 : PioneerModelQwen35GGUFRequirement;
        }
    }

    verification def VerifyREQ010_ReusableLibraryIsolation {
        doc /* Discharged by check_library_isolation() in tools/check_sysml.py ensuring lib/ sub-libraries have zero back-dependencies on Herald-specific headers or sources. */
        subject server : InferenceServer;
        objective {
            verify req010 : ReusableLibraryIsolationRequirement;
        }
    }

    verification def VerifyREQ011_ScopedLibraryFormalVerification {
        doc /* Discharged by check_library_formal_verification() in tools/check_sysml.py ensuring each lib/<name>/ has its own formal model scoped strictly to declared Herald REQ-XXX requirements. */
        subject server : InferenceServer;
        objective {
            verify req011 : ScopedLibraryFormalVerificationRequirement;
        }
    }
}
