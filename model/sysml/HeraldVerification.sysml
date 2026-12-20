package HeraldVerification {
    private import HeraldTypes::*;
    private import HeraldRequirements::*;
    private import HeraldBlocks::*;

    verification def VerifyREQ001_RouteReachability {
        doc /* Discharged by TLA+ / Python BFS reachability (POST /v1/chat/completions reaches Dispatch), http_tests, json_tests, and herald_tests. */
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla (1386 states), HttpResponseCommit.tla (16 states), http_tests, json_tests, herald_tests";
        }
        objective {
            verify req001 : AcceptPostRequirement;
        }
    }

    verification def VerifyREQ002_ResponseSchema {
        doc /* Discharged by TLA+ invariant REQ002_ResponseSchemaInv, fastjsonschema Draft-07 validation, json_tests, and herald_tests. */
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla REQ002_ResponseSchemaInv, test_schemas.py, json_tests, herald_tests";
        }
        objective {
            verify req002 : ResponseSchemaRequirement;
        }
    }

    verification def VerifyREQ003_StreamSSE {
        doc /* Discharged by TLA+ REQ003_SSESyntaxInv, NoErrorAfterSSECommitInv, REQ003_StreamCommitLiveness, SSEEncoder.tla, sse_tests, and herald_tests. */
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla, SSEEncoder.tla (12 states), HttpResponseCommit.tla, test_schemas.py, sse_tests, herald_tests";
        }
        objective {
            verify req003 : StreamSSERequirement;
        }
    }

    verification def VerifyREQ004_ErrorSchema {
        doc /* Discharged by TLA+ invariant REQ004_ErrorSchemaInv, Draft-07 validation across 400/401/404/405/429/500, http_tests, json_tests, and herald_tests. */
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla REQ004_ErrorSchemaInv, test_schemas.py, http_tests, json_tests, herald_tests";
        }
        objective {
            verify req004 : ErrorSchemaRequirement;
        }
    }

    verification def VerifyREQ005_UsageAccounting {
        doc /* Discharged by TLA+ invariant REQ005_UsageAccountingInv, checked makeTokenUsage(), test_schemas.py, and herald_tests. */
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla REQ005_UsageAccountingInv, test_schemas.py, herald_tests (incl. uint64 overflow rejection)";
        }
        objective {
            verify req005 : UsageAccountingRequirement;
        }
    }

    verification def VerifyREQ006_FinishReasons {
        doc /* Discharged by TLA+ invariant REQ006_FinishReasonInv, cross-artifact enum alignment tests, and herald_tests. */
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla REQ006_FinishReasonInv, test_finish_reasons_aligned_across_all_artifacts, herald_tests";
        }
        objective {
            verify req006 : FinishReasonsRequirement;
        }
    }

    verification def VerifyREQ007_StdlibOnlyCpp23 {
        doc /* Discharged by CMakeLists.txt (-std=c++23, zero third-party deps), clang-format, doxygen, and 5/5 CTest suites. */
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "CMakeLists.txt (C++23, 0 external deps), clang-format --dry-run --Werror, doxygen Doxyfile, 5/5 CTest";
        }
        objective {
            verify req007 : StdlibOnlyCpp23Requirement;
        }
    }

    verification def VerifyREQ008_PortableComputePlatform {
        doc /* Partially discharged on POSIX.1-2024 host; pluggable C++23 CPU reference, dlopen OpenCL 1.2/3.0 (gfx1200, Polaris, Kepler, Maxwell), Metal (Apple M1), and optional gfx1200 Wave32/WMMA backends pending. */
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "partial";
            :>> evidence = "POSIX.1-2024 host C++23 build and TCP/mmap verified (5/5 CTest); CPU reference, dlopen OpenCL 1.2/3.0, Metal M1, and optional gfx1200 WMMA backends pending";
        }
        objective {
            verify req008 : PortableComputePlatformRequirement;
        }
    }

    verification def VerifyREQ009_PioneerModelQwen35GGUF {
        doc /* Partially discharged by lib/gguf GGUF v3 mmap loader and Q4_K/Q6_K dequantization verified against Qwen3.5-4B-Q4_K_M.gguf; hybrid inference runtime pending. */
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "partial";
            :>> evidence = "GGUF v3 mmap loader and Q4_K/Q6_K dequantization verified against /models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf (gguf_tests, GgufLoader.tla); Qwen3.5-4B hybrid Gated DeltaNet + GQA + MTP inference runtime pending";
        }
        objective {
            verify req009 : PioneerModelQwen35GGUFRequirement;
        }
    }

    verification def VerifyREQ010_ReusableLibraryIsolation {
        doc /* Discharged by check_library_isolation() across 27 files in lib/sse, lib/json, lib/http, and lib/gguf. */
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "check_library_isolation(): 27 lib files isolated with zero back-dependencies on Herald headers";
        }
        objective {
            verify req010 : ReusableLibraryIsolationRequirement;
        }
    }

    verification def VerifyREQ011_ScopedLibraryFormalVerification {
        doc /* Discharged by check_library_formal_verification(), check_sysml_hygiene(), syster, and TLC across all 4 reusable sub-libraries. */
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "4/4 lib/*/model/ verified: SSEEncoder.tla (12 states), JsonCodec.tla (172), HttpResponseCommit.tla (16), GgufLoader.tla (57); syster 0 errors/0 warnings";
        }
        objective {
            verify req011 : ScopedLibraryFormalVerificationRequirement;
        }
    }
}
