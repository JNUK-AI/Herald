package HeraldVerification {
    doc /* Verification objectives and machine-readable parent and leaf traces for REQ-001..REQ-021. */
    private import HeraldTypes::*;
    private import HeraldRequirements::*;
    private import HeraldBlocks::*;
    private import HeraldStandards::*;

    verification def VerifyREQ001_RouteReachability {
        doc /* Discharged by TLA+ / Python BFS reachability, http_tests, json_tests, and herald_tests. */
        @VerificationTrace {
            requirementId = "REQ-001";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/RequestHandler.hpp, src/herald/protocol/RequestHandler.cpp, include/herald/server/InferenceServer.hpp, src/herald/server/InferenceServer.cpp, include/herald/server/TcpServer.hpp, src/herald/server/TcpServer.cpp, src/herald/protocol/RequestRouting.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, system, fuzz";
            testTargets = "unit_ctest, sys_e2e, fuzz_request";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla (1386 states), HttpResponseCommit.tla (16 states), http_tests, json_tests, herald_tests (split-packet and >64 kB loopback TCP)";
        }
        objective {
            verify req001 : AcceptPostRequirement;
        }
    }

    verification def VerifyREQ001_01_RequestHandler {
        doc /* Leaf trace for POST /v1/chat/completions routing and JSON parsing. */
        @VerificationTrace {
            requirementId = "REQ-001-01";
            parentRequirementId = "REQ-001";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/RequestHandler.hpp, src/herald/protocol/RequestHandler.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, fuzz";
            testTargets = "unit_ctest, fuzz_request";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ001_02_ServerDispatch {
        doc /* Leaf trace for inference server chat completion request dispatch. */
        @VerificationTrace {
            requirementId = "REQ-001-02";
            parentRequirementId = "REQ-001";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/server/InferenceServer.hpp, src/herald/server/InferenceServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, system";
            testTargets = "unit_ctest, sys_e2e";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ001_03_TcpTransport {
        doc /* Leaf trace for bounded HTTP/1.1 POST request framing. */
        @VerificationTrace {
            requirementId = "REQ-001-03";
            parentRequirementId = "REQ-001";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/server/TcpServer.hpp, src/herald/server/TcpServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "system, security";
            testTargets = "sys_e2e, sec_static";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ002_ResponseSchema {
        doc /* Discharged by TLA+ invariant REQ002_ResponseSchemaInv, Draft-07 validation, and herald_tests. */
        @VerificationTrace {
            requirementId = "REQ-002";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Schemas.hpp, src/herald/types/Schemas.cpp, include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "tools/tests/test_schemas.py";
            testCategories = "unit, integration";
            testTargets = "unit_ctest, int_schemas";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla REQ002_ResponseSchemaInv, test_schemas.py, json_tests, herald_tests";
        }
        objective {
            verify req002 : ResponseSchemaRequirement;
        }
    }

    verification def VerifyREQ002_01_SchemaDefinition {
        doc /* Leaf trace for ChatCompletion Draft-07 schema definitions. */
        @VerificationTrace {
            requirementId = "REQ-002-01";
            parentRequirementId = "REQ-002";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Schemas.hpp, src/herald/types/Schemas.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "tools/tests/test_schemas.py";
            testCategories = "integration";
            testTargets = "int_schemas";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ002_02_SchemaSerialisation {
        doc /* Leaf trace for non-streaming ChatCompletion schema validation and serialisation. */
        @VerificationTrace {
            requirementId = "REQ-002-02";
            parentRequirementId = "REQ-002";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, integration";
            testTargets = "unit_ctest, int_schemas";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ003_StreamSSE {
        doc /* Discharged by TLA+ SSE invariants, incremental streaming, sse_tests, and herald_tests. */
        @VerificationTrace {
            requirementId = "REQ-003";
            subsystem = "sse";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp, include/herald/server/InferenceServer.hpp, src/herald/server/InferenceServer.cpp, include/herald/server/TcpServer.hpp, src/herald/server/TcpServer.cpp, src/herald/server/ResponseStream.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, system, resilience";
            testTargets = "unit_ctest, sys_e2e, resilience_tla_bfs";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla, SSEEncoder.tla (12 states), HttpResponseCommit.tla, incremental streaming, test_schemas.py, sse_tests, herald_tests";
        }
        objective {
            verify req003 : StreamSSERequirement;
        }
    }

    verification def VerifyREQ003_01_SSEChunkSerialisation {
        doc /* Leaf trace for SSE chunk schema validation and serialisation. */
        @VerificationTrace {
            requirementId = "REQ-003-01";
            parentRequirementId = "REQ-003";
            subsystem = "sse";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, integration";
            testTargets = "unit_ctest, int_schemas";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ003_02_SSEWireEmission {
        doc /* Leaf trace for incremental SSE wire frame emission and DONE marker. */
        @VerificationTrace {
            requirementId = "REQ-003-02";
            parentRequirementId = "REQ-003";
            subsystem = "sse";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/server/InferenceServer.hpp, src/herald/server/InferenceServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, system";
            testTargets = "unit_ctest, sys_e2e";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ003_03_SSEHeaderCommitBoundary {
        doc /* Leaf trace for disconnect-safe SSE header commit boundary. */
        @VerificationTrace {
            requirementId = "REQ-003-03";
            parentRequirementId = "REQ-003";
            subsystem = "sse";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/server/TcpServer.hpp, src/herald/server/TcpServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "system, resilience";
            testTargets = "sys_e2e, resilience_tla_bfs";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ004_ErrorSchema {
        doc /* Discharged by TLA+ invariant REQ004_ErrorSchemaInv and Draft-07 validation across error statuses. */
        @VerificationTrace {
            requirementId = "REQ-004";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Types.hpp, src/herald/types/Types.cpp, include/herald/protocol/RequestHandler.hpp, src/herald/protocol/RequestHandler.cpp, include/herald/types/Schemas.hpp, src/herald/types/Schemas.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, integration, coverage, fuzz";
            testTargets = "unit_ctest, int_schemas, cov_cpp, fuzz_request";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla REQ004_ErrorSchemaInv, test_schemas.py, http_tests, json_tests, herald_tests";
        }
        objective {
            verify req004 : ErrorSchemaRequirement;
        }
    }

    verification def VerifyREQ004_01_ErrorTypes {
        doc /* Leaf trace for APIError record construction and status mapping. */
        @VerificationTrace {
            requirementId = "REQ-004-01";
            parentRequirementId = "REQ-004";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Types.hpp, src/herald/types/Types.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/TypesCoverageTest.cpp";
            testCategories = "unit, coverage";
            testTargets = "unit_ctest, cov_cpp";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ004_02_ErrorValidation {
        doc /* Leaf trace for HTTP, Bearer auth, JSON, and parameter error generation. */
        @VerificationTrace {
            requirementId = "REQ-004-02";
            parentRequirementId = "REQ-004";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/RequestHandler.hpp, src/herald/protocol/RequestHandler.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, fuzz, security";
            testTargets = "unit_ctest, fuzz_request, sec_static";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ004_03_ErrorContract {
        doc /* Leaf trace for APIError Draft-07 schema contract. */
        @VerificationTrace {
            requirementId = "REQ-004-03";
            parentRequirementId = "REQ-004";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Schemas.hpp, src/herald/types/Schemas.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "tools/tests/test_schemas.py";
            testCategories = "integration";
            testTargets = "int_schemas";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ005_UsageAccounting {
        doc /* Discharged by TLA+ REQ005_UsageAccountingInv, checked makeTokenUsage(), and herald_tests. */
        @VerificationTrace {
            requirementId = "REQ-005";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Types.hpp, src/herald/types/Types.cpp, include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp, src/herald/runner/Qwen35Runner.cpp, src/herald/runner/Qwen4ExpRunner.cpp, src/herald/runner/Qwen4ExpDecode.cpp, include/herald/runner/Qwen35State.hpp, src/herald/runner/Qwen35Decode.cpp, src/herald/runner/Qwen35Sampling.cpp, src/herald/runner/Qwen35Forward.cpp, src/herald/runner/Qwen35DecodeUtils.hpp, src/herald/runner/Qwen35Quantisation.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, coverage, integration";
            testTargets = "unit_ctest, cov_cpp, int_schemas";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla REQ005_UsageAccountingInv, test_schemas.py, TypesCoverageTest, herald_tests";
        }
        objective {
            verify req005 : UsageAccountingRequirement;
        }
    }

    verification def VerifyREQ005_01_UsageCheckedMath {
        doc /* Leaf trace for overflow-safe makeTokenUsage() accounting. */
        @VerificationTrace {
            requirementId = "REQ-005-01";
            parentRequirementId = "REQ-005";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Types.hpp, src/herald/types/Types.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/TypesCoverageTest.cpp";
            testCategories = "unit, coverage";
            testTargets = "unit_ctest, cov_cpp";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ005_02_UsageSerialisation {
        doc /* Leaf trace for usage invariant checks inside ResponseSerializer. */
        @VerificationTrace {
            requirementId = "REQ-005-02";
            parentRequirementId = "REQ-005";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, integration";
            testTargets = "unit_ctest, int_schemas";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ005_03_UsageQwen35Runner {
        doc /* Leaf trace for Qwen3.5 token usage reporting. */
        @VerificationTrace {
            requirementId = "REQ-005-03";
            parentRequirementId = "REQ-005";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Runner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ005_04_UsageQwen4ExpRunner {
        doc /* Leaf trace for Qwen4Exp token usage reporting. */
        @VerificationTrace {
            requirementId = "REQ-005-04";
            parentRequirementId = "REQ-005";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpDecode.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ006_FinishReasons {
        doc /* Discharged by TLA+ invariant REQ006_FinishReasonInv and cross-artefact enum alignment tests. */
        @VerificationTrace {
            requirementId = "REQ-006";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Types.hpp, src/herald/types/Types.cpp, include/herald/runner/ModelRunner.hpp, src/herald/runner/ModelRunner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "tools/tests/test_model_traceability.py";
            testCategories = "unit, coverage";
            testTargets = "unit_pytest, cov_cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla REQ006_FinishReasonInv, cross-artefact enum alignment test, herald_tests";
        }
        objective {
            verify req006 : FinishReasonsRequirement;
        }
    }

    verification def VerifyREQ006_01_FinishReasonEnum {
        doc /* Leaf trace for FinishReason enum string mapping. */
        @VerificationTrace {
            requirementId = "REQ-006-01";
            parentRequirementId = "REQ-006";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Types.hpp, src/herald/types/Types.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/TypesCoverageTest.cpp";
            testCategories = "unit, coverage";
            testTargets = "unit_ctest, cov_cpp";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ006_02_FinishReasonRunner {
        doc /* Leaf trace for ModelRunner finish reason reporting interface. */
        @VerificationTrace {
            requirementId = "REQ-006-02";
            parentRequirementId = "REQ-006";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/ModelRunner.hpp, src/herald/runner/ModelRunner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "tools/tests/test_model_traceability.py";
            testCategories = "unit";
            testTargets = "unit_pytest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ007_StdlibOnlyCpp23 {
        doc /* Discharged by CMakeLists.txt, strict clang-format, strict Doxygen, and CTest suites. */
        @VerificationTrace {
            requirementId = "REQ-007";
            subsystem = "core";
            status = "verified";
            targetPhase = "Phase 1";
            component = "CMakeLists.txt, src/tests/HeraldServerTest.cpp, src/tests/TypesCoverageTest.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/BuildClosure.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, coverage, smoke, performance";
            testTargets = "unit_ctest, cov_cpp, smoke_cli, perf_budget";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "CMakeLists.txt (C++23, zero external deps), clang-format, doxygen, CTest suites";
        }
        objective {
            verify req007 : StdlibOnlyCpp23Requirement;
        }
    }

    verification def VerifyREQ007_01_BuildConfig {
        doc /* Leaf trace for C++23 stdlib-only CMake build configuration. */
        @VerificationTrace {
            requirementId = "REQ-007-01";
            parentRequirementId = "REQ-007";
            subsystem = "core";
            status = "verified";
            targetPhase = "Phase 1";
            component = "CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/BuildClosure.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "smoke, security";
            testTargets = "smoke_cli, sec_static";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ007_02_ServerTests {
        doc /* Leaf trace for stdlib-only HeraldServerTest runtime suite. */
        @VerificationTrace {
            requirementId = "REQ-007-02";
            parentRequirementId = "REQ-007";
            subsystem = "core";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/tests/HeraldServerTest.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/BuildClosure.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, system, performance";
            testTargets = "unit_ctest, sys_e2e, perf_budget";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ007_03_CoverageTests {
        doc /* Leaf trace for stdlib-only TypesCoverageTest suite. */
        @VerificationTrace {
            requirementId = "REQ-007-03";
            parentRequirementId = "REQ-007";
            subsystem = "core";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/tests/TypesCoverageTest.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/BuildClosure.tla";
            runtimeTest = "src/tests/TypesCoverageTest.cpp";
            testCategories = "coverage";
            testTargets = "cov_cpp";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ008_PortableComputePlatform {
        doc /* Partially discharged: POSIX.1-2024 CPU and OpenCL backends verified; Apple Metal pending. */
        @VerificationTrace {
            requirementId = "REQ-008";
            subsystem = "compute";
            status = "planned";
            targetPhase = "Phase 2";
            component = "CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "partial";
            :>> evidence = "POSIX.1-2024 host, compute and opencl backends verified on live AMD gfx1200; Apple Metal (M1) pending";
        }
        objective {
            verify req008 : PortableComputePlatformRequirement;
        }
    }

    verification def VerifyREQ009_PioneerModelQwen35GGUF {
        doc /* Discharged by gguf, tokeniser, and Qwen35ModelRunner verification on Qwen3.5-4B-Q4_K_M.gguf. */
        @VerificationTrace {
            requirementId = "REQ-009";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/Qwen35Runner.hpp, src/herald/runner/Qwen35Runner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, system";
            testTargets = "unit_ctest, sys_e2e";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "GgufLoader.tla, BpeTokenizer.tla, and Qwen35ModelRunner verified against Qwen3.5-4B-Q4_K_M.gguf";
        }
        objective {
            verify req009 : PioneerModelQwen35GGUFRequirement;
        }
    }

    verification def VerifyREQ010_ReusableLibraryIsolation {
        doc /* Discharged by check_library_isolation across all eight reusable sub-libraries. */
        @VerificationTrace {
            requirementId = "REQ-010";
            subsystem = "architecture";
            status = "verified";
            targetPhase = "Phase 1";
            component = "CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/BuildClosure.tla";
            runtimeTest = "tools/tests/test_model_traceability.py";
            testCategories = "unit, security";
            testTargets = "unit_pytest, sec_static";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "check_library_isolation verified zero Herald back-dependencies across sse, json, http, gguf, compute, opencl, speculative, and tokeniser libraries";
        }
        objective {
            verify req010 : ReusableLibraryIsolationRequirement;
        }
    }

    verification def VerifyREQ011_ScopedLibraryFormalVerification {
        doc /* Discharged by syster, hygiene checks, and TLC across all eight reusable sub-libraries. */
        @VerificationTrace {
            requirementId = "REQ-011";
            subsystem = "verification";
            status = "verified";
            targetPhase = "Phase 1";
            component = "CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "tools/tests/test_model_traceability.py";
            testCategories = "unit, resilience";
            testTargets = "unit_pytest, resilience_tla_bfs";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "8/8 reusable library models verified with SysML v2 and TLC";
        }
        objective {
            verify req011 : ScopedLibraryFormalVerificationRequirement;
        }
    }

    verification def VerifyREQ012_ClientCompatibilityEndpoints {
        doc /* Discharged by HeraldServer.tla, test_schemas.py, and testClientCompatibilityEndpoints. */
        @VerificationTrace {
            requirementId = "REQ-012";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/RequestHandler.hpp, src/herald/protocol/RequestHandler.cpp, include/herald/server/InferenceServer.hpp, src/herald/server/InferenceServer.cpp, include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, integration, system";
            testTargets = "unit_ctest, int_schemas, sys_e2e";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "GET /health, GET /v1/models, stream_options.include_usage, and standard request fields verified";
        }
        objective {
            verify req012 : ClientCompatibilityEndpointsRequirement;
        }
    }

    verification def VerifyREQ012_01_CompatRouting {
        doc /* Leaf trace for GET /v1/models and GET /health routing. */
        @VerificationTrace {
            requirementId = "REQ-012-01";
            parentRequirementId = "REQ-012";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/RequestHandler.hpp, src/herald/protocol/RequestHandler.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, fuzz";
            testTargets = "unit_ctest, fuzz_request";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ012_02_CompatStreamUsage {
        doc /* Leaf trace for stream_options.include_usage and compatibility dispatch. */
        @VerificationTrace {
            requirementId = "REQ-012-02";
            parentRequirementId = "REQ-012";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/server/InferenceServer.hpp, src/herald/server/InferenceServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, system";
            testTargets = "unit_ctest, sys_e2e";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ012_03_CompatSerialisation {
        doc /* Leaf trace for models list and health response serialisation. */
        @VerificationTrace {
            requirementId = "REQ-012-03";
            parentRequirementId = "REQ-012";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "tools/tests/test_schemas.py";
            testCategories = "integration";
            testTargets = "int_schemas";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ013_ToolCalling {
        doc /* Discharged by ToolCallParser.tla, test_schemas.py, herald_tests, and live multi-turn tests. */
        @VerificationTrace {
            requirementId = "REQ-013";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/ToolCalling.hpp, src/herald/types/ToolCalling.cpp, include/herald/protocol/RequestHandler.hpp, src/herald/protocol/RequestHandler.cpp, include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp, src/herald/runner/Qwen35Runner.cpp, src/herald/runner/Qwen4ExpRunner.cpp, src/herald/runner/Qwen4ExpDecode.cpp, src/herald/types/ChatTemplates.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/ToolCallParser.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, integration, fuzz";
            testTargets = "unit_ctest, int_schemas, fuzz_request";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "ToolCallParser.tla, XML tool prompt formatting, streaming tool call recovery, and whitespace preservation verified";
        }
        objective {
            verify req013 : ToolCallingRequirement;
        }
    }

    verification def VerifyREQ013_01_ToolParser {
        doc /* Leaf trace for XML prompt formatting and StreamingToolCallParser. */
        @VerificationTrace {
            requirementId = "REQ-013-01";
            parentRequirementId = "REQ-013";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/ToolCalling.hpp, src/herald/types/ToolCalling.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/ToolCallParser.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, fuzz";
            testTargets = "unit_ctest, fuzz_request";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ013_02_ToolValidation {
        doc /* Leaf trace for tools and tool_choice request validation. */
        @VerificationTrace {
            requirementId = "REQ-013-02";
            parentRequirementId = "REQ-013";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/RequestHandler.hpp, src/herald/protocol/RequestHandler.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/ToolCallParser.tla";
            runtimeTest = "tools/tests/test_schemas.py";
            testCategories = "integration, fuzz";
            testTargets = "int_schemas, fuzz_request";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ013_03_ToolSerialisation {
        doc /* Leaf trace for tool_calls JSON serialisation. */
        @VerificationTrace {
            requirementId = "REQ-013-03";
            parentRequirementId = "REQ-013";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/ToolCallParser.tla";
            runtimeTest = "tools/tests/test_schemas.py";
            testCategories = "integration";
            testTargets = "int_schemas";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ013_04_ToolQwen35 {
        doc /* Leaf trace for Qwen3.5 streaming tool call integration. */
        @VerificationTrace {
            requirementId = "REQ-013-04";
            parentRequirementId = "REQ-013";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Runner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/ToolCallParser.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ013_05_ToolQwen4Exp {
        doc /* Leaf trace for Qwen4Exp streaming tool call integration. */
        @VerificationTrace {
            requirementId = "REQ-013-05";
            parentRequirementId = "REQ-013";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpDecode.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/ToolCallParser.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ014_BoundedAdmissionQueue {
        doc /* Discharged by testBoundedAdmissionQueue and live concurrency verification. */
        @VerificationTrace {
            requirementId = "REQ-014";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/ModelRunner.hpp, src/herald/runner/ModelRunner.cpp, include/herald/runner/Qwen35Runner.hpp, src/herald/runner/Qwen35Runner.cpp, src/herald/server/TcpServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, resilience";
            testTargets = "unit_ctest, resilience_tla_bfs";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "Zero-allocation FIFO AdmissionQueue with 429 backpressure and shutdown wakeup verified";
        }
        objective {
            verify req014 : BoundedAdmissionQueueRequirement;
        }
    }

    verification def VerifyREQ014_01_AdmissionQueueLogic {
        doc /* Leaf trace for AdmissionQueue FIFO, depth, and timeout logic. */
        @VerificationTrace {
            requirementId = "REQ-014-01";
            parentRequirementId = "REQ-014";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/ModelRunner.hpp, src/herald/runner/ModelRunner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ014_02_AdmissionQueueRunner {
        doc /* Leaf trace for Qwen3.5 runner admission slot lifecycle. */
        @VerificationTrace {
            requirementId = "REQ-014-02";
            parentRequirementId = "REQ-014";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/Qwen35Runner.hpp, src/herald/runner/Qwen35Runner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ014_03_AdmissionQueueShutdown {
        doc /* Leaf trace for graceful TCP shutdown waking queued waiters. */
        @VerificationTrace {
            requirementId = "REQ-014-03";
            parentRequirementId = "REQ-014";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/server/TcpServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "system, resilience";
            testTargets = "sys_e2e, resilience_tla_bfs";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ015_StructuredOutputs {
        doc /* Discharged by JsonConstraint.tla, test_schemas.py, and testStructuredOutputs. */
        @VerificationTrace {
            requirementId = "REQ-015";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/RequestHandler.hpp, src/herald/protocol/RequestHandler.cpp, src/herald/runner/Qwen35Runner.cpp, src/herald/runner/Qwen4ExpDecode.cpp, src/herald/protocol/StrictSchema.hpp, src/herald/runner/StrictOutput.hpp, src/herald/runner/Qwen35Sampling.cpp, src/herald/runner/Qwen4ExpSampling.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, integration";
            testTargets = "unit_ctest, int_schemas";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "response_format validation and token-level constrained decoding verified";
        }
        objective {
            verify req015 : StructuredOutputsRequirement;
        }
    }

    verification def VerifyREQ015_01_StructuredValidation {
        doc /* Leaf trace for response_format JSON schema validation. */
        @VerificationTrace {
            requirementId = "REQ-015-01";
            parentRequirementId = "REQ-015";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/protocol/StrictSchema.hpp, src/herald/protocol/RequestHandler.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "tools/tests/test_schemas.py";
            testCategories = "integration, fuzz";
            testTargets = "int_schemas, fuzz_request";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ015_02_StructuredDecoding {
        doc /* Check strict token selection in both Qwen runners. */
        @VerificationTrace {
            requirementId = "REQ-015-02";
            parentRequirementId = "REQ-015";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Runner.cpp, src/herald/runner/Qwen4ExpDecode.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ015_03_StructuredCompletion {
        doc /* Check streaming completion and token budget exhaustion in both Qwen runners. */
        @VerificationTrace {
            requirementId = "REQ-015-03";
            parentRequirementId = "REQ-015";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/StrictOutput.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ016_ReasoningContentExtraction {
        doc /* Discharged by test_schemas.py and testReasoningContentExtraction. */
        @VerificationTrace {
            requirementId = "REQ-016";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/ToolCalling.hpp, src/herald/types/ToolCalling.cpp, include/herald/protocol/RequestHandler.hpp, src/herald/protocol/RequestHandler.cpp, include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp, src/herald/server/InferenceServer.cpp, src/herald/runner/Qwen35Runner.cpp, src/herald/runner/Qwen4ExpRunner.cpp, src/herald/runner/Qwen4ExpDecode.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, integration, fuzz";
            testTargets = "unit_ctest, int_schemas, fuzz_request";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "StreamingThinkingParser extracts think blocks cleanly into reasoning_content";
        }
        objective {
            verify req016 : ReasoningContentExtractionRequirement;
        }
    }

    verification def VerifyREQ016_01_ThinkingParser {
        doc /* Leaf trace for StreamingThinkingParser state machine. */
        @VerificationTrace {
            requirementId = "REQ-016-01";
            parentRequirementId = "REQ-016";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/ToolCalling.hpp, src/herald/types/ToolCalling.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, fuzz";
            testTargets = "unit_ctest, fuzz_request";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ016_02_ReasoningSerialisation {
        doc /* Leaf trace for reasoning_content JSON serialisation. */
        @VerificationTrace {
            requirementId = "REQ-016-02";
            parentRequirementId = "REQ-016";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "tools/tests/test_schemas.py";
            testCategories = "integration";
            testTargets = "int_schemas";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ016_03_ReasoningAccumulation {
        doc /* Leaf trace for InferenceServer reasoning delta accumulation. */
        @VerificationTrace {
            requirementId = "REQ-016-03";
            parentRequirementId = "REQ-016";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/server/InferenceServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ016_04_ReasoningQwen35 {
        doc /* Leaf trace for Qwen3.5 thinking phase synchronisation. */
        @VerificationTrace {
            requirementId = "REQ-016-04";
            parentRequirementId = "REQ-016";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Runner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ016_05_ReasoningQwen4Exp {
        doc /* Leaf trace for Qwen4Exp thinking phase synchronisation. */
        @VerificationTrace {
            requirementId = "REQ-016-05";
            parentRequirementId = "REQ-016";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpDecode.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ016_06_ReasoningToolCallBoundary {
        doc /* Leaf trace for implicit tool-call think termination and request reasoning_content parsing. */
        @VerificationTrace {
            requirementId = "REQ-016-06";
            parentRequirementId = "REQ-016";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/types/ToolCalling.cpp, src/herald/protocol/RequestHandler.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/ToolCallParser.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, fuzz";
            testTargets = "unit_ctest, fuzz_request";
        }
        subject server : InferenceServer;
        objective {
            verify req016_06 : ReasoningToolCallBoundary;
        }
    }

    verification def VerifyREQ017_HttpTransportErgonomics {
        doc /* Discharged by HttpTest, fuzz_http, and testHttpTransportErgonomics. */
        @VerificationTrace {
            requirementId = "REQ-017";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/server/TcpServer.hpp, src/herald/server/TcpServer.cpp, src/herald/server/InferenceServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "system, security";
            testTargets = "sys_e2e, sec_static";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "CORS OPTIONS 204 preflight, chunked decoding, TE+CL smuggling defence, and keep-alive verified";
        }
        objective {
            verify req017 : HttpTransportErgonomicsRequirement;
        }
    }

    verification def VerifyREQ017_01_TcpFraming {
        doc /* Leaf trace for chunked decoding, smuggling defence, and keep-alive. */
        @VerificationTrace {
            requirementId = "REQ-017-01";
            parentRequirementId = "REQ-017";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/server/TcpServer.hpp, src/herald/server/TcpServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "system, security";
            testTargets = "sys_e2e, sec_static";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ017_02_CorsHeaders {
        doc /* Leaf trace for CORS preflight handling and response headers. */
        @VerificationTrace {
            requirementId = "REQ-017-02";
            parentRequirementId = "REQ-017";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/server/InferenceServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, system";
            testTargets = "unit_ctest, sys_e2e";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ018_OperationalTelemetry {
        doc /* Discharged by testOperationalTelemetry and live /metrics and access-log verification. */
        @VerificationTrace {
            requirementId = "REQ-018";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Types.hpp, src/herald/types/Types.cpp, include/herald/runner/ModelRunner.hpp, include/herald/server/InferenceServer.hpp, src/herald/server/InferenceServer.cpp, src/herald/runner/Qwen35Runner.cpp, src/herald/runner/Qwen4ExpRunner.cpp, src/herald/runner/Qwen4ExpDecode.cpp, src/herald/protocol/RequestHandler.cpp, src/herald/app/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, smoke, coverage";
            testTargets = "unit_ctest, smoke_cli, cov_cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "Prometheus GET /metrics and compact JSON access logging verified";
        }
        objective {
            verify req018 : OperationalTelemetryRequirement;
        }
    }

    verification def VerifyREQ018_01_TelemetryTypes {
        doc /* Leaf trace for TokenUsage timing fields. */
        @VerificationTrace {
            requirementId = "REQ-018-01";
            parentRequirementId = "REQ-018";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Types.hpp, src/herald/types/Types.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/TypesCoverageTest.cpp";
            testCategories = "unit, coverage";
            testTargets = "unit_ctest, cov_cpp";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ018_02_TelemetrySnapshot {
        doc /* Leaf trace for lock-free RunnerTelemetry snapshot interface. */
        @VerificationTrace {
            requirementId = "REQ-018-02";
            parentRequirementId = "REQ-018";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/ModelRunner.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ018_03_TelemetryRendering {
        doc /* Leaf trace for Prometheus exposition and JSON access log emission. */
        @VerificationTrace {
            requirementId = "REQ-018-03";
            parentRequirementId = "REQ-018";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/server/InferenceServer.hpp, src/herald/server/InferenceServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, system";
            testTargets = "unit_ctest, sys_e2e";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ018_04_TelemetryQwen35 {
        doc /* Leaf trace for Qwen3.5 split prefill and decode timing measurement. */
        @VerificationTrace {
            requirementId = "REQ-018-04";
            parentRequirementId = "REQ-018";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Runner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ018_05_TelemetryQwen4Exp {
        doc /* Leaf trace for Qwen4Exp split prefill and decode timing measurement. */
        @VerificationTrace {
            requirementId = "REQ-018-05";
            parentRequirementId = "REQ-018";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpDecode.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ018_06_TelemetryRouting {
        doc /* Leaf trace for GET /metrics routing in RequestHandler. */
        @VerificationTrace {
            requirementId = "REQ-018-06";
            parentRequirementId = "REQ-018";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/protocol/RequestHandler.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, fuzz";
            testTargets = "unit_ctest, fuzz_request";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ018_07_TelemetryCliFlags {
        doc /* Leaf trace for access logging CLI flags in main.cpp. */
        @VerificationTrace {
            requirementId = "REQ-018-07";
            parentRequirementId = "REQ-018";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/app/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "smoke";
            testTargets = "smoke_cli";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ019_MultiArchitectureGGUF {
        doc /* Discharged by PrefixCacheSync.tla, GgufLoader.tla, and Qwen4Exp end-to-end tests. */
        @VerificationTrace {
            requirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/Qwen4ExpRunner.hpp, src/herald/runner/Qwen4ExpRunner.cpp, src/herald/runner/Qwen4ExpState.cpp, src/herald/runner/Qwen4ExpForward.cpp, src/herald/runner/Qwen4ExpBatch.cpp, src/herald/runner/Qwen4ExpTp.cpp, src/herald/runner/Qwen4ExpSpec.cpp, src/herald/runner/Qwen4ExpDecode.cpp, src/herald/app/main.cpp, include/herald/runner/Qwen4ExpTypes.hpp, include/herald/runner/Qwen4ExpConfig.hpp, src/herald/runner/Qwen4ExpTpCollectives.cpp, src/herald/runner/TpOps.hpp, src/herald/runner/Qwen4ExpTpUtils.hpp, src/herald/runner/Qwen4ExpSnapshots.cpp, src/herald/runner/StateOps.hpp, src/herald/runner/Qwen4ExpStateUtils.hpp, src/herald/runner/Qwen4ExpMtp.cpp, src/herald/runner/Qwen4ExpVerify.cpp, src/herald/runner/SpecOps.hpp, src/herald/runner/Qwen4ExpSpecUtils.hpp, src/herald/runner/Qwen4ExpExperts.cpp, src/herald/runner/ForwardOps.hpp, src/herald/runner/Qwen4ExpForwardUtils.hpp, src/herald/runner/Qwen4ExpBatchLayers.cpp, src/herald/runner/Qwen4ExpBatchBuffers.cpp, src/herald/runner/BatchOps.hpp, src/herald/runner/Qwen4ExpBatchUtils.hpp, src/herald/runner/Qwen4ExpSpecDecode.cpp, src/herald/runner/Qwen4ExpDraft.cpp, src/herald/runner/Qwen4ExpPrefill.cpp, src/herald/runner/Qwen4ExpSampling.cpp, src/herald/runner/DecodeOps.hpp, src/herald/runner/Qwen4ExpDecodeUtils.hpp, src/herald/runner/Qwen4ExpPipeline.cpp, src/herald/runner/Qwen4ExpTpInit.cpp, src/herald/runner/Qwen4ExpTpLayers.cpp, src/herald/runner/Qwen4ExpSharding.cpp, src/herald/runner/Qwen4ExpWeights.cpp, src/herald/runner/Qwen4ExpRelease.cpp, src/herald/runner/RunnerInitOps.hpp, src/herald/runner/Qwen4ExpRunnerUtils.hpp, src/herald/runner/Qwen4ExpExpertPool.cpp, src/herald/runner/Qwen4ExpPlacement.cpp, src/herald/runner/Qwen4ExpQuant.cpp, src/herald/types/ChatTemplates.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, smoke, resilience, performance";
            testTargets = "unit_ctest, smoke_cli, resilience_tla_bfs, perf_budget";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "GgufLoader.tla, PrefixCacheSync.tla (AppendOnlyKvPrefixSoundnessInv), VRAM-aware KV tiering, delta prefix cache, hoisted PLE, and Qwen4Exp parity tests verified";
        }
        objective {
            verify req019 : MultiArchitectureGGUFRequirement;
        }
    }

    verification def VerifyREQ019_01_Qwen4ExpRunner {
        doc /* Leaf trace for Qwen4Exp execution, VRAM-aware KV tiering, and delta prefix caching. */
        @VerificationTrace {
            requirementId = "REQ-019-01";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/Qwen4ExpRunner.hpp, src/herald/runner/Qwen4ExpRunner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, resilience, performance";
            testTargets = "unit_ctest, resilience_tla_bfs, perf_budget";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ019_02_Qwen4ExpCli {
        doc /* Leaf trace for Qwen4Exp CLI flags including --kv-streaming and --no-kv-streaming. */
        @VerificationTrace {
            requirementId = "REQ-019-02";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/app/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "smoke";
            testTargets = "smoke_cli";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ019_03_Qwen4ExpState {
        doc /* Leaf trace for Qwen4Exp KV capacity, prefix snapshots, and DFlash tap buffers. */
        @VerificationTrace {
            requirementId = "REQ-019-03";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpState.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, resilience";
            testTargets = "unit_ctest, resilience_tla_bfs";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ019_04_Qwen4ExpForward {
        doc /* Leaf trace for Qwen4Exp single-token forward execution. */
        @VerificationTrace {
            requirementId = "REQ-019-04";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpForward.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ019_05_Qwen4ExpBatch {
        doc /* Leaf trace for Qwen4Exp batched prefill execution. */
        @VerificationTrace {
            requirementId = "REQ-019-05";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpBatch.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ019_06_Qwen4ExpTp {
        doc /* Leaf trace for Qwen4Exp tensor-parallel execution and all-reduce. */
        @VerificationTrace {
            requirementId = "REQ-019-06";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpTp.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ019_07_Qwen4ExpDecode {
        doc /* Leaf trace for Qwen4Exp sampling distribution and streaming decode. */
        @VerificationTrace {
            requirementId = "REQ-019-07";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpDecode.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ019_08_StartupPlacement {
        doc /* Check device placement and pipeline eligibility against the loaded runner. */
        @VerificationTrace {
            requirementId = "REQ-019-08";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpDecode.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_08 : Qwen4ExpStartupPlacement;
        }
    }

    verification def VerifyREQ020_DraftlessSpeculativeDecoding {
        doc /* Discharged by NgramProposer.tla and draftless speculative parity tests. */
        @VerificationTrace {
            requirementId = "REQ-020";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/Qwen35Runner.hpp, src/herald/runner/Qwen35Runner.cpp, include/herald/runner/Qwen4ExpRunner.hpp, src/herald/runner/Qwen4ExpRunner.cpp, src/herald/runner/Qwen4ExpSpec.cpp, src/herald/app/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, smoke";
            testTargets = "unit_ctest, smoke_cli";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "NgramProposer.tla and bit-exact greedy parity tests on Qwen35 and Qwen4Exp verified";
        }
        objective {
            verify req020 : DraftlessSpeculativeDecodingRequirement;
        }
    }

    verification def VerifyREQ020_01_DraftlessQwen35 {
        doc /* Leaf trace for Qwen3.5 draftless n-gram speculation rollback. */
        @VerificationTrace {
            requirementId = "REQ-020-01";
            parentRequirementId = "REQ-020";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/Qwen35Runner.hpp, src/herald/runner/Qwen35Runner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ020_02_DraftlessQwen4Exp {
        doc /* Leaf trace for Qwen4Exp draftless n-gram speculation rollback. */
        @VerificationTrace {
            requirementId = "REQ-020-02";
            parentRequirementId = "REQ-020";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/Qwen4ExpRunner.hpp, src/herald/runner/Qwen4ExpSpec.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ020_03_DraftlessCli {
        doc /* Leaf trace for draftless speculation CLI options. */
        @VerificationTrace {
            requirementId = "REQ-020-03";
            parentRequirementId = "REQ-020";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/app/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "smoke";
            testTargets = "smoke_cli";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ021_DFlash2BlockSpeculative {
        doc /* Discharged by testDFlash2SyntheticDraftAndParity and live Qwen4Exp verification. */
        @VerificationTrace {
            requirementId = "REQ-021";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/DFlash2Drafter.hpp, src/herald/runner/DFlash2Drafter.cpp, include/herald/runner/Qwen4ExpRunner.hpp, src/herald/runner/Qwen4ExpRunner.cpp, src/herald/runner/Qwen4ExpSpec.cpp, src/herald/app/main.cpp, src/herald/runner/DFlash2Forward.cpp, src/herald/runner/DFlash2Kernels.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, smoke";
            testTargets = "unit_ctest, smoke_cli";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "DFlash2 loader, dynamic grouped conv, path selector, and rollback parity verified";
        }
        objective {
            verify req021 : DFlash2BlockSpeculativeRequirement;
        }
    }

    verification def VerifyREQ021_01_DFlash2Drafter {
        doc /* Leaf trace for DFlash2Drafter module implementation. */
        @VerificationTrace {
            requirementId = "REQ-021-01";
            parentRequirementId = "REQ-021";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/DFlash2Drafter.hpp, src/herald/runner/DFlash2Drafter.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ021_02_DFlash2Runner {
        doc /* Leaf trace for DFlash2 integration in Qwen4ExpModelRunner. */
        @VerificationTrace {
            requirementId = "REQ-021-02";
            parentRequirementId = "REQ-021";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/Qwen4ExpRunner.hpp, src/herald/runner/Qwen4ExpSpec.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ021_03_DFlash2Cli {
        doc /* Leaf trace for --dflash-model CLI option. */
        @VerificationTrace {
            requirementId = "REQ-021-03";
            parentRequirementId = "REQ-021";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/app/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "smoke";
            testTargets = "smoke_bench";
        }
        subject server : InferenceServer;
    }

    verification def VerifyREQ022_ComputeBenchmark {
        doc /* Check ComputeBenchmark through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-022";
            subsystem = "bench";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/bench/HeraldBench.cpp, src/herald/bench/Benchmark.hpp, src/herald/bench/DenseBench.cpp, src/herald/bench/AttentionBench.cpp, src/herald/bench/ExpertBench.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_bench";
        }
        subject server : InferenceServer;
        objective {
            verify req022 : ComputeBenchmark;
        }
    }

    verification def VerifyREQ022_01_BenchmarkOptions {
        doc /* Check BenchmarkOptions through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-022-01";
            parentRequirementId = "REQ-022";
            subsystem = "bench";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/bench/HeraldBench.cpp, src/herald/bench/Benchmark.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_bench";
        }
        subject server : InferenceServer;
        objective {
            verify req022_01 : BenchmarkOptions;
        }
    }

    verification def VerifyREQ022_02_BenchmarkStorage {
        doc /* Check BenchmarkStorage through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-022-02";
            parentRequirementId = "REQ-022";
            subsystem = "bench";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/bench/Benchmark.hpp, src/herald/bench/HeraldBench.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_bench";
        }
        subject server : InferenceServer;
        objective {
            verify req022_02 : BenchmarkStorage;
        }
    }

    verification def VerifyREQ022_03_BenchmarkTiming {
        doc /* Check BenchmarkTiming through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-022-03";
            parentRequirementId = "REQ-022";
            subsystem = "bench";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/bench/Benchmark.hpp, src/herald/bench/HeraldBench.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_bench";
        }
        subject server : InferenceServer;
        objective {
            verify req022_03 : BenchmarkTiming;
        }
    }

    verification def VerifyREQ022_04_BenchmarkDense {
        doc /* Check BenchmarkDense through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-022-04";
            parentRequirementId = "REQ-022";
            subsystem = "bench";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/bench/DenseBench.cpp, src/herald/bench/Benchmark.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_bench";
        }
        subject server : InferenceServer;
        objective {
            verify req022_04 : BenchmarkDense;
        }
    }

    verification def VerifyREQ022_05_BenchmarkExperts {
        doc /* Check BenchmarkExperts through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-022-05";
            parentRequirementId = "REQ-022";
            subsystem = "bench";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/bench/ExpertBench.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_bench";
        }
        subject server : InferenceServer;
        objective {
            verify req022_05 : BenchmarkExperts;
        }
    }

    verification def VerifyREQ022_06_BenchmarkAttention {
        doc /* Check BenchmarkAttention through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-022-06";
            parentRequirementId = "REQ-022";
            subsystem = "bench";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/bench/AttentionBench.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_bench";
        }
        subject server : InferenceServer;
        objective {
            verify req022_06 : BenchmarkAttention;
        }
    }

    verification def VerifyREQ022_07_BenchmarkRecurrent {
        doc /* Check BenchmarkRecurrent through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-022-07";
            parentRequirementId = "REQ-022";
            subsystem = "bench";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/bench/AttentionBench.cpp, src/herald/bench/DenseBench.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_bench";
        }
        subject server : InferenceServer;
        objective {
            verify req022_07 : BenchmarkRecurrent;
        }
    }

    verification def VerifyREQ022_08_BenchmarkTransfers {
        doc /* Check BenchmarkTransfers through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-022-08";
            parentRequirementId = "REQ-022";
            subsystem = "bench";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/bench/HeraldBench.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_bench";
        }
        subject server : InferenceServer;
        objective {
            verify req022_08 : BenchmarkTransfers;
        }
    }

    verification def VerifyREQ022_09_BenchmarkReport {
        doc /* Check BenchmarkReport through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-022-09";
            parentRequirementId = "REQ-022";
            subsystem = "bench";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/bench/HeraldBench.cpp, src/herald/bench/Benchmark.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_bench";
        }
        subject server : InferenceServer;
        objective {
            verify req022_09 : BenchmarkReport;
        }
    }

    verification def VerifyREQ023_ServerStartup {
        doc /* Check ServerStartup through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-023";
            subsystem = "app";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/app/main.cpp, src/herald/app/CommandLine.hpp, src/herald/app/CommandLine.cpp, include/herald/runner/ModelRunner.hpp, src/herald/runner/ModelRunner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_cli";
        }
        subject server : InferenceServer;
        objective {
            verify req023 : ServerStartup;
        }
    }

    verification def VerifyREQ023_01_StartupArguments {
        doc /* Check StartupArguments through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-023-01";
            parentRequirementId = "REQ-023";
            subsystem = "app";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/app/CommandLine.cpp, src/herald/app/CommandLine.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_cli";
        }
        subject server : InferenceServer;
        objective {
            verify req023_01 : StartupArguments;
        }
    }

    verification def VerifyREQ023_02_StartupLimits {
        doc /* Check StartupLimits through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-023-02";
            parentRequirementId = "REQ-023";
            subsystem = "app";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/app/CommandLine.cpp, src/herald/app/CommandLine.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_cli";
        }
        subject server : InferenceServer;
        objective {
            verify req023_02 : StartupLimits;
        }
    }

    verification def VerifyREQ023_03_StartupBackends {
        doc /* Check StartupBackends through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-023-03";
            parentRequirementId = "REQ-023";
            subsystem = "app";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/app/main.cpp, src/herald/app/CommandLine.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_cli";
        }
        subject server : InferenceServer;
        objective {
            verify req023_03 : StartupBackends;
        }
    }

    verification def VerifyREQ023_04_StartupLifecycle {
        doc /* Check StartupLifecycle through the executable test suite. */
        @VerificationTrace {
            requirementId = "REQ-023-04";
            parentRequirementId = "REQ-023";
            subsystem = "app";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/app/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "CMakeLists.txt";
            testCategories = "smoke";
            testTargets = "smoke_cli";
        }
        subject server : InferenceServer;
        objective {
            verify req023_04 : StartupLifecycle;
        }
    }

    verification def VerifyREQ024_Qwen35Inference {
        doc /* Exercise Qwen35Inference through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-024";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Quantisation.hpp, src/herald/runner/Qwen35DecodeUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req024 : Qwen35Inference;
        }
    }

    verification def VerifyREQ024_01_Qwen35PrefixPacking {
        doc /* Exercise Qwen35PrefixPacking through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-024-01";
            parentRequirementId = "REQ-024";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Quantisation.hpp, src/herald/runner/Qwen35DecodeUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req024_01 : Qwen35PrefixPacking;
        }
    }

    verification def VerifyREQ024_02_Qwen35PrefixRestore {
        doc /* Exercise Qwen35PrefixRestore through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-024-02";
            parentRequirementId = "REQ-024";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Quantisation.hpp, src/herald/runner/Qwen35DecodeUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req024_02 : Qwen35PrefixRestore;
        }
    }

    verification def VerifyREQ024_03_Qwen35Sampling {
        doc /* Exercise Qwen35Sampling through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-024-03";
            parentRequirementId = "REQ-024";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Quantisation.hpp, src/herald/runner/Qwen35DecodeUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req024_03 : Qwen35Sampling;
        }
    }

    verification def VerifyREQ024_04_Qwen35Penalties {
        doc /* Exercise Qwen35Penalties through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-024-04";
            parentRequirementId = "REQ-024";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Quantisation.hpp, src/herald/runner/Qwen35DecodeUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req024_04 : Qwen35Penalties;
        }
    }

    verification def VerifyREQ024_05_Qwen35DraftVerification {
        doc /* Exercise Qwen35DraftVerification through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-024-05";
            parentRequirementId = "REQ-024";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Quantisation.hpp, src/herald/runner/Qwen35DecodeUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req024_05 : Qwen35DraftVerification;
        }
    }

    verification def VerifyREQ024_06_Qwen35Prefill {
        doc /* Exercise Qwen35Prefill through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-024-06";
            parentRequirementId = "REQ-024";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Quantisation.hpp, src/herald/runner/Qwen35DecodeUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req024_06 : Qwen35Prefill;
        }
    }

    verification def VerifyREQ024_07_Qwen35DecodeControl {
        doc /* Exercise Qwen35DecodeControl through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-024-07";
            parentRequirementId = "REQ-024";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Quantisation.hpp, src/herald/runner/Qwen35DecodeUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req024_07 : Qwen35DecodeControl;
        }
    }

    verification def VerifyREQ024_08_Qwen35ModelInput {
        doc /* Exercise Qwen35ModelInput through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-024-08";
            parentRequirementId = "REQ-024";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen35Quantisation.hpp, src/herald/runner/Qwen35DecodeUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req024_08 : Qwen35ModelInput;
        }
    }

    verification def VerifyREQ019_09_Qwen4KvTransfer {
        doc /* Exercise Qwen4KvTransfer through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-09";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpStateUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_09 : Qwen4KvTransfer;
        }
    }

    verification def VerifyREQ019_10_Qwen4ExpertRouting {
        doc /* Exercise Qwen4ExpertRouting through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-10";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpForwardUtils.hpp, src/herald/runner/Qwen4ExpBatchUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_10 : Qwen4ExpertRouting;
        }
    }

    verification def VerifyREQ019_11_Qwen4Projection {
        doc /* Exercise Qwen4Projection through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-11";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpForwardUtils.hpp, src/herald/runner/Qwen4ExpBatchUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_11 : Qwen4Projection;
        }
    }

    verification def VerifyREQ019_12_Qwen4TokenDistribution {
        doc /* Exercise Qwen4TokenDistribution through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-12";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpDecodeUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_12 : Qwen4TokenDistribution;
        }
    }

    verification def VerifyREQ019_13_Qwen4MemoryBudget {
        doc /* Exercise Qwen4MemoryBudget through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-13";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpRunnerUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_13 : Qwen4MemoryBudget;
        }
    }

    verification def VerifyREQ019_14_Qwen4SnapshotTransfer {
        doc /* Exercise Qwen4SnapshotTransfer through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-14";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpSpecUtils.hpp, src/herald/runner/Qwen4ExpDecodeUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_14 : Qwen4SnapshotTransfer;
        }
    }
    verification def VerifyREQ019_15_Qwen4VocabularyProjection {
        doc /* Exercise Qwen4VocabularyProjection through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-15";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpPipeline.cpp, src/herald/runner/Qwen4ExpForward.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_15 : Qwen4VocabularyProjection;
        }
    }
    verification def VerifyREQ019_16_Qwen4ExpertStaging {
        doc /* Check independent staging capacities across consecutive changes in expert weight size. */
        @VerificationTrace {
            requirementId = "REQ-019-16";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpBatchLayers.cpp, src/herald/runner/Qwen4ExpBatchUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_16 : Qwen4ExpertStaging;
        }
    }
    verification def VerifyREQ019_17_Qwen4PartitionWinner {
        doc /* Exercise Qwen4PartitionWinner through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-17";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpDecode.cpp, src/herald/runner/Qwen4ExpSampling.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_17 : Qwen4PartitionWinner;
        }
    }
    verification def VerifyREQ019_18_Qwen4PartitionGather {
        doc /* Exercise Qwen4PartitionGather through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-18";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpDecode.cpp, src/herald/runner/Qwen4ExpSampling.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_18 : Qwen4PartitionGather;
        }
    }
    verification def VerifyREQ019_19_Qwen4DecodeUpload {
        doc /* Exercise Qwen4DecodeUpload through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-19";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpForward.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_19 : Qwen4DecodeUpload;
        }
    }
    verification def VerifyREQ019_20_Qwen4PartitionCandidates {
        doc /* Exercise Qwen4PartitionCandidates through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-20";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpSampling.cpp, src/herald/runner/Qwen4ExpDecode.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_20 : Qwen4PartitionCandidates;
        }
    }
    verification def VerifyREQ019_21_Qwen4PenaltyHistory {
        doc /* Exercise Qwen4PenaltyHistory through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-21";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpDecode.cpp, src/herald/runner/Qwen4ExpPrefill.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_21 : Qwen4PenaltyHistory;
        }
    }
    verification def VerifyREQ019_22_Qwen4CandidateBudget {
        doc /* Exercise Qwen4CandidateBudget through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-22";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpPipeline.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_22 : Qwen4CandidateBudget;
        }
    }
    verification def VerifyREQ019_23_Qwen4VocabularyBalance {
        doc /* Exercise Qwen4VocabularyBalance through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-23";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpPipeline.cpp, src/herald/runner/RunnerInitOps.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_23 : Qwen4VocabularyBalance;
        }
    }
    verification def VerifyREQ019_24_Qwen4BoundarySubmission {
        doc /* Exercise Qwen4BoundarySubmission through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-24";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpForward.cpp, src/herald/runner/ForwardOps.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_24 : Qwen4BoundarySubmission;
        }
    }

    verification def VerifyREQ019_31_Qwen4EmbeddingOverlap {
        doc /* Exercise Qwen4EmbeddingOverlap through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-31";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpForward.cpp, src/herald/runner/ForwardOps.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_31 : Qwen4EmbeddingOverlap;
        }
    }

    verification def VerifyREQ019_32_Qwen4EmbeddingReuse {
        doc /* Exercise Qwen4EmbeddingReuse through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-32";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpBatch.cpp, src/herald/runner/Qwen4ExpBatchUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_32 : Qwen4EmbeddingReuse;
        }
    }

    verification def VerifyREQ019_25_Qwen4TokenEmbeddingResidency {
        doc /* Exercise Qwen4TokenEmbeddingResidency through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-25";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpWeights.cpp, include/herald/runner/Qwen4ExpRunner.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_25 : Qwen4TokenEmbeddingResidency;
        }
    }

    verification def VerifyREQ019_26_Qwen4PipelinePageAdvice {
        doc /* Exercise Qwen4PipelinePageAdvice through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-26";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpWeights.cpp, src/herald/runner/RunnerInitOps.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_26 : Qwen4PipelinePageAdvice;
        }
    }

    verification def VerifyREQ019_27_Qwen4WeightStaging {
        doc /* Exercise Qwen4WeightStaging through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-27";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/RunnerInitOps.hpp, src/herald/runner/Qwen4ExpPipeline.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_27 : Qwen4WeightStaging;
        }
    }

    verification def VerifyREQ019_28_Qwen4WeightStripes {
        doc /* Exercise Qwen4WeightStripes through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-28";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/RunnerInitOps.hpp, src/herald/runner/Qwen4ExpWeights.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_28 : Qwen4WeightStripes;
        }
    }

    verification def VerifyREQ019_29_Qwen4HostBudget {
        doc /* Exercise Qwen4HostBudget through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-29";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpPlacement.cpp, src/herald/runner/Qwen4ExpWeights.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_29 : Qwen4HostBudget;
        }
    }

    verification def VerifyREQ019_30_Qwen4EmbeddingReadAhead {
        doc /* Exercise Qwen4EmbeddingReadAhead through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-30";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/RunnerInitOps.hpp, src/herald/runner/Qwen4ExpWeights.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_30 : Qwen4EmbeddingReadAhead;
        }
    }

    verification def VerifyREQ021_04_DFlashWeightAccess {
        doc /* Exercise DFlashWeightAccess through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-021-04";
            parentRequirementId = "REQ-021";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/DFlash2Kernels.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req021_04 : DFlashWeightAccess;
        }
    }

    verification def VerifyREQ021_05_DFlashCandidateSelection {
        doc /* Exercise DFlashCandidateSelection through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-021-05";
            parentRequirementId = "REQ-021";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/DFlash2Kernels.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req021_05 : DFlashCandidateSelection;
        }
    }

    verification def VerifyREQ021_06_DFlashProjection {
        doc /* Exercise DFlashProjection through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-021-06";
            parentRequirementId = "REQ-021";
            subsystem = "runner";
            status = "runtime";
            targetPhase = "Phase 1";
            component = "src/herald/runner/DFlash2Kernels.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req021_06 : DFlashProjection;
        }
    }

    verification def VerifyREQ019_33_Qwen4UnfusedProjections {
        doc /* Exercise Qwen4UnfusedProjections through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-33";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpPipeline.cpp, src/herald/runner/Qwen4ExpSharding.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_33 : Qwen4UnfusedProjections;
        }
    }

    verification def VerifyREQ019_34_Qwen4SplitRecurrentExecution {
        doc /* Exercise Qwen4SplitRecurrentExecution through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-34";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpForward.cpp, src/herald/runner/Qwen4ExpVerify.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_34 : Qwen4SplitRecurrentExecution;
        }
    }

    verification def VerifyREQ019_35_Qwen4SmallBlockExperts {
        doc /* Exercise Qwen4SmallBlockExperts through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-019-35";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpQuant.cpp, src/herald/runner/Qwen4ExpWeights.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_35 : Qwen4SmallBlockExperts;
        }
    }

    verification def VerifyREQ019_36_Qwen4AsymmetricPciePlacement {
        doc /* Exercise Qwen4AsymmetricPciePlacement through placement and performance tests. */
        @VerificationTrace {
            requirementId = "REQ-019-36";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/Qwen4ExpConfig.hpp, src/herald/runner/Qwen4ExpPlacement.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
        objective {
            verify req019_36 : Qwen4AsymmetricPciePlacement;
        }
    }

    verification def VerifyREQ019_37_Qwen4TieredGroupedPrefill {
        doc /* Exercise Qwen4TieredGroupedPrefill through unit and performance tests. */
        @VerificationTrace {
            requirementId = "REQ-019-37";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpBatchBuffers.cpp, src/herald/runner/Qwen4ExpPipeline.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
        objective {
            verify req019_37 : Qwen4TieredGroupedPrefill;
        }
    }

    verification def VerifyREQ019_38_Qwen4AsyncColdExpertPrefetch {
        doc /* Exercise Qwen4AsyncColdExpertPrefetch through unit and performance tests. */
        @VerificationTrace {
            requirementId = "REQ-019-38";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpBatchLayers.cpp, src/herald/runner/Qwen4ExpDecodeUtils.hpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
        objective {
            verify req019_38 : Qwen4AsyncColdExpertPrefetch;
        }
    }

    verification def VerifyREQ019_39_Qwen4HalfPrecisionDenseFallback {
        doc /* Exercise Qwen4HalfPrecisionDenseFallback through unit and performance tests. */
        @VerificationTrace {
            requirementId = "REQ-019-39";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpWeights.cpp, src/herald/runner/Qwen4ExpBatch.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
        objective {
            verify req019_39 : Qwen4HalfPrecisionDenseFallback;
        }
    }

    verification def VerifyREQ019_40_Qwen4HalfPrecisionHyperCombine {
        doc /* Exercise Qwen4HalfPrecisionHyperCombine through unit and performance tests. */
        @VerificationTrace {
            requirementId = "REQ-019-40";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpForward.cpp, src/herald/runner/Qwen4ExpBatch.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
        objective {
            verify req019_40 : Qwen4HalfPrecisionHyperCombine;
        }
    }

    verification def VerifyREQ019_41_Qwen4StageZeroSpillPeerReserve {
        doc /* Exercise Qwen4StageZeroSpillPeerReserve through unit and performance tests. */
        @VerificationTrace {
            requirementId = "REQ-019-41";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpPipeline.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
        objective {
            verify req019_41 : Qwen4StageZeroSpillPeerReserve;
        }
    }

    verification def VerifyREQ019_42_Qwen4TemplateSelection {
        doc /* Exercise Qwen4TemplateSelection across Qwen3.8 and Qwen4 ChatML metadata profiles. */
        @VerificationTrace {
            requirementId = "REQ-019-42";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/types/ChatTemplates.hpp, src/herald/runner/Qwen4ExpPlacement.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/ToolCallParser.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_42 : Qwen4TemplateSelection;
        }
    }

    verification def VerifyREQ019_43_Qwen4TurnBoundaryCheckpoints {
        doc /* Exercise Qwen4TurnBoundaryCheckpoints across multi-turn Qwen3.8 and shared-system prompts. */
        @VerificationTrace {
            requirementId = "REQ-019-43";
            parentRequirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/runner/Qwen4ExpPrefill.cpp, src/herald/runner/Qwen4ExpSnapshots.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req019_43 : Qwen4TurnBoundaryCheckpoints;
        }
    }

    verification def VerifyREQ023_05_StartupModelDirectory {
        doc /* Exercise StartupModelDirectory through runner tests. */
        @VerificationTrace {
            requirementId = "REQ-023-05";
            parentRequirementId = "REQ-023";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/ModelRunner.hpp, src/herald/runner/ModelRunner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit";
            testTargets = "unit_ctest";
        }
        subject server : InferenceServer;
        objective {
            verify req023_05 : StartupModelDirectory;
        }
    }

    verification def VerifyREQ025_EmbeddingsEndpoint {
        doc /* Verify OpenAI-compatible POST /v1/embeddings endpoint and Qwen3-Embedding GGUF runner. */
        @VerificationTrace {
            requirementId = "REQ-025";
            subsystem = "embeddings";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Types.hpp, src/herald/types/Schemas.cpp, include/herald/protocol/RequestHandler.hpp, src/herald/protocol/RequestHandler.cpp, src/herald/protocol/EmbeddingRequest.hpp, include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp, include/herald/server/InferenceServer.hpp, src/herald/server/InferenceServer.cpp, include/herald/runner/EmbeddingRunner.hpp, src/herald/runner/EmbeddingRunner.cpp, include/herald/runner/Qwen3EmbeddingRunner.hpp, src/herald/runner/Qwen3EmbeddingRunner.cpp, src/herald/runner/Qwen3EmbeddingForward.cpp, src/herald/app/CommandLine.cpp, src/herald/app/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, integration, system";
            testTargets = "unit_ctest, int_schemas, sys_e2e";
        }
        subject server : InferenceServer;
        objective {
            verify req025 : EmbeddingsEndpointRequirement;
        }
    }

    verification def VerifyREQ025_01_EmbeddingsSchemaAndTypes {
        doc /* Leaf trace for typed embedding contracts and Draft-07 JSON schemas. */
        @VerificationTrace {
            requirementId = "REQ-025-01";
            parentRequirementId = "REQ-025";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/types/Types.hpp, src/herald/types/Schemas.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "tools/tests/test_schemas.py";
            testCategories = "unit, integration";
            testTargets = "unit_ctest, int_schemas";
        }
        subject server : InferenceServer;
        objective {
            verify req025_01 : EmbeddingsSchemaAndTypes;
        }
    }

    verification def VerifyREQ025_02_EmbeddingsRequestValidation {
        doc /* Leaf trace for POST /v1/embeddings routing and parameter validation. */
        @VerificationTrace {
            requirementId = "REQ-025-02";
            parentRequirementId = "REQ-025";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/RequestHandler.hpp, src/herald/protocol/RequestHandler.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, fuzz";
            testTargets = "unit_ctest, fuzz_request";
        }
        subject server : InferenceServer;
        objective {
            verify req025_02 : EmbeddingsRequestValidation;
        }
    }

    verification def VerifyREQ025_03_EmbeddingsResponseSerialisation {
        doc /* Leaf trace for float and base64 embedding response serialisation. */
        @VerificationTrace {
            requirementId = "REQ-025-03";
            parentRequirementId = "REQ-025";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/protocol/ResponseSerializer.hpp, src/herald/protocol/ResponseSerializer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, integration";
            testTargets = "unit_ctest, int_schemas";
        }
        subject server : InferenceServer;
        objective {
            verify req025_03 : EmbeddingsResponseSerialisation;
        }
    }

    verification def VerifyREQ025_04_EmbeddingsServerLifecycle {
        doc /* Leaf trace for embedding authentication, admission, dispatch, and telemetry. */
        @VerificationTrace {
            requirementId = "REQ-025-04";
            parentRequirementId = "REQ-025";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/server/InferenceServer.hpp, src/herald/server/InferenceServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, system";
            testTargets = "unit_ctest, sys_e2e";
        }
        subject server : InferenceServer;
        objective {
            verify req025_04 : EmbeddingsServerLifecycle;
        }
    }

    verification def VerifyREQ025_05_Qwen3EmbeddingRunnerExecution {
        doc /* Leaf trace for Qwen3 causal GQA execution, last-token pooling, truncation, and L2 normalisation. */
        @VerificationTrace {
            requirementId = "REQ-025-05";
            parentRequirementId = "REQ-025";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/runner/Qwen3EmbeddingRunner.hpp, src/herald/runner/Qwen3EmbeddingRunner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "unit, performance";
            testTargets = "unit_ctest, perf_budget";
        }
        subject server : InferenceServer;
        objective {
            verify req025_05 : Qwen3EmbeddingRunnerExecution;
        }
    }

    verification def VerifyREQ025_06_EmbeddingsCliConfiguration {
        doc /* Leaf trace for standalone and co-hosted embedding model CLI loading. */
        @VerificationTrace {
            requirementId = "REQ-025-06";
            parentRequirementId = "REQ-025";
            subsystem = "app";
            status = "verified";
            targetPhase = "Phase 1";
            component = "src/herald/app/CommandLine.cpp, src/herald/app/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
            testCategories = "smoke, system";
            testTargets = "smoke_cli, sys_e2e";
        }
        subject server : InferenceServer;
        objective {
            verify req025_06 : EmbeddingsCliConfiguration;
        }
    }
}
