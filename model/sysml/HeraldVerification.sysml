package HeraldVerification {
    doc /* Top-level verification objectives and machine-readable traces for REQ-001..REQ-011. */
    private import HeraldTypes::*;
    private import HeraldRequirements::*;
    private import HeraldBlocks::*;
    private import HeraldStandards::*;

    verification def VerifyREQ001_RouteReachability {
        doc /* Discharged by TLA+ / Python BFS reachability (POST /v1/chat/completions reaches Dispatch), http_tests, json_tests, and herald_tests. */
        @VerificationTrace {
            requirementId = "REQ-001";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/RequestHandler.hpp, src/RequestHandler.cpp, include/herald/InferenceServer.hpp, src/InferenceServer.cpp, include/herald/TcpServer.hpp, src/TcpServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla (1386 states), HttpResponseCommit.tla (16 states), http_tests (incl. inspectRequestFraming), json_tests, herald_tests (incl. split-packet & >64 KiB loopback TCP)";
        }
        objective {
            verify req001 : AcceptPostRequirement;
        }
    }

    verification def VerifyREQ002_ResponseSchema {
        doc /* Discharged by TLA+ invariant REQ002_ResponseSchemaInv, fastjsonschema Draft-07 validation, json_tests, and herald_tests. */
        @VerificationTrace {
            requirementId = "REQ-002";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/Schemas.hpp, src/Schemas.cpp, include/herald/ResponseSerializer.hpp, src/ResponseSerializer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "tools/tests/test_schemas.py";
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

    verification def VerifyREQ003_StreamSSE {
        doc /* Discharged by TLA+ REQ003_SSESyntaxInv, NoErrorAfterSSECommitInv, REQ003_StreamCommitLiveness, SSEEncoder.tla, incremental streaming (ModelRunner::generateStreaming, InferenceServer::WireSink), sse_tests, and herald_tests. */
        @VerificationTrace {
            requirementId = "REQ-003";
            subsystem = "sse";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/ResponseSerializer.hpp, src/ResponseSerializer.cpp, include/herald/InferenceServer.hpp, src/InferenceServer.cpp, include/herald/TcpServer.hpp, src/TcpServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla, SSEEncoder.tla (12 states), HttpResponseCommit.tla, incremental streaming (ModelRunner::generateStreaming, InferenceServer::FallibleWireSink, MSG_NOSIGNAL disconnect-safe TcpServer), test_schemas.py, sse_tests, herald_tests";
        }
        objective {
            verify req003 : StreamSSERequirement;
        }
    }

    verification def VerifyREQ004_ErrorSchema {
        doc /* Discharged by TLA+ invariant REQ004_ErrorSchemaInv, Draft-07 validation across 400/401/404/405/429/500, http_tests, json_tests, and herald_tests. */
        @VerificationTrace {
            requirementId = "REQ-004";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/Types.hpp, src/Types.cpp, include/herald/RequestHandler.hpp, src/RequestHandler.cpp, include/herald/Schemas.hpp, src/Schemas.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla REQ004_ErrorSchemaInv, test_schemas.py, http_tests, json_tests, herald_tests (incl. concurrent 429 & early oversized 400 over loopback TCP)";
        }
        objective {
            verify req004 : ErrorSchemaRequirement;
        }
    }

    verification def VerifyREQ005_UsageAccounting {
        doc /* Discharged by TLA+ invariant REQ005_UsageAccountingInv, checked makeTokenUsage() (incl. cached_tokens <= prompt_tokens), test_schemas.py, and herald_tests (covering non-streaming usage, default streaming usage chunk, explicit stream_options.include_usage=false opt-out, and prompt_tokens_details.cached_tokens across both runners). */
        @VerificationTrace {
            requirementId = "REQ-005";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/Types.hpp, src/Types.cpp, include/herald/ResponseSerializer.hpp, src/ResponseSerializer.cpp, src/Qwen35Runner.cpp, src/Qwen4ExpRunner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "HeraldServer.tla REQ005_UsageAccountingInv (incl. cached_tokens <= prompt_tokens), test_schemas.py, herald_tests (incl. uint64 overflow and cached > prompt rejection, default streaming usage chunk, include_usage=false opt-out, and prefix cache cached_tokens reporting)";
        }
        objective {
            verify req005 : UsageAccountingRequirement;
        }
    }

    verification def VerifyREQ006_FinishReasons {
        doc /* Discharged by TLA+ invariant REQ006_FinishReasonInv, cross-artifact enum alignment tests, and herald_tests. */
        @VerificationTrace {
            requirementId = "REQ-006";
            subsystem = "serializer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/Types.hpp, src/Types.cpp, include/herald/ModelRunner.hpp, src/ModelRunner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "tools/tests/test_model_traceability.py";
        }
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
        doc /* Discharged by CMakeLists.txt (-std=c++23, zero third-party deps, incl. standalone herald_bench), clang-format (C++23 and OpenCL C 1.2 *.cl), strict Doxygen, and 16/16 CTest suites (9 C++23 suites + 7 Vanguard gates). */
        @VerificationTrace {
            requirementId = "REQ-007";
            subsystem = "core";
            status = "verified";
            targetPhase = "Phase 1";
            component = "CMakeLists.txt, src/tests/HeraldServerTest.cpp, src/tests/TypesCoverageTest.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "CMakeLists.txt (C++23, 0 external deps, incl. standalone herald_bench in src/bench/HeraldBench.cpp), clang-format --dry-run --Werror (incl. *.cl), doxygen Doxyfile (incl. *.cl via EXTENSION_MAPPING = cl=C), 16/16 CTest (9 C++23 suites + 7 Vanguard gates)";
        }
        objective {
            verify req007 : StdlibOnlyCpp23Requirement;
        }
    }

    verification def VerifyREQ008_PortableComputePlatform {
        doc /* Partially discharged: POSIX.1-2024 (sockets, mmap, dlopen), lib/compute 3-tier CPU hierarchy (generic/, fused x86_64/generic SSE2, runtime CPUID+XGETBV-dispatched amd/zen3 AVX2+FMA3+F16C incl. HostQuant) with 3-way parity, and lib/opencl modular generic/ + qwen/qwen35/ + amd/gfx1200/ 154-kernel (97 generic + 57 amd/gfx1200) dlopen OpenCL backend with CL_DEVICE_TOPOLOGY_AMD/sysfs free-VRAM and upstream PCIe link discovery, O(1) generation-tagged buffer and fence slot tables, MemoryTier::PinnedHostZeroCopy (CL_MEM_READ_ONLY|CL_MEM_ALLOC_HOST_PTR with 50% MemAvailable guard), dual-queue m_transferQueue + FenceId async copyBuffer overlap, native F16 matVecF16/matMatF16 (incl. RDNA4 64x64x64 WMMA herald_amd_gfx1200_matmat_wmma_f16), fused headRmsNormSigmoidMul and fusedSwiGluQ4K/Q5K/Q6K, exact Qwen4 on-device PLE (pleNormGate, pleCircularConv1dAdd), mean-scaled hcUpCombine, tiered MoE remap kernels, VGPR-resident 13-arg gated_deltanet_batch_snap, dual-GPU chunk-pipelined prefill and tensor-parallel offload, and standalone HAL roofline microbenchmark herald_bench (incl. f16hc and ple_moe suites) verified on live AMD gfx1200; Apple Metal (M1) remains pending. */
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
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "partial";
            :>> evidence = "POSIX.1-2024 host (sockets/mmap/dlopen), lib/compute kernels/{generic,x86_64/generic,amd/zen3} (ComputeBackend.tla, compute_tests 3-way parity + copyBufferAsyncOnTransferQueue offset regression), and lib/opencl kernels/{generic,amd/gfx1200} + qwen/qwen35/ 154-kernel (97 generic + 57 amd/gfx1200) dlopen OpenCL (OpenCLBackend.tla incl. transfer_queue_live/live_events, live gfx1200 opencl_tests Generic+Auto parity for deviceTopology, gatedDeltaNetBatchSnap 13-arg ABI batch=2..4, dual-queue async copyBuffer, matVecF16/matMatF16 incl. WMMA matmat_wmma_f16, headRmsNormSigmoidMul, fusedSwiGluQ5K/Q6K, exact Qwen4 pleNormGate/pleCircularConv1dAdd, hcUpCombine, and tiered PinnedHostZeroCopy moeMatVecTiered Q4_K), plus herald_bench (incl. f16hc and ple_moe) verified; Apple Metal (M1) pending";
        }
        objective {
            verify req008 : PortableComputePlatformRequirement;
        }
    }

    verification def VerifyREQ009_PioneerModelQwen35GGUF {
        doc /* Discharged: lib/gguf (Q4_K/Q5_K/Q6_K/Q8_0), lib/tokenizer, and Qwen35ModelRunner hybrid 3:1 Gated DeltaNet + full GQA + Split-K FlashDecoding + blk.32 MTP speculative decoding verified end-to-end against Qwen3.5-4B-Q4_K_M.gguf on live gfx1200. */
        @VerificationTrace {
            requirementId = "REQ-009";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/Qwen35Runner.hpp, src/Qwen35Runner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "lib/gguf (GgufLoader.tla 57 states, Q4_K/Q5_K/Q6_K/Q8_0/Q4_0, fp32->fp16, quantizeQ80/Q40), lib/tokenizer (BpeTokenizer.tla 16 states, tokenizer_tests), and Qwen35ModelRunner hybrid 3:1 Gated DeltaNet + full GQA + Split-K FlashDecoding + blk.32 MTP + on-device quantized active KV cache (f16/q8_0/q4_0/f32) + zero-copy KV & parallel prefix state caching (testPrefixStateCaching) + model-card top_k/presence_penalty/enable_thinking + --max-context verified against /models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf";
        }
        objective {
            verify req009 : PioneerModelQwen35GGUFRequirement;
        }
    }

    verification def VerifyREQ010_ReusableLibraryIsolation {
        doc /* Discharged by check_library_isolation() across all 8 reusable sub-libraries (lib/sse, lib/json, lib/http, lib/gguf, lib/compute incl. kernels/, lib/opencl incl. kernels/*.cl, lib/speculative, lib/tokenizer). */
        @VerificationTrace {
            requirementId = "REQ-010";
            subsystem = "architecture";
            status = "verified";
            targetPhase = "Phase 1";
            component = "CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "tools/tests/test_model_traceability.py";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "check_library_isolation(): all 8 reusable sub-libraries (sse, json, http, gguf, compute incl. kernels/, opencl incl. kernels/*.cl, speculative, tokenizer) isolated with zero back-dependencies on Herald headers";
        }
        objective {
            verify req010 : ReusableLibraryIsolationRequirement;
        }
    }

    verification def VerifyREQ011_ScopedLibraryFormalVerification {
        doc /* Discharged by check_library_formal_verification(), check_sysml_hygiene(), syster, sysml-v2-lsp, and TLC across all 8 reusable sub-libraries. */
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
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "8/8 lib/*/model/ verified: SSEEncoder.tla (12 states), JsonCodec.tla (172), JsonConstraint.tla (34), HttpResponseCommit.tla (17), GgufLoader.tla (57), ComputeBackend.tla (116), OpenCLBackend.tla (18), BpeTokenizer.tla (16), NgramProposer.tla (35); syster 0 errors/0 warnings; sysml-v2-lsp 14 files, 0 errors/warnings/info";
        }
        objective {
            verify req011 : ScopedLibraryFormalVerificationRequirement;
        }
    }

    verification def VerifyREQ012_ClientCompatibilityEndpoints {
        doc /* Discharged by HeraldServer.tla (GET /v1/models, GET /health, default and explicit stream_options.include_usage), test_schemas.py, and herald_tests (testClientCompatibilityEndpoints). */
        @VerificationTrace {
            requirementId = "REQ-012";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/RequestHandler.hpp, src/RequestHandler.cpp, include/herald/InferenceServer.hpp, src/InferenceServer.cpp, include/herald/ResponseSerializer.hpp, src/ResponseSerializer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "GET /health (200 unauthenticated, 405 non-GET), GET /v1/models (200 OpenAI list, 401 auth, 405 non-GET), default streaming trailing usage chunk + explicit stream_options.include_usage=true/false, max_completion_tokens, seed, n=1, user verified via schemas, TLA+, and herald_tests";
        }
        objective {
            verify req012 : ClientCompatibilityEndpointsRequirement;
        }
    }

    verification def VerifyREQ013_ToolCalling {
        doc /* Discharged by model/tla/ToolCallParser.tla (TLC: NoToolMarkupLeakInv, CompleteToolCallsRecoveredInv, FlushedBufferEmptyInv, EventuallyFlushed), test_schemas.py (test_tool_calling_schemas_req013), herald_tests (testToolCallingEndToEnd incl. truncated/EOF-recovery/restart/consecutive/literal regressions and formatQwen4ChatPrompt verbatim system/user/tool whitespace preservation), and live Qwen3.5-4B / Qwen4-35B-A3B gfx1200 multi-turn edit_file tool calling verification. */
        @VerificationTrace {
            requirementId = "REQ-013";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/ToolCalling.hpp, src/ToolCalling.cpp, include/herald/RequestHandler.hpp, src/RequestHandler.cpp, include/herald/ResponseSerializer.hpp, src/ResponseSerializer.cpp, src/Qwen35Runner.cpp, src/Qwen4ExpRunner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/ToolCallParser.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "ToolCallParser.tla (NoToolMarkupLeakInv, CompleteToolCallsRecoveredInv), OpenAI tools/tool_choice validation, Qwen3.5/Qwen4 XML <tools>/<tool_call>/<tool_response> ChatML formatting (preserving system/user/tool whitespace verbatim and trimming only assistant turns), unique per-turn IDs, EOF/restart/consecutive recovery, truncated markup suppression, streaming/non-streaming tool_calls with finish_reason=tool_calls, and live 3-trial Qwen4 multi-turn edit_file verification passed";
        }
        objective {
            verify req013 : ToolCallingRequirement;
        }
    }

    verification def VerifyREQ014_BoundedAdmissionQueue {
        doc /* Discharged by herald_tests (testBoundedAdmissionQueue: FIFO order, queue-full 429, timeout 429, TcpServer::requestStop wakeup) and live multi-client AMD gfx1200 concurrency test. */
        @VerificationTrace {
            requirementId = "REQ-014";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/ModelRunner.hpp, src/ModelRunner.cpp, include/herald/Qwen35Runner.hpp, src/Qwen35Runner.cpp, src/TcpServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "Zero-allocation FIFO AdmissionQueue with --max-queued, --queue-timeout-ms, 429 backpressure, and SIGINT/SIGTERM waiter wakeup verified";
        }
        objective {
            verify req014 : BoundedAdmissionQueueRequirement;
        }
    }

    verification def VerifyREQ015_StructuredOutputs {
        doc /* Discharged by JsonConstraint.tla (TLC), json_tests, test_schemas.py (test_response_format_schemas_req015), herald_tests (testStructuredOutputs), and live Qwen3.5-4B gfx1200 verification. */
        @VerificationTrace {
            requirementId = "REQ-015";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/RequestHandler.hpp, src/RequestHandler.cpp, src/Qwen35Runner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "response_format (text, json_object, json_schema) schema validation and byte-level PDA token-level constrained decoding verified";
        }
        objective {
            verify req015 : StructuredOutputsRequirement;
        }
    }

    verification def VerifyREQ016_ReasoningContentExtraction {
        doc /* Discharged by test_schemas.py (test_reasoning_content_schemas_req016), herald_tests (testReasoningContentExtraction, testToolCallingEndToEnd startsInThinking sync), and live Qwen3.5-4B / Qwen4-35B-A3B gfx1200 thinking + json_schema tests. */
        @VerificationTrace {
            requirementId = "REQ-016";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/ToolCalling.hpp, src/ToolCalling.cpp, include/herald/ResponseSerializer.hpp, src/ResponseSerializer.cpp, src/InferenceServer.cpp, src/Qwen35Runner.cpp, src/Qwen4ExpRunner.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "StreamingThinkingParser extracts Qwen3.5/Qwen4 <think>...</think> into message.reasoning_content and delta.reasoning_content, syncs startsInThinking with resolved reasoning_effort, and keeps content clean for tool calls and json_schema";
        }
        objective {
            verify req016 : ReasoningContentExtractionRequirement;
        }
    }

    verification def VerifyREQ017_HttpTransportErgonomics {
        doc /* Discharged by HttpTest, fuzz_http (ASan+UBSan), herald_tests (testHttpTransportErgonomics), and live gfx1200 CORS+chunked+keep-alive test. */
        @VerificationTrace {
            requirementId = "REQ-017";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/TcpServer.hpp, src/TcpServer.cpp, src/InferenceServer.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "CORS OPTIONS 204 preflight, Access-Control-Allow-* headers, bounded Transfer-Encoding: chunked request decoding with TE+CL smuggling defense, and HTTP/1.1 keep-alive verified";
        }
        objective {
            verify req017 : HttpTransportErgonomicsRequirement;
        }
    }

    verification def VerifyREQ018_OperationalTelemetry {
        doc /* Discharged by herald_tests (testOperationalTelemetry, runner timing checks) and live gfx1200 /metrics + --log-requests verification including runner-measured prefill_ms/decode_ms, uncached prefill_tokens_per_sec (prompt_tokens - cached_tokens), and parser-buffer-immune decode_tokens_per_sec access-log fields. */
        @VerificationTrace {
            requirementId = "REQ-018";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/Types.hpp, src/Types.cpp, include/herald/ModelRunner.hpp, include/herald/InferenceServer.hpp, src/InferenceServer.cpp, src/Qwen35Runner.cpp, src/Qwen4ExpRunner.cpp, src/RequestHandler.cpp, src/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "Unauthenticated GET /metrics Prometheus exposition (0.0.4) with lock-free counters and structured compact JSON access logging (--log-requests, incl. prefill_ms/decode_ms, uncached prefill_tokens_per_sec, and parser-buffer-immune decode_tokens_per_sec) verified";
        }
        objective {
            verify req018 : OperationalTelemetryRequirement;
        }
    }

    verification def VerifyREQ019_MultiArchitectureGGUF {
        doc /* Discharged by lib/gguf/model/GgufLoader.tla, model/tla/PrefixCacheSync.tla (TLC: LiveTokensSoundnessInv, NoStaleStateCorruptionInv, EventuallyDone incl. pending_snapshot), gguf_tests (BF16/IQ4_NL/IQ4_XS, typed array getters, ShardedModel), tokenizer_tests (formatQwen4Chat, QwenPreTokenizationAndIgnoreMerges, Qwen4VocabularyIfPresent), herald_tests (testPipelineLayerPlacementOverflow, testQwen4ExpDualDevicePipelinedPrefill, testQwen4ExpSyntheticForward, kvGrowStep=4 reallocation regression, Turn-2 prefix-cache parity, TP=2 parity), and live 2-shard Qwen4-35B-A3B-UD-Q4_K_M verification on dual gfx1200 + Zen 3. */
        @VerificationTrace {
            requirementId = "REQ-019";
            subsystem = "runner";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/Qwen4ExpRunner.hpp, src/Qwen4ExpRunner.cpp, src/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/PrefixCacheSync.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "GgufLoader.tla, PrefixCacheSync.tla (incl. pending_snapshot, LiveTokensSoundnessInv, NoStaleStateCorruptionInv), tokenizer_tests (Qwen3.5/Qwen4 regex pre-tokenization and qwen4 ignore_merges), Release default CMake build, topology-aware --gpus auto ordering and exact free-VRAM ledger with overflow-safe proportional multi-GPU layer placement (testPipelineLayerPlacementOverflow), on-device Layer-1 PLE, dispatch pruning (headRmsNormSigmoidMul, fusedSwiGluQ4K/Q5K/Q6K), dual-GPU chunk-pipelined prefill (testQwen4ExpDualDevicePipelinedPrefill), --kv-grow/--no-kv-grow (verified with kvGrowStep=4 regression test in herald_tests) and --kv-streaming (PinnedHostZeroCopy above 32K), on-GPU f32ToF16 ssmState prefix snapshots, --ubatch <64..2048> (default 512) with 2-slot VRAM cold-expert staging ring, native device F16 2D projection storage, blk.40 MTP (DeviceLocal preferred with PinnedHostZeroCopy fallback), --moe-profile/--moe-profile-out/--pcie-frac/--mtp-p-min/--pipeline-windows CLI options, QSA sparse FlashAttention, and dual-GPU PP/TP verified";
        }
        objective {
            verify req019 : MultiArchitectureGGUFRequirement;
        }
    }

    verification def VerifyREQ020_DraftlessSpeculativeDecoding {
        doc /* Discharged by lib/speculative/model/NgramProposer.tla, speculative_tests, and herald_tests (testDraftlessSpeculativeQwen35, testDraftlessSpeculativeQwen4Exp PP and TP=2 parity). */
        @VerificationTrace {
            requirementId = "REQ-020";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/Qwen35Runner.hpp, src/Qwen35Runner.cpp, include/herald/Qwen4ExpRunner.hpp, src/Qwen4ExpRunner.cpp, src/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "NgramProposer.tla (35 states: StateCountBoundedInv, CommittedAlignmentInv, RollbackExactnessInv, GreedyEquivalenceInv), lib/speculative SAM/PLD + ngram-simple + ngram-map-k unit suite, bit-exact greedy parity tests on Qwen35 and Qwen4Exp (PP and TP=2), and live dual-gfx1200 + Zen 3 CPU benchmarks (benchmarks/QWEN4_OPT6_SAM_PLD.md) verified";
        }
        objective {
            verify req020 : DraftlessSpeculativeDecodingRequirement;
        }
    }

    verification def VerifyREQ021_DFlash2BlockSpeculative {
        doc /* Discharged by herald_tests (testDFlash2SyntheticDraftAndParity) and live dual-gfx1200 verification with dflash2-Qwen4-35B-A3B-Q8_0.gguf. */
        @VerificationTrace {
            requirementId = "REQ-021";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "include/herald/DFlash2Drafter.hpp, src/DFlash2Drafter.cpp, include/herald/Qwen4ExpRunner.hpp, src/Qwen4ExpRunner.cpp, src/main.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "model/tla/HeraldServer.tla";
            runtimeTest = "src/tests/HeraldServerTest.cpp";
        }
        subject server : InferenceServer;
        attribute result : VerificationRecord {
            :>> verdict = "pass";
            :>> evidence = "DFlash2 GGUF v3 loader, target-layer hcStreamMean tapping, grouped dynamic causal conv, low-rank candidate path selector, exact greedy rollback verification (testDFlash2SyntheticDraftAndParity), and live Qwen4-35B-A3B + dflash2-Q8_0.gguf verified";
        }
        objective {
            verify req021 : DFlash2BlockSpeculativeRequirement;
        }
    }
}
