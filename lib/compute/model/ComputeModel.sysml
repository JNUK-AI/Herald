package ComputeStandards {
    doc /* Standalone normative standards catalog for the reusable compute-backend HAL and C++23 CPU reference backend.
           Scoped strictly to Herald requirements REQ-007, REQ-008, REQ-009, REQ-010, and REQ-011. */
    private import ScalarValues::*;

    item def NormativeSpecification {
        doc /* Metadata item describing an external normative standard or specification governing lib/compute. */
        attribute identifier : String;
        attribute title : String;
        attribute version : String;
        attribute uri : String;
    }

    metadata def NormativeRef {
        doc /* Clause-level citation annotation applied directly to lib/compute requirement definitions. */
        attribute spec_name : String;
        attribute clause : String;
        attribute uri : String;
    }

    metadata def VerificationTrace {
        doc /* Machine-readable traceability link from a requirement to component, formal proofs, and runtime tests. */
        attribute requirementId : String;
        attribute subsystem : String;
        attribute status : String;
        attribute targetPhase : String;
        attribute component : String;
        attribute smtProof : String;
        attribute bmcProof : String;
        attribute tlaModel : String;
        attribute runtimeTest : String;
    }

    item ISO_IEC_14882_2024_Cpp23 : NormativeSpecification {
        doc /* ISO/IEC 14882:2024 C++23 language and standard library specification. */
        :>> identifier = "ISO/IEC 14882:2024";
        :>> title = "Programming Languages — C++ (C++23)";
        :>> version = "2024";
        :>> uri = "https://www.iso.org/standard/83626.html";
    }

    item GGUF_v3_Spec : NormativeSpecification {
        doc /* GGML Universal File Format v3 Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS quantized block layouts consumed by quantized matvec and MoE ops. */
        :>> identifier = "GGUF v3";
        :>> title = "GGML Universal File Format Specification (v3, Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS)";
        :>> version = "v3";
        :>> uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
    }

    item Qwen35_ModelSpec : NormativeSpecification {
        doc /* Qwen3.5-4B hybrid Gated DeltaNet + full GQA + MTP architecture operator specification. */
        :>> identifier = "Qwen3.5-4B";
        :>> title = "Qwen3.5-4B Hybrid Gated DeltaNet + GQA + MTP Model Architecture";
        :>> version = "Qwen3.5-4B-Q4_K_M";
        :>> uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
    }

    item Qwen4_ModelSpec : NormativeSpecification {
        doc /* Qwen4-35B-A3B hybrid Hyper-Connections + PLE + DeltaNet + QSA + 256-expert Sparse MoE architecture operator specification. */
        :>> identifier = "Qwen4-35B-A3B";
        :>> title = "Qwen4-35B-A3B Hybrid Hyper-Connections + PLE + DeltaNet + QSA + 256-Expert Sparse MoE";
        :>> version = "Qwen4-35B-A3B-UD-Q4_K_M";
        :>> uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
    }

    item SysV_AMD64_ABI : NormativeSpecification {
        doc /* System V AMD64 ABI defining baseline x86-64 hardware capabilities including mandatory SSE2. */
        :>> identifier = "System V AMD64 ABI";
        :>> title = "System V Application Binary Interface AMD64 Architecture Processor Supplement";
        :>> version = "1.0";
        :>> uri = "https://gitlab.com/x86-psABIs/x86-64-ABI";
    }

    item AMD_Zen3_ISA : NormativeSpecification {
        doc /* AMD64 / Zen 3 processor programming specification governing AVX2, FMA3, and F16C kernel overrides. */
        :>> identifier = "AMD Zen 3 ISA";
        :>> title = "AMD64 Architecture / Zen 3 AVX2, FMA3, and F16C Extensions";
        :>> version = "Family 19h";
        :>> uri = "https://www.amd.com/en/developer/processor-programming-reference.html";
    }
}

package ComputeTypes {
    doc /* Value types and enumerations for the standalone compute HAL (REQ-008, REQ-009, REQ-010, REQ-011). */
    private import ScalarValues::*;

    enum def BackendKind {
        doc /* Supported compute-backend execution targets under the portable HAL. */
        enum cpu_reference;
        enum opencl;
        enum metal;
        enum native_gfx1200;
    }

    enum def BufferLifecycle {
        doc /* Monotonic lifecycle states of a compute buffer handle. */
        enum unallocated;
        enum allocated;
        enum freed;
    }

    item def ComputeBuffer {
        doc /* Handle and bounds-safety properties of a backend-managed device/host buffer. */
        attribute is_allocated : Boolean;
        attribute has_positive_size : Boolean;
        attribute is_within_bounds : Boolean;
    }

    attribute def KernelDispatchProfile {
        doc /* Operator coverage and validation guarantees of a Compute::Backend implementation. */
        attribute supports_quantized_matvec : Boolean;
        attribute supports_gated_deltanet : Boolean;
        attribute supports_gqa_attention : Boolean;
        attribute supports_sparse_moe_and_hc : Boolean;
        attribute supports_batched_prefill_ops : Boolean;
        attribute checks_shapes_and_bounds : Boolean;
        attribute supports_x86_64_baseline : Boolean;
    }

    attribute def LibraryImplementationProfile {
        doc /* Language standard, dependency budget, and isolation profile for lib/compute. */
        attribute language_standard : String;
        attribute third_party_dep_count : Natural;
        attribute has_herald_back_deps : Boolean;
    }
}

package ComputeRequirements {
    doc /* Scoped requirements for lib/compute derived from Herald REQ-007, REQ-008, REQ-009, REQ-010, and REQ-011. */
    private import ComputeTypes::*;
    private import ComputeStandards::*;

    requirement def <'COMP-001'> BufferSafetyRequirement {
        doc /* Every buffer allocation shall have positive size, reject invalid/freed handles, and bounds-check every transfer, device-to-device copyBuffer, and kernel access before execution. */
        @NormativeRef {
            spec_name = "ISO/IEC 14882:2024";
            clause = "Safe span/buffer bounds and defined memory access";
            uri = "https://www.iso.org/standard/83626.html";
        }
        subject buf : ComputeBuffer;
        require constraint {
            buf.is_allocated and buf.has_positive_size and buf.is_within_bounds
        }
    }

    requirement def <'COMP-002'> QuantizedMatVecRequirement {
        doc /* Backends shall support matrix-vector, batched matrix multiplication, expert-indexed Sparse MoE GEMV and fused SwiGLU (moeMatVec, moeFusedSwiGlu), expert-grouped MoE WMMA GEMM and fused SwiGLU (moeGroupedMatMul, moeGroupedFusedSwiGlu), and quantized host dot kernels (HostQuant / Zen 3 AVX2+FMA3+F16C) over F32, Q4_K, Q5_K, Q6_K, IQ4_XS (256-element / 136-byte), and Q8_0 (32-element) blocks with checked dimensions. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "K-Quant Super-Blocks (Q4_K, Q5_K, Q6_K, QK_K = 256), IQ4_XS (256 elems / 136 B), and Q8_0 (QK8_0 = 32)";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        subject profile : KernelDispatchProfile;
        require constraint {
            profile.supports_quantized_matvec and profile.checks_shapes_and_bounds
        }
    }

    requirement def <'COMP-003'> HybridAttentionOpsRequirement {
        doc /* Backends shall provide RMSNorm, RoPE, fused headRmsNormRope and kNormRopeKvStore, SiLU*Mul, softmax, add, Gated DeltaNet recurrent step, Grouped Query Attention (dense and sparse QSA), Hyper-Connections (groupedRmsNorm, hcActivateLo with optional fused loOnlyDst extraction, hcCombineStreams, hcResidualInject, hcResidualInjectAndNorm), Qwen4 MTP concat (mtpConcatHc), QSA indexer pooling and top-K selection (qsaAppendAndPoolKeys, qsaScoreAndSelectTopK), Sparse MoE (moeTopKRouter, moeBuildExpertSchedule, moeWeightedCombine), multi-GPU synchronization and FP16 All-Reduce helpers (flush, f32ToF16, f16ToF32), on-device sampling primitives (applyTokenPenalties, topKSelect), and batched prefill (copyFloatSliceBatch, batched HC/MoE/RoPE) primitives required by Qwen3.5-4B and Qwen4-35B-A3B. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "Hybrid 3:1 Gated DeltaNet + full GQA operator set";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        @NormativeRef {
            spec_name = "Qwen4-35B-A3B";
            clause = "Hybrid Hyper-Connections + PLE + DeltaNet + QSA + 256-expert Sparse MoE operator set";
            uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
        }
        subject profile : KernelDispatchProfile;
        require constraint {
            profile.supports_gated_deltanet
            and profile.supports_gqa_attention
            and profile.supports_sparse_moe_and_hc
            and profile.supports_batched_prefill_ops
            and profile.checks_shapes_and_bounds
        }
    }

    requirement def <'COMP-004'> StdlibOnlyIsolationRequirement {
        doc /* lib/compute shall use ISO/IEC 14882:2024 C++23 and the C++ standard library exclusively (plus sibling lib/gguf), with zero third-party dependencies and zero back-dependencies on Herald headers. */
        @NormativeRef {
            spec_name = "ISO/IEC 14882:2024";
            clause = "C++23 language, standard library, and header isolation";
            uri = "https://www.iso.org/standard/83626.html";
        }
        subject impl : LibraryImplementationProfile;
        require constraint {
            impl.language_standard == "ISO/IEC 14882:2024"
            and impl.third_party_dep_count == 0
            and not impl.has_herald_back_deps
        }
    }

    requirement def <'COMP-005'> KernelHierarchyRequirement {
        doc /* lib/compute shall separate portable kernels/generic/ (including qwen/qwen35/) from hardware-specific optimizations under kernels/<manufacturer>/<model>/, covering kernels/x86_64/generic/ (fused SSE2 and hybrid spin/sleep std::thread pool) and kernels/amd/zen3/ (CPUID/XGETBV-gated AVX2, FMA3, and F16C including quantized host dot kernels via HostQuant for Q4_K, Q5_K, Q6_K, Q8_0, and IQ4_XS). */
        @NormativeRef {
            spec_name = "ISO/IEC 14882:2024";
            clause = "Standard library std::thread, std::atomic, and portable scalar fallback";
            uri = "https://www.iso.org/standard/83626.html";
        }
        @NormativeRef {
            spec_name = "System V AMD64 ABI";
            clause = "Baseline x86-64 ISA with mandatory SSE2 vector instructions";
            uri = "https://gitlab.com/x86-psABIs/x86-64-ABI";
        }
        @NormativeRef {
            spec_name = "AMD Zen 3 ISA";
            clause = "AVX2, FMA3, and F16C runtime-detected via CPUID/XGETBV";
            uri = "https://www.amd.com/en/developer/processor-programming-reference.html";
        }
        subject profile : KernelDispatchProfile;
        require constraint {
            profile.supports_x86_64_baseline and profile.checks_shapes_and_bounds
        }
    }

    dependency comp001_standards from BufferSafetyRequirement to ISO_IEC_14882_2024_Cpp23;
    dependency comp002_standards from QuantizedMatVecRequirement to GGUF_v3_Spec;
    dependency comp003_standards from HybridAttentionOpsRequirement to Qwen35_ModelSpec, Qwen4_ModelSpec;
    dependency comp004_standards from StdlibOnlyIsolationRequirement to ISO_IEC_14882_2024_Cpp23;
    dependency comp005_standards from KernelHierarchyRequirement to ISO_IEC_14882_2024_Cpp23, SysV_AMD64_ABI, AMD_Zen3_ISA;
}

package ComputeBlocks {
    doc /* Structural contract for the standalone ComputeHal component (REQ-008, REQ-009, REQ-010, REQ-011). */
    private import ComputeTypes::*;
    private import ComputeRequirements::*;

    part def ComputeHal {
        doc /* Pluggable compute-backend HAL and portable C++23 CPU reference backend providing numerical ground truth for GPU kernels. */
        item active_buffer : ComputeBuffer;
        attribute dispatch_profile : KernelDispatchProfile;
        attribute implementation : LibraryImplementationProfile;

        assert satisfy requirement comp001 : BufferSafetyRequirement by active_buffer;
        assert satisfy requirement comp002 : QuantizedMatVecRequirement by dispatch_profile;
        assert satisfy requirement comp003 : HybridAttentionOpsRequirement by dispatch_profile;
        assert satisfy requirement comp004 : StdlibOnlyIsolationRequirement by implementation;
        assert satisfy requirement comp005 : KernelHierarchyRequirement by dispatch_profile;
    }
}

package ComputeVerification {
    doc /* Verification objectives for lib/compute requirements COMP-001..COMP-005 (REQ-007, REQ-008, REQ-009, REQ-010, REQ-011). */
    private import ComputeRequirements::*;
    private import ComputeBlocks::*;
    private import ComputeStandards::*;

    verification def VerifyCOMP001_BufferSafety {
        doc /* Discharged by TLC invariants NoDispatchAfterFreeInv, ClosedRequiresNoLiveBufferInv, and ComputeTest buffer lifecycle/bounds checks. */
        @VerificationTrace {
            requirementId = "COMP-001";
            subsystem = "compute";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/compute/include, lib/compute/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/compute/model/ComputeBackend.tla";
            runtimeTest = "lib/compute/tests/ComputeTest.cpp";
        }
        subject hal : ComputeHal;
        objective {
            verify comp001 : BufferSafetyRequirement;
        }
    }

    verification def VerifyCOMP002_QuantizedMatVec {
        doc /* Discharged by ComputeTest verifying matVecF32, matVecQ4K, matVecQ5K, matVecQ6K, matVecQ80, matMatQ80, IQ4_XS, moeMatVec, moeFusedSwiGlu, moeGroupedMatMul, moeGroupedFusedSwiGlu, quantized HostQuant dot kernels, and copyBuffer accuracy and shape/bounds validation. */
        @VerificationTrace {
            requirementId = "COMP-002";
            subsystem = "compute";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/compute/kernels";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/compute/model/ComputeBackend.tla";
            runtimeTest = "lib/compute/tests/ComputeTest.cpp";
        }
        subject hal : ComputeHal;
        objective {
            verify comp002 : QuantizedMatVecRequirement;
        }
    }

    verification def VerifyCOMP003_HybridAttentionOps {
        doc /* Discharged by ComputeTest verifying add, rmsNorm, siluMul, softmax, rope, gatedDeltaNetStep, gqaAttention (including F32, F16, Q8_0, and Q4_0 active KV cache formats), fused headRmsNormRope and kNormRopeKvStore, mtpConcatHc, QSA sparse attention (qsaAppendAndPoolKeys, qsaScoreAndSelectTopK, gqaAttentionSparse, gqaAttentionBatchSparse), Hyper-Connections (groupedRmsNorm, hcActivateLo with optional fused loOnlyDst extraction, hcCombineStreams, hcResidualInject, hcResidualInjectAndNorm), Sparse MoE (moeTopKRouter, moeBuildExpertSchedule, moeWeightedCombine), multi-GPU helpers (flush, f32ToF16, f16ToF32), on-device sampling primitives (applyTokenPenalties, topKSelect), and batched prefill (copyFloatSliceBatch, batched HC/MoE/RoPE) accuracy and parameter checks. */
        @VerificationTrace {
            requirementId = "COMP-003";
            subsystem = "compute";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/compute/kernels";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/compute/model/ComputeBackend.tla";
            runtimeTest = "lib/compute/tests/ComputeTest.cpp";
        }
        subject hal : ComputeHal;
        objective {
            verify comp003 : HybridAttentionOpsRequirement;
        }
    }

    verification def VerifyCOMP004_StdlibOnlyIsolation {
        doc /* Discharged by CMake build configuration and check_library_isolation() confirming zero third-party or Herald back-dependencies. */
        @VerificationTrace {
            requirementId = "COMP-004";
            subsystem = "compute";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/compute/CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/compute/tests/ComputeTest.cpp";
        }
        subject hal : ComputeHal;
        objective {
            verify comp004 : StdlibOnlyIsolationRequirement;
        }
    }

    verification def VerifyCOMP005_KernelHierarchy {
        doc /* Discharged by directory layout (lib/compute/kernels/generic/, kernels/x86_64/generic/, and kernels/amd/zen3/), detectCpuProfile() unit checks, and ComputeTest 3-way parity verification across generic, x86_64/generic, and amd/zen3 profiles (including Zen 3 AVX2+FMA3+F16C quantized HostQuant dot kernels for Q4_K, Q5_K, Q6_K, Q8_0, and IQ4_XS). */
        @VerificationTrace {
            requirementId = "COMP-005";
            subsystem = "compute";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/compute/kernels";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/compute/tests/ComputeTest.cpp";
        }
        subject hal : ComputeHal;
        objective {
            verify comp005 : KernelHierarchyRequirement;
        }
    }
}
