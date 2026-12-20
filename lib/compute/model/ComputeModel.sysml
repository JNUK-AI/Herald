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

    item ISO_IEC_14882_2024_Cpp23 : NormativeSpecification {
        doc /* ISO/IEC 14882:2024 C++23 language and standard library specification. */
        :>> identifier = "ISO/IEC 14882:2024";
        :>> title = "Programming Languages — C++ (C++23)";
        :>> version = "2024";
        :>> uri = "https://www.iso.org/standard/83626.html";
    }

    item GGUF_v3_Spec : NormativeSpecification {
        doc /* GGML Universal File Format v3 Q4_K/Q6_K super-block layouts consumed by quantized matvec ops. */
        :>> identifier = "GGUF v3";
        :>> title = "GGML Universal File Format Specification (v3, Q4_K/Q6_K)";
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
        attribute checks_shapes_and_bounds : Boolean;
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
        doc /* Every buffer allocation shall have positive size, reject invalid/freed handles, and bounds-check every transfer and kernel access before execution. */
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
        doc /* Backends shall support matrix-vector multiplication over F32, Q4_K, Q5_K, and Q6_K super-block weights with checked dimensions. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "K-Quant Super-Blocks (Q4_K, Q5_K, Q6_K, QK_K = 256)";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        subject profile : KernelDispatchProfile;
        require constraint {
            profile.supports_quantized_matvec and profile.checks_shapes_and_bounds
        }
    }

    requirement def <'COMP-003'> HybridAttentionOpsRequirement {
        doc /* Backends shall provide RMSNorm, RoPE, SiLU*Mul, softmax, add, Gated DeltaNet recurrent step, and Grouped Query Attention primitives required by Qwen3.5-4B. */
        @NormativeRef {
            spec_name = "Qwen3.5-4B";
            clause = "Hybrid 3:1 Gated DeltaNet + full GQA operator set";
            uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
        }
        subject profile : KernelDispatchProfile;
        require constraint {
            profile.supports_gated_deltanet
            and profile.supports_gqa_attention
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

    dependency comp001_standards from BufferSafetyRequirement to ISO_IEC_14882_2024_Cpp23;
    dependency comp002_standards from QuantizedMatVecRequirement to GGUF_v3_Spec;
    dependency comp003_standards from HybridAttentionOpsRequirement to Qwen35_ModelSpec;
    dependency comp004_standards from StdlibOnlyIsolationRequirement to ISO_IEC_14882_2024_Cpp23;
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
    }
}

package ComputeVerification {
    doc /* Verification objectives for lib/compute requirements COMP-001..COMP-004 (REQ-007, REQ-008, REQ-009, REQ-010, REQ-011). */
    private import ComputeRequirements::*;
    private import ComputeBlocks::*;

    verification def VerifyCOMP001_BufferSafety {
        doc /* Discharged by TLC invariants NoDispatchAfterFreeInv, ClosedRequiresNoLiveBufferInv, and ComputeTest buffer lifecycle/bounds checks. */
        subject hal : ComputeHal;
        objective {
            verify comp001 : BufferSafetyRequirement;
        }
    }

    verification def VerifyCOMP002_QuantizedMatVec {
        doc /* Discharged by ComputeTest verifying matVecF32, matVecQ4K, matVecQ5K, and matVecQ6K accuracy and shape validation. */
        subject hal : ComputeHal;
        objective {
            verify comp002 : QuantizedMatVecRequirement;
        }
    }

    verification def VerifyCOMP003_HybridAttentionOps {
        doc /* Discharged by ComputeTest verifying add, rmsNorm, siluMul, softmax, rope, gatedDeltaNetStep, and gqaAttention accuracy and parameter checks. */
        subject hal : ComputeHal;
        objective {
            verify comp003 : HybridAttentionOpsRequirement;
        }
    }

    verification def VerifyCOMP004_StdlibOnlyIsolation {
        doc /* Discharged by CMake build configuration and check_library_isolation() confirming zero third-party or Herald back-dependencies. */
        subject hal : ComputeHal;
        objective {
            verify comp004 : StdlibOnlyIsolationRequirement;
        }
    }
}
