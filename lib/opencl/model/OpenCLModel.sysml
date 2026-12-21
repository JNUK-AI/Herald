package OpenCLStandards {
    doc /* Standalone normative standards catalog for the reusable dlopen OpenCL 1.2/3.0 backend.
           Scoped strictly to Herald requirements REQ-007, REQ-008, REQ-009, REQ-010, and REQ-011. */
    private import ScalarValues::*;

    item def NormativeSpecification {
        doc /* Metadata item describing an external normative standard or specification governing lib/opencl. */
        attribute identifier : String;
        attribute title : String;
        attribute version : String;
        attribute uri : String;
    }

    metadata def NormativeRef {
        doc /* Clause-level citation annotation applied directly to lib/opencl requirement definitions. */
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

    item Khronos_OpenCL_Spec : NormativeSpecification {
        doc /* Khronos OpenCL 1.2 / 3.0 compute API and C99 kernel language specification. */
        :>> identifier = "OpenCL 1.2 / 3.0";
        :>> title = "Khronos OpenCL 1.2 / 3.0 Specification";
        :>> version = "1.2 / 3.0";
        :>> uri = "https://registry.khronos.org/OpenCL/";
    }

    item POSIX_2024_Dlopen : NormativeSpecification {
        doc /* IEEE Std 1003.1-2024 (POSIX.1-2024) dynamic loading interface (dlopen, dlsym, dlclose). */
        :>> identifier = "POSIX.1-2024";
        :>> title = "IEEE Std 1003.1-2024 (POSIX.1-2024) Dynamic Linking";
        :>> version = "2024";
        :>> uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
    }

    item ISO_IEC_14882_2024_Cpp23 : NormativeSpecification {
        doc /* ISO/IEC 14882:2024 C++23 language and standard library specification. */
        :>> identifier = "ISO/IEC 14882:2024";
        :>> title = "Programming Languages — C++ (C++23)";
        :>> version = "2024";
        :>> uri = "https://www.iso.org/standard/83626.html";
    }

    item AMD_RDNA4_ISA : NormativeSpecification {
        doc /* AMD RDNA 4 (gfx1200) Instruction Set Architecture Reference Guide governing Wave32 kernel overrides. */
        :>> identifier = "AMD RDNA4 ISA";
        :>> title = "AMD RDNA4 Instruction Set Architecture Reference Guide";
        :>> version = "gfx1200";
        :>> uri = "https://gpuopen.com/amd-gpu-architecture-programming-documentation/";
    }
}

package OpenCLTypes {
    doc /* Value types and enumerations for the standalone OpenCL backend (REQ-008, REQ-009, REQ-010, REQ-011). */
    private import ScalarValues::*;

    enum def RuntimePhase {
        doc /* Monotonic lifecycle states of the dynamic OpenCL runtime handle. */
        enum unloaded;
        enum loaded;
        enum ready;
        enum closed;
    }

    item def OpenCLRuntimeArtifact {
        doc /* Loading, SDK-independence, multi-device enumeration, VRAM query, and cleanup properties of the dlopen OpenCL runtime. */
        attribute uses_dlopen : Boolean;
        attribute requires_link_time_sdk : Boolean;
        attribute releases_all_handles_on_close : Boolean;
        attribute supports_multi_device_enumeration : Boolean;
        attribute queries_device_global_mem_size : Boolean;
    }

    attribute def KernelParityProfile {
        doc /* Portability, generic/hardware separation, and CPU-oracle parity profile for the embedded OpenCL 1.2 kernels (generic/, qwen/qwen35/, and amd/gfx1200/ overrides). */
        attribute uses_opencl12_core_only : Boolean;
        attribute covers_all_hal_ops : Boolean;
        attribute matches_cpu_oracle : Boolean;
        attribute separates_generic_and_hw_kernels : Boolean;
        attribute supports_moe_and_hc_ops : Boolean;
    }

    attribute def LibraryImplementationProfile {
        doc /* Language standard, dependency budget, and isolation profile for lib/opencl. */
        attribute language_standard : String;
        attribute third_party_dep_count : Natural;
        attribute has_herald_back_deps : Boolean;
    }
}

package OpenCLRequirements {
    doc /* Scoped requirements for lib/opencl derived from Herald REQ-007, REQ-008, REQ-009, REQ-010, and REQ-011. */
    private import OpenCLTypes::*;
    private import OpenCLStandards::*;

    requirement def <'OCL-001'> DynamicLoaderRequirement {
        doc /* lib/opencl shall load the OpenCL ICD loader dynamically at runtime via POSIX.1-2024 dlopen/dlsym without requiring any link-time OpenCL SDK or third-party headers, and shall support runtime GPU device enumeration (enumerateDeviceCount / concurrent multi-device contexts) and CL_DEVICE_GLOBAL_MEM_SIZE VRAM budgeting. */
        @NormativeRef {
            spec_name = "POSIX.1-2024";
            clause = "dlopen, dlsym, dlclose";
            uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
        }
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "ICD Loader ABI (libOpenCL.so.1 / libOpenCL.so), clGetDeviceIDs, and CL_DEVICE_GLOBAL_MEM_SIZE";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject runtime : OpenCLRuntimeArtifact;
        require constraint {
            runtime.uses_dlopen
            and not runtime.requires_link_time_sdk
            and runtime.supports_multi_device_enumeration
            and runtime.queries_device_global_mem_size
        }
    }

    requirement def <'OCL-002'> OpenCL12KernelPortabilityRequirement {
        doc /* All 82 portable kernels under generic/ (Core.cl: 40, Quant.cl: 28) and generic/qwen/qwen35/ (Qwen35.cl: 14) shall use strictly OpenCL 1.2 C99 core features (portable across gfx1200, Polaris, Kepler, and Maxwell), cover core, fused headRmsNormRope and kNormRopeKvStore, Qwen4 MTP mtpConcatHc, QSA pooling/scoring/radix top-K selection/sparse GQA, FP16 All-Reduce conversion (herald_f32_to_f16, herald_f16_to_f32), on-device sampling (herald_apply_token_penalties, herald_topk_stage1, herald_topk_stage2), quantized matvec/matmat, Hyper-Connections (including fused herald_hc_residual_inject_and_norm and optional fused loOnlyDst extraction in herald_hc_activate_lo), Sparse MoE (router, CSR expert scheduler, expert GEMV, fused SwiGLU, weighted combine), and batched prefill slice ops, and match the Compute::CpuBackend oracle. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "OpenCL C 1.2 kernel language";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject parity : KernelParityProfile;
        require constraint {
            parity.uses_opencl12_core_only
            and parity.covers_all_hal_ops
            and parity.supports_moe_and_hc_ops
            and parity.matches_cpu_oracle
        }
    }

    requirement def <'OCL-003'> DeviceResourceSafetyRequirement {
        doc /* OpenCLBackend shall release all live cl_mem buffers, unmap and release any optional CL_MEM_ALLOC_HOST_PTR pinned staging buffer, and release kernels, program, command queue, context, and dlopen library handle deterministically on destruction. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "Object lifetime and reference counting";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        subject runtime : OpenCLRuntimeArtifact;
        require constraint {
            runtime.releases_all_handles_on_close
        }
    }

    requirement def <'OCL-004'> StdlibOnlyIsolationRequirement {
        doc /* lib/opencl shall use ISO/IEC 14882:2024 C++23 and the C++ standard library exclusively (plus sibling lib/compute and POSIX dlopen), with zero third-party dependencies and zero back-dependencies on Herald headers. */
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

    requirement def <'OCL-005'> HardwareModelKernelHierarchyRequirement {
        doc /* lib/opencl shall organize kernels into portable kernels/generic/ (including qwen/qwen35/) and separate hardware/model-specific optimization files under kernels/<manufacturer>/<model>/ (starting with kernels/amd/gfx1200/, providing 45 overrides including 16 Wave32 dense/MoE/small-batch GEMV and fused SwiGLU kernels using register-only __builtin_amdgcn_ds_bpermute butterfly reductions with zero LDS/reduction barriers, half-warp small-K Q5_K MoE GEMV, 7 4-wave multi-row CSR expert-deduplicated small-batch MoE kernels (scalar accumulators, cnt == 1 fast path, density-aware WMMA crossover), QSA WMMA prefill scorer (qsa_score_pools_wmma) and Wave32 decode scorer (qsa_score_pools_wave32), Wave32 small-batch Q8_0 matmat (matmat_small_q8_0, 8-token scalar tiles for B < 16), vectorized coalesced Q5_K/Q6_K loads, 4-block Q8_0 Wave32 GEMV, Wave32 ds_bpermute GQA-grouped Split-K decode attention (dense and QSA sparse), Wave32 batched sparse GQA head_dim=256, MTP/Split-K, register-resident gated_deltanet_batch, chunkwise WY BC=16 RDNA 4 WMMA gated_deltanet_wy_chunk16, tiled BQ=32 BK=16 RDNA 4 WMMA FlashAttention-2 gqa_flash_wmma_256, native RDNA 4 v_wmma_f32_16x16x16_f16 dense prefill GEMMs for Q4_K/Q5_K/Q6_K/Q8_0, and 7 expert-grouped MoE WMMA GEMM/SwiGLU kernels for Q4_K/Q5_K/Q6_K/IQ4_XS via cl_khr_fp16), selected dynamically via CL_DEVICE_VENDOR and CL_DEVICE_NAME with fallback to generic. */
        @NormativeRef {
            spec_name = "OpenCL 1.2 / 3.0";
            clause = "CL_DEVICE_VENDOR and CL_DEVICE_NAME device identification";
            uri = "https://registry.khronos.org/OpenCL/";
        }
        @NormativeRef {
            spec_name = "AMD RDNA4 ISA";
            clause = "Wave32 gfx1200 kernel overrides, cl_khr_fp16, and 16x16x16 WMMA prefill GEMMs";
            uri = "https://gpuopen.com/amd-gpu-architecture-programming-documentation/";
        }
        subject parity : KernelParityProfile;
        require constraint {
            parity.separates_generic_and_hw_kernels and parity.matches_cpu_oracle
        }
    }

    dependency ocl001_standards from DynamicLoaderRequirement to POSIX_2024_Dlopen, Khronos_OpenCL_Spec;
    dependency ocl002_standards from OpenCL12KernelPortabilityRequirement to Khronos_OpenCL_Spec;
    dependency ocl003_standards from DeviceResourceSafetyRequirement to Khronos_OpenCL_Spec;
    dependency ocl004_standards from StdlibOnlyIsolationRequirement to ISO_IEC_14882_2024_Cpp23;
    dependency ocl005_standards from HardwareModelKernelHierarchyRequirement to Khronos_OpenCL_Spec, AMD_RDNA4_ISA;
}

package OpenCLBlocks {
    doc /* Structural contract for the standalone OpenCLComputeBackend component (REQ-008, REQ-009, REQ-010, REQ-011). */
    private import OpenCLTypes::*;
    private import OpenCLRequirements::*;

    part def OpenCLComputeBackend {
        doc /* Self-contained dlopen OpenCL 1.2/3.0 Compute::Backend targeting AMD gfx1200, Polaris, NVIDIA Kepler, and Maxwell. */
        item runtime_artifact : OpenCLRuntimeArtifact;
        attribute parity_profile : KernelParityProfile;
        attribute implementation : LibraryImplementationProfile;

        assert satisfy requirement ocl001 : DynamicLoaderRequirement by runtime_artifact;
        assert satisfy requirement ocl002 : OpenCL12KernelPortabilityRequirement by parity_profile;
        assert satisfy requirement ocl003 : DeviceResourceSafetyRequirement by runtime_artifact;
        assert satisfy requirement ocl004 : StdlibOnlyIsolationRequirement by implementation;
        assert satisfy requirement ocl005 : HardwareModelKernelHierarchyRequirement by parity_profile;
    }
}

package OpenCLVerification {
    doc /* Verification objectives for lib/opencl requirements OCL-001..OCL-005 (REQ-007, REQ-008, REQ-009, REQ-010, REQ-011). */
    private import OpenCLRequirements::*;
    private import OpenCLBlocks::*;
    private import OpenCLStandards::*;

    verification def VerifyOCL001_DynamicLoader {
        doc /* Discharged by CMake build (zero OpenCL SDK link deps) and opencl_tests confirming graceful NotSupported when library path is absent, multi-device enumeration (enumerateDeviceCount), CL_DEVICE_GLOBAL_MEM_SIZE VRAM query support, and non-blocking command-queue flush() for multi-GPU concurrent dispatch. */
        @VerificationTrace {
            requirementId = "OCL-001";
            subsystem = "opencl";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/opencl/include, lib/opencl/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/opencl/model/OpenCLBackend.tla";
            runtimeTest = "lib/opencl/tests/OpenCLTest.cpp";
        }
        subject backend : OpenCLComputeBackend;
        objective {
            verify ocl001 : DynamicLoaderRequirement;
        }
    }

    verification def VerifyOCL002_OpenCL12KernelPortability {
        doc /* Discharged by opencl_tests verifying lib/opencl/kernels/ (127 embedded kernels: 82 portable OpenCL C 1.2 generic/ [Core.cl: 40, Quant.cl: 28] + qwen/qwen35/ [Qwen35.cl: 14], and 45 hardware-specialized amd/gfx1200/ overrides, Doxygen and WebKit clang-format gated) and live AMD gfx1200 CPU-oracle parity against Compute::CpuBackend. */
        @VerificationTrace {
            requirementId = "OCL-002";
            subsystem = "opencl";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/opencl/kernels";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/opencl/tests/OpenCLTest.cpp";
        }
        subject backend : OpenCLComputeBackend;
        objective {
            verify ocl002 : OpenCL12KernelPortabilityRequirement;
        }
    }

    verification def VerifyOCL003_DeviceResourceSafety {
        doc /* Discharged by TLC invariants ReadyRequiresProgramAndLibInv, ClosedReleasesAllInv, and opencl_tests buffer leak checks. */
        @VerificationTrace {
            requirementId = "OCL-003";
            subsystem = "opencl";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/opencl/include, lib/opencl/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/opencl/model/OpenCLBackend.tla";
            runtimeTest = "lib/opencl/tests/OpenCLTest.cpp";
        }
        subject backend : OpenCLComputeBackend;
        objective {
            verify ocl003 : DeviceResourceSafetyRequirement;
        }
    }

    verification def VerifyOCL004_StdlibOnlyIsolation {
        doc /* Discharged by CMake build configuration and check_library_isolation() confirming zero third-party or Herald back-dependencies. */
        @VerificationTrace {
            requirementId = "OCL-004";
            subsystem = "opencl";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/opencl/CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/opencl/tests/OpenCLTest.cpp";
        }
        subject backend : OpenCLComputeBackend;
        objective {
            verify ocl004 : StdlibOnlyIsolationRequirement;
        }
    }

    verification def VerifyOCL005_HardwareModelKernelHierarchy {
        doc /* Discharged by opencl_tests verifying detectHardwareProfile(), kernelSourcesForProfile(), and live CPU-oracle parity under both generic and amd/gfx1200 profiles (including 45 RDNA 4 overrides with Wave32 ds_bpermute zero-LDS/zero-barrier dense/MoE/small-batch GEMV and fused SwiGLU kernels, half-warp small-K Q5_K MoE GEMV, 7 4-wave multi-row CSR dedup small-batch MoE kernels (verified across cnt = 0..5, odd rows, and 64-expert tiling), QSA WMMA prefill scorer (qsa_score_pools_wmma) and Wave32 decode scorer (qsa_score_pools_wave32), Wave32 small-batch Q8_0 matmat (matmat_small_q8_0) and 64 KiB pinned PCIe staging, vectorized Q5_K/Q6_K loads, 4-block Q8_0 Wave32 GEMV, Wave32 ds_bpermute GQA-grouped Split-K decode attention (dense and QSA sparse), Wave32 batched sparse GQA head_dim=256, native 16x16x16 WMMA prefill GEMMs for Q4_K/Q5_K/Q6_K/Q8_0, 7 expert-grouped MoE WMMA GEMM/SwiGLU kernels for Q4_K/Q5_K/Q6_K/IQ4_XS, register-resident gated_deltanet_batch, chunkwise WY BC=16 WMMA gated_deltanet_wy_chunk16, and tiled BQ=32 BK=16 WMMA FlashAttention-2 gqa_flash_wmma_256). */
        @VerificationTrace {
            requirementId = "OCL-005";
            subsystem = "opencl";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/opencl/kernels";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/opencl/tests/OpenCLTest.cpp";
        }
        subject backend : OpenCLComputeBackend;
        objective {
            verify ocl005 : HardwareModelKernelHierarchyRequirement;
        }
    }
}
