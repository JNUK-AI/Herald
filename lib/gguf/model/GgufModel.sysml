package GgufStandards {
    doc /* Standalone normative standards catalog for the reusable GGUF v3 reader and Q4_K/Q5_K/Q6_K library.
           Scoped strictly to Herald requirements REQ-007, REQ-009, REQ-010, and REQ-011. */
    private import ScalarValues::*;

    item def NormativeSpecification {
        doc /* Metadata item describing an external normative standard or specification governing lib/gguf. */
        attribute identifier : String;
        attribute title : String;
        attribute version : String;
        attribute uri : String;
    }

    metadata def NormativeRef {
        doc /* Clause-level citation annotation applied directly to lib/gguf requirement definitions. */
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

    item GGUF_v3_Spec : NormativeSpecification {
        doc /* GGML Universal File Format v3 binary specification and Q4_K/Q5_K/Q6_K super-block layouts. */
        :>> identifier = "GGUF v3";
        :>> title = "GGML Universal File Format Specification (v3, Q4_K/Q5_K/Q6_K)";
        :>> version = "v3";
        :>> uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
    }

    item POSIX_2017_Mmap : NormativeSpecification {
        doc /* IEEE Std 1003.1-2017 POSIX read-only file mapping (open, fstat, mmap, munmap). */
        :>> identifier = "POSIX.1-2017";
        :>> title = "IEEE Std 1003.1-2017 mmap / munmap Interface";
        :>> version = "2017";
        :>> uri = "https://pubs.opengroup.org/onlinepubs/9699919799/";
    }

    item ISO_IEC_14882_2024_Cpp23 : NormativeSpecification {
        doc /* ISO/IEC 14882:2024 C++23 language and standard library specification. */
        :>> identifier = "ISO/IEC 14882:2024";
        :>> title = "Programming Languages — C++ (C++23)";
        :>> version = "2024";
        :>> uri = "https://www.iso.org/standard/83626.html";
    }
}

package GgufTypes {
    doc /* Value types and enumerations for the standalone GGUF v3 library (REQ-009, REQ-010, REQ-011). */
    private import ScalarValues::*;

    enum def TensorQuantType {
        doc /* Core tensor element and quantization formats used by Qwen3.5-4B-Q4_K_M and Qwen4-35B-A3B-UD-Q4_K_M GGUF files. */
        enum f32;
        enum f16;
        enum bf16;
        enum q4_0;
        enum q8_0;
        enum q4_k;
        enum q5_k;
        enum q6_k;
        enum iq4_nl;
        enum iq4_xs;
    }

    enum def LoaderPhase {
        doc /* Lifecycle phases of the read-only GGUF file loader. */
        enum unopened;
        enum mapped;
        enum parsed;
        enum closed;
    }

    item def GgufFileArtifact {
        doc /* Structural and bounds-safety properties of a mapped GGUF v3 model file. */
        attribute has_valid_magic : Boolean;
        attribute is_version_three : Boolean;
        attribute has_valid_metadata : Boolean;
        attribute all_tensors_in_bounds : Boolean;
        attribute is_read_only_mapped : Boolean;
        attribute supports_sharded_files : Boolean;
    }

    attribute def QuantizationSupportProfile {
        doc /* Super-block dequantization capability profile required by Q4_K_M artifacts. */
        attribute supports_q4_k : Boolean;
        attribute supports_q6_k : Boolean;
        attribute super_block_size : Natural;
    }

    attribute def LibraryImplementationProfile {
        doc /* Language standard, dependency budget, and isolation profile for lib/gguf. */
        attribute language_standard : String;
        attribute third_party_dep_count : Natural;
        attribute has_herald_back_deps : Boolean;
    }
}

package GgufRequirements {
    doc /* Scoped requirements for lib/gguf derived from Herald REQ-007, REQ-009, REQ-010, and REQ-011. */
    private import GgufTypes::*;
    private import GgufStandards::*;

    requirement def <'GGUF-001'> HeaderAndMetadataParseRequirement {
        doc /* The GGUF reader shall validate the 'GGUF' magic bytes, enforce format version 3, and decode typed little-endian metadata KV pairs using strict memcpy reads. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "File Structure: Header & Metadata KV pairs";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        subject artifact : GgufFileArtifact;
        require constraint {
            artifact.has_valid_magic
            and artifact.is_version_three
            and artifact.has_valid_metadata
        }
    }

    requirement def <'GGUF-002'> MmapTensorBoundsSafetyRequirement {
        doc /* Read-only POSIX mmap file loading shall verify overflow-checked tensor offsets, dimensions, and byte sizes fit strictly within the mapped file bounds. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "Tensor Info Table & Alignment";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        @NormativeRef {
            spec_name = "POSIX.1-2017";
            clause = "mmap / munmap PROT_READ MAP_PRIVATE";
            uri = "https://pubs.opengroup.org/onlinepubs/9699919799/";
        }
        subject artifact : GgufFileArtifact;
        require constraint {
            artifact.is_read_only_mapped implies artifact.all_tensors_in_bounds
        }
    }

    requirement def <'GGUF-003'> Q4KAndQ6KDequantRequirement {
        doc /* The library shall define exact zero-padding layouts and dequantization routines for 256-element Q4_K (144-byte), Q5_K (176-byte), Q6_K (210-byte), and IQ4_XS (136-byte) super-blocks, 32-element Q8_0 (34-byte), Q4_0 (18-byte), and IQ4_NL (18-byte) blocks, plus BF16 and IEEE-754 float32ToFp16 / quantizeQ80 / quantizeQ40 encoders required by Qwen3.5-4B and Qwen4-35B-A3B. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "K-Quant Super-Blocks (Q4_K, Q5_K, Q6_K, IQ4_XS, QK_K = 256) and 32-elem blocks (Q8_0, Q4_0, IQ4_NL)";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        subject quant : QuantizationSupportProfile;
        require constraint {
            quant.supports_q4_k and quant.supports_q6_k and quant.super_block_size == 256
        }
    }

    requirement def <'GGUF-004'> StdlibOnlyIsolationRequirement {
        doc /* lib/gguf shall use ISO/IEC 14882:2024 C++23 and the C++ standard library exclusively (plus POSIX mmap), with zero third-party dependencies and zero back-dependencies on Herald headers. */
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

    requirement def <'GGUF-005'> ShardedGgufLoadingRequirement {
        doc /* The library shall open multi-shard GGUF v3 files via split.count / split.no / split.tensors.count metadata, validating sequential shard indices and exposing unified bounds-checked tensor lookup. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "Split GGUF Sharding Metadata (split.no, split.count, split.tensors.count)";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        @NormativeRef {
            spec_name = "POSIX.1-2017";
            clause = "mmap / munmap PROT_READ MAP_PRIVATE across shards";
            uri = "https://pubs.opengroup.org/onlinepubs/9699919799/";
        }
        subject artifact : GgufFileArtifact;
        require constraint {
            artifact.supports_sharded_files and artifact.all_tensors_in_bounds
        }
    }

    dependency gguf001_standards from HeaderAndMetadataParseRequirement to GGUF_v3_Spec;
    dependency gguf002_standards from MmapTensorBoundsSafetyRequirement to GGUF_v3_Spec, POSIX_2017_Mmap;
    dependency gguf003_standards from Q4KAndQ6KDequantRequirement to GGUF_v3_Spec;
    dependency gguf004_standards from StdlibOnlyIsolationRequirement to ISO_IEC_14882_2024_Cpp23;
    dependency gguf005_standards from ShardedGgufLoadingRequirement to GGUF_v3_Spec, POSIX_2017_Mmap;
}

package GgufBlocks {
    doc /* Structural contract for the standalone GgufReader component (REQ-009, REQ-010, REQ-011). */
    private import GgufTypes::*;
    private import GgufRequirements::*;

    part def GgufReader {
        doc /* Self-contained GGUF v3 binary parser, POSIX mmap RAII wrapper, and Q4_K/Q5_K/Q6_K super-block dequantizer. */
        item artifact : GgufFileArtifact;
        attribute quant_profile : QuantizationSupportProfile;
        attribute implementation : LibraryImplementationProfile;

        assert satisfy requirement gguf001 : HeaderAndMetadataParseRequirement by artifact;
        assert satisfy requirement gguf002 : MmapTensorBoundsSafetyRequirement by artifact;
        assert satisfy requirement gguf003 : Q4KAndQ6KDequantRequirement by quant_profile;
        assert satisfy requirement gguf004 : StdlibOnlyIsolationRequirement by implementation;
        assert satisfy requirement gguf005 : ShardedGgufLoadingRequirement by artifact;
    }
}

package GgufVerification {
    doc /* Verification objectives for lib/gguf requirements GGUF-001..GGUF-004 (REQ-007, REQ-009, REQ-010, REQ-011). */
    private import GgufRequirements::*;
    private import GgufBlocks::*;
    private import GgufStandards::*;

    verification def VerifyGGUF001_HeaderAndMetadataParse {
        doc /* Discharged by GgufTest verifying synthetic GGUF v3 parsing, metadata types, and rejection of bad magic/version/truncation. */
        @VerificationTrace {
            requirementId = "GGUF-001";
            subsystem = "gguf";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/gguf/include, lib/gguf/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/gguf/model/GgufLoader.tla";
            runtimeTest = "lib/gguf/tests/GgufTest.cpp";
        }
        subject reader : GgufReader;
        objective {
            verify gguf001 : HeaderAndMetadataParseRequirement;
        }
    }

    verification def VerifyGGUF002_MmapTensorBoundsSafety {
        doc /* Discharged by TLC invariants ClosedUnmappedInv, LoadedSoundnessInv, ReadyMappedInv, and GgufTest overflow/out-of-bounds/mmap tests. */
        @VerificationTrace {
            requirementId = "GGUF-002";
            subsystem = "gguf";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/gguf/include, lib/gguf/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/gguf/model/GgufLoader.tla";
            runtimeTest = "lib/gguf/tests/GgufTest.cpp";
        }
        subject reader : GgufReader;
        objective {
            verify gguf002 : MmapTensorBoundsSafetyRequirement;
        }
    }

    verification def VerifyGGUF003_Q4KAndQ6KDequant {
        doc /* Discharged by static_assert block sizes (144/176/210/34/18 bytes) and GgufTest numerical checks for fp16ToFloat32, float32ToFp16, dequantizeQ4K, dequantizeQ5K, dequantizeQ6K, quantizeQ80/dequantizeQ80, and quantizeQ40/dequantizeQ40. */
        @VerificationTrace {
            requirementId = "GGUF-003";
            subsystem = "gguf";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/gguf/include, lib/gguf/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/gguf/tests/GgufTest.cpp";
        }
        subject reader : GgufReader;
        objective {
            verify gguf003 : Q4KAndQ6KDequantRequirement;
        }
    }

    verification def VerifyGGUF004_StdlibOnlyIsolation {
        doc /* Discharged by CMake build configuration and check_library_isolation() confirming zero third-party or Herald back-dependencies. */
        @VerificationTrace {
            requirementId = "GGUF-004";
            subsystem = "gguf";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/gguf/CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/gguf/tests/GgufTest.cpp";
        }
        subject reader : GgufReader;
        objective {
            verify gguf004 : StdlibOnlyIsolationRequirement;
        }
    }

    verification def VerifyGGUF005_ShardedGgufLoading {
        doc /* Discharged by GgufTest verifying 2-shard ShardedModel loading, cross-shard tensor lookup, and rejection of invalid split.no/split.count sequences. */
        @VerificationTrace {
            requirementId = "GGUF-005";
            subsystem = "gguf";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/gguf/include/gguf/ShardedFile.hpp, lib/gguf/src/ShardedFile.cpp";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/gguf/model/GgufLoader.tla";
            runtimeTest = "lib/gguf/tests/GgufTest.cpp";
        }
        subject reader : GgufReader;
        objective {
            verify gguf005 : ShardedGgufLoadingRequirement;
        }
    }
}
