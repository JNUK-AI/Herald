package TokenizerStandards {
    doc /* Standalone normative standards catalog for the reusable GPT-2 byte-level BPE tokenizer library.
           Scoped strictly to Herald requirements REQ-007, REQ-009, REQ-010, and REQ-011. */
    private import ScalarValues::*;

    item def NormativeSpecification {
        doc /* Metadata item describing an external normative standard or specification governing lib/tokenizer. */
        attribute identifier : String;
        attribute title : String;
        attribute version : String;
        attribute uri : String;
    }

    metadata def NormativeRef {
        doc /* Clause-level citation annotation applied directly to lib/tokenizer requirement definitions. */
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
        doc /* GGML Universal File Format v3 tokenizer metadata keys (tokens, token_type, merges, eos_token_id). */
        :>> identifier = "GGUF v3";
        :>> title = "GGML Universal File Format Specification (v3, Tokenizer Metadata)";
        :>> version = "v3";
        :>> uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
    }

    item RFC_3629_UTF8 : NormativeSpecification {
        doc /* IETF RFC 3629 UTF-8 encoding specification for lossless byte-level round-trip decoding. */
        :>> identifier = "RFC 3629";
        :>> title = "UTF-8, a transformation format of ISO 10646";
        :>> version = "2003";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc3629";
    }

    item ISO_IEC_14882_2024_Cpp23 : NormativeSpecification {
        doc /* ISO/IEC 14882:2024 C++23 language and standard library specification. */
        :>> identifier = "ISO/IEC 14882:2024";
        :>> title = "Programming Languages — C++ (C++23)";
        :>> version = "2024";
        :>> uri = "https://www.iso.org/standard/83626.html";
    }
}

package TokenizerTypes {
    doc /* Value types and enumerations for the standalone BPE tokenizer (REQ-009, REQ-010, REQ-011). */
    private import ScalarValues::*;

    enum def TokenClass {
        doc /* Classification of vocabulary entries per GGUF tokenizer.ggml.token_type. */
        enum normal;
        enum unknown;
        enum control;
        enum user_defined;
        enum byte;
    }

    item def TokenizerVocabulary {
        doc /* Structural properties of a loaded GGUF v3 BPE vocabulary and merge table. */
        attribute is_non_empty : Boolean;
        attribute has_valid_ids : Boolean;
        attribute preserves_special_tokens : Boolean;
    }

    attribute def EncodingProfile {
        doc /* Losslessness and stop-token handling guarantees of the BPE encoder/decoder. */
        attribute byte_round_trip_lossless : Boolean;
        attribute terminates_bpe_merges : Boolean;
        attribute recognizes_stop_tokens : Boolean;
    }

    attribute def LibraryImplementationProfile {
        doc /* Language standard, dependency budget, and isolation profile for lib/tokenizer. */
        attribute language_standard : String;
        attribute third_party_dep_count : Natural;
        attribute has_herald_back_deps : Boolean;
    }
}

package TokenizerRequirements {
    doc /* Scoped requirements for lib/tokenizer derived from Herald REQ-007, REQ-009, REQ-010, and REQ-011. */
    private import TokenizerTypes::*;
    private import TokenizerStandards::*;

    requirement def <'TOK-001'> GgufVocabularyLoadRequirement {
        doc /* The tokenizer shall load vocabulary tokens, token types, merge ranks, and stop token IDs from GGUF v3 metadata, rejecting empty or missing vocabularies. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "tokenizer.ggml.* metadata keys";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        subject vocab : TokenizerVocabulary;
        require constraint {
            vocab.is_non_empty and vocab.has_valid_ids
        }
    }

    requirement def <'TOK-002'> SpecialTokenPreservationRequirement {
        doc /* Control and user-defined special tokens (e.g., <|im_start|>, <|im_end|>, <think>, </think>) shall be matched verbatim before pre-tokenization and never fragmented by BPE merges. */
        @NormativeRef {
            spec_name = "GGUF v3";
            clause = "tokenizer.ggml.token_type (control=3, user_defined=4)";
            uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
        }
        subject vocab : TokenizerVocabulary;
        require constraint {
            vocab.preserves_special_tokens
        }
    }

    requirement def <'TOK-003'> LosslessByteRoundTripRequirement {
        doc /* GPT-2 byte-level BPE encoding and decoding shall terminate in finite merge steps and preserve arbitrary UTF-8 byte sequences losslessly. */
        @NormativeRef {
            spec_name = "RFC 3629";
            clause = "UTF-8 byte sequence preservation";
            uri = "https://www.rfc-editor.org/rfc/rfc3629";
        }
        subject profile : EncodingProfile;
        require constraint {
            profile.byte_round_trip_lossless
            and profile.terminates_bpe_merges
            and profile.recognizes_stop_tokens
        }
    }

    requirement def <'TOK-004'> StdlibOnlyIsolationRequirement {
        doc /* lib/tokenizer shall use ISO/IEC 14882:2024 C++23 and the C++ standard library exclusively (plus sibling lib/gguf), with zero third-party dependencies and zero back-dependencies on Herald headers. */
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

    dependency tok001_standards from GgufVocabularyLoadRequirement to GGUF_v3_Spec;
    dependency tok002_standards from SpecialTokenPreservationRequirement to GGUF_v3_Spec;
    dependency tok003_standards from LosslessByteRoundTripRequirement to RFC_3629_UTF8;
    dependency tok004_standards from StdlibOnlyIsolationRequirement to ISO_IEC_14882_2024_Cpp23;
}

package TokenizerBlocks {
    doc /* Structural contract for the standalone BpeTokenizerComponent (REQ-009, REQ-010, REQ-011). */
    private import TokenizerTypes::*;
    private import TokenizerRequirements::*;

    part def BpeTokenizerComponent {
        doc /* Self-contained GPT-2 byte-level BPE tokenizer and Qwen3.5 ChatML formatter backed by lib/gguf metadata. */
        item vocab : TokenizerVocabulary;
        attribute encoding_profile : EncodingProfile;
        attribute implementation : LibraryImplementationProfile;

        assert satisfy requirement tok001 : GgufVocabularyLoadRequirement by vocab;
        assert satisfy requirement tok002 : SpecialTokenPreservationRequirement by vocab;
        assert satisfy requirement tok003 : LosslessByteRoundTripRequirement by encoding_profile;
        assert satisfy requirement tok004 : StdlibOnlyIsolationRequirement by implementation;
    }
}

package TokenizerVerification {
    doc /* Verification objectives for lib/tokenizer requirements TOK-001..TOK-004 (REQ-007, REQ-009, REQ-010, REQ-011). */
    private import TokenizerRequirements::*;
    private import TokenizerBlocks::*;
    private import TokenizerStandards::*;

    verification def VerifyTOK001_GgufVocabularyLoad {
        doc /* Discharged by TokenizerTest verifying vocabulary loading and empty/invalid metadata rejection. */
        @VerificationTrace {
            requirementId = "TOK-001";
            subsystem = "tokenizer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/tokenizer/include, lib/tokenizer/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/tokenizer/model/BpeTokenizer.tla";
            runtimeTest = "lib/tokenizer/tests/TokenizerTest.cpp";
        }
        subject tok : BpeTokenizerComponent;
        objective {
            verify tok001 : GgufVocabularyLoadRequirement;
        }
    }

    verification def VerifyTOK002_SpecialTokenPreservation {
        doc /* Discharged by TLC invariant SpecialTokenPreservedInv and TokenizerTest special-token exact-match checks. */
        @VerificationTrace {
            requirementId = "TOK-002";
            subsystem = "tokenizer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/tokenizer/include, lib/tokenizer/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/tokenizer/model/BpeTokenizer.tla";
            runtimeTest = "lib/tokenizer/tests/TokenizerTest.cpp";
        }
        subject tok : BpeTokenizerComponent;
        objective {
            verify tok002 : SpecialTokenPreservationRequirement;
        }
    }

    verification def VerifyTOK003_LosslessByteRoundTrip {
        doc /* Discharged by TLC invariants ValidTokenIdsInv, RoundTripLosslessInv, temporal property MergeTerminationProp, and TokenizerTest round-trip tests. */
        @VerificationTrace {
            requirementId = "TOK-003";
            subsystem = "tokenizer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/tokenizer/include, lib/tokenizer/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/tokenizer/model/BpeTokenizer.tla";
            runtimeTest = "lib/tokenizer/tests/TokenizerTest.cpp";
        }
        subject tok : BpeTokenizerComponent;
        objective {
            verify tok003 : LosslessByteRoundTripRequirement;
        }
    }

    verification def VerifyTOK004_StdlibOnlyIsolation {
        doc /* Discharged by CMake build configuration and check_library_isolation() confirming zero third-party or Herald back-dependencies. */
        @VerificationTrace {
            requirementId = "TOK-004";
            subsystem = "tokenizer";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/tokenizer/CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/tokenizer/tests/TokenizerTest.cpp";
        }
        subject tok : BpeTokenizerComponent;
        objective {
            verify tok004 : StdlibOnlyIsolationRequirement;
        }
    }
}
