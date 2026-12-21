package SpeculativeStandards {
    doc /* Standalone normative standards catalog for the reusable draftless speculative decoding library.
           Scoped strictly to Herald requirements REQ-007, REQ-010, REQ-011, and REQ-020. */
    private import ScalarValues::*;

    item def NormativeSpecification {
        doc /* Metadata item describing an external normative standard or specification governing lib/speculative. */
        attribute identifier : String;
        attribute title : String;
        attribute version : String;
        attribute uri : String;
    }

    metadata def NormativeRef {
        doc /* Clause-level citation annotation applied directly to lib/speculative requirement definitions. */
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

    item SAM_Decoding_Spec : NormativeSpecification {
        doc /* Draftless Suffix Automaton (SAM) and Prompt Lookup Decoding (PLD) speculative decoding reference. */
        :>> identifier = "SAM-Decoding / Prompt Lookup Decoding";
        :>> title = "SAM-Decoding: Speculative Decoding via Suffix Automaton & Prompt Lookup Decoding";
        :>> version = "2024";
        :>> uri = "https://arxiv.org/abs/2411.10666";
    }

    item ISO_IEC_14882_2024_Cpp23 : NormativeSpecification {
        doc /* ISO/IEC 14882:2024 C++23 language and standard library specification. */
        :>> identifier = "ISO/IEC 14882:2024";
        :>> title = "Programming Languages — C++ (C++23)";
        :>> version = "2024";
        :>> uri = "https://www.iso.org/standard/83626.html";
    }
}

package SpeculativeTypes {
    doc /* Value types and enumerations for lib/speculative (REQ-010, REQ-011, REQ-020). */
    private import ScalarValues::*;

    enum def ProposerKind {
        doc /* Supported draftless speculative proposer strategies. */
        enum off;
        enum simple;
        enum map_k;
        enum sam;
    }

    attribute def ProposerProfile {
        doc /* Memory-boundedness, alignment, and greedy-equivalence guarantees of NgramProposer. */
        attribute enforces_bounded_index : Boolean;
        attribute guarantees_follower_exists : Boolean;
        attribute preserves_exact_greedy : Boolean;
        attribute enforces_zero_refeed_rollback : Boolean;
    }

    attribute def LibraryImplementationProfile {
        doc /* Language standard, dependency budget, and isolation profile for lib/speculative. */
        attribute language_standard : String;
        attribute third_party_dep_count : Natural;
        attribute has_herald_back_deps : Boolean;
    }
}

package SpeculativeRequirements {
    doc /* Scoped requirements for lib/speculative derived from Herald REQ-007, REQ-010, REQ-011, and REQ-020. */
    private import SpeculativeTypes::*;
    private import SpeculativeStandards::*;

    requirement def <'SPEC-001'> BoundedProposerIndexRequirement {
        doc /* MapK and SAM indexes shall enforce strict memory bounds and index only positions guaranteed to have at least one follower token. */
        @NormativeRef {
            spec_name = "SAM-Decoding / Prompt Lookup Decoding";
            clause = "Bounded online Suffix Automaton and position-indexed n-gram lookup";
            uri = "https://arxiv.org/abs/2411.10666";
        }
        subject profile : ProposerProfile;
        require constraint {
            profile.enforces_bounded_index and profile.guarantees_follower_exists
        }
    }

    requirement def <'SPEC-002'> ExactGreedyVerifyRollbackRequirement {
        doc /* Draftless verification shall emit only target-confirmed greedy tokens, restore recurrent state to the exact accepted prefix on mismatch, and observe only committed tokens. */
        @NormativeRef {
            spec_name = "SAM-Decoding / Prompt Lookup Decoding";
            clause = "Speculative greedy accept-prefix verification and exact rollback";
            uri = "https://arxiv.org/abs/2411.10666";
        }
        subject profile : ProposerProfile;
        require constraint {
            profile.preserves_exact_greedy and profile.enforces_zero_refeed_rollback
        }
    }

    requirement def <'SPEC-003'> StdlibOnlyIsolationRequirement {
        doc /* lib/speculative shall use ISO/IEC 14882:2024 C++23 and the C++ standard library exclusively, with zero third-party dependencies and zero back-dependencies on Herald headers. */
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

    dependency spec001_standards from BoundedProposerIndexRequirement to SAM_Decoding_Spec;
    dependency spec002_standards from ExactGreedyVerifyRollbackRequirement to SAM_Decoding_Spec;
    dependency spec003_standards from StdlibOnlyIsolationRequirement to ISO_IEC_14882_2024_Cpp23;
}

package SpeculativeBlocks {
    doc /* Structural contract for the standalone NgramProposerComponent (REQ-010, REQ-011, REQ-020). */
    private import SpeculativeTypes::*;
    private import SpeculativeRequirements::*;

    part def NgramProposerComponent {
        doc /* Self-contained draftless SAM/PLD, ngram-simple, and ngram-map-k proposer library. */
        attribute proposer_profile : ProposerProfile;
        attribute implementation : LibraryImplementationProfile;

        assert satisfy requirement spec001 : BoundedProposerIndexRequirement by proposer_profile;
        assert satisfy requirement spec002 : ExactGreedyVerifyRollbackRequirement by proposer_profile;
        assert satisfy requirement spec003 : StdlibOnlyIsolationRequirement by implementation;
    }
}

package SpeculativeVerification {
    doc /* Verification objectives for lib/speculative requirements SPEC-001..SPEC-003 (REQ-007, REQ-010, REQ-011, REQ-020). */
    private import SpeculativeRequirements::*;
    private import SpeculativeBlocks::*;
    private import SpeculativeStandards::*;

    verification def VerifySPEC001_BoundedProposerIndex {
        doc /* Discharged by NgramProposer.tla (StateCountBoundedInv) and SpeculativeTest bounded-index tests. */
        @VerificationTrace {
            requirementId = "SPEC-001";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/speculative/include, lib/speculative/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/speculative/model/NgramProposer.tla";
            runtimeTest = "lib/speculative/tests/SpeculativeTest.cpp";
        }
        subject prop : NgramProposerComponent;
        objective {
            verify spec001 : BoundedProposerIndexRequirement;
        }
    }

    verification def VerifySPEC002_ExactGreedyVerifyRollback {
        doc /* Discharged by NgramProposer.tla (CommittedAlignmentInv, RollbackExactnessInv, GreedyEquivalenceInv) and SpeculativeTest. */
        @VerificationTrace {
            requirementId = "SPEC-002";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/speculative/include, lib/speculative/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/speculative/model/NgramProposer.tla";
            runtimeTest = "lib/speculative/tests/SpeculativeTest.cpp";
        }
        subject prop : NgramProposerComponent;
        objective {
            verify spec002 : ExactGreedyVerifyRollbackRequirement;
        }
    }

    verification def VerifySPEC003_StdlibOnlyIsolation {
        doc /* Discharged by DAG isolation audit and zero-dependency CMake target build. */
        @VerificationTrace {
            requirementId = "SPEC-003";
            subsystem = "speculative";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/speculative/CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/speculative/tests/SpeculativeTest.cpp";
        }
        subject prop : NgramProposerComponent;
        objective {
            verify spec003 : StdlibOnlyIsolationRequirement;
        }
    }
}
