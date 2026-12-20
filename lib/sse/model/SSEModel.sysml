package SSEStandards {
    doc /* Standalone normative standards catalog for the reusable SSE encoder library.
           Scoped strictly to Herald requirements REQ-003, REQ-007, REQ-010, and REQ-011. */
    private import ScalarValues::*;

    item def NormativeSpecification {
        doc /* Metadata item describing an external normative standard or specification governing lib/sse. */
        attribute identifier : String;
        attribute title : String;
        attribute version : String;
        attribute uri : String;
    }

    metadata def NormativeRef {
        doc /* Clause-level citation annotation applied directly to lib/sse requirement definitions. */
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

    item WHATWG_HTML_SSE : NormativeSpecification {
        doc /* WHATWG HTML Living Standard section 9.2 defining text/event-stream framing. */
        :>> identifier = "WHATWG HTML Living Standard §9.2";
        :>> title = "Server-Sent Events";
        :>> version = "Living Standard";
        :>> uri = "https://html.spec.whatwg.org/multipage/server-sent-events.html";
    }

    item OpenAIChatCompletionsStreaming : NormativeSpecification {
        doc /* OpenAI Chat Completions streaming chunk format and data: [DONE] terminator. */
        :>> identifier = "OpenAI Chat Completions API";
        :>> title = "Chat Completions Streaming API Reference";
        :>> version = "v1";
        :>> uri = "https://platform.openai.com/docs/api-reference/chat/streaming";
    }

    item RFC9112_HTTP11_Framing : NormativeSpecification {
        doc /* IETF HTTP/1.1 section 6 irreversible response header commitment rules. */
        :>> identifier = "RFC 9112";
        :>> title = "HTTP/1.1 Message Body Length and Header Commitment";
        :>> version = "June 2022";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc9112#section-6";
    }

    item ISO_IEC_14882_2024_Cpp23 : NormativeSpecification {
        doc /* ISO/IEC 14882:2024 C++23 language and standard library specification. */
        :>> identifier = "ISO/IEC 14882:2024";
        :>> title = "Programming Languages — C++ (C++23)";
        :>> version = "2024";
        :>> uri = "https://www.iso.org/standard/83626.html";
    }
}

package SSETypes {
    doc /* Value types and enumerations for the standalone SSE encoder library (REQ-003, REQ-010, REQ-011). */
    private import ScalarValues::*;

    enum def FrameKind {
        doc /* Classification of outbound SSE frames emitted by the encoder. */
        enum chunk;
        enum final_chunk;
        enum done_marker;
    }

    enum def StreamState {
        doc /* Monotonic lifecycle states of an outbound SSE stream. */
        enum open;
        enum finalized;
        enum closed;
    }

    item def EncodedFrame {
        doc /* Single outbound SSE event frame and its structural validation flags. */
        attribute kind : FrameKind;
        attribute payload : String;
        attribute is_non_empty : Boolean;
        attribute has_embedded_newline : Boolean;
    }

    attribute def StreamProfile {
        doc /* Lifecycle and post-commit invariants of an active SSE stream. */
        attribute stream_state : StreamState;
        attribute is_closed : Boolean;
        attribute done_emitted : Boolean;
        attribute allows_error_reset : Boolean;
    }

    attribute def LibraryImplementationProfile {
        doc /* Language standard, dependency budget, and isolation profile for lib/sse. */
        attribute language_standard : String;
        attribute third_party_dep_count : Natural;
        attribute has_herald_back_deps : Boolean;
    }
}

package SSERequirements {
    doc /* Scoped requirements for lib/sse derived from Herald REQ-003, REQ-007, REQ-010, and REQ-011. */
    private import SSETypes::*;
    private import SSEStandards::*;

    requirement def <'SSE-001'> DataFrameSyntaxRequirement {
        doc /* Outbound SSE data frames shall be formatted as 'data: <single-line-payload>\n\n' with non-empty payloads containing no embedded CR or LF characters. */
        @NormativeRef {
            spec_name = "WHATWG HTML Living Standard §9.2";
            clause = "§9.2.6 Interpreting an event stream";
            uri = "https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation";
        }
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "Streaming data event framing";
            uri = "https://platform.openai.com/docs/api-reference/chat/streaming";
        }
        subject encoded_frame : EncodedFrame;
        require constraint {
            encoded_frame.is_non_empty and not encoded_frame.has_embedded_newline
        }
    }

    requirement def <'SSE-002'> DoneTerminatorRequirement {
        doc /* An SSE stream shall close only after emitting a final_chunk frame followed immediately by 'data: [DONE]\n\n', and shall emit no frames after [DONE]. */
        @NormativeRef {
            spec_name = "OpenAI Chat Completions API";
            clause = "data: [DONE] terminal marker";
            uri = "https://platform.openai.com/docs/api-reference/chat/streaming";
        }
        @NormativeRef {
            spec_name = "WHATWG HTML Living Standard §9.2";
            clause = "§9.2.6 Interpreting an event stream";
            uri = "https://html.spec.whatwg.org/multipage/server-sent-events.html#event-stream-interpretation";
        }
        subject profile : StreamProfile;
        require constraint {
            profile.is_closed implies profile.done_emitted
        }
    }

    requirement def <'SSE-003'> PostCommitNoErrorResetRequirement {
        doc /* Once SSE streaming is active after HTTP 200 header commit, the encoder shall expose no HTTP error-status reset operation. */
        @NormativeRef {
            spec_name = "RFC 9112";
            clause = "§6 Message Body Length (irreversible header commit boundary)";
            uri = "https://www.rfc-editor.org/rfc/rfc9112#section-6";
        }
        subject profile : StreamProfile;
        require constraint {
            not profile.allows_error_reset
        }
    }

    requirement def <'SSE-004'> StdlibOnlyIsolationRequirement {
        doc /* lib/sse shall use ISO/IEC 14882:2024 C++23 and the C++ standard library exclusively, with zero third-party dependencies and zero back-dependencies on Herald headers. */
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

    dependency sse001_standards from DataFrameSyntaxRequirement to WHATWG_HTML_SSE, OpenAIChatCompletionsStreaming;
    dependency sse002_standards from DoneTerminatorRequirement to OpenAIChatCompletionsStreaming, WHATWG_HTML_SSE;
    dependency sse003_standards from PostCommitNoErrorResetRequirement to RFC9112_HTTP11_Framing;
    dependency sse004_standards from StdlibOnlyIsolationRequirement to ISO_IEC_14882_2024_Cpp23;
}

package SSEBlocks {
    doc /* Structural contract for the standalone SSEStreamEncoder component (REQ-003, REQ-010, REQ-011). */
    private import SSETypes::*;
    private import SSERequirements::*;

    part def SSEStreamEncoder {
        doc /* Stateful outbound text/event-stream encoder enforcing frame syntax, [DONE] termination, and no post-commit error reset. */
        item current_frame : EncodedFrame;
        attribute stream_profile : StreamProfile;
        attribute implementation : LibraryImplementationProfile;

        assert satisfy requirement sse001 : DataFrameSyntaxRequirement by current_frame;
        assert satisfy requirement sse002 : DoneTerminatorRequirement by stream_profile;
        assert satisfy requirement sse003 : PostCommitNoErrorResetRequirement by stream_profile;
        assert satisfy requirement sse004 : StdlibOnlyIsolationRequirement by implementation;
    }
}

package SSEVerification {
    doc /* Verification objectives for lib/sse requirements SSE-001..SSE-004 (REQ-003, REQ-007, REQ-010, REQ-011). */
    private import SSERequirements::*;
    private import SSEBlocks::*;
    private import SSEStandards::*;

    verification def VerifySSE001_DataFrameSyntax {
        doc /* Discharged by SSEEncoderTest verifying formatDataFrame output and empty/CR/LF rejection. */
        @VerificationTrace {
            requirementId = "SSE-001";
            subsystem = "sse";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/sse/include, lib/sse/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/sse/model/SSEEncoder.tla";
            runtimeTest = "lib/sse/tests/SSEEncoderTest.cpp";
        }
        subject encoder : SSEStreamEncoder;
        objective {
            verify sse001 : DataFrameSyntaxRequirement;
        }
    }

    verification def VerifySSE002_DoneTerminator {
        doc /* Discharged by TLC invariants DoneOnlyLastInv, NoChunkAfterFinalInv, ClosedImpliesDoneInv, DoneImpliesClosedInv, and SSEEncoderTest. */
        @VerificationTrace {
            requirementId = "SSE-002";
            subsystem = "sse";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/sse/include, lib/sse/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/sse/model/SSEEncoder.tla";
            runtimeTest = "lib/sse/tests/SSEEncoderTest.cpp";
        }
        subject encoder : SSEStreamEncoder;
        objective {
            verify sse002 : DoneTerminatorRequirement;
        }
    }

    verification def VerifySSE003_PostCommitNoErrorReset {
        doc /* Discharged by API surface inspection confirming StreamEncoder exposes no error-status reset operation. */
        @VerificationTrace {
            requirementId = "SSE-003";
            subsystem = "sse";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/sse/include, lib/sse/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/sse/model/SSEEncoder.tla";
            runtimeTest = "lib/sse/tests/SSEEncoderTest.cpp";
        }
        subject encoder : SSEStreamEncoder;
        objective {
            verify sse003 : PostCommitNoErrorResetRequirement;
        }
    }

    verification def VerifySSE004_StdlibOnlyIsolation {
        doc /* Discharged by CMake build configuration and check_library_isolation() confirming zero third-party or Herald back-dependencies. */
        @VerificationTrace {
            requirementId = "SSE-004";
            subsystem = "sse";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/sse/CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/sse/tests/SSEEncoderTest.cpp";
        }
        subject encoder : SSEStreamEncoder;
        objective {
            verify sse004 : StdlibOnlyIsolationRequirement;
        }
    }
}
