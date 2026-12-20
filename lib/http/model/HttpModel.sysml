package HttpStandards {
    doc /* Standalone normative standards catalog for the reusable HTTP/1.1 subset library.
           Scoped strictly to Herald requirements REQ-001, REQ-003, REQ-004, REQ-007, REQ-010, REQ-011, and REQ-017. */
    private import ScalarValues::*;

    item def NormativeSpecification {
        doc /* Metadata item describing an external normative standard or specification governing lib/http. */
        attribute identifier : String;
        attribute title : String;
        attribute version : String;
        attribute uri : String;
    }

    metadata def NormativeRef {
        doc /* Clause-level citation annotation applied directly to lib/http requirement definitions. */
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

    item RFC9110_HTTPSemantics : NormativeSpecification {
        doc /* IETF HTTP Semantics covering methods, header field names, and status codes. */
        :>> identifier = "RFC 9110";
        :>> title = "HTTP Semantics";
        :>> version = "June 2022";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc9110";
    }

    item RFC9112_HTTP11 : NormativeSpecification {
        doc /* IETF HTTP/1.1 message syntax, Content-Length framing, and irreversible header commit rules. */
        :>> identifier = "RFC 9112";
        :>> title = "HTTP/1.1";
        :>> version = "June 2022";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc9112";
    }

    item RFC6750_BearerToken : NormativeSpecification {
        doc /* OAuth 2.0 Bearer Token Usage defining the Authorization: Bearer request header. */
        :>> identifier = "RFC 6750";
        :>> title = "The OAuth 2.0 Authorization Framework: Bearer Token Usage";
        :>> version = "October 2012";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc6750";
    }

    item ISO_IEC_14882_2024_Cpp23 : NormativeSpecification {
        doc /* ISO/IEC 14882:2024 C++23 language and standard library specification. */
        :>> identifier = "ISO/IEC 14882:2024";
        :>> title = "Programming Languages — C++ (C++23)";
        :>> version = "2024";
        :>> uri = "https://www.iso.org/standard/83626.html";
    }
}

package HttpTypes {
    doc /* Value types and enumerations for the standalone HTTP/1.1 subset library (REQ-001, REQ-003, REQ-004, REQ-010, REQ-011, REQ-017). */
    private import ScalarValues::*;

    enum def Method {
        doc /* HTTP request method parsed from the HTTP/1.1 request line. */
        enum GET;
        enum POST;
        enum PUT;
        enum DELETE;
        enum OPTIONS;
        enum OTHER;
    }

    enum def ResponseWriterState {
        doc /* Monotonic lifecycle states of Http::ResponseWriter. */
        enum open;
        enum headers_committed;
        enum closed;
    }

    item def ParsedRequest {
        doc /* Structural validation flags of a parsed HTTP/1.1 request message. */
        attribute has_valid_request_line : Boolean;
        attribute has_valid_headers : Boolean;
        attribute has_valid_content_length : Boolean;
        attribute has_valid_bearer_token : Boolean;
    }

    attribute def ResponseCommitProfile {
        doc /* Header commitment boundary invariant profile enforced by Http::ResponseWriter. */
        attribute headers_committed : Boolean;
        attribute is_streaming : Boolean;
        attribute allows_status_override_after_commit : Boolean;
    }

    attribute def LibraryImplementationProfile {
        doc /* Language standard, dependency budget, and isolation profile for lib/http. */
        attribute language_standard : String;
        attribute third_party_dep_count : Natural;
        attribute has_herald_back_deps : Boolean;
    }

    attribute def ChunkedAndCorsProfile {
        doc /* Chunked request decoding, smuggling defense, keep-alive, and extra response header profile (REQ-017). */
        attribute supports_chunked_decoding : Boolean;
        attribute rejects_te_cl_smuggling : Boolean;
        attribute supports_keep_alive_connection_header : Boolean;
        attribute validates_extra_response_headers : Boolean;
    }
}

package HttpRequirements {
    doc /* Scoped requirements for lib/http derived from Herald REQ-001, REQ-003, REQ-004, REQ-007, REQ-010, REQ-011, and REQ-017. */
    private import HttpTypes::*;
    private import HttpStandards::*;

    requirement def <'HTTP-001'> RequestParsingRequirement {
        doc /* The HTTP/1.1 parser shall accept well-formed HTTP/1.1 requests with bounded headers, valid Content-Length or Transfer-Encoding: chunked, rejecting TE+CL smuggling, unknown encodings, malformed syntax, and truncated messages. */
        @NormativeRef {
            spec_name = "RFC 9112";
            clause = "§3 Message Format, §6.3 Message Body Length";
            uri = "https://www.rfc-editor.org/rfc/rfc9112#section-3";
        }
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§5.1 Field Names, §9.3.3 POST";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-5.1";
        }
        subject req : ParsedRequest;
        require constraint {
            req.has_valid_request_line
            and req.has_valid_headers
            and req.has_valid_content_length
        }
    }

    requirement def <'HTTP-002'> BearerAuthExtractionRequirement {
        doc /* Authorization: Bearer token extraction shall match the scheme case-insensitively and require a non-empty RFC 6750 b64token value. */
        @NormativeRef {
            spec_name = "RFC 6750";
            clause = "§2.1 Authorization Request Header Field";
            uri = "https://www.rfc-editor.org/rfc/rfc6750#section-2.1";
        }
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§11.6.2 Authorization";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-11.6.2";
        }
        subject req : ParsedRequest;
        require constraint {
            req.has_valid_headers implies req.has_valid_bearer_token
        }
    }

    requirement def <'HTTP-003'> IrreversibleHeaderCommitRequirement {
        doc /* Once HTTP 200 text/event-stream headers are committed, ResponseWriter shall forbid overriding the status code or emitting a complete non-streaming response. */
        @NormativeRef {
            spec_name = "RFC 9112";
            clause = "§6 Message Body Length (irreversible header commit boundary)";
            uri = "https://www.rfc-editor.org/rfc/rfc9112#section-6";
        }
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§15 Status Codes";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-15";
        }
        subject profile : ResponseCommitProfile;
        require constraint {
            profile.headers_committed implies not profile.allows_status_override_after_commit
        }
    }

    requirement def <'HTTP-004'> StdlibOnlyIsolationRequirement {
        doc /* lib/http shall use ISO/IEC 14882:2024 C++23 and the C++ standard library exclusively, with zero third-party dependencies and zero back-dependencies on Herald headers. */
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

    requirement def <'HTTP-005'> ChunkedAndTransportErgonomicsRequirement {
        doc /* lib/http shall decode bounded Transfer-Encoding: chunked request bodies, reject TE+CL request smuggling, support HTTP/1.1 keep-alive connection negotiation, and validate extra response headers and 204 No Content framing. */
        @NormativeRef {
            spec_name = "RFC 9112";
            clause = "§6.3 Message Body Length, §7.1 Chunked Transfer Coding, §9.3 Persistence";
            uri = "https://www.rfc-editor.org/rfc/rfc9112#section-7.1";
        }
        @NormativeRef {
            spec_name = "RFC 9110";
            clause = "§9.3.7 OPTIONS, §15.3.5 204 No Content";
            uri = "https://www.rfc-editor.org/rfc/rfc9110#section-9.3.7";
        }
        subject transport : ChunkedAndCorsProfile;
        require constraint {
            transport.supports_chunked_decoding
            and transport.rejects_te_cl_smuggling
            and transport.supports_keep_alive_connection_header
            and transport.validates_extra_response_headers
        }
    }

    dependency http001_standards from RequestParsingRequirement to RFC9112_HTTP11, RFC9110_HTTPSemantics;
    dependency http002_standards from BearerAuthExtractionRequirement to RFC6750_BearerToken, RFC9110_HTTPSemantics;
    dependency http003_standards from IrreversibleHeaderCommitRequirement to RFC9112_HTTP11, RFC9110_HTTPSemantics;
    dependency http004_standards from StdlibOnlyIsolationRequirement to ISO_IEC_14882_2024_Cpp23;
    dependency http005_standards from ChunkedAndTransportErgonomicsRequirement to RFC9112_HTTP11, RFC9110_HTTPSemantics;
}

package HttpBlocks {
    doc /* Structural contract for the standalone HttpCodec component (REQ-001, REQ-003, REQ-004, REQ-010, REQ-011, REQ-017). */
    private import HttpTypes::*;
    private import HttpRequirements::*;

    part def HttpCodec {
        doc /* Self-contained HTTP/1.1 subset request parser, Bearer extractor, and irreversible-commit response writer. */
        item parsed_request : ParsedRequest;
        attribute commit_profile : ResponseCommitProfile;
        attribute implementation : LibraryImplementationProfile;
        attribute transport_profile : ChunkedAndCorsProfile;

        assert satisfy requirement http001 : RequestParsingRequirement by parsed_request;
        assert satisfy requirement http002 : BearerAuthExtractionRequirement by parsed_request;
        assert satisfy requirement http003 : IrreversibleHeaderCommitRequirement by commit_profile;
        assert satisfy requirement http004 : StdlibOnlyIsolationRequirement by implementation;
        assert satisfy requirement http005 : ChunkedAndTransportErgonomicsRequirement by transport_profile;
    }
}

package HttpVerification {
    doc /* Verification objectives for lib/http requirements HTTP-001..HTTP-005 (REQ-001, REQ-003, REQ-004, REQ-007, REQ-010, REQ-011, REQ-017). */
    private import HttpRequirements::*;
    private import HttpBlocks::*;
    private import HttpStandards::*;

    verification def VerifyHTTP001_RequestParsing {
        doc /* Discharged by HttpTest verifying HTTP/1.1 request line, headers, Content-Length, incremental TCP framing inspection (inspectRequestFraming), and rejection of malformed or unsupported requests. */
        @VerificationTrace {
            requirementId = "HTTP-001";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/http/include, lib/http/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/http/model/HttpResponseCommit.tla";
            runtimeTest = "lib/http/tests/HttpTest.cpp";
        }
        subject codec : HttpCodec;
        objective {
            verify http001 : RequestParsingRequirement;
        }
    }

    verification def VerifyHTTP002_BearerAuthExtraction {
        doc /* Discharged by HttpTest verifying case-insensitive Bearer parsing and RFC 6750 b64token validation. */
        @VerificationTrace {
            requirementId = "HTTP-002";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/http/include, lib/http/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/http/tests/HttpTest.cpp";
        }
        subject codec : HttpCodec;
        objective {
            verify http002 : BearerAuthExtractionRequirement;
        }
    }

    verification def VerifyHTTP003_IrreversibleHeaderCommit {
        doc /* Discharged by TLC invariants StreamAlways200Inv, ClosedImpliesCommittedInv, OpenHasNoHeadersInv, and HttpTest. */
        @VerificationTrace {
            requirementId = "HTTP-003";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/http/include, lib/http/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/http/model/HttpResponseCommit.tla";
            runtimeTest = "lib/http/tests/HttpTest.cpp";
        }
        subject codec : HttpCodec;
        objective {
            verify http003 : IrreversibleHeaderCommitRequirement;
        }
    }

    verification def VerifyHTTP004_StdlibOnlyIsolation {
        doc /* Discharged by CMake build configuration and check_library_isolation() confirming zero third-party or Herald back-dependencies. */
        @VerificationTrace {
            requirementId = "HTTP-004";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/http/CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/http/tests/HttpTest.cpp";
        }
        subject codec : HttpCodec;
        objective {
            verify http004 : StdlibOnlyIsolationRequirement;
        }
    }

    verification def VerifyHTTP005_ChunkedAndTransportErgonomics {
        doc /* Discharged by HttpTest and fuzz_http (ASan+UBSan) verifying Transfer-Encoding: chunked decoding, TE+CL smuggling rejection, keep-alive negotiation, 204 No Content, and extra response header validation. */
        @VerificationTrace {
            requirementId = "HTTP-005";
            subsystem = "http";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/http/include, lib/http/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/http/model/HttpResponseCommit.tla";
            runtimeTest = "lib/http/tests/HttpTest.cpp";
        }
        subject codec : HttpCodec;
        objective {
            verify http005 : ChunkedAndTransportErgonomicsRequirement;
        }
    }
}
