package JsonStandards {
    doc /* Standalone normative standards catalog for the reusable JSON codec, Draft-07 subset validator, and constrained decoding engine.
           Scoped strictly to Herald requirements REQ-001, REQ-002, REQ-004, REQ-005, REQ-006, REQ-007, REQ-010, REQ-011, and REQ-015. */
    private import ScalarValues::*;

    item def NormativeSpecification {
        doc /* Metadata item describing an external normative standard or specification governing lib/json. */
        attribute identifier : String;
        attribute title : String;
        attribute version : String;
        attribute uri : String;
    }

    metadata def NormativeRef {
        doc /* Clause-level citation annotation applied directly to lib/json requirement definitions. */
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

    item RFC8259_JSON : NormativeSpecification {
        doc /* IETF RFC 8259 defining JSON grammar, UTF-8 encoding, numbers, strings, arrays, and objects. */
        :>> identifier = "RFC 8259";
        :>> title = "The JavaScript Object Notation (JSON) Data Interchange Format";
        :>> version = "December 2017";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc8259";
    }

    item JSONSchemaDraft07 : NormativeSpecification {
        doc /* JSON Schema Draft-07 validation specification scoped to Herald's 13-keyword subset. */
        :>> identifier = "JSON Schema Draft-07";
        :>> title = "JSON Schema Validation (draft-handrews-json-schema-01)";
        :>> version = "Draft-07";
        :>> uri = "https://json-schema.org/draft-07/json-schema-release-notes";
    }

    item ISO_IEC_14882_2024_Cpp23 : NormativeSpecification {
        doc /* ISO/IEC 14882:2024 C++23 language and standard library specification. */
        :>> identifier = "ISO/IEC 14882:2024";
        :>> title = "Programming Languages — C++ (C++23)";
        :>> version = "2024";
        :>> uri = "https://www.iso.org/standard/83626.html";
    }
}

package JsonTypes {
    doc /* Value types and enumerations for the standalone JSON library (REQ-001, REQ-002, REQ-004, REQ-005, REQ-006, REQ-010, REQ-011, REQ-015). */
    private import ScalarValues::*;

    enum def JsonValueKind {
        doc /* Discriminant of JSON value kinds represented by Json::Value. */
        enum null_value;
        enum boolean_value;
        enum integer_value;
        enum number_value;
        enum string_value;
        enum array_value;
        enum object_value;
    }

    item def JsonDocument {
        doc /* Structural and framing properties of a parsed or serialized JSON document. */
        attribute has_valid_syntax : Boolean;
        attribute has_trailing_tokens : Boolean;
        attribute within_depth_limit : Boolean;
        attribute is_compact_single_line : Boolean;
    }

    attribute def SchemaValidationProfile {
        doc /* Scoped JSON Schema Draft-07 validation profile covering Herald's 13-keyword subset. */
        attribute uses_herald_keyword_subset : Boolean;
        attribute rejects_unknown_properties : Boolean;
        attribute validates_all_constraints : Boolean;
    }

    attribute def LibraryImplementationProfile {
        doc /* Language standard, dependency budget, and isolation profile for lib/json. */
        attribute language_standard : String;
        attribute third_party_dep_count : Natural;
        attribute has_herald_back_deps : Boolean;
    }

    attribute def ConstrainedDecodingProfile {
        doc /* Token-level incremental JSON and Draft-07 schema constrained decoding profile (REQ-015). */
        attribute guarantees_rfc8259_syntax : Boolean;
        attribute enforces_schema_constraints : Boolean;
        attribute gates_eos_on_completeness : Boolean;
    }
}

package JsonRequirements {
    doc /* Scoped requirements for lib/json derived from Herald REQ-001, REQ-002, REQ-004, REQ-005, REQ-006, REQ-007, REQ-010, REQ-011, and REQ-015. */
    private import JsonTypes::*;
    private import JsonStandards::*;

    requirement def <'JSON-001'> Rfc8259ParseRequirement {
        doc /* The parser shall accept valid RFC 8259 UTF-8 JSON within the nesting depth limit and reject malformed syntax, unescaped control characters, invalid UTF-16 surrogates, and trailing tokens. */
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§2 JSON Grammar, §6 Numbers, §7 Strings, §8 String and Character Issues";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-2";
        }
        subject doc_input : JsonDocument;
        require constraint {
            doc_input.has_valid_syntax
            and not doc_input.has_trailing_tokens
            and doc_input.within_depth_limit
        }
    }

    requirement def <'JSON-002'> CompactSingleLineSerializeRequirement {
        doc /* The serializer shall emit valid compact single-line RFC 8259 JSON with no unescaped CR or LF characters and shall reject non-finite floating-point numbers. */
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§6 Numbers, §7 Strings";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-7";
        }
        subject doc_output : JsonDocument;
        require constraint {
            doc_output.has_valid_syntax and doc_output.is_compact_single_line
        }
    }

    requirement def <'JSON-003'> Draft07SubsetValidationRequirement {
        doc /* The validator shall enforce strictly the 13 Draft-07 keywords used by Herald schemas: type, properties, required, additionalProperties, items, minItems, maxItems, minLength, minimum, maximum, const, enum, and anyOf. */
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (§6 Validation Keywords)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject profile : SchemaValidationProfile;
        require constraint {
            profile.uses_herald_keyword_subset and profile.validates_all_constraints
        }
    }

    requirement def <'JSON-004'> StdlibOnlyIsolationRequirement {
        doc /* lib/json shall use ISO/IEC 14882:2024 C++23 and the C++ standard library exclusively, with zero third-party dependencies and zero back-dependencies on Herald headers. */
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

    requirement def <'JSON-005'> ConstrainedJsonDecodingRequirement {
        doc /* The constrained decoding engine shall enforce incremental RFC 8259 syntax and Draft-07 schema constraints byte-by-byte and permit EOS only when the root JSON value is complete. */
        @NormativeRef {
            spec_name = "RFC 8259";
            clause = "§2 JSON Grammar (incremental syntax enforcement)";
            uri = "https://www.rfc-editor.org/rfc/rfc8259#section-2";
        }
        @NormativeRef {
            spec_name = "JSON Schema Draft-07";
            clause = "draft-handrews-json-schema-01 (schema-constrained decoding)";
            uri = "https://json-schema.org/draft-07/json-schema-release-notes";
        }
        subject decoding : ConstrainedDecodingProfile;
        require constraint {
            decoding.guarantees_rfc8259_syntax
            and decoding.enforces_schema_constraints
            and decoding.gates_eos_on_completeness
        }
    }

    dependency json001_standards from Rfc8259ParseRequirement to RFC8259_JSON;
    dependency json002_standards from CompactSingleLineSerializeRequirement to RFC8259_JSON;
    dependency json003_standards from Draft07SubsetValidationRequirement to JSONSchemaDraft07;
    dependency json004_standards from StdlibOnlyIsolationRequirement to ISO_IEC_14882_2024_Cpp23;
    dependency json005_standards from ConstrainedJsonDecodingRequirement to RFC8259_JSON, JSONSchemaDraft07;
}

package JsonBlocks {
    doc /* Structural contract for the standalone JsonCodecAndValidator component (REQ-001, REQ-002, REQ-004, REQ-005, REQ-006, REQ-010, REQ-011, REQ-015). */
    private import JsonTypes::*;
    private import JsonRequirements::*;

    part def JsonCodecAndValidator {
        doc /* Self-contained RFC 8259 JSON parser, compact serializer, and 13-keyword Draft-07 schema validator. */
        item parsed_doc : JsonDocument;
        item serialized_doc : JsonDocument;
        attribute validation_profile : SchemaValidationProfile;
        attribute implementation : LibraryImplementationProfile;
        attribute constrained_decoding : ConstrainedDecodingProfile;

        assert satisfy requirement json001 : Rfc8259ParseRequirement by parsed_doc;
        assert satisfy requirement json002 : CompactSingleLineSerializeRequirement by serialized_doc;
        assert satisfy requirement json003 : Draft07SubsetValidationRequirement by validation_profile;
        assert satisfy requirement json004 : StdlibOnlyIsolationRequirement by implementation;
        assert satisfy requirement json005 : ConstrainedJsonDecodingRequirement by constrained_decoding;
    }
}

package JsonVerification {
    doc /* Verification objectives for lib/json requirements JSON-001..JSON-005 (REQ-001, REQ-002, REQ-004, REQ-005, REQ-006, REQ-007, REQ-010, REQ-011, REQ-015). */
    private import JsonRequirements::*;
    private import JsonBlocks::*;
    private import JsonStandards::*;

    verification def VerifyJSON001_Rfc8259Parse {
        doc /* Discharged by JsonTest covering all RFC 8259 value types, escapes, surrogate pairs, numbers, and error codes, plus TLC AcceptedSoundnessInv and DepthBoundedInv. */
        @VerificationTrace {
            requirementId = "JSON-001";
            subsystem = "json";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/json/include, lib/json/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/json/model/JsonCodec.tla";
            runtimeTest = "lib/json/tests/JsonTest.cpp";
        }
        subject codec : JsonCodecAndValidator;
        objective {
            verify json001 : Rfc8259ParseRequirement;
        }
    }

    verification def VerifyJSON002_CompactSingleLineSerialize {
        doc /* Discharged by JsonTest verifying compact single-line output, escaping, round-trip equality, and non-finite number rejection. */
        @VerificationTrace {
            requirementId = "JSON-002";
            subsystem = "json";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/json/include, lib/json/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/json/model/JsonCodec.tla";
            runtimeTest = "lib/json/tests/JsonTest.cpp";
        }
        subject codec : JsonCodecAndValidator;
        objective {
            verify json002 : CompactSingleLineSerializeRequirement;
        }
    }

    verification def VerifyJSON003_Draft07SubsetValidation {
        doc /* Discharged by JsonTest verifying all 13 Draft-07 keywords and OpenAI request/response/chunk/error schema contracts. */
        @VerificationTrace {
            requirementId = "JSON-003";
            subsystem = "json";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/json/include, lib/json/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/json/model/JsonCodec.tla";
            runtimeTest = "lib/json/tests/JsonTest.cpp";
        }
        subject codec : JsonCodecAndValidator;
        objective {
            verify json003 : Draft07SubsetValidationRequirement;
        }
    }

    verification def VerifyJSON004_StdlibOnlyIsolation {
        doc /* Discharged by CMake build configuration and check_library_isolation() confirming zero third-party or Herald back-dependencies. */
        @VerificationTrace {
            requirementId = "JSON-004";
            subsystem = "json";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/json/CMakeLists.txt";
            smtProof = "";
            bmcProof = "";
            tlaModel = "";
            runtimeTest = "lib/json/tests/JsonTest.cpp";
        }
        subject codec : JsonCodecAndValidator;
        objective {
            verify json004 : StdlibOnlyIsolationRequirement;
        }
    }

    verification def VerifyJSON005_ConstrainedJsonDecoding {
        doc /* Discharged by JsonTest covering incremental RFC 8259 and Draft-07 schema constraints, 256-byte mask parity, and TLC EosSoundnessInv / NeverDeadWhileMaskedInv. */
        @VerificationTrace {
            requirementId = "JSON-005";
            subsystem = "json";
            status = "verified";
            targetPhase = "Phase 1";
            component = "lib/json/include, lib/json/src";
            smtProof = "";
            bmcProof = "";
            tlaModel = "lib/json/model/JsonConstraint.tla";
            runtimeTest = "lib/json/tests/JsonTest.cpp";
        }
        subject codec : JsonCodecAndValidator;
        objective {
            verify json005 : ConstrainedJsonDecodingRequirement;
        }
    }
}
