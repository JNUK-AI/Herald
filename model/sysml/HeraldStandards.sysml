package HeraldStandards {
    doc /* Normative standards catalogue and verification metadata definitions governing Herald requirements. */
    private import ScalarValues::*;

    item def NormativeSpecification {
        doc /* Metadata item describing an external normative standard or specification governing Herald requirements. */
        attribute identifier : String;
        attribute title : String;
        attribute version : String;
        attribute uri : String;
    }

    metadata def NormativeRef {
        doc /* Clause-level citation annotation applied directly to requirement definitions. */
        attribute spec_name : String;
        attribute clause : String;
        attribute uri : String;
    }

    metadata def VerificationTrace {
        doc /* Machine-readable traceability link from a requirement to component, formal proofs, and runtime tests. */
        attribute requirementId : String;
        attribute parentRequirementId : String;
        attribute subsystem : String;
        attribute status : String;
        attribute targetPhase : String;
        attribute component : String;
        attribute smtProof : String;
        attribute bmcProof : String;
        attribute tlaModel : String;
        attribute runtimeTest : String;
        attribute testCategories : String;
        attribute testTargets : String;
    }

    item OpenAIChatCompletionsSpec : NormativeSpecification {
        doc /* OpenAI Chat Completions REST and SSE streaming API contract. */
        :>> identifier = "OpenAI Chat Completions API";
        :>> title = "Chat Completions API Reference";
        :>> version = "v1";
        :>> uri = "https://platform.openai.com/docs/api-reference/chat";
    }

    item RFC9110_HTTPSemantics : NormativeSpecification {
        doc /* IETF HTTP Semantics covering methods, status codes, and header semantics. */
        :>> identifier = "RFC 9110";
        :>> title = "HTTP Semantics";
        :>> version = "June 2022";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc9110";
    }

    item RFC9112_HTTP11 : NormativeSpecification {
        doc /* IETF HTTP/1.1 message syntax, framing, and response commitment rules. */
        :>> identifier = "RFC 9112";
        :>> title = "HTTP/1.1";
        :>> version = "June 2022";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc9112";
    }

    item RFC6750_BearerToken : NormativeSpecification {
        doc /* OAuth 2.0 Bearer Token Usage defining Authorisation header and 401 responses. */
        :>> identifier = "RFC 6750";
        :>> title = "The OAuth 2.0 Authorization Framework: Bearer Token Usage";
        :>> version = "October 2012";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc6750";
    }

    item RFC6585_HTTPStatusCodes : NormativeSpecification {
        doc /* Additional HTTP Status Codes including 429 Too Many Requests. */
        :>> identifier = "RFC 6585";
        :>> title = "Additional HTTP Status Codes";
        :>> version = "April 2012";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc6585";
    }

    item RFC8259_JSON : NormativeSpecification {
        doc /* The JavaScript Object Notation (JSON) Data Interchange Format. */
        :>> identifier = "RFC 8259";
        :>> title = "The JavaScript Object Notation (JSON) Data Interchange Format";
        :>> version = "December 2017";
        :>> uri = "https://www.rfc-editor.org/rfc/rfc8259";
    }

    item JSONSchemaDraft07 : NormativeSpecification {
        doc /* JSON Schema Draft-07 validation specification used for payload contracts. */
        :>> identifier = "JSON Schema Draft-07";
        :>> title = "JSON Schema Validation (draft-handrews-json-schema-01)";
        :>> version = "Draft-07";
        :>> uri = "https://json-schema.org/draft-07/json-schema-release-notes";
    }

    item WHATWG_HTML_SSE : NormativeSpecification {
        doc /* WHATWG HTML Living Standard section 9.2 defining text/event-stream framing. */
        :>> identifier = "WHATWG HTML Living Standard §9.2";
        :>> title = "Server-Sent Events";
        :>> version = "Living Standard";
        :>> uri = "https://html.spec.whatwg.org/multipage/server-sent-events.html";
    }

    item ISO_IEC_14882_2024_Cpp23 : NormativeSpecification {
        doc /* ISO/IEC 14882:2024 C++23 language and standard library specification. */
        :>> identifier = "ISO/IEC 14882:2024";
        :>> title = "Programming Languages — C++ (C++23)";
        :>> version = "2024";
        :>> uri = "https://www.iso.org/standard/83626.html";
    }

    item LinuxPageAdvice : NormativeSpecification {
        doc /* Linux memory advice for anonymous mappings with transparent huge pages. */
        :>> identifier = "Linux madvise";
        :>> title = "Linux madvise(2)";
        :>> version = "Linux 3.0";
        :>> uri = "https://man7.org/linux/man-pages/man2/madvise.2.html";
    }

    item POSIX_2024_Interface : NormativeSpecification {
        doc /* IEEE Std 1003.1-2024 (POSIX.1-2024) system interfaces covering sockets, mmap, and dlopen. */
        :>> identifier = "POSIX.1-2024";
        :>> title = "IEEE Std 1003.1-2024 (POSIX.1-2024) System Interfaces (sockets, mmap, dlopen)";
        :>> version = "2024";
        :>> uri = "https://pubs.opengroup.org/onlinepubs/9799919799/";
    }

    item SysV_AMD64_ABI : NormativeSpecification {
        doc /* System V Application Binary Interface for x86-64 hosts. */
        :>> identifier = "System V AMD64 ABI";
        :>> title = "System V Application Binary Interface — AMD64 Architecture Processor Supplement";
        :>> version = "1.0";
        :>> uri = "https://gitlab.com/x86-psABIs/x86-64-ABI";
    }

    item AMD_RDNA4_ISA : NormativeSpecification {
        doc /* AMD RDNA 4 (gfx1200) Instruction Set Architecture Reference Guide (Wave32, 16x16x16 WMMA). */
        :>> identifier = "AMD RDNA4 ISA";
        :>> title = "AMD RDNA 4 Instruction Set Architecture Reference Guide (gfx1200)";
        :>> version = "RDNA 4 (gfx1200)";
        :>> uri = "https://gpuopen.com/amd-gpu-architecture-programming-documentation/";
    }

    item Khronos_OpenCL_Spec : NormativeSpecification {
        doc /* Khronos OpenCL 1.2 / 3.0 compute API loaded dynamically via POSIX dlopen for portable GPU execution (gfx1200, Polaris, Kepler, Maxwell). */
        :>> identifier = "OpenCL 1.2 / 3.0";
        :>> title = "Khronos OpenCL 1.2 / 3.0 Specification";
        :>> version = "1.2 / 3.0";
        :>> uri = "https://registry.khronos.org/OpenCL/";
    }

    item Apple_Metal_Spec : NormativeSpecification {
        doc /* Apple Metal compute API for native Apple Silicon (M1) GPU execution. */
        :>> identifier = "Apple Metal";
        :>> title = "Apple Metal Programming Guide & Shading Language Specification";
        :>> version = "Metal 3";
        :>> uri = "https://developer.apple.com/metal/";
    }

    item GGUF_v3_Spec : NormativeSpecification {
        doc /* GGML Universal File Format v3 binary specification and Q4_K_M quantization layout. */
        :>> identifier = "GGUF v3";
        :>> title = "GGML Universal File Format Specification (v3, Q4_K_M)";
        :>> version = "v3";
        :>> uri = "https://github.com/ggml-org/ggml/blob/master/docs/gguf.md";
    }

    item Qwen35_ModelSpec : NormativeSpecification {
        doc /* Qwen3.5-4B hybrid Gated DeltaNet + full GQA + MTP architecture reference artefact. */
        :>> identifier = "Qwen3.5-4B";
        :>> title = "Qwen3.5-4B Hybrid Gated DeltaNet + GQA + MTP Model Architecture";
        :>> version = "Qwen3.5-4B-Q4_K_M";
        :>> uri = "https://huggingface.co/unsloth/Qwen3.5-4B-MTP-GGUF";
    }

    item ISO_IEC_25010_2023_SQuaRE : NormativeSpecification {
        doc /* ISO/IEC 25010:2023 SQuaRE product quality model (Maintainability: Modularity and Reusability). */
        :>> identifier = "ISO/IEC 25010:2023";
        :>> title = "Systems and software Quality Requirements and Evaluation (SQuaRE) — Product quality model";
        :>> version = "2023";
        :>> uri = "https://www.iso.org/standard/78176.html";
    }

    item IEEE_1012_2016_VV : NormativeSpecification {
        doc /* IEEE Std 1012-2016 System, Software, and Hardware Verification and Validation. */
        :>> identifier = "IEEE Std 1012-2016";
        :>> title = "IEEE Standard for System, Software, and Hardware Verification and Validation";
        :>> version = "2016";
        :>> uri = "https://standards.ieee.org/ieee/1012/5609/";
    }

    item OMG_SysML_v2_0 : NormativeSpecification {
        doc /* OMG Systems Modelling Language (SysML) Version 2.0 specification. */
        :>> identifier = "OMG SysML v2.0";
        :>> title = "OMG Systems Modeling Language (SysML) Version 2.0";
        :>> version = "2.0";
        :>> uri = "https://www.omg.org/spec/SysML/2.0/";
    }

    item TLAPlus_SpecifyingSystems : NormativeSpecification {
        doc /* TLA+ formal specification language and TLC model checker reference. */
        :>> identifier = "TLA+ / TLC";
        :>> title = "Specifying Systems: The TLA+ Language and Tools for Hardware and Software Engineers";
        :>> version = "2002";
        :>> uri = "https://lamport.azurewebsites.net/tla/book.html";
    }

    item Qwen4_35B_A3B_Model : NormativeSpecification {
        doc /* Qwen4-35B-A3B (qwen4exp) sharded GGUF v3 architecture with Hyper-Connections, PLE n-gram table, hybrid Gated DeltaNet + QSA, 256-expert Sparse MoE, and BF16/IQ4_XS/IQ4_NL tensors. */
        :>> identifier = "Qwen4-35B-A3B";
        :>> title = "Qwen4-35B-A3B-UD-Q4_K_M Sharded GGUF v3 Architecture (qwen4exp)";
        :>> version = "UD-Q4_K_M";
        :>> uri = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF";
    }

    item SAM_Decoding_Spec : NormativeSpecification {
        doc /* Draftless Suffix Automaton (SAM) and Prompt Lookup Decoding (PLD) speculative decoding reference. */
        :>> identifier = "SAM-Decoding / Prompt Lookup Decoding";
        :>> title = "SAM-Decoding: Speculative Decoding via Suffix Automaton & Prompt Lookup Decoding";
        :>> version = "2024";
        :>> uri = "https://arxiv.org/abs/2411.10666";
    }

    item DFlash2_Spec : NormativeSpecification {
        doc /* RadixArk DFlash2 parallel block-diffusion speculative decoding with grouped dynamic convolutions and low-rank candidate path selector. */
        :>> identifier = "DFlash2";
        :>> title = "DFlash2 Parallel Block-Diffusion Speculative Decoding";
        :>> version = "2.0";
        :>> uri = "https://huggingface.co/RadixArk";
    }

    item Qwen38_Flash_Next_GSQ_RCO_Model : NormativeSpecification {
        doc /* Qwen3.8-Flash-Next-GSQ-RCO-Coder sharded GGUF v3 architecture with unfused Hyper-Connection and recurrent projections plus Q2_0 and IQ4_NL routed experts. */
        :>> identifier = "Qwen3.8-Flash-Next-GSQ-RCO-Coder";
        :>> title = "Qwen3.8-Flash-Next-GSQ-RCO-Coder Sharded GGUF v3 Architecture";
        :>> version = "IQ1_M";
        :>> uri = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF";
    }

    item OpenAIEmbeddingsSpec : NormativeSpecification {
        doc /* OpenAI Embeddings REST API contract for vector generation over POST /v1/embeddings. */
        :>> identifier = "OpenAI Embeddings API";
        :>> title = "OpenAI Embeddings API Reference";
        :>> version = "v1";
        :>> uri = "https://platform.openai.com/docs/api-reference/embeddings";
    }

    item Qwen3Embedding_ModelSpec : NormativeSpecification {
        doc /* Qwen3-Embedding-0.6B causal transformer last-token pooling embedding architecture in GGUF v3 format. */
        :>> identifier = "Qwen3-Embedding-0.6B";
        :>> title = "Qwen3-Embedding-0.6B Causal Transformer Last-Token Embedding Architecture";
        :>> version = "Qwen3-Embedding-0.6B-Q8_0";
        :>> uri = "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF";
    }
}
