# Strict structured output for Qwen chat completions

## Executive Summary

Herald now constrains each generated token when a client requests a strict JSON schema. Qwen3.5 and Qwen4 share the same completion checks. Clients can distinguish a complete document from a partial response when the token budget expires.

## Architecture and behaviour

The request handler checks the schema before dispatch under `REQ-015-01`. It requires a closed root object and a required entry for each property. It rejects unsupported assertions, active tools and custom stop sequences with HTTP 400.

Each session copies the initial grammar. Both runners include the schema in the prompt and disable thinking and speculative decoding for strict requests. This keeps the grammar aligned with the emitted bytes.

```mermaid
flowchart LR
    A[Chat request] --> B{Supported strict schema?}
    B -->|No| C[HTTP 400]
    B -->|Yes| D[Compile grammar]
    D --> E[Qwen3.5 or Qwen4]
    E --> F[Select legal token]
    F --> G[Advance grammar]
    G --> H[Emit complete UTF-8 characters]
    H -->|More tokens required and available| F
```

## Mathematical analysis

Under `REQ-015-02`, let the vocabulary be $V$ and the generated prefix be $p$. Let $b(t)$ denote the bytes of token $t$. The grammar accepts a set of prefixes $P$. The sampler ranks legal candidates by score $s$.

$$
A(p) = \{t \in V \mid b(t) \ne \epsilon,\ p\,b(t) \in P\},
\qquad C_k(p) = \operatorname{TopK}_{t \in A(p)} s(t).
$$

A required token can rank below every candidate in the original top group. Filtering before the final cut keeps that token available. An empty legal set causes a decode error.

## Quantitative findings

The CPU tests use two synthetic models and a nested object that takes three tokens to generate. Both runners report normal completion when the third token closes the document. With a budget of one token, both report truncation.

```mermaid
xychart-beta
    title "Generated tokens for the same nested object on both CPU models"
    x-axis ["Budget of 1 (length)", "Budget of 3 (stop)"]
    y-axis "Generated tokens" 0 --> 3
    bar [1, 3]
```

## Verification evidence

The TLA+ invariant for `REQ-015-03` checks completion precedence over budget exhaustion. The HTTP tests exercise greedy decoding, streamed sampling, local references, nested arrays, schema rejection and truncation. The implementation run passed all 11 CTest gates, including host sanitisers and fuzzing. Vanguard traced 120 requirements and reported zero coding standard findings.

## Risks and limitations

The README lists the supported schema subset. Each closed object can contain up to 64 properties. Clients must check the finish reason before parsing streamed content. Qwen4 transfers vocabulary scores to the host for strict sampling. This can reduce throughput. The CPU tests establish functional behaviour. Production GPU throughput remains unmeasured.
