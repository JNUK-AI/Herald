# Full-context prefill measurement

## Executive Summary

The benchmark appends one cold prompt to the historical sequence. It checks the actual prompt length and cache use before reporting throughput separately from the original three long requests.

## Architecture and behaviour

The template and fixed text contribute 39 tokens. Each complete sentence contributes 16. The final fragment adds nine. One completion token fits inside the existing context limit.

```mermaid
flowchart LR
    A[Smoke test] --> B[Seven reference requests] --> C[Cold full context] --> D[Validated result]
```

## Mathematical analysis

$$
39 + 8189 \times 16 + 9 = 131072 < 131074
$$

## Quantitative findings

```mermaid
xychart-beta
    title "Largest cold prompt"
    x-axis ["Original", "Revised"]
    y-axis "Tokens" 0 --> 140000
    bar [5319, 131072]
```

## Verification and limits

The model tokeniser confirmed the exact length. All 33 harness tests passed. The capped run recorded 75.39 s for the cold prompt and matched all seven reference hashes. One completion token cannot establish sustained decode throughput.
