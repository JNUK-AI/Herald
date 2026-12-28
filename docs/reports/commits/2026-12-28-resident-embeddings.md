# Resident Qwen4 token embeddings

## Executive Summary

Herald can copy encoded token rows into host memory when the model shard uses ZFS. This avoids storage stalls at the start of decode steps. The runner retains the mapped view when memory is scarce.

## Architecture and behaviour

The runner checks capacity after the input table enters memory. It allows up to 671088640 bytes for encoded rows and reserves 8589934592 bytes beyond both copies. For table size S and available memory A in bytes, the check requires

```mermaid
flowchart LR
    A[Mapped table] --> B{Fits host budget} -->|Yes| C[Owned rows]
    B -->|No| D[Mapped rows]
```

## Mathematical analysis

$$
2S + 8 \cdot 2^{30} \le A
$$

## Quantitative findings

```mermaid
xychart-beta
    title "Major page faults during 588 embedding reads"
    x-axis ["Original", "Revised"]
    y-axis "Faults" 0 --> 65
    bar [62, 0]
```

## Verification and limits

Runner tests check ownership, size boundaries and fallback. The prefix model checks byte identity. Three long prompts spent 0.36 ms reading embeddings after the change against 122.29 ms before it. Storage load and cache state affect the result.
