# Bound Qwen4 host memory during startup

## Executive Summary

Herald checks available memory after weight uploads. On OpenZFS it can warm the file cache in small blocks when the embedding table exceeds the remaining budget. Explicit user choices take precedence.

## Architecture and behaviour

```mermaid
flowchart LR
    A[Stage expert tensors] --> B[Sample available memory] --> C{Two copies fit with reserve}
    C -->|Yes| D[Resident table]
    C -->|No| E[Bounded warm up and positional reads]
```

## Mathematical analysis

For available bytes $A$ and table size $S$, automatic resident placement on OpenZFS requires the following bound.

$$
2S+8\cdot 2^{30} \le A
$$

The optional reader also reserves 2147483648 bytes for runtime work and space for two blocks.

## Quantitative findings

```mermaid
xychart-beta
    x-axis ["Cold reads", "Warm reads"]
    y-axis "Median decode tokens per second" 0 --> 60
    bar [33.15, 53.71]
```

## Verification and limits

REQ-019-26 through REQ-019-30 cover page advice, bounded expert staging, parallel stripes, placement and cache warming. Tests exercise thresholds and fallback. The [startup study](../../../benchmarks/QWEN4_WEIGHT_LOADING.md) recorded 9.75 GB minimum available memory. Cache eviction can still slow reads.
