# Overlap Qwen4 embedding reads and reuse exact contexts

## Executive Summary

Herald submits independent device work before reading the next embedding. It also reuses completed prefill rows when token histories match. The changes preserve the host memory policy and prefix cache.

## Architecture and behaviour

```mermaid
flowchart LR
    A[Submit first layer] --> B[Read embedding] --> C[Stage write] --> D[Run projections]
```

## Mathematical analysis

The two tables store 1024 indices each. Their combined size in bytes is

$$
2 \times 1024 \times 2 = 4096
$$

## Quantitative findings

```mermaid
xychart-beta
    x-axis ["Bounded reads", "Matched A", "Matched B"]
    y-axis "Median decode tokens per second" 0 --> 60
    bar [53.71, 55.04, 54.95]
```

## Verification and limits

REQ-019-31 and REQ-019-32 cover ordering and reuse. Tests check device boundaries, history resets, collisions and oversized batches. Both [matched runs](../../../benchmarks/QWEN4_EMBEDDING_READS.md) reproduced all eight response hashes. Mean prefill at 131072 tokens remained near 2319 tokens per second.
