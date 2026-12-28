# Dual-device Qwen4 decode

## Executive Summary

Herald stages the residual and hidden vectors and removes redundant queue submissions. The runner balances the vocabulary projection within the device budget and merges bounded candidate sets in global token order. The accompanying profiles document the serial stages and the limits of the available timing evidence.

## Architecture and behaviour

The producer read still blocks. The destination owns the bytes before the caller reuses them. A blocking residual read replaces a scheduled flush only on the same queue.

```mermaid
flowchart LR
    A[First stage] --> B[Residual] --> C[Second stage]
    C --> D[Local scores]
    C --> E[Peer scores]
    D --> F[Ordered merge]
    E --> F
```

Penalties and grammar constraints retain the full gather. Candidate storage costs 2048 bytes on the peer. Placement preserves context and prefix slots.

## Mathematical analysis

Rank raw logits in descending order with the global token index breaking ties. Any discarded candidate already has at least $k$ better candidates on its own partition. Apply temperature after selection.

$$
T_k(A \cup B) = T_k(T_k(A) \cup T_k(B))
$$

## Quantitative findings

The archived 17 and 23 layer split saves one periodic flush. The 18 and 22 layer split keeps its existing count.

```mermaid
xychart-beta
    title "Periodic flushes with the diagnostic split"
    x-axis ["Before", "After"]
    y-axis "Calls per token" 0 --> 12
    bar [11, 10]
```

## Verification and limits

The prefix cache model checks ordering and candidate selection. Runner tests cover ties, budgets and fallbacks. The full Herald suite passed with graphics devices hidden. The last comparable Release run measured 46.36 tokens per second. The archived timings cannot establish the new throughput.
