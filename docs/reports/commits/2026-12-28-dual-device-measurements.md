# Qwen4 dual-device timing evidence

## Executive Summary

The measurements separate kernel timing from ordinary queue throughput. They document the paired scale schedule, recurrent projection trials and two prefill changes. The records retain the slow requests and the memory guard refusal.

## Architecture and behaviour

The capped builds preserved 131074 context tokens and four prefix slots. Each stage used the same layer range in the matched trials. For the sparse attention comparison the relative throughput gain follows from the two full-context medians.

```mermaid
flowchart LR
    A[Profile] --> B[Compare schedules] --> C[Repeat without profiling] --> D[Check response hashes]
```

## Mathematical analysis

$$
100 \left(\frac{2331.23}{2135.31}-1\right) \approx 9.18
$$

## Quantitative findings

```mermaid
xychart-beta
    title "Full-context sparse attention comparison"
    x-axis ["Original", "Revised"]
    y-axis "Tokens per second" 0 --> 2500
    bar [2135.31, 2331.23]
```

## Verification and limits

The revised full-context requests matched the reference hashes. First-request decode stalls reduced aggregate throughput. Reversing the implementation order also produced a stall with the original kernel. The evidence does not identify the cause.
