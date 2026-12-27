# Qwen4 pipeline placement and decode

## Executive Summary

Herald now overlaps vocabulary projections across two pipeline devices. Greedy sampling compares two scores and reads only the winning index. The runner retains the full context budget, prefix snapshots and original model weights. Startup diagnostics explain placement and expert residency.

## Architecture and behaviour

The runner selects a contiguous vocabulary tail when the first device has enough memory. It reserves space for the full context before placing the tail. The output device keeps the lower token indices.

```mermaid
flowchart TD
    A[Final hidden vector] --> B[Lower vocabulary rows]
    A --> C[Higher vocabulary rows]
    B --> D{Sampling mode}
    C --> D
    D -->|Greedy without penalties| E[Compare partition maxima]
    D -->|Penalties or probability| F[Gather all rows in token order]
    E --> G[Global token index]
    F --> G
```

Equal scores favour the lower global index. Tied embeddings and speculative verification retain the complete output head. The runner submits the first layer early and uses tiled multiplication for eligible prefill batches.

The staging path checks all three expert weight copies before dispatch. The runner grows the selected buffers when later layers require more space. The final prefix snapshot remains available for follow-up requests.

The build now tracks smaller runner, command, benchmark and service translation units. Their verification bindings and sanitiser inputs move with them. The guarded benchmark checks device identity, placement, memory and desktop state before a live run.

## Mathematical analysis

The profiled model places 99,328 of 248,320 vocabulary rows on the peer. The previous path read and uploaded every peer score before reading one index. Greedy selection now reads two scores and one index.

$$
\Delta B = (2 \times 99\,328 + 1) \times 4 - 3 \times 4
         = 794\,616\ \mathrm{bytes/token}.
$$

The residual and hidden vector transfers still account for 81,920 bytes. The calculation excludes driver traffic and command submission.

## Quantitative findings

```mermaid
xychart-beta
    title "Selected transfer payload per greedy token"
    x-axis ["Gather", "Partition maxima"]
    y-axis "Bytes" 0 --> 900000
    bar [876548, 81932]
```

An earlier comparison of six long requests per configuration measured median decode rates of 45.20 and 46.36 tokens/s. The runs retained 131,074 context tokens and four prefix slots. Follow-up requests reused 5,414 of 5,434 prompt tokens. The measurements predate the final greedy transfer change.

## Verification evidence

Vanguard revision `4aaa70e` passed all 11 project gates before packaging. The formal checks covered 119 requirements and four temporal models. Tests compare uneven partitions, ties, failed reductions and seeded sampling against a single-device reference. Additional tests exercise expert staging and the benchmark safeguards.

The [regression investigation](../../../benchmarks/QWEN4_GFX1200_REGRESSION.md) records the measurements and the staging failure. The [headless procedure](../../../benchmarks/QWEN4_HEADLESS.md) describes the conditions for a repeat run. The [pool selection measurements](../../../benchmarks/QWEN4_POOL_SELECTION.md) isolate the device kernel.

## Risks and limitations

The transfer calculation predicts payload size only. Small blocking reads still incur queue latency. The serial transformer stages remain on the critical path. The final combined changes need a headless dual-device measurement before any throughput claim.
