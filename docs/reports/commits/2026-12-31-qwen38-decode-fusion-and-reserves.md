# Fuse FP16 hyper-connections and guard stage-0 VRAM during decode

## Executive Summary

Herald now fuses single-token and small-batch half-precision hyper-connection activation directly inside `hcUpCombine`.
This removes 97 separate activation launches per decoded token.
Pipeline budgeting now includes recurrent convolution snapshot bytes and adds a 402653184 byte speculative margin on stage 0.
It also reserves 536870912 bytes before peer-vocabulary partitioning so stage 0 avoids host GTT eviction during decode or `SAM` verification.

## Architecture and behaviour

```mermaid
flowchart LR
    A["Stage-0 device budget"] --> B["Deduct specReserve + 402653184 B margin"]
    B --> C["Assign largest MoE layers"]
    C --> D["Reserve 536870912 B before peer vocab"]
    D --> E["Fused FP16 hcUpCombine decode"]
```

## Mathematical analysis

Let $L_r$ be recurrent layers, $D$ device count, $C_s$ convolution bytes, $S_s$ state bytes, and $K$ verification window.
Stage 0 reserves speculative and spill headroom so

$$
B_{\text{peer}} \le B_0 - U_0 - R_{\text{spill}}
$$

Here $R_{\text{spec},0} = 402653184$ bytes during speculative verification and $R_{\text{spill}} = 536870912$ bytes when stage 0 spills MoE layers.

## Quantitative findings

```mermaid
xychart-beta
    x-axis ["Baseline", "Wave 1", "Wave 2 off", "Wave 2 SAM"]
    y-axis "Dual-gfx1200 decode tokens per second" 0 --> 30
    bar [20.7, 25.9, 26.5, 25.3]
```

## Verification and limits

`REQ-019-40` covers fused half-precision hyper-connection up-projection and stream combination.
`REQ-019-41` covers stage-0 speculative, cold-staging, and KV-growth reserves.
All 144 traced requirements, `verify_all.py`, and all 11 parallel `CTest` gates passed (`132.62 s` warm with Vanguard caching).
Live dual-`gfx1200` runs recorded zero GTT eviction across both `SPEC_TYPE=off` and `SPEC_TYPE=sam`.
Peak decode remains limited when external desktop applications occupy device memory on stage 0.
