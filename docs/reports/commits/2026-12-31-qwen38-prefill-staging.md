# Support Qwen3.8 unfused models and stage cold experts during prefill

## Executive Summary

Herald now loads directory paths, unfused projections, and small-block routed experts for Qwen3.8 models. Asymmetric placement keeps slow links resident in device memory and reserves space for asynchronous expert staging. Batched prefill also converts non-native two-dimensional weights to half precision and snapshots two-rank partials between barriers.

## Architecture and behaviour

```mermaid
flowchart LR
    A["Reserve stage 0 slot"] --> B["Prefetch gate and up on transfer queue"]
    B --> C["Wait on transfer fence"]
    C --> D["Run resident gate and up"]
    D --> E["Stream Q2_0 down projection"]
```

## Mathematical analysis

When stage 0 spills at least one expert layer and its budget $B_0 \ge 2^{30}$ bytes, placement reserves $R = 335544320$ bytes so resident expert assignments satisfy

$$
U_{\text{dense}} + \sum_{i \in S_0} M_i \le B_0 - R
$$

## Quantitative findings

```mermaid
xychart-beta
    x-axis ["Baseline", "Wave 1", "Wave 2", "Wave 3"]
    y-axis "Long-prompt prefill tokens per second" 0 --> 1100
    bar [276.3, 494.9, 867.1, 1002.6]
```

## Verification and limits

`REQ-019-33` through `REQ-019-39` cover unfused projections, placement, grouped prefill, staging, and half-precision conversion. `REQ-023-05` covers directory resolution, while `REQ-019-06` and `REQ-020-02` cover two-rank partial snapshots. All eleven test suites and formal checks passed. Short prompts below 512 tokens still see partial transfer cost.
