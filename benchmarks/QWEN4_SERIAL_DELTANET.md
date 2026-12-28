# Serial DeltaNet work on gfx1200

## Scope and budget

The [stage timings](QWEN4_PIPELINE_SYNC.md) show two serial stages per token.
The first stage must produce the residual before the second can use it.
Within each recurrent layer, the output projection needs the updated DeltaNet result.
The [diagnostic split](QWEN4_DECODE_BUDGET.md) ran 13 such layers on the first device and 17 on the second.

The [isolated benchmark](ROOFLINE_GFX1200.md) recorded 16.7 µs for a single 32-head step of width 128.
The [benchmark driver](../src/herald/bench/AttentionBench.cpp) uses the step kernel at batch size one.
Thirty calls at that rate would take 0.501 ms.
This figure describes the whole operation. Only part of it can be saved.
The archive does not measure this revision or attribute a duration to barriers.

The step reads and writes 4194304 state bytes across 32 heads.
At the archived 300.4 GB/s add bandwidth, that traffic alone would take about 14.0 µs.
Cache behaviour and the access pattern can change the effective bandwidth.
This limits confidence in any estimate based on instructions alone.
The [recurrent input projections](QWEN4_RECURRENT_Q8_0.md) remain a larger historical cost.

## Wave exchanges

The gfx1200 step keeps 256 work items per head.
Each wave now owns sixteen columns. Lanes separated by sixteen process the two halves of the same column.
Both halves retain their 64 ordered row updates.
One workgroup barrier publishes the interleaved query and key vectors.

The lower lane adds the upper prediction to its own and computes the correction once.
It broadcasts that correction to its partner. Both lanes update their own state.
The lower lane adds the upper result to its own and writes the output once.
This removes three workgroup barriers per step, or 90 across the 30 calls per token.
State traffic, precision, dispatch count and prefill remain unchanged.

## Offline comparison

ROCm Clang 20 compiled both complete profiles for gfx1200 with OpenCL C 1.2 and
`-O3 -cl-mad-enable -cl-no-signed-zeros -S`.
The table reports the single-token step only.

| Compiler output | Original | Revised |
| --- | ---: | ---: |
| Workgroup waits | 4 | 1 |
| Wave exchanges | 0 | 3 |
| Shared bytes per group | 2048 | 1024 |
| Vector registers per lane | 97 | 86 |
| Scratch bytes | 0 | 0 |
| Compiler occupancy estimate in waves | 12 | 16 |

Computing the correction in both lanes required 189 registers per lane in an earlier experiment.
Broadcasting it reduced register demand without a compiler occupancy override.
Each state access now spans two runs of sixteen floats per wave.
Hardware timing must establish the effect on memory transactions and throughput.

The OpenCL tests check the embedded exchanges and unique ownership of all 16384 elements per head.
The bounded model checks partner selection, correction ownership and shared vector indexing.
A separate CPU replay simulated barriers and lane exchanges with address and undefined behaviour sanitisers.
It compared both kernel bodies after each of twelve synthetic steps with 32 heads.
All 6291456 state values and 49152 outputs matched bit for bit.
Device parity and end-to-end throughput remain unmeasured.
