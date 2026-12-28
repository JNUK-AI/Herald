# Qwen4 recurrent input projections on gfx1200

## Archived measurements

The 30 recurrent layers each read a 12,288 × 2,048 Q8_0 matrix
(`attn_qkv_gate`). Each row has 64 blocks of 34 bytes. The weights
total 26,738,688 bytes per layer and 802,160,640 bytes per token.

Use the [archived decode steps](QWEN4_DECODE_BUDGET.md) and select
`matvec_q8_0` events with 196,608 global items, 32 local items and one
token. Compute the median call duration on each device. Sum all 30 calls
within each step before taking the median across steps.

| Prompt tokens | Steps | First stage, 13 calls (µs each) | Second stage, 17 calls (µs each) | Combined (ms/token) |
|---:|---:|---:|---:|---:|
| 167 | 15 | 102.36 | 118.40 | 3.351 |
| 5,319 | 31 | 102.00 | 118.32 | 3.340 |

The similar timings across prompts point to work that scales with matrix
size. The archive predates the [independent waves](QWEN4_GFX1200_REGRESSION.md#measurements-with-model-weights).
That later isolated comparison reduced the weighted mean of batch medians
from 138.76 to 112.61 µs per matrix. Those times include queue submission
and completion. The new comparison below starts from the independent waves.

At the [vector addition reference rate](ROOFLINE_GFX1200.md) of 300.4 GB/s,
reading the packed matrices once would take 2.670 ms per token. The
isolated independent waves took 3.378 ms for the same matrix count.
The difference of 0.708 ms illustrates the scale of the opportunity.
Cache reuse, clock changes and the different operations limit this comparison.
The historical Release gap was 4.902 ms per token.

## Implementation

The gfx1200 registry supplies a dedicated kernel for this shape. The wrapper
still validates the packed weights, 8,192 input bytes and 49,152 output
bytes before dispatch. The initial implementation left the attention queries
unchanged. The [attention follow-up](QWEN4_ATTENTION_Q8_0.md) extends
the same kernel to 8,192 rows and records the revised instruction counts.

Each of 6,144 groups contains two independent waves. A wave computes one
row in four passes. In each pass, each group of four lanes loads four
successive scales in parallel. Register permutations deliver each scale
to its consumers. Lanes keep their original four signed weights, input
positions and accumulation order. Only lane zero writes the result.
The [ordered reduction](QWEN4_MIXING.md) preserves the original sum tree
for that lane.

## Offline compiler comparison

ROCm Clang compiled the complete OpenCL C 1.2 sources for gfx1200 with
`-O3 -cl-mad-enable -cl-no-signed-zeros`. The table counts instructions
on the executed one-row path per wave. It excludes the general kernel's
inactive second row and its separate 512-column path.

| Measure | Independent waves | Dedicated kernel |
|---|---:|---:|
| Loop passes | 16 | 4 |
| Global scale loads | 16 | 4 |
| All global loads | 48 | 36 |
| Load wait instructions | 16 | 20 |
| Four-lane broadcasts | 0 | 16 |
| Reduction cross-lane permutes (`ds_bpermute`) | 5 | 1 |
| Vector registers | 28 | 47 |
| Compiler occupancy | 16 | 16 |
| Scratch bytes | 0 | 0 |

The dedicated loop issues nine loads before its first load wait. The
general loop issues three. The extra waits allow different numbers of
outstanding loads. Wider variants covering eight or 16 iterations at once
used 85 or 92 vector registers in isolated builds. The four-iteration
version limits register use. The separate entry keeps the general kernel
at its existing register allocation.

These counts describe instructions. They do not measure memory transactions or elapsed
time. The packed matrix size remains unchanged. The full build retained
the previous compiler warning types and counts.

## Verification and limitations

The temporal model checks dispatch boundaries, two-wave row ownership,
scale selection and buffer bounds. The host regression test covers both
waves, the final workgroup and every input position. It also checks that
the generic profile omits the specialised entry.

A CPU harness compiled the previous and dedicated OpenCL C bodies with
address and undefined behaviour sanitisers. It emulated two independent
waves per group and used the original 30 packed model matrices. The
input contained 2,048 FP32 values from a uniform distribution over
$[-1,1]$ with seed 73. All 368,640 outputs were finite and matched bit
for bit. An excess group, a wrong row count, a wrong column count and
a 32-item group returned before dereferencing null buffers.

The CPU comparison checks this input and the emulated lane exchanges.
Device compilation and execution can differ. No live timing covers this kernel.
A future [headless comparison](QWEN4_HEADLESS.md)
should match device order, layer placement, greedy output, full context
budget and prefix reuse. Compare the general independent waves against
the dedicated kernel on the same revision to isolate this change.
