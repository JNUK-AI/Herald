# Qwen4 hyper-connection mixing on gfx1200

## Archived decode profile

The [routing analysis](QWEN4_ROUTING.md) describes the 31 long-prompt decode
steps. For each step, sum the durations of matching OpenCL events across
the two pipeline stages. Take the median of each set of sums separately.

| Operation | Calls per token | Median ms per token |
|---|---:|---:|
| Q8_0 split-K down projection, 260 × 8,192 | 80 | 1.210 |
| Q8_0 up projection and four-stream combination | 81 | 1.021 |
| Residual injection and normalisation | 78 | 0.321 |
| All three operations | 239 | 2.564 |

The two remaining injection calls use a different kernel. Including them
gives 2.569 ms per token. The medians do not add. The table excludes the
30 calls that use the shared split-K kernel for 64 rows. Those calls also
use the updated reduction.

## Lane-zero reduction

Only lane zero consumes each wave sum in these three kernels. The split-K
projection and normalisation then combine four wave sums in local memory.
The up projection uses lane zero to apply the gates in stream order.

The first exchange still pairs lanes 16 apart. Within each 16-lane row,
the next four steps shift by 8, 4, 2 and 1 lanes. At step N, each lane
below N reads lane plus N. This equals lane XOR N for those lanes. Other
lanes can discard their partial results. The original reduction remains
available wherever all lanes need the sum.

The archived shapes require 748,000 wave reductions per token across the
three rows above. The counts are 80 × 260 × 4, 81 × 2,048 × 4 and
78 × 4 × 4. Each reduction replaces four of five `ds_bpermute` operations
with row shifts. It keeps the same input loads and ordered FP32 additions.

## Offline verification

ROCm Clang compiled the complete OpenCL C 1.2 source for gfx1200 at
optimisation level 3 with `-cl-mad-enable -cl-no-signed-zeros`. The table
counts static instructions in each kernel entry, including fallback paths.

| Kernel | Permutes before → after | Waits for data share before → after | Vector registers |
|---|---:|---:|---:|
| Split-K projection | 5 → 1 | 7 → 3 | 19 |
| Up projection and combination | 25 → 5 | 21 → 4 | 91 |
| Injection and normalisation | 10 → 2 | 14 → 6 | 37 |

Register counts and compiler occupancy stayed constant. Neither build
allocated scratch memory. The compiler reported the same warning types
and counts in both builds.

The TLA+ invariant compares ordered addition trees under `OCL-005-11`.
The host GTest checks surviving lane sequences and the embedded shift controls.
A separate sanitised CPU test compiled the original and updated kernel bodies
with simulated lane exchanges and workgroup barriers. All 110,842 compared
FP32 values matched bit for bit. Checks included the first and last groups
of large projections, two-token batches, short inputs, repeated normalisation
weights, the in-place injection logits and residual updates.

## Performance limits

The archived timings predate the recent kernel changes. They cannot establish
the current rate. The 2.564 ms includes weight reads and arithmetic that
the new reduction retains. Only part of that time can be saved.
The earlier 46.36 tokens/s requires a reduction of 4.90 ms per token to
reach 60 tokens/s. Mixing alone cannot account for the full gap.

Device parity and throughput remain unmeasured. Use the
[guarded headless procedure](QWEN4_HEADLESS.md) for the eventual comparison.

## Follow-up on the 260 × 8,192 split-K projection

### Archived event selection

Select the `matvec_q8_0_splitk` events with 33,280 global items, 128 local
items and one token from the [decode trace](QWEN4_DECODE_BUDGET.md).
Each step contains 34 matches on the first stage and 46 on the second.
Exclude the 30 calls with 64 rows and the single call with 256 rows.
The stage columns show median calls. The last column takes the median
of each step's combined duration.

| Prompt tokens | Steps | First stage (µs/call) | Second stage (µs/call) | Combined (ms/token) |
|---|---:|---:|---:|---:|
| 167 | 15 | 15.04 | 14.20 | 1.211 |
| 5,319 | 31 | 15.00 | 14.20 | 1.210 |

Each matrix contains 2,263,040 packed bytes. The 80 projections read
181,043,200 weight bytes per token. At the [vector addition reference
rate](ROOFLINE_GFX1200.md) of 300.4 GB/s, that volume would take 0.603 ms.
This comparison omits activation reads, arithmetic and synchronisation.
It cannot predict a saving. Even the full historical 1.210 ms represents
only about a quarter of the 4.902 ms gap to 60 tokens/s.

### Four-wave scale sharing

The [tall projections](QWEN4_ATTENTION_Q8_0.md) and these split rows
both require sixteen ordered products per work item. The shared helper
uses a stride of four blocks for tall rows and sixteen for split rows.
Each group of four lanes loads four scales and broadcasts them in order.

For local index $l$ and iteration $i$, the split path reads block
$\lfloor l/8\rfloor + 16i$ and starts at input position $4l + 512i$.
Item 127 finishes block 255 at input 8,191. The wrapper still validates
the 32,768 input bytes, 1,040 output bytes and full packed matrix.
All 128 items reach the same barrier. Item zero adds the first two wave
sums and the last two wave sums before combining the pairs.

Only the exact shape takes the new branch. Other split rows keep the
variable-length loop. An incorrect local width or excess group returns
before accessing memory.

### Offline comparison

ROCm Clang compiled both complete OpenCL C 1.2 sources with the options
above. The table counts the executed projection path per wave. The
baseline already includes the lane-zero reduction.

| Measure | Previous loop | Shared loop |
|---|---:|---:|
| Loop passes | 16 | 4 |
| Scale loads | 16 | 4 |
| All global loads | 48 | 36 |
| Load wait instructions | 32 | 20 |
| Four-lane broadcasts | 0 | 16 |
| Vector registers | 19 | 47 |
| Compiler occupancy | 16 | 16 |
| Scratch bytes | 0 | 0 |

The loop issues nine loads before its first load wait, up from three.
The kernel uses more registers even for fallback shapes. Device timings
must establish whether the extra broadcasts and register use offset the
reduction in load instructions. The packed matrix size remains unchanged.
The tall kernel retained the same instruction sequence. Both builds
produced the same warning types and counts.

### Correctness checks

The temporal model and host tests check the scale owner, original block
order and last addresses across all four waves. A CPU harness compiled
both kernel bodies with address and undefined behaviour sanitisers.
It emulated wave exchanges and barriers with 128 host threads. The
harness generated a distinct FP32 input for each matrix with seed 73.

All 20,800 outputs matched bit for bit across 40 attention and 40
feed-forward down projections from the original model. Checks also
passed for eight fallback shapes, the first and last 16 rows of each
tall shape and invalid workgroups. The comparison covers the tested
inputs under CPU emulation. Device parity and throughput remain open.
