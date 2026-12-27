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
