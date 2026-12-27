# Sparse attention pool selection on gfx1200

## Decode cost

The [archived profile](QWEN4_SPARSE_ATTENTION.md) contains 310 pool
selections across 31 long-prompt decode steps. The two pipeline stages
account for four and six calls per token. The median sum per token was
0.467 ms. Moving from 46.36 to 60 tokens/s requires about 4.90 ms per token.
Even removing selection entirely would cover about 10% of that gap at the
archived cost. The throughput and event traces came from separate runs.

## Algorithm

The generic selector uses four radix passes. One work item searches up
to 256 histogram bins per pass. The kernel then counts all scores above
the threshold and performs two group scans for each chunk.

The gfx1200 override assigns one descending bin to each work item.
Eight waves compute inclusive counts. Only the bin containing the current
rank updates the threshold. After the final pass, the residual rank
gives the exact number of equal scores to retain.

The selector packs greater and equal flags into separate 16-bit fields.
Each scan covers at most 256 positions. The selector unpacks both fields
before accumulating totals across chunks. The output position follows
from the preceding greater scores and the capped number of preceding ties.
Lower pool indices win ties. Selected pools retain their original order.
The selector appends all positions from the incomplete final pool.

The wrapper keeps the existing arguments and workgroup dimensions.
Other profiles retain the generic kernel. No model, cache or precision
settings change. The selector uses 266 local 32-bit words per group.
The original used 514.

## Bounded device comparison

The test used only the non-display gfx1200 at PCI `0000:06:00.0`.
The runtime filtered devices by unique identifier. The harness checked
the sole visible device, address, display status, memory and buffer sizes.
KWin remained active on the other device.

The model uses four positions per pool and retains 2,048 positions
from complete pools. The test supplied deterministic synthetic scores.
Each kernel ran in the same profiling queue. The harness alternated the
order of the kernels and discarded one warm-up round. Each run took
the median of nine rounds of 16 OpenCL event durations per kernel.
The table reports the median across three runs. Each duration covers
one dispatch from device start to device end.

| Positions | Scores | Batch | Generic µs | gfx1200 µs | Speedup |
|---:|---|---:|---:|---:|---:|
| 2,047 | Random | 1 | 2.92 | 2.88 | 1.01× |
| 2,052 | Random | 1 | 111.02 | 6.12 | 18.14× |
| 5,319 | Random | 1 | 97.40 | 8.68 | 11.22× |
| 5,319 | All zero | 1 | 116.98 | 9.56 | 12.24× |
| 5,319 | Repeated values | 1 | 112.84 | 8.78 | 12.85× |
| 5,319 | Random | 8 | 106.32 | 8.44 | 12.60× |
| 8,192 | Random | 1 | 104.48 | 10.46 | 9.99× |
| 32,768 | Random | 1 | 140.48 | 80.46 | 1.75× |
| 131,074 | Random | 1 | 336.96 | 181.54 | 1.86× |

The 2,047-position case copies every position directly. Larger selections
still require repeated reads and synchronisation across chunks. Synthetic
scores and device clocks can change the absolute costs. The isolated
baseline differs from the original application trace. These figures do
not establish an end-to-end decode rate.

## Correctness

Each run compared 47 cases against an independent stable sort on the CPU.
Both kernels matched all counts, indices, unused slots and sentinel words.
The cases included chunk boundaries, repeated keys, non-positive values,
partial pools, multiple rows and compression ratios of 1, 2, 4, 8 and 16.
The integrated `OpenCLTest.SparsePoolOrder` test also exercised the
score kernel and selector together with a late winner among tied pools.

The bounded model checks the lane partitions, packed counts, residual
quota and stable ordering. The offline compiler reported zero scratch
bytes for both kernels. It emitted local-memory warnings for both
standalone sources. The live runtime compiled and executed both.
