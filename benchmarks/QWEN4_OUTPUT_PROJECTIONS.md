# Qwen4 output projections on gfx1200

## Evidence from the archived trace

The [routing analysis](QWEN4_ROUTING.md) describes the 31 long-prompt decode
steps. Filter the original Q8_0 matrix-vector events to 32,768 global items,
32 local items and one token. Sum their durations within each step before
taking the median. The two stage medians do not add exactly.

| Scope | Calls per token | Median ms per token |
|---|---:|---:|
| First stage | 17 | 0.793 |
| Second stage | 23 | 1.308 |
| Both stages | 40 | 2.095 |

The model has 30 state-space output matrices and ten attention output
matrices of this shape. The [earlier real-weight test](QWEN4_GFX1200_REGRESSION.md)
measured 53.69 and 53.53 µs per matrix with the same layout. The independent
waves for tall matrices did not apply here. The archived tuning runs showed
little benefit from unrolling the general loop alone.

## Implementation

Only the gfx1200 registry supplies the new kernel. The wrapper checks all
buffer extents before dispatch. It selects the kernel for exactly 2,048 rows
and 4,096 columns. Other dimensions keep the existing paths.

A group of 32 items computes two complete rows. Each lane shares one
four-element input load between the two rows. The fixed shape removes
the inner check for an incomplete pair. Four consecutive iterations
share loop control. Each accumulator keeps the original block order.
The [lane-zero reduction](QWEN4_MIXING.md) preserves the addition tree.

| Buffer | Required bytes |
|---|---:|
| Packed weights | 8,912,896 |
| Input | 16,384 |
| Output | 8,192 |

## Offline compiler comparison

ROCm Clang compiled the complete OpenCL C 1.2 source for gfx1200 at
optimisation level 3 with `-cl-mad-enable -cl-no-signed-zeros`. Counts below
follow the complete two-row path in the assembly. Wait instructions specify
how many loads can remain outstanding. Their count cannot establish stall time.

| Per wave | Previous | Dedicated |
|---|---:|---:|
| Loop iterations | 32 | 8 |
| Loads issued before the first load wait in the loop | 5 | 20 |
| Global load instructions in the loop | 160 | 160 |
| Load wait instructions in the loop | 96 | 120 |
| Vector registers | 28 | 66 |
| Compiler occupancy | 16 | 16 |
| Scratch bytes | 0 | 0 |

An eight-way version used 94 registers. A two-way version issued ten loads
before its first wait. Four-way unrolling balances these two considerations.
A separate kernel keeps the general kernel at 28 registers. The complete
source produced the same warning types and counts as before.

## Correctness and limitations

The TLA+ model checks row ownership, the final reads and writes, block
order, lane-zero reduction and dispatch. A host test checks input coverage.
The live parity suite includes this shape, neighbouring shapes and short
buffers. Live GPU checks remain deferred.

A separate CPU test compiled both OpenCL kernel bodies for the host with
address and undefined behaviour sanitisers. It simulated 32 lanes and their
exchanges. It read all 40 Q8_0 matrices from the original model and used
the historical deterministic input vector with seed 73. All 81,920 FP32
outputs were finite and matched bit for bit. Invalid dimensions, a wrong
local width and an excess group returned before reading any buffer.

The affected operations accounted for about 2.095 ms in the archived trace.
They still read 356,515,840 packed weight bytes per token. Reaching 60 tokens/s
from 46.36 requires a 4.90 ms reduction per token. A [guarded headless run](QWEN4_HEADLESS.md)
is necessary to measure the combined throughput and check device results.

## Follow-up on recurrent layers

The [decode budget](QWEN4_DECODE_BUDGET.md) separates recurrent and
attention calls by the preceding kernel. Recurrent calls took a median
51.08 and 71.32 µs on the two stages. Attention calls took 36.04 and
36.68 µs respectively. These events predate both versions of the
dedicated kernel. They cannot identify a specific memory stall.

Both callers supply the same dimensions and encoding. The backend has
no producer identifier. The revised kernel shares scales on all 30
recurrent and ten attention projections. The existing dispatch, packed
weights, activation buffers and reduction tree stay unchanged.

### Share two scales within each group of four lanes

Each group of eight lanes consumes one 34-byte block per row per iteration.
Two groups of four lanes cover that block. Each lane in a quartet loads
the two 16-bit scale fields for one of four consecutive iterations.
A register permutation broadcasts the pair to the quartet. The kernel
converts each half to FP32 before use.

For lane $l$ and iteration $i$, the source lane is
$4\lfloor l/4\rfloor + (i \bmod 4)$. Both lanes belong to the same
eight-lane group. The source therefore reads the original block
$\lfloor l/8\rfloor + 4i$ for each row. The last block is 127.
The two scale reads retain two-byte alignment.

### Offline evidence

The comparison uses VictoriOS `a395605` as the baseline and the same
compiler options as above. Counts cover eight passes through the loop
for one pair of rows on gfx1200.

| Assembly measure | Dedicated | Shared scales |
|---|---:|---:|
| Global scale loads | 64 | 16 |
| All global loads | 160 | 112 |
| Load wait instructions | 120 | 72 |
| Quad permutations | 0 | 32 |
| Vector registers | 66 | 59 |
| Compiler occupancy | 16 | 16 |
| Scratch bytes | 0 | 0 |

The instruction counts exclude loop setup. The matrix still occupies
8,912,896 bytes. The compiler emitted fewer dual instructions and the
new scale loads span several blocks. Cache behaviour and scheduling
can offset the reduction in load instructions.

The OpenCL temporal model checks the source lane and final scale
addresses. A host test checks all 1,024 combinations of lane and
iteration. The CPU comparison used the two dedicated kernel bodies,
emulated quad permutations and the same seed and matrices as above.
All 61,440 recurrent and 20,480 attention outputs matched bit for bit.
The guard checks rejected invalid dimensions, an excess group and the
wrong local width before accessing memory.

No GPU measurement covers this change. Compare the two producers
separately at the same layer split in a future headless run. Check
both output parity and end-to-end latency before claiming a gain.
