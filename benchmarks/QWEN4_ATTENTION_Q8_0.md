# Qwen4 attention query projections on gfx1200

## Scope and archived timings

Ten layers each multiply an 8,192 × 2,048 Q8_0 query matrix by one
activation vector. The key and value projections, sparse attention and
[output projections](QWEN4_OUTPUT_PROJECTIONS.md) use different paths.

Use the [archived decode steps](QWEN4_DECODE_BUDGET.md) and select
`matvec_q8_0` events with 131,072 global items, 32 local items and one token.
Each query precedes two smaller projections with 8,192 global items.
The stage columns give median call times. The last column gives the
median of the ten-call sums across steps.

| Prompt tokens | Steps | First stage, four calls (µs each) | Second stage, six calls (µs each) | Combined (ms/token) |
|---|---:|---:|---:|---:|
| 167 | 15 | 71.72 | 88.48 | 0.820 |
| 5,319 | 31 | 71.84 | 88.42 | 0.820 |

The trace predates the [independent waves](QWEN4_GFX1200_REGRESSION.md#measurements-with-model-weights).
That separate test measured 111.53 and 87.16 µs per matrix before and
after the change. These weighted means of batch medians include queue
submission and completion. The new kernel has no live timing.

Each query uses 17,825,792 packed bytes. Reading all ten matrices once
at the [vector addition reference rate](ROOFLINE_GFX1200.md) of 300.4 GB/s
would take 0.593 ms. The previous isolated test took 0.872 ms across ten
matrices. The 0.279 ms difference gives context for the historical
4.902 ms gap per token. Neither rate establishes a hardware limit.

## Shared kernel

The [recurrent projection](QWEN4_RECURRENT_Q8_0.md) has the same 64 blocks
per row and the same lane schedule. One predicate selects the shared
kernel and its 64-item group size. It requires the gfx1200 kernel slot,
2,048 columns and either 8,192 or 12,288 rows. The wrapper validates
all three buffer extents before selection.

For attention, 4,096 groups of two waves write 8,192 rows. Each group
uses four-lane permutations to share scales within each wave. Each lane
retains its original block sequence. Only lane zero writes the ordered sum.
The last two rows are 8,190 and 8,191. The guard checks the actual height
before access. The input requires 8,192 bytes and the output requires
32,768 bytes. The kernel needs no new buffers.

## Offline compiler comparison

ROCm Clang compiled the complete OpenCL C 1.2 sources for gfx1200 with
`-O3 -cl-mad-enable -cl-no-signed-zeros`. Counts follow the executed path
per wave. The general kernel skips the second accumulator at local width 64.

| Measure | Previous attention path | Shared kernel |
|---|---:|---:|
| Loop passes | 16 | 4 |
| Global scale loads | 16 | 4 |
| All global loads | 48 | 36 |
| Load wait instructions | 16 | 16 |
| Four-lane broadcasts | 0 | 16 |
| Reduction permutes (`ds_bpermute`) | 5 | 1 |
| Vector registers | 28 | 47 |
| Compiler occupancy | 16 | 16 |
| Scratch bytes | 0 | 0 |

The shared loop issues nine loads before the first load wait, up from
three. The new height guard changed compiler scheduling relative to the
recurrent-only build. The shared entry issues 16 load waits per wave
compared with 20 in that build. Both complete builds produced the same
warning types and counts. Instruction counts cannot predict cache traffic,
stall duration or decode throughput.

## Verification

The temporal model checks both heights, adjacent shapes, scale ownership
and buffer limits. Host tests cover both waves, the last group, an absent
kernel slot, neighbouring dimensions and the separate output path.

A CPU harness compiled the OpenCL C bodies with address and undefined
behaviour sanitisers. The harness emulated both waves, their register
permutations and the reduction tree. It used the original 40 model matrices
and a 2,048-element FP32 input with seed 73.

| Matrices | Reference | Finite outputs matching bit for bit |
|---|---|---:|
| Ten attention queries | General independent waves | 81,920 of 81,920 |
| Thirty recurrent projections | Previous recurrent kernel | 368,640 of 368,640 |

An initial harness used an indirect function pointer that failed the
sanitiser type check. The corrected harness called each entry directly
and completed with the same sanitisers enabled. For each height, the
first excess group, adjacent heights, adjacent block widths and a group
of 32 items returned before accessing null buffers. CPU emulation covers
the tested input. Device parity and timing remain unmeasured.

The next [guarded headless comparison](QWEN4_HEADLESS.md) should keep
the same device order, layer split, model, context and prefix slots.
Compare both matrix heights and check greedy token identity and cache
reuse before attributing any change in decode rate to this kernel.
