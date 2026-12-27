# Qwen4 expert routing on gfx1200

## Decode profile

The archived OpenCL trace covers 31 long-prompt decode steps on two cards.
It predates the recent kernel changes. For each step, pair the 32,768-byte
read (396 or 400 events) with the 8,192-byte read (534 or 540 events).
Sum event durations across both stages within each step, then take the
median over steps. Device clocks need no synchronisation for these sums.

| Operation | Median ms per token |
|---|---:|
| Score 256 experts with the FP32 matrix-vector product | 0.401 |
| Select and normalise eight experts | 0.334 |
| Both routing operations together | 0.736 |
| Selected expert gate and up projections | 1.885 |
| Selected expert down projections | 1.463 |
| Weighted combination | 0.185 |

The [earlier grouped estimate](QWEN4_HEADLESS.md) excluded the separate FP32
scoring operation. The median of individual top-K dispatches was 7.76 µs.
Multiplying that by 40 gives 0.310 ms. A median of per-token sums captures
the variation between layers and gives 0.334 ms instead.

## Change under OCL-005-03

Each Wave32 lane still owns up to eight candidates. The kernel masks the
winner with constant slot indices. Lane zero supplies the winning pair.
Lane k retains rank k until normalisation. The sum follows the same FP32
rank order. Each active lane writes one identifier and one final weight.

For eight ranks, this removes eight temporary writes and sixteen reads
per layer. Across 40 layers that removes 3,840 bytes of logical accesses
per token. The main opportunity is to avoid serial memory dependencies.
Caches can absorb much of the traffic.

The scoring kernel keeps its original loop. The two archived tuning runs
favoured different unroll factors. Neither establishes a repeatable gain
for the complete model.

## Offline evidence

ROCm Clang compiled the isolated router for gfx1200 with OpenCL C 1.2,
optimisation level 3 and the backend flags `-cl-mad-enable -cl-no-signed-zeros`.

| Compiler output | Before | After |
|---|---:|---:|
| Kernel code bytes | 4,112 | 3,780 |
| Vector registers | 30 | 31 |
| Reported occupancy | 16 | 16 |
| Private segment bytes | 0 | 0 |

A CPU simulation ran both kernel bodies with 32 synchronised threads.
All 300 cases matched bit for bit for indices and weights. The cases cover
1 to 256 experts, all supported rank counts at 256 experts, ties, partial
waves, near-equal scores and extreme scores. The simulation checked output
guards, unique indices and weight sums under address and undefined behaviour
sanitisers. It cannot establish device parity or throughput.

The [headless benchmark](QWEN4_HEADLESS.md) remains the end-to-end test.
At the earlier 46.36 tokens/s, reaching 60 requires 4.90 ms less per token.
The entire top-K event budget is about 7% of that gap. Event durations
do not translate directly into elapsed time. Reprofile expert projections
after measuring the new build in a headless window.
