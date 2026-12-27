# Qwen4 expert projections on gfx1200

## Existing profile

The [routing analysis](QWEN4_ROUTING.md) describes the 31 long-prompt
decode steps. For each step, sum the OpenCL event durations across the two
pipeline stages. Take the median of those sums for each row.

| Projection | Calls per token | Median ms per token |
|---|---:|---:|
| Q5_K down, 2,048 × 512 | 32 | 1.189 |
| Q5_K fused gate and up, 512 × 2,048 | 8 | 0.496 |
| Q4_K fused gate and up | 24 | 1.073 |
| IQ4_XS fused gate and up | 8 | 0.314 |
| Q6_K down | 8 | 0.276 |
| Both Q5_K paths | 40 | 1.672 |
| All expert projections | 80 | 3.354 |

Medians do not add. These timings exclude the router, shared expert and
weighted combination. The trace predates the [block unrolling changes](QWEN4_GFX1200_REGRESSION.md).
It identifies repeated work but cannot establish current latency.

## Packed Q5_K extraction

The down and fused gate and up kernels now reconstruct four weights in
one unsigned word. Each byte contributes a low nibble and a fifth bit.
The masks remove bits from neighbouring bytes after each shift. Explicit
byte extraction preserves the order of the four FP32 dot product inputs.
The patch keeps the original loads, scales, minima, accumulation order,
work sizes and tail checks. It changes neither model storage nor caching.

ROCm Clang compiled the full OpenCL C 1.2 source offline for gfx1200 at
optimisation level 3 with `-cl-mad-enable -cl-no-signed-zeros`.
The table counts static assembly lines starting with `v_` in each kernel
entry. These counts include loop bodies and tails once. They do not measure cycles.

| Kernel | Vector instruction lines | Code bytes | Vector registers | Reported occupancy |
|---|---:|---:|---:|---:|
| Q5_K down | 676 → 460 | 4,964 → 3,968 | 62 → 49 | 16 → 16 |
| Q5_K fused gate and up | 1,006 → 738 | 7,072 → 5,624 | 102 → 99 | 12 → 12 |

Neither kernel uses scratch memory. The complete compilation reported the
same warning types and counts as before. A Q4_K trial produced no reduction
in code size or vector instruction count, so that kernel remains unchanged.

## CPU verification

The host GTest compares packed extraction against the GGUF decoder for
65,536 weights. A separate sanitised CPU run compiled the OpenCL helper
for the host. It checked all 256 × 256 low and high byte combinations at
each of four byte positions and eight bit planes with neighbouring bits set.

A second host check compiled the original and revised OpenCL kernel bodies.
CPU threads simulated the wave exchanges and work identifiers. Across 60
configurations, all 4,488 sampled FP32 outputs matched bit for bit. Checks
included repeated expert identifiers, shared and strided inputs, all row
tails, short blocks and the first and last groups of the production shapes.

## Implication for 60 tokens/s

The two affected paths account for about half the archived expert projection
time. The 1.672 ms figure measures work before optimisation. It is not a
saving. The earlier 46.36 tokens/s result needs a reduction of 4.90 ms per
token to reach 60. The same packed weights still cross the memory interface,
so instruction reductions alone cannot establish the throughput gain.

The [guarded headless procedure](QWEN4_HEADLESS.md) remains necessary to
measure device parity and throughput in a separate headless window.
