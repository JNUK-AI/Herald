# Sparse attention on gfx1200

## Archived measurements

The [long-prompt trace](QWEN4_ROUTING.md) contains 31 decode steps.
Each step has four sparse layers on the first device and six on the second.
For each kernel, sum the ten event durations within each step and take
the median across steps. Use each event's own start and end timestamps.

| Operation | Median µs per call | Median ms per token |
|---|---:|---:|
| Score key pools | 6.52 | 0.066 |
| Select pools | 45.16 | 0.467 |
| Sparse attention, first stage | 168.26 | 1.921 |
| Combine partial results | 8.60 | 0.088 |

The [earlier estimate](QWEN4_GFX1200_REGRESSION.md) multiplied the median
call by ten to obtain 1.68 ms. Both estimates predate the Q4_0 specialisation.
Neither measures current latency. Pool selection uses the generic kernel.
It performs four serial histogram searches in one work item per query.

The archived workgroup sweep in `build/kprof/attn.log` used a constant
Q4_0 format and 2,048 strided positions. Each entry below uses the first
specialised variant without explicit unrolling. The harness warmed up
eight times and took the median of five batches of 32 launches.

| Local work items | Waves per group | Median µs per launch |
|---:|---:|---:|
| 32 | 1 | 99.57 |
| 128 | 4 | 99.71 |
| 256 | 8 | 93.52 |

Eight waves keep the eight query heads that share a cache head in one
workgroup. The historical difference of 6.19 µs over ten layers amounts
to 0.062 ms per token in that experiment. It excludes the new reduction.
The last measured 46.36 tokens/s leaves a gap of 4.90 ms per token to
60 tokens/s. The two measurements use different workloads.

## Changes

The gfx1200 sparse dispatcher selects eight waves for 16 query heads,
two cache heads, 256 components, Q4_0 storage and capacity for at least
2,048 selections. This uses capacity because the device owns the active
count. The launch retains 512 global work items and 16 splits.
Each split still writes 16 vectors of 256 floats, 16 maxima and 16
denominators. The output buffers and combine pass retain their layout.

All gfx1200 sparse split reductions need the result in every lane.
The first exchange crosses the two halves of the wave. A rotation by
eight exchanges the two halves of each row. Reversing each eight-lane
group and then each four-lane group exchanges adjacent groups of four.
Two final permutations exchange partners at distances two and one.
The five additions keep their original order. The selection order,
cache decoding, scale, online softmax and empty split handling stay intact.

## Offline checks

ROCm Clang compiled the full OpenCL C 1.2 source at optimisation level
three with `-cl-mad-enable -cl-no-signed-zeros` for gfx1200.

| Sparse first stage | Previous | Revised |
|---|---:|---:|
| Cross-lane permutation waits per score | 5 | 1 |
| Vector registers | 69 | 65 |
| Compiler occupancy | 16 | 16 |
| Scratch bytes | 0 | 0 |
| Code bytes | 9,832 | 9,668 |

The dense first stage produced identical assembly. Both full builds
emitted 582 existing local-memory warnings and two unrolling warnings.
Wait counts do not measure stall duration. A future headless run must
check sparse partials, token parity and throughput on the actual devices.

A temporary host harness compiled the original and revised OpenCL C
functions for the CPU. It emulated lane exchanges with a 32-thread barrier.
AddressSanitizer and UndefinedBehaviorSanitizer checked the run. All 224
partial vectors, maxima and denominators matched bit for bit. The cases
covered heads 0, 7, 8 and 15, the first and last splits, all four cache
formats and selection lengths 0, 1, 17, 197, 2,047, 2,048 and 2,051.
The positions included scattered indices and the final allocated cache row.
This checks host arithmetic and indexing. Device scheduling remains untested.
