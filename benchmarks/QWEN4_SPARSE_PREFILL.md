# Sparse attention during dual-device Qwen4 prefill

## Measurement

The baseline includes the [eight-element Q8_0 prefill change](QWEN4_PREFILL_FRAGMENTS.md).
The [extended benchmark](QWEN4_HEADLESS.md) used the original Qwen4 launcher with isolated instrumented and capped Release builds.
The display device retained a 10 GiB buffer cap. The second device retained 14.5 GiB.
KWin stayed active during monitoring. The experiment kept 131,074 context tokens, Q4_0 attention storage and four F16 prefix slots.

The profiler timed only the batched sparse attention dispatches on 1,024-token chunks.
It waited for the queue before and after each timed call. These waits perturb throughput.
Each trial rotated four variants in forward then reverse order across chunks.
The 128k prompt produced 126 sparse chunks after the initial dense region.
Each chunk issued four calls on device zero and six on device one.
The first trial replaced shared reads with independent reads per wave.
Those variants took 24.89 to 27.92 ms per call on device one against a 24.62 ms reference.

## Shared reads

The next trial kept shared reads. Each workgroup of eight waves covers eight query heads with a common key and value head.
Each position uses 64 four-element key fragments and 64 value fragments.
The original workgroup synchronised twice for each position.
The revised group synchronises twice for each tile and processes only its valid prefix.
The table shows median dispatch times within the second trial.

| Positions per tile | Chunks | Display device ms | Second device ms |
| ---: | ---: | ---: | ---: |
| 1 (original) | 31 | 29.07 | 24.67 |
| 2 | 31 | 25.44 | 18.41 |
| 4 | 32 | 24.91 | 17.79 |
| 8 | 32 | 22.91 | 17.63 |

Under OCL-005-26 the packed load reads four bytes at two-byte alignment.
A shift and mask select the same four nibbles as the scalar calculation.
OCL-005-14 preserves the reduction partners. Online softmax still visits positions in selection order.
Other group sizes and cache formats retain the original calculation.
Static local storage for this kernel grows from 2 KiB to 16 KiB per group, including its fallback branches.
No additional device buffers are required. Other cache formats were not benchmarked.

The offline gfx1200 assembly comparison found one changed function body among 198 entry points.
The separate single-token decode kernels were unchanged.
Both offline compilations emitted the same existing local memory and loop unrolling warnings.

## End-to-end results

The two original and two revised runs used a 17/23 layer split and 124,160 peer vocabulary rows.
All 40 expert layers stayed on the cards. The comparison includes the saved baseline from the preceding Q8_0 work.
Each launch supplied three cold 5,319-token requests and one sample at each other length.

| Prompt tokens | Original median tokens/s | Revised median tokens/s | Change |
| ---: | ---: | ---: | ---: |
| 167 | 676.84 | 672.54 | −0.6% |
| 2,119 | 1,682.74 | 1,686.30 | +0.2% |
| 5,319 | 1,947.24 | 2,043.24 | +4.9% |
| 131,072 | 2,135.31 | 2,331.23 | +9.2% |

The full-context requests took 56.252 s and 56.197 s with the change, against 61.209 s and 61.558 s.
Both revised runs matched all eight reference response hashes. Both reused 5,414 of 5,434 tokens on the cached follow-up.
Each full-context request used one completion token and zero cached tokens. This workload measures sustained decode only on shorter prompts.
The revised runs retained at least 2.34 GiB free on the display device and 1.75 GiB on the second device.
Maximum sampled junction temperatures reached 67 °C and 89 °C respectively.

## Decode variability

On the six cold 5,319-token requests, median decode changed from 55.25 to 54.97 tokens/s.
Aggregate decode across the same 570 steps changed from 55.25 to 50.86 tokens/s.
The first long request on each revised launch measured 43.28 and 44.92 tokens/s.
These stalls matter for latency even though the median barely changed.

Two additional diagnostic launches alternated complete prefill implementations in blocks of four requests.
Each used 12 distinct cold prompts of 5,319 tokens and 96 completion tokens.
The first launch started with the revised kernel. The second used the reverse order.
The first long request was slow in both orders.

| Starting kernel | First decode tokens/s | Original median after first request | Revised median after first request |
| --- | ---: | ---: | ---: |
| Revised | 44.25 | 55.21 | 55.20 |
| Original | 51.07 | 55.25 | 55.24 |

The first diagnostic recorded request timings only. Its step timer targeted an inactive decode path.
After all twelve trials, the allocator refused a further 192 MiB on the display card during an additional 128k request.
That allocation would have breached the free-memory reserve. This diagnostic produced no full-context measurement.
The reverse diagnostic timed the standard decode loop and ended after the twelve trials.
The original kernel's first request had nine steps above 20 ms between steps 29 and 39, counting from zero.
None incurred a major process page fault. All 570 revised steps took under 19 ms.
These comparisons show similar steady-state throughput. They do not establish the cause of the first-request stalls or guarantee unchanged aggregate throughput.
