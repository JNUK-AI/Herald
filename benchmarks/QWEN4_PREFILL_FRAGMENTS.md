# Dual-GPU Qwen4 prefill with eight-element fragments

## Profile

The experiment used the [extended workload](QWEN4_HEADLESS.md) and the original Qwen4 launcher.
The isolated allocator limited device buffers to 10 GiB on the KWin card and 14.5 GiB on the second card.
Both gfx1200 cards retained all 40 expert layers in a 17/23 split.
Herald used 1,024-token batches, 131,074 context tokens, Q4_0 attention storage and four F16 prefix slots.

The 128k request used 128 chunks. Host timestamps covered submission, transfers and blocking waits.
For full chunks away from the endpoints and sampled chunks, the first stage took a median 484 ms.
The second stage took 577 ms. Its next blocking upload waits for previous work on the same queue.
The intervals overlap and do not measure isolated GPU execution.

The profiler synchronised individual dispatches in chunks starting at positions 1,024, 32,768, 98,304 and 129,024.
This adds overhead. Use the samples to rank operations and the ordinary queues to compare throughput.

| Second device at position 98,304 | Calls | Total measured ms |
| --- | ---: | ---: |
| Q8_0 matrix multiplication | 236 | 206.82 |
| Sparse attention | 6 | 150.46 |
| Fused Q4_K and Q5_K expert projections | 23 | 89.46 |
| Gated DeltaNet | 17 | 54.21 |
| All sampled kernels | | 629.85 |

## Kernel change

Under OCL-005-25 each group still produces a 64 by 64 tile with 128 work items.
Eight neighbouring items read one row in eight-element fragments.
Four passes cover the 64 rows. The local slot for fragment p of row r is (r + p) modulo 8.
The matrix instructions read the same slots in the original column order.
The kernel keeps the original half conversions, barriers, zero padding and output mapping.

The offline gfx1200 compiler reported 16 KiB of local storage and no private scratch for both builds.
Only the batched Q8_0 function body changed across 198 assembly entry points.
Both compilations emitted the same existing local memory and loop unrolling warnings.
The single-token path selects the separate matrix-vector routine before batched dispatch.

## Matched comparison

Both capped Release binaries used 124,160 vocabulary rows on the peer.
The original executable used the paired scale and resident embedding changes.
The comparison excludes the earlier run with 99,328 peer rows and the instrumented run.
The 5,319-token rates use three uncached requests per launch. Other lengths use one request each.

| Prompt tokens | Original prefill tokens/s | Revised prefill tokens/s | Change |
| ---: | ---: | ---: | ---: |
| 167 | 575.02 | 678.24 | +18.0% |
| 2,119 | 1,297.44 | 1,681.03 | +29.6% |
| 5,319 | 1,548.27 | 1,946.42 | +25.7% |
| 131,072 | 1,741.53 | 2,141.37 | +23.0% |

The 128k prompt used zero cached tokens and one completion token.
Prefill took 61.209 s against 75.263 s, saving 14.053 s before rounding.
The cached follow-up reused 5,414 of 5,434 tokens. Its prefill took 144.275 ms against 155.562 ms.
All seven reference hashes and the extra full-context hash matched.

Median decode on the 5,319-token prompts measured 55.26 tokens/s against 55.06 tokens/s.
An earlier launch of the same kernel before a documentation edit measured 54.37 tokens/s and 2,138.35 tokens/s at 128k prefill.
The decode difference falls within observed launch variation. The full-context request cannot measure sustained decode.

The 8 GiB host memory guard stopped one baseline attempt during loading. The retry passed after memory recovered.
The final revised run retained at least 2.44 GiB free on the display device and 1.75 GiB on the second device.
Peak junction temperatures reached 62 °C and 88 °C respectively.
