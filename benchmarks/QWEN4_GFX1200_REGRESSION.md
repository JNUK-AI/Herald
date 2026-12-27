# Qwen4 on two gfx1200 GPUs

## Scope

The before run used the existing Release executable in the Herald checkout at
`8d9598a`. The after run used the rebuilt working tree with VictoriOS libraries
at `dd909af`. Both runs used automatic GPU clocks. The two runs cover the same
prompts and settings. They do not isolate changes to the linked libraries.

The log for `d6f8c10` reports 1,370.1 tokens/s on long prefill and 48.73 tokens/s
on decode. It does not identify a reproducible prompt or complete run
configuration. Use those figures as historical context only.

## What changed

* `5b343e1` extended the fused Q8_0 hyper-connection mixer to batched prefill.
  Its gfx1200 kernel performs a separate weight traversal for every token.
  The runner now uses activation, tiled Q8_0 matrix multiplication and stream
  combination when the gfx1200 backend supports the tiled shape (at least 16
  tokens and rank divisible by 64). Small batches retain fusion.
* `8d9598a` changed single-token dispatch from a flush after the first layer
  and every fourth layer thereafter to one flush after the fourth layer on each
  device. The runner restores the earlier submission schedule. OpenCL flush
  submits pending work without waiting for completion.
* With all draft modes disabled, placement no longer budgets for speculative
  rollback buffers. Display headroom and full-length KV budgeting remain.
  The runner skips unused intermediate snapshot boundary lookups while retaining
  the final prefix snapshot.
* A separate synthetic test exposed an invalid upload when the first pipeline
  stage had no PLE layer. The stage now uses the global missing-layer sentinel.
  The reference model has a PLE layer on the first stage.

## Mixer timing

Median microseconds per call on one gfx1200 GPU, three bursts with three
warm-ups and 20 timed calls each. The test used four streams, hidden width
2,048 and low rank 256. It compared `hcUpCombineQ80` against `hcActivateLo`,
`matMatQ80` and `hcCombineStreams` together, with a blocking read after each
burst. These are isolated kernel timings with synthetic inputs.

| Tokens | Fused (µs) | Separate (µs) |
| ---: | ---: | ---: |
| 1 | 13.2 | 22.3 |
| 8 | 51.4 | 72.8 |
| 16 | 82.5 | 76.5 |
| 64 | 303.7 | 83.7 |
| 256 | 1,210.0 | 141.9 |
| 512 | 2,362.0 | 279.5 |
| 1,024 | 4,687.0 | 658.8 |

## End-to-end method

Use Qwen4-35B-A3B-UD-Q4_K_M, OpenCL, automatic split and PLE selection,
131,074 tokens of context, growing Q4_0 KV, four F16 prefix slots, a
1,024-token batch cap, and no speculation. Send requests sequentially to
a loopback server with request logging, temperature zero and streaming off.
For each pair from `enumerate([8, 130, 330, 330, 330])` use the following user
message.

```python
message = (f"Test {j}. "
           + "The red fox crossed a river and walked along the forest path under the trees. " * n
           + "Write a detailed 500 word essay about forests.")
```

Allow 16 generated tokens for the first request and 96 thereafter. Exclude
the first request as warm-up. Compare the server's logged rates, which count
uncached prompt tokens and exclude the first generated token from decode.
The repeated sentence favours expert reuse. Source code and longer histories
can give different rates.

## Results

| Prompt tokens | Runs | Before prefill | After prefill | Before decode | After decode |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,119 | 1 | 940.7 | 1,286.6 | 43.67 | 44.80 |
| 5,319 | 3 | 1,164.0 | 1,535.0 | 44.01 | 44.60 |

Rates are in tokens/s. The three-run medians improved by 31.9% for prefill
and 1.3% for decode. Both runs placed 17 layers on device 0 and 23 on
device 1. The rebuilt runner reported 40/40 device-local expert layers,
zero pinned expert layers, pipeline eligibility and 4,080 / 2,557 MiB free
before lazy batch allocation. No evidence of a placement spill appeared
in this run. Both used RAM-backed PLE.

Two additional checks used only the rebuilt executable.

* A follow-up to the last request reused 5,414 of 5,434 tokens. Prefill took
  166 ms (120.3 new tokens/s) and decode reached 35.94 tokens/s. The short
  uncached tail falls below the 256-token pipeline threshold.
* A 16,486-token review of `Qwen4ExpForward.cpp` with no cached tokens reached
  1,607.1 prefill and 44.13 decode tokens/s.

The two binaries returned different hashes of the response choices on all
five paired requests. Tiled and fused kernels can differ in floating-point
rounding. The benchmark does not establish the cause of the differences or
quality equivalence. The single and dual synthetic CPU runs agreed on greedy
text. The 131,074-token configuration was retained but the full window was
not filled. The original 600 tokens/s prefill observation was not reproduced
in these cold tests.

## Repeat after the Vanguard refactor

The rebuilt Release executable used the same prompts, including the original
source text for the 16,486-token review. Vanguard checks ran concurrently,
so small timing differences cannot be attributed to the file split.

| Prompt tokens | Cached tokens | Runs | Prefill tokens/s | Decode tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 2,119 | 0 | 1 | 1,164.6 | 44.72 |
| 5,319 | 0 | 3 | 1,509.9 | 44.39 |
| 5,434 | 5,414 | 1 | 118.0 | 44.51 |
| 16,486 | 0 | 1 | 1,631.0 | 44.05 |

The three-run row gives medians. The cached request processed 20 new tokens.
All five response choice hashes matched the optimised executable from before
the file split. The earlier difference from the original baseline remains.
The 17/23 split, 40 device-local expert layers, four prefix slots and
131,074-token context setting were unchanged.

## Decode investigation with the same GGUF and context

One token at 60 tokens/s has a budget of 16.67 ms. Pipeline parallelism
overlaps different prompt chunks. During ordinary autoregressive decode the
second device needs the first device's residual for that same token. The next
token depends on the sampled output. The stages therefore execute in series.

A temporary instrumented executable timed 285 decode passes after the first
token of the three 5,319-token requests. It used the same 18/22 layer split
and computed both projections on the same hidden vector. Median wall times
were as follows.

| Operation | Median ms |
| --- | ---: |
| Embedding, first 18 layers and residual handoff | 9.418 |
| Remaining 22 layers, final mixing and hidden vector read | 11.147 |
| Original Q8_0 projection, including a scalar read for completion | 1.817 |
| Parallel projection, including return of the peer logits | 1.327 |

Stage times include host dispatch and queue waits. The split projection
needs the hidden vector read included in the second stage. The original
path can queue the projection directly. The difference between the two
projection timings is therefore an upper estimate of the saving. Even
eliminating the projection would leave the two stages above the target.
The audit did extra work and its overall throughput is unsuitable for
comparison with ordinary inference.

Herald now sends the final 99,328 of 248,320 vocabulary rows to device 0.
Device 1 computes the first 148,992 rows while device 0 works. The output
device receives the peer logits before penalties or probabilistic sampling.
The two partitions keep the original GGUF row encoding. The 40% peer share
was selected from a local microbenchmark including transfers. Both devices
must use the gfx1200 profile, with sufficient space after reserving the
full context. The CPU reference pair exercises the gather in tests.
Speculation, tensor parallelism and tied output embeddings retain the
original projection. Startup logs report `peer_vocab_rows` (zero when inactive).

### Back-to-back Release comparison

After verification finished, both binaries ran the end-to-end method above
with automatic clocks, 18/22 layers and 40 device-local expert layers.
The control was the optimised executable immediately before this change.
The following rates are in tokens/s.

| Prompt | Previous decode | Split decode |
| --- | ---: | ---: |
| 2,119 tokens | 43.91 | 45.92 |
| 5,319 tokens, median of three | 44.80 | 45.78 |
| Follow-up, 5,414 of 5,434 cached | 44.94 | 45.95 |
| Seeded sampling, 39 tokens | 47.21 | 49.58 |

Median prefill at 5,319 tokens changed from 1,572.2 to 1,564.2 tokens/s.
An earlier pair during concurrent compilation gave 41.82 and 41.28 decode
tokens/s respectively. Avoid attributing small timing changes under load to
the projection alone. The final median saves 0.48 ms/token, leaving another
5.18 ms/token to reach 60 tokens/s.

All seven response choice hashes matched across the final pair. The two
audit runs compared 592 complete vocabulary vectors each, including prefill
and decode. One vector differed in the first run. All 592 matched on repeat.
The original discrepancy remains unexplained. No response changed in these
tests. This is limited parity evidence, not a general quality evaluation.
Context remained 131,074 tokens with four F16 prefix slots. The runs did
not fill the window.

## VictoriOS gfx1200 kernel measurements

The baseline here includes the vocabulary split above. Both executables used
the same Herald working tree and Release build options. Only the linked
OpenCL kernels changed. The model was Qwen4-35B-A3B-UD-Q4_K_M.

### Where decode time goes

A diagnostic build recorded OpenCL command start and end events on both
devices. The table uses 31 decode steps after a long prompt. Each estimate
multiplies the median dispatch time by the number of calls per token.
Event collection changes queue timing. The table ranks work and cannot
predict wall time directly.

| Kernel and shape | Calls/token | µs/call | ms/token |
|---|---:|---:|---:|
| Q8_0 matrix-vector product, 12,288 × 2,048 | 30 | 116.42 | 3.49 |
| Q8_0 matrix-vector product, 2,048 × 4,096 | 40 | 51.00 | 2.04 |
| Sparse attention, stage one | 10 | 168.26 | 1.68 |
| Q5_K expert down projection | 32 | 36.24 | 1.16 |
| Q8_0 split projection, 260 rows | 80 | 14.48 | 1.16 |
| Q4_K expert gate and up projections | 24 | 40.76 | 0.98 |
| Q5_K expert gate and up projections | 8 | 72.20 | 0.58 |

The first projection alone reads 26,738,688 bytes of packed weights per
call. That is about 802 MB per generated token across 30 layers. Unrolling
that loop gave inconsistent timings, so the Q8_0 kernels remain unchanged.

### Isolated measurements

The gfx1200 attention kernels now choose the Q4_0 path once per dispatch.
Dense and sparse attention share one ordered reduction. With 16 query
heads, two cache heads and 16 partitions, the following timings use the
median of five groups of 32 dispatches after warm-up.

| Q4_0 attention, 2,048 positions | Before (µs) | After (µs) |
|---|---:|---:|
| Sparse | 140.34 | 104.38 |
| Dense | 132.37 | 89.03 |

All three output buffers matched byte for byte in 32 comparisons. The
checks covered dense and sparse reads at 1, 197, 2,047 and 2,048 positions
with F32, F16, Q8_0 and Q4_0 storage.

The fused expert kernels unroll eight Q4_K blocks or four Q5_K blocks.
They keep the original FP32 accumulation order. A separate test rotated
eight expert selections using 512 × 2,048 matrices. Q5_K took 45.49 µs
against 55.22–56.41 µs for the original. Q4_K took 37.78 µs against
38.30–42.91 µs. The sampled outputs matched exactly.

### Release comparison

Two pairs ran in opposite orders with automatic clocks. Each process used
18 layers on the first GPU and 22 on the second. The peer projected
99,328 vocabulary rows. Each process ran three distinct 5,319-token prompts
with greedy sampling and 96 generated tokens per request. The comparison
excludes an earlier baseline that overlapped a GPU microbenchmark.

| Measurement | Original kernels | Updated kernels |
|---|---:|---:|
| First pair, median decode (tokens/s) | 44.59 | 46.26 |
| Reverse pair, median decode (tokens/s) | 45.59 | 46.46 |
| All six requests, median decode (tokens/s) | 45.20 | 46.36 |
| All six requests, median prefill (tokens/s) | 1,524.69 | 1,563.66 |
| Follow-up decode (tokens/s) | 45.36, 45.56 | 46.50, 46.00 |
| Seeded sampling (tokens/s) | 47.39, 49.45 | 49.25, 47.03 |

The median decode rate rose by 2.6%. Time per token fell from 22.12 ms to
21.57 ms. Reaching 60 tokens/s would require another 4.90 ms per token.
Host verification ran concurrently. The short sampling results varied
between runs. This experiment cannot establish a prefill or sampling gain.

All seven response choice hashes agreed across the four processes.
Each follow-up reused 5,414 of 5,434 prompt tokens. The runs retained
131,074 configured tokens, four prefix slots, growing Q4_0 cache storage,
the original model weights and disabled multi-token prediction. They did
not exercise the full window or measure quality on a separate corpus.

## Q8_0 projection follow-up

The previous section gives the last measured dual-device decode rate.
This follow-up measures isolated kernels on the GPU with no connected
display. The desktop GPU did not participate.

### Safety and scope

An earlier benchmark allocated weights for at most 12,288 rows and passed
the original row count to OpenCL. A vocabulary projection then read beyond
the allocation. Discard those measurements. The corrected harness computes
the following extents in bytes for R rows and C columns.

| Buffer | Required bytes |
|---|---:|
| Packed weights | R × (C / 32) × 34 |
| Input | C × 4 |
| Output | R × 4 |

The harness rejects misaligned dimensions and checks the reported device
allocation size before binding each buffer. It checks the launch dimensions
and rejects aliased buffers. A CPU regression test rejects the previous
26,738,688-byte allocation for both vocabulary partitions. They require
216,137,728 and 324,206,592 bytes respectively. The benchmark excludes
those partitions from GPU execution. Their production dispatch is unchanged.

### Measurements with model weights

Each 64-item group computes two output rows on the selected shapes.
Two independent waves each compute one row. The previous 32-item group
shared one activation load across two accumulators. Both mappings use the
same lane assignments, block order, FP32 arithmetic and butterfly reduction.

The test used all corresponding Q8_0 tensors from the 40 main model layers
and a deterministic FP32 input vector. Each batch contained at most six
different matrices. Each kernel ran once before timing. The test alternated
the original and updated kernels in forward and reverse order. Each entry
is a matrix-count-weighted mean of batch medians across 24 timed repetitions
per implementation. The times include queue submission and completion.

| Shape (rows × columns) | Matrices | Before (µs) | After (µs) | Time saved |
|---|---:|---:|---:|---:|
| 12,288 × 2,048 | 30 | 138.76 | 112.61 | 18.8% |
| 8,192 × 2,048 | 10 | 111.53 | 87.16 | 21.9% |
| 2,048 × 4,096, unchanged layout | 40 | 53.69 | 53.53 | 0.3% |

All 80 output vectors matched byte for byte. The changed shapes saved
approximately 1.03 ms summed over one pass through the 40 layers on this
device. Device placement, host scheduling and queue overlap affect the
server result. This experiment does not establish a new decode rate or
measure full-window quality. The implementation retains the existing
context, prefix caching, model precision and sampling settings.

## Isolated end-to-end attempt after Q8_0 changes

The test selected the non-display GPU by its hardware identifier and
verified the only visible OpenCL device at PCI address 06:00.0. The
server loaded all 40 layers, with 24 sets of experts in device memory and
16 in pinned host memory. It retained the 131,074-token context limit,
four F16 prefix slots, growing Q4_0 cache and 1,024-token batch limit.

The first request failed during prefill. No completion or decode rate
was recorded. The host observed 359 MiB of free device memory and asked
the server to stop. The kernel logged a page fault and reset on the
non-display GPU. The fault pages started immediately beyond a 144 MiB
mapping. The log does not identify the executing kernel.

A CPU test reproduced a matching staging defect. Layers 30 and 31 need
144 MiB each for their packed gate weights. Layers 32 and 33 need 176 MiB
each. Growing the even slot updated a shared capacity and left the odd
slot undersized. The backend rejected the next copy, but the runner
still installed the handles. The fix checks each allocation independently
and requires all copies to enqueue on the compute queue before dispatch.
The scaled CPU test passed. The following section covers the live retry.

The isolated configuration differs materially from the earlier dual-device
run. Eight selected experts per layer across the last 16 layers represent
256.5 MiB of packed host weights per token before any caching. The earlier
dual-device placement kept all experts resident and split the vocabulary
projection. The isolated run cannot establish its performance.

At the last measured dual-device median of 46.36 tokens/s, the gap to
60 tokens/s is 4.90 ms per token. Even if all 1.03 ms of isolated projection
savings transferred to that configuration, about 3.87 ms would remain.
The earlier trace identified 40 output projections and 80 small split
projections per token. Together those Q8_0 operations accounted for about
3.20 ms of dispatch time. They retained the original layout. The pipeline
also runs consecutive groups of layers serially for each generated token.

## Live staging validation and isolated decode retry

The retry used the rebuilt Release server with the staging fix and the
optimised Q8_0 projections. The harness selected the non-display card by
hardware identifier and required exactly one visible OpenCL device at
PCI address 06:00.0. The display remained on 2d:00.0.

### Bounded staging checks

The CPU and gfx1200 tests called the production slot and copy helpers.
Each test alternated the two ring slots across layers 24 to 39. Gate and
up buffers grew from 144 to 176 units. Down buffers grew from 176 to 210.
Each source used pinned host memory on the GPU. Each destination had to
match the required capacity and return the complete expected byte pattern.
Both scales passed on each backend, with 48 transfers per scale and
units of one byte and 4,096 bytes. The largest transfer was 840 KiB.

### End-to-end HTTP measurements

The test limited GPU expert placement to 19 layers to preserve memory
headroom. Herald reported 21 pinned layers, no peer projection and
4,162 MiB of free device memory after loading. The run kept the
131,074-token context limit, four F16 prefix slots, growing Q4_0 cache,
1,024-token microbatch limit and original model. It disabled MTP.
It began with a separate four-token smoke test. All eight requests
returned HTTP 200. Rates below use Herald's request telemetry.

| Prompt tokens | Cached | Generated | Prefill (tokens/s) | Decode (tokens/s) |
|---:|---:|---:|---:|---:|
| 167 | 0 | 16 | 43.38 | 7.35 |
| 2,119 | 0 | 96 | 127.11 | 7.52 |
| 5,319 | 0 | 96 | 170.85 | 7.69 |
| 5,319 | 0 | 96 | 193.59 | 7.69 |
| 5,319 | 0 | 96 | 203.23 | 7.67 |
| 5,434 | 5,414 | 96 | 8.43 | 5.50 |
| 39 | 0 | 96 | 10.47 | 7.76 |

The three long prompts gave a median of 193.59 tokens/s for prefill
and 7.69 tokens/s for decode (130.05 ms per token). The minimum sampled
free device memory was 2,478 MiB. The highest sampled GPU temperature
was 55 °C. The kernel log showed no GPU fault or reset. KWin retained
its process and the server exited normally.

The 2,119-token and all three 5,319-token response choice hashes matched
the earlier dual-device run. The 167-token prompt, cached follow-up
and seeded sample differed. Only hashes were retained. The test cannot
attribute these differences to a particular change or establish quality
equivalence. It did not fill the full context window.

For this placement the eight selected experts per layer account for
329 MiB of packed host weights per token before caching. Ordinary decode
uses tiered reads for those weights. The staging fix applies to batched
prefill. This run validates the retry under spill. It cannot measure the
Q8_0 speedup in isolation or replace the previous dual-device result.


### Dual-device greedy sampling and queue waits

The archived `build/kprof/events` trace contains 46 ordinary decode steps
with the same four blocking reads. The table counts payload bytes from
the trace and the matching writes in the runner. It excludes command
traffic and driver overhead.

| Operation per token | Previous bytes | Revised bytes |
| --- | ---: | ---: |
| Residual read and write | 65,536 | 65,536 |
| Hidden vector read and write | 16,384 | 16,384 |
| Peer logit read and write | 794,624 | 0 |
| Maximum scores and winning index | 4 | 12 |
| Total for these operations | 876,548 | 81,932 |

Across those steps, median kernel durations were 1.243 ms for the
output projection partition and 0.802 ms for the peer partition. The
two argmax kernels together took a median 10.52 µs. The same output
queue shows a median gap of 10.378 ms between projection completion and
the first argmax kernel. The profiler collects events and flushes a log
on blocking reads. That interval includes host work and instrumentation.
It exceeds the separate wall timing for the entire split projection,
so it cannot serve as a transfer cost or a forecast saving.

With zero temperature and no active penalties, each device reduces its
own rows in queue order. Herald submits the output device reduction
before waiting for the peer score. The host reads both FP32 maxima and
only the winning index. An equal score selects the lower partition.
The first peer index maps to token 148,992 for this placement.
The peer needs eight extra bytes of result storage. The residual and
hidden vector still cross the device boundary at full precision.

This removes the dependency of the output reduction on the peer copy.
Three small blocking reads replace a blocking read, a blocking write and
an index read. Each device now runs a reduction. The archive does not
isolate the latency of the copy or measure this revision. The 1.327 ms
above includes both projections and the gather. The last 46.36 tokens/s
median leaves 4.90 ms per token to save for 60 tokens/s. The serial
transformer stages remain the larger cost.

For a future headless comparison, check identical greedy token sequences,
placement, context and prefix hits. Compare wall time per token with the same
prompt lengths. Check separately that penalties and seeded sampling still
gather the complete vocabulary. Device timestamps across queues do not
establish elapsed host time.
