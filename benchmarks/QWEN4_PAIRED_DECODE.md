# Dual-device Qwen4 decode with paired Q8_0 scale groups

## Measurement conditions

The benchmark used the original Qwen4 script and Release settings with two gfx1200 cards.
Herald started from `c65c180` and VictoriOS from `dc3c7d8`.
An isolated build counted page-rounded device buffers before each allocation.
The display card had a 10 GiB cap and the other card had a 14.5 GiB cap.
Separate checks monitored free memory, temperature and the kernel log.
These limits apply to Herald buffers. They do not cap driver allocations or other desktop clients.
KWin remained active. The normal headless launcher still refuses an active desktop.

All 40 expert layers stayed on the cards with a 17/23 pipeline split.
The vocabulary split gave each card 124,160 rows. The context limit stayed at 131,074 tokens.
The run used the Q4_0 cache, four F16 prefix slots and a prefill batch limit of 1,024.
The launcher used the same model shards, sampling settings and prompt sequence throughout.

## Event profile

The trace contains 588 decode steps with a residual read of 32,768 bytes followed by a hidden vector read of 8,192 bytes.
Skip 113 steps for the smoke, short and medium prompts.
Use the next 285 steps from three uncached 5,319-token prompts with 96 generated tokens each.
The first token comes from prefill.
Sum kernel event durations across the serial stages within each step and take the median.

| Operation | Calls per token | Median ms per token |
| --- | ---: | ---: |
| Recurrent Q8_0 projection, 12,288 × 2,048 | 30 | 2.974 |
| Output Q8_0 projection, 2,048 × 4,096 | 40 | 1.584 |
| Sparse attention first stage | 10 | 1.251 |
| Hyper-connection up projection | 81 | 1.132 |
| Fused Q4_K expert gate and up projection | 24 | 1.074 |
| Split-K Q8_0 projection, 260 × 8,192 | 80 | 0.965 |
| Q5_K expert down projection | 32 | 0.946 |
| Attention Q8_0 projection, 8,192 × 2,048 | 10 | 0.643 |
| All kernels in both serial stages | 920 or 930 | 16.363 |

The two stages spanned 21.874 ms including gaps inside each queue.
Event profiling and log collection reduced median decode to 30.42 tokens per second.
Queue gaps from this run cannot predict recoverable time in the ordinary build.
The vocabulary projections ran outside these stages and took about 0.97 ms each on separate queues.

## Selecting the schedule

The comparison build rotated the original, two-group and four-group variants every seven calls per kernel and device.
Each invocation used the same arguments and launch geometry as its original.
For each call position within a stage, take the median duration of each variant across the 285 steps.
Sum those medians across positions to control for variation between layers.

| Projection and stage | Positions | Original µs | Two groups µs | Four groups µs |
| --- | ---: | ---: | ---: | ---: |
| Recurrent, first | 13 | 1173.88 | 1159.96 | 1169.20 |
| Recurrent, second | 17 | 1715.11 | 1703.71 | 1712.73 |
| Attention, first | 4 | 247.84 | 242.46 | 245.32 |
| Attention, second | 6 | 366.84 | 362.84 | 365.66 |
| Split-K, first | 34 | 380.00 | 349.90 | 363.64 |
| Split-K, second | 46 | 508.40 | 481.10 | 500.56 |

The two-group variant reduced all 120 position medians. The summed difference was 92.10 µs per token.
The second and third recurrent projections on the second card still took about 186 µs each.
Most other recurrent projections on that card took about 89 µs. The trace does not establish the cause.
The candidate output and sparse attention schedules increased median latency on both cards, so both keep their original loops.

VictoriOS now asks the compiler to unroll the outer scale loop twice in the shared Q8_0 accumulator.
This exposes loads for adjacent groups while retaining all sixteen products in order.
The OpenCL model checks both block strides under `OCL-005-16` and `PairedScaleInv`.
The offline compiler used 84 vector registers per lane in place of 48, with no scratch spills and unchanged estimated occupancy.

## Release comparison

Each row reports the median across the same three long requests with event collection disabled.
These four launches used equal vocabulary partitions.

| Build in launch order | Prefill tokens/s | Decode tokens/s | Gap to 60 in ms per token |
| --- | ---: | ---: | ---: |
| Earlier capped baseline | 1539.04 | 48.68 | 3.87 |
| Paired groups | 1546.39 | 55.11 | 1.48 |
| Repeated baseline | 1537.78 | 54.27 | 1.76 |
| Repeated paired groups | 1542.96 | 47.63 | 4.33 |

The variation between launches exceeds the measured kernel savings. These results cannot establish a repeatable throughput gain.
All seven recorded response hashes matched across the four launches.
The follow-up reused 5,414 of 5,434 prompt tokens. The workload did not exercise the full context window.

## Timing the handoffs

A separate comparison disabled OpenCL event collection and alternated schedules every two tokens in one process.
It used a monotonic clock after each blocking read, with the same argument updates for both schedules.
The first interval starts after the preceding sampling result and ends at the residual read.
The second interval ends at the hidden vector read. The last interval ends at the final sampling result.
The three interval sums agreed with each request's decode time within 0.01 ms.

| Schedule | Steps | Median first stage ms | Median second stage ms | Median sampling and vocabulary ms | Median total ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 143 | 7.557 | 9.597 | 1.089 | 18.296 |
| Paired | 142 | 7.532 | 9.539 | 1.083 | 18.189 |

The paired schedule reduced median step time by 0.108 ms.
A few long first-stage stalls reversed the comparison by mean time.
One preliminary run used an unsplit vocabulary and did not switch schedules.
A kernel-log query timed out in another run. The monitor stopped that run before the last long prompt.
The table excludes both attempts.

## Token embedding reads

The host dequantises a different mapped GGUF row for each input token.
Timing the row access with the thread's major page fault counter identified delays before either device could start.
The three long requests incurred 4, 3 and 55 major faults in those reads.
One row took 83.62 ms. The median across all 588 decode steps was 1.46 µs.

Under `REQ-019-25` the runner can copy the encoded table once after the PLE table enters RAM.
The token shard must use ZFS. The table must fit within 640 MiB.
Available host memory must cover both copies and an 8 GiB reserve, excluding reclaimable ZFS cache.
The runner retains its mapped view when the check or allocation fails.
This trades host memory and startup work for fewer storage stalls. The copy uses no additional VRAM.

## Combined result

The host timing build observed no major page faults during 588 embedding reads.
The longest read took 6.14 µs and the median was 1.15 µs.
Across the three long prompts the reads totalled 0.36 ms, down from 122.29 ms in the measured comparison.
The samples depend on the host page cache and storage load.

| Final build | First decode tokens/s | Second | Third | Median |
| --- | ---: | ---: | ---: | ---: |
| Host timing enabled | 55.06 | 55.17 | 55.10 | 55.10 |
| Timing disabled | 54.90 | 54.84 | 55.24 | 54.90 |

The final capped Release run reached 1,540.03 prefill tokens per second and 55.09 cached decode tokens per second.
The median uncached decode interval was 18.21 ms, leaving 1.55 ms to recover for 60 tokens per second.
The repeated baseline reached 54.27 tokens per second. The 1.18% difference falls within the observed launch variation.
The clearest benefit is the removal of mapped embedding stalls in the measured workload.

All seven response hashes matched the original capped run. The follow-up reused 5,414 of 5,434 tokens.
The minimum sampled free memory was 3.21 GiB on the display card and 2.31 GiB on the second card.
Both cards reached a maximum junction temperature of 62 °C in the final run.
The next investigation should isolate the two slow recurrent projections and record memory clocks during the second stage.
