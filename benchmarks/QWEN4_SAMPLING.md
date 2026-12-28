# Qwen4 sampling on two devices

## Scope of the timing evidence

The [archived comparison](QWEN4_GFX1200_REGRESSION.md#dual-device-greedy-sampling-and-queue-waits)
used 148,992 lower rows and 99,328 upper rows. The older argmax pair took a median 10.52 µs.
The 10.378 ms gap before that pair includes profiler logging and queue waits.
It cannot establish the cost of sampling.

The [46.36 tokens/s baseline](QWEN4_DECODE_BUDGET.md) used greedy decoding.
It already avoided the full vocabulary gather for greedy sampling without penalties.
The historical gap to 60 tokens/s was 4.902 ms per token.
A bounded stochastic selection cannot close that greedy gap.

## Bounded stochastic selection

For an unconstrained request without active penalties, each device selects up to the requested number of rows.
Herald submits the output reduction before requesting peer results.
Each device returns raw scores and local indices. Herald offsets the peer indices and merges both ordered lists.
It divides the retained scores by the temperature after ranking.

A candidate below local rank k already has k better candidates on its device.
It cannot enter the global first k. Lower token indices win ties, including ties across devices.
The bounded model checks both sides of every cut, every k and ternary scores for two and three tokens.

The peer reserves 2048 additional bytes within the placement budget for 256 scores and indices.
Insufficient headroom disables the split. Active penalties, grammar constraints and limits above 256 retain the complete gather.
The context and prefix cache allocations stay unchanged.

| Host transfer for k = 20 | Earlier bytes | Revised bytes |
|---|---:|---:|
| Read and upload peer logits | 794624 | 0 |
| Read output scores and indices | 160 | 160 |
| Read peer scores and indices | 0 | 160 |
| Total per selection | 794784 | 320 |

The revised path runs two local selections and reads four small buffers.
Actual latency depends on device reduction time, queue overlap and read overhead.

## CPU replay

The replay used two CPU backends and synthetic logits with the archived row counts.
The baseline copied the upper partition into the lower device's complete logit buffer before selecting candidates.
The comparison called `DecodeOps::gatherPartitionTopK` on the two original ranges.
Each trial alternated execution order and used temperatures 0.7 or 1.1.

With 51 trials per score distribution and limits 1, 20, 64 and 256, all 408 candidate lists matched exactly.
The second distribution used only 19 score values to force ties.
The table gives median selection times at the default limit of 20 in the final Release replay.

| Input | Full gather (µs) | Partition merge (µs) |
|---|---:|---:|
| Broad score range | 436.35 | 416.75 |
| Frequent ties | 526.39 | 499.90 |

An isolated 96-token history loop took 31.68 ns per token before the change and 0.70 ns with penalties disabled.
Each median covers 51 trials of 1000 sequences with uniformly distributed token indices.
This loop includes history allocation and disposal. It excludes tokenisation and inference.

The random source comparison matched 10000 seeded and unseeded draws and the shared generator state.
The CPU integration tests compare single-device and split output with cached prefixes, penalties and bounded and full sampling.
No GPU workloads ran. These measurements cannot establish current device throughput.
