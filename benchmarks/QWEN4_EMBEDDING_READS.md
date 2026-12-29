# Qwen4 embedding reads during generation

## Investigation

The [host memory change](QWEN4_WEIGHT_LOADING.md) retained positional reads when a resident table would consume too much memory.
Timing the 16 embedding reads per decode step gave median costs of 0.326, 0.113 and 0.326 ms on three cold 5,319-token requests.
The gap between 53.71 and 55.11 tokens/s is about 0.47 ms per step.
The first 65 batches of a 131,072-token prompt spent 779 ms in embedding gathers.
These timings measure work, some of which can overlap device execution.

For REQ-019-31, Herald submits the independent first layer before it reads embeddings for the second layer on the same device.
The in-order queue stages the write before both projections.
For REQ-019-32, two fixed tables use 4 KiB in total to identify repeated contexts in a batch of at most 1,024 tokens.
All eight context elements must match after the end token resets history.
Workers finish all independent reads before Herald copies any rows. A failed read prevents all copies.
The runner executes each recurrent update and convolution at its original position.

## Measurements

The capped launcher retained the 10 GiB display and 14.5 GiB secondary limits, 131,074-token context, four half-precision prefix slots and 1,024-token batches.
The two devices held 17 and 23 layers. All 40 expert layers stayed on the devices.
The new runs used the file-backed table. The placement column counts vocabulary rows on the first device.
Decode and short prefill are medians of three cold 5,319-token requests with 95 timed decode steps each.

| Run | Peer rows | Decode (tokens/s) | Short prefill (tokens/s) | 131,072-token prefill (tokens/s) | Minimum available RAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier resident reference | 124,160 | 55.11 | 2,040.43 | 2,343.64 | — |
| Previous bounded reads | 124,160 | 53.71 | 2,008.73 | 2,318.62 | 9.08 |
| Deferred reads and reuse, first run | 0 | 52.92 | 2,041.55 | 2,332.07 | 10.38 |
| Deferred reads and reuse, second run | 99,328 | 47.33 | 2,020.18 | Guard refused allocation | 9.52 |
| Deferred reads and reuse, matched run A | 124,160 | 55.04 | 2,021.28 | 2,326.66 | 10.09 |
| Deferred reads and reuse, matched run B | 124,160 | 54.95 | 1,992.25 | 2,310.93 | 9.95 |

The first run took about 199 s to the smoke response. All eight response hashes matched the reference.
The follow-up used 5,414 cached tokens out of 5,434. The long prefill took 56.20 s and generated one completion token.
The second run completed eight requests before the display reserve prevented a 128 MiB scratch allocation.
Automatic placement depended on available display memory. Different vocabulary splits confound comparisons of decode speed.
The long prompt repeats a sentence 8,189 times. Prompts with distinct contexts give fewer opportunities for reuse.

## Matched placement

Both matched runs completed nine requests. All eight response hashes matched on each run.
Both follow-ups reused 5,414 tokens. The smoke responses arrived after about 133 and 155 s.
The median decode rates recovered most of the loss. Aggregate rates across 285 steps were 55.04 and 53.85 tokens/s.
The first long request in run B decoded at 51.76 tokens/s.

The two 128k results average 2,318.79 tokens/s. This gives no clear improvement over the previous bounded reads.
The second device averaged 99.5% and 99.2% busy during the interior of the long prompt, excluding the first 2 s and last 1 s.
In run A, three samples near 4.7 s recorded 42,124 page migrations in total while this device was 26% to 40% busy.
Run B showed similar dips near 3.7 and 35.3 s. The latter included three direct compaction stalls.
These host counters cannot identify which process owned the pages. The timings include these stalls.
No system memory settings changed.

The lowest sampled display and secondary free memory across matched runs were 2.30 and 1.82 GiB.
KWin retained the same process ID. No GPU reset or out-of-memory event appeared in the kernel journal.
