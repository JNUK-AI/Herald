# Qwen4 decode budget on two gfx1200 devices

## What the archive establishes

The [last paired Release comparison](QWEN4_GFX1200_REGRESSION.md#release-comparison)
measured 46.36 tokens/s. The current combined kernels have no comparable
dual-device measurement. The data below cannot establish their throughput.

The six updated requests in `build/kprof/{final,second}.log` each used 5,319
prompt tokens and generated 96 tokens. Divide each decode time by 95 to
exclude the first token. The median was 21.569 ms per token, against a
16.667 ms budget at 60 tokens/s. That leaves 4.902 ms, or 22.7% of the
median. Even the fastest request missed the budget by 4.744 ms per token.
Five of six requests improved against the same prompt in the corresponding
`clean` or `reverse` log. One regressed by 0.553 ms per token.

These runs placed 18 layers on the first device and 22 on the second.
They retained 131,074 context tokens, four prefix slots and the Q4_0
cache. The follow-up requests reused 5,414 of 5,434 prompt tokens.

## Identical projection dimensions hide two timing patterns

The diagnostic run used a 17/23 split. Its long request ran at 22.55
tokens/s with profiling active. Use the events to compare operations
within that run. Keep them separate from Release wall times.

The local archive is `build/kprof/events`, SHA-256
`ae7cf1a00f95b700fd3c638b9cbb9eef4fd09dee04ae103f648a1d01c02a9abb`.
Pair consecutive residual and hidden-vector reads (32,768 and 8,192
bytes). The 15 short steps contain 380 or 384 and 510 or 516 events
respectively. The 31 long steps contain 396 or 400 and 534 or 540.
Exclude the vocabulary projections, sampling and prefill.

Select Q8_0 matrix-vector calls with 32,768 global items, 32 local items
and one token. Each reads a 2,048 × 4,096 matrix. The preceding kernel
identifies the path in [the forward pass](../src/herald/runner/Qwen4ExpForward.cpp).
The recurrent path follows `head_rms_norm_sigmoid_mul`. Attention follows
`sigmoid_mul`. The table gives medians over individual calls.

| Stage | Path | Calls per token | 167-token prompt (µs) | 5,319-token prompt (µs) |
|---|---|---:|---:|---:|
| First | Recurrent | 13 | 51.32 | 51.08 |
| First | Attention | 4 | 35.20 | 36.04 |
| Second | Recurrent | 17 | 71.52 | 71.32 |
| Second | Attention | 6 | 36.82 | 36.68 |

Individual recurrent layers also changed speed between tokens. In the long
run, 44 of 403 first-stage calls and 133 of 527 second-stage calls finished
in under 46 µs. Moving the threshold anywhere from 44 to 48 µs gives the
same counts.

Compare fast and slow calls within each recurrent layer with at least
three samples in each group. Subtract the fast median from the slow
median, then take the median across eligible layers. Repeat for elapsed
time from the start of the sixth preceding kernel to the end of the
fourth following kernel on the same queue.

| Stage | Eligible layers | Projection difference (µs) | Eleven-kernel span difference (µs) |
|---|---:|---:|---:|
| First | 5 of 13 | 11.56 | 11.70 |
| Second | 14 of 17 | 31.71 | 31.66 |

The difference persists across adjacent work. Fixed matrix dimensions
and layer identity alone cannot explain it. The trace lacks clock and
cache counters, so it cannot identify the cause.

For each token and stage, subtract the number of recurrent calls times
the stage's median attention call time from the sum of recurrent call
times. Sum both differences before taking the median across tokens.
Matching the attention timing would save 0.637 ms per long step and
0.614 ms per short step in this scenario. The long figure is about 13%
of the historical gap. The [specialised output kernel](QWEN4_OUTPUT_PROJECTIONS.md)
postdates this trace and could already have changed the distribution.

## How much could projection tuning explain?

The 30 tall recurrent, ten query and 40 output matrices contain
1,336,934,400 packed bytes per token. Their combined median event time
was 6.259 ms across the long steps. Streaming those bytes once at the
[measured vector addition rate](ROOFLINE_GFX1200.md) of 300.4 GB/s
would take 4.451 ms. The difference is 1.808 ms. This illustrative
comparison includes the output projections above. Cache reuse, activation
traffic and clock changes limit the comparison. The addition rate is
neither a guaranteed matrix-vector rate nor a hardware limit.

The median sum of kernel durations across both transformer stages was
18.392 ms. Gaps between adjacent events on each queue totalled a median
5.576 ms. Together the stages spanned a median 23.968 ms, already longer
than the Release token time. Event recording changes scheduling. Counting
those gaps as recoverable launch time would overstate the opportunity.

## Next measurement

Use the [guarded headless procedure](QWEN4_HEADLESS.md) for an unprofiled
comparison of the current build and the earlier Release baseline. Match
the device order and layer split, prompt hashes, greedy output, context
and prefix reuse. Record the two serial stage times separately from the
vocabulary projection and sampling. Compare against the 16.667 ms budget.

If the recurrent timing pattern persists, compare the previous and current
output kernels on the same layers after their actual producers. Record
device clocks alongside the timings. Isolated repeated matrix tests omit
that sequence. Also measure [expert projections](QWEN4_PROJECTIONS.md)
and [hyper-connection mixing](QWEN4_MIXING.md) in the same revision.
Their historical medians were 3.354 and 2.564 ms per token. None of the
isolated savings can establish a combined speedup.
