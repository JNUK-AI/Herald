# Recurrent projection timing on the second gfx1200

## Scope

This investigation follows the [paired scale and embedding measurements](QWEN4_PAIRED_DECODE.md).
Layer numbers start at zero. Layers 18 and 20 run on the second device in the 17/23 pipeline.
Each reads 26,738,688 weight bytes for a 12,288 × 2,048 Q8_0 product under REQ-019-04.
The original launch assigns two independent Wave32 rows to each 64-item group.

The isolated builds used the original Qwen4 script and the paired schedule.
The allocator limited device buffers to 10 GiB on the KWin card and 14.5 GiB on the other card.
Each run checked free memory, temperatures and driver messages.
The model retained 131,074 context tokens, Q4_0 attention storage and four F16 prefix slots.
Each comparison used three 5,319-token prompts with 95 decode steps each.

## Workgroup comparison

Rotate group sizes 64, 32, 128, 256 and 64 across successive steps.
The first four cases collect events for tall projections. The last case collects all kernels.
All cases enable queue profiling and preserve the global extent, row ownership and arithmetic.
Group the second stage by dispatch count before taking medians.
Six extra key pooling calls distinguish the 534-call steps from the 528-call steps.

| Local items | Events | Steps without / with pooling | Layer 18 without / with pooling (µs) | Layer 20 without / with pooling (µs) |
| ---: | --- | ---: | ---: | ---: |
| 64 | Tall | 42 / 15 | 188.1 / 87.4 | 189.5 / 89.6 |
| 32 | Tall | 45 / 12 | 188.3 / 87.4 | 189.4 / 90.0 |
| 128 | Tall | 42 / 15 | 187.6 / 87.4 | 189.7 / 89.7 |
| 256 | Tall | 42 / 15 | 188.2 / 87.4 | 190.1 / 89.9 |
| 64 | All | 42 / 15 | 188.3 / 87.4 | 189.5 / 89.7 |

The same weights run near 89 µs in every pooling case.
The extra time also appears in unrelated kernels at intervals of roughly 25 dispatches in the earlier full trace.
The first outlier precedes the first extra pooling call. The association does not establish causality.
All 124 memory clock samples inside the three conservative decode windows read 1,258 MHz.
Sampling every 50 ms cannot resolve a change lasting 100 µs.

## Ordinary queues

Disable queue profiling. Measure elapsed host time between the completed 32,768-byte residual read and the completed 8,192-byte hidden vector read.
This includes the stage transfer and execution. It cannot isolate one kernel.
Rotate submission policies in forward and reverse order on the second device.

| Extra queue submission | Steps | Median second stage (ms) |
| --- | ---: | ---: |
| None | 70 | 9.5144 |
| After the first tall projection | 71 | 9.5322 |
| Before each recurrent projection | 72 | 9.6459 |
| After each recurrent projection | 72 | 9.6482 |

The control medians across the four token positions ranged from 9.498 to 9.536 ms.
The profiled 64-item stage spanned 12.381 or 11.401 ms between the first and last tall projection events.
These event spans alone exceed the ordinary stage time. Do not budget the two apparent 100 µs penalties as recoverable decode time.

A separate run rotated the order of the recurrent operations on the second device.
Both projections read the same mixed vector. The convolution requires the gate projection.
The preparation kernel waited for all three operations in every case.

| Order | Steps | Median second stage (ms) | Mean (ms) |
| --- | ---: | ---: | ---: |
| Gate, beta and alpha, convolution | 96 | 9.5498 | 9.5585 |
| Beta and alpha, gate, convolution | 95 | 9.5494 | 9.5519 |
| Gate, convolution, beta and alpha | 94 | 9.5403 | 9.5939 |

The last order lost on the first two prompts. Its pooled median gain of 9.5 µs did not repeat consistently.

## Confirmation without event profiling

Change only the second device's 12,288-row launches. Keep the 8,192-row projections at 64 items.
For the initial screen, rotate 64, 32, 128 and 256 items in forward and reverse order.
For confirmation, repeat 64, 128, 128, 64, 128, 64, 64, 128.
This balances the two sizes across all four token positions in each full cycle.

| Test | Local items | Steps | Median second stage (ms) | Mean (ms) |
| --- | ---: | ---: | ---: | ---: |
| Screen | 32 | 71 | 9.6877 | 9.7032 |
| Screen | 64 | 70 | 9.6340 | 9.6444 |
| Screen | 128 | 72 | 9.6171 | 9.6362 |
| Screen | 256 | 72 | 9.6472 | 9.7676 |
| Confirmation | 64 | 142 | 9.5536 | 9.5624 |
| Confirmation | 128 | 143 | 9.5501 | 9.5777 |

The initial 16.9 µs median advantage fell to 3.5 µs.
Compare the two means inside each complete four-step block within a prompt.
The 128-item groups won 35 of 69 blocks. Keep the existing 64-item launch and queue order.

## End-to-end checks

| Comparison build | Median uncached decode (tokens/s) |
| --- | ---: |
| Profiling enabled | 30.84 |
| Queue submission | 54.99 |
| Operation order | 54.87 |
| Group size screen | 53.43 |
| Balanced confirmation | 54.77 |

These rates mix variants within each request. The unchanged capped Release reference reached 54.90 tokens/s.
It needs about 1.55 ms less per step to reach 60 tokens/s.
The ordinary queue tests provide no evidence of a repeatable gain from changing these two launches.
Future comparisons should measure complete stages on ordinary queues before assigning a cost to an individual event.

All five runs matched the seven reference response hashes and reused 5,414 of 5,434 prompt tokens.
Minimum sampled free memory across runs was 2.94 GiB on the display device and 2.31 GiB on the second device.
The highest sampled junction temperature was 76 °C.
Only the isolated measurement builds changed dispatch. The production path retains the paired implementation.
