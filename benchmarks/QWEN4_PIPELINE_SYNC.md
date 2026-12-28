# Dual-device decode synchronisation

## Where a token waits

The [archived wall measurements](QWEN4_GFX1200_REGRESSION.md) cover 285 passes.
The first 18 layers with embedding and residual handoff took a median 9.418 ms.
The next 22 layers with final mixing and the hidden vector read took 11.147 ms.
Each token needs both stages in order. Moving the cut cannot overlap those stages.
The waits include computation, dispatch and transfers.

The [Release comparison](QWEN4_DECODE_BUDGET.md) left 4.902 ms per token to recover for 60 tokens/s.
That comparison used different instrumentation. The old projection and gather took 1.327 ms in the wall experiment.
The profiler gap of 10.378 ms before sampling includes logging and cannot measure a removable wait.

## Submission at the layer boundary

Herald submits the first layer and then every fourth layer on each device.
A blocking residual read submits the same queue under OpenCL 1.2 §5.13.
REQ-019-24 omits the adjacent explicit flush when those operations coincide.
The 17/23 diagnostic split drops from eleven periodic calls to ten.
The 18/22 Release split keeps all eleven. The final layer retains its previous schedule.

## Balancing the vocabulary projection

The two projections use the same hidden vector and can run concurrently.
The [archived kernel medians](QWEN4_GFX1200_REGRESSION.md#dual-device-greedy-sampling-and-queue-waits)
give this estimate if duration scales with rows.

| Partition | Archived rows | Median (ms) | Equal rows | Estimate (ms) |
| --- | ---: | ---: | ---: | ---: |
| Output | 148992 | 1.243 | 124160 | 1.036 |
| Peer | 99328 | 0.802 | 124160 | 1.003 |

For a peer launch delay of $d$ milliseconds the projected completion time is
$\max(1.243 \times 5/6, d + 0.802 \times 5/4)$ milliseconds.
With simultaneous starts the difference is 0.207 ms, about 4% of the historical gap.
A delay above 0.2405 ms could reverse the benefit. The archive predates the latest kernels.
No device timing establishes the current delay or a throughput gain.

REQ-019-23 limits the change to the 248320 by 2048 Q8_0 head on two gfx1200 devices.
The peer takes 54034432 more weight bytes and 99328 more logit bytes.
The planner charges a proportional share of the full output footprint plus logits and reduction storage.
It retains the smaller partition or a single head if necessary.
The layer plan, context length, prefix slots and cache precision stay unchanged.

Greedy and bounded top-k selection can exchange compact results.
A full gather can transfer 198656 extra bytes across the read and write.
Compare both modes separately during any future device measurement.
The CPU replay matched full selection for 102 greedy and 408 top-k cases including ties.

## Offline checks

The OpenCL tests check that the embedded kernel guard accepts each partition that the host dispatches.
A separate CPU simulation used synthetic signed weights with unit scales and integer inputs.
It substituted host operations for wave intrinsics and checked both partitions against scalar products.
All 248320 results matched under address and undefined behaviour sanitisers.
This checks row coverage and indexing. It cannot establish device arithmetic or queue timing.
