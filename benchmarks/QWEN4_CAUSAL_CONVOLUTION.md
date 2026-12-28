# Four-tap recurrent convolution on gfx1200

## Serial work

The [archived profile](QWEN4_RECURRENT_Q8_0.md) counts 13 recurrent layers on the first device and 17 on the second.
[Herald](../src/herald/runner/Qwen4ExpForward.cpp) runs a causal convolution after the input projections and before [DeltaNet preparation](QWEN4_DELTANET_PREPARE.md).
The [reference configuration](../include/herald/runner/Qwen4ExpConfig.hpp) uses 16 key groups, 32 value heads and width 128.
Each call therefore processes $(2 \times 16 + 32) \times 128 = 8192$ channels.

The earlier input projection timings exclude this operation.
The archive identifies how often the convolution runs but gives no separate timing for it.
The figures below describe instruction and byte counts. They cannot establish a throughput gain.

## Packed history

The original loop reads the three samples for each channel and then reads the newest two again during the shift.
For four taps, the shared OpenCL kernel now loads three samples and four coefficients into registers.
It accumulates the four products in their original order and writes the two retained samples followed by the current input.
OpenCL 1.2 section 6.12.7 specifies the three-element stride of `vload3` and `vstore3`.
A four-element history access could touch the next channel or exceed the final allocation.

The host still validates the input, output, history and coefficient extents.
The 8192-channel case uses 32768 bytes each for input and output, 98304 for history and 131072 for coefficients.
The specialisation applies to all OpenCL profiles at width four.
Other widths keep their loops. Batched prefill and snapshot kernels remain unchanged.

## Offline comparison

ROCm Clang 20 compiled the complete gfx1200 profile with OpenCL C 1.2 and
`-O3 -cl-mad-enable -cl-no-signed-zeros -S`.
Instruction counts include loop iterations for four taps and count each vector operation once per wave.

| Measure | Original | Revised |
| --- | ---: | ---: |
| Global load instructions per wave | 10 | 3 |
| Global store instructions per wave | 4 | 2 |
| History floats read per channel | 5 | 3 |
| Vector registers per lane | 14 | 16 |
| Estimated occupancy in waves | 16 | 16 |
| Scratch bytes | 0 | 0 |

At 30 calls per token this removes $30 \times 8192 \times 2 \times 4 = 1966080$ bytes of repeated history reads.
The old reads may hit the cache. External memory traffic depends on the device.
The number of launches and the stored state size stay the same.

## Correctness

The bounded model checks sample order, the state shift and channel bounds.
The OpenCL tests check the embedded path and history across six tokens.
The live device test now compares a second state update when hardware is available.

A separate CPU replay compiled both kernel bodies with host substitutes for vector loads, stores, the channel index and the exponential.
It used address and undefined behaviour sanitisers and ran with arithmetic contraction enabled and disabled.
It tested 24 consecutive steps at widths 2, 3, 4, 5 and 8.
Channel counts were 1, 31, 32, 33, 8191, 8192 and 8193 with 31 extra work items per launch.
Each run matched all 2960760 outputs and 10066584 state values bit for bit.
Device parity and end-to-end decode timing remain unmeasured.
