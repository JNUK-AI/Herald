# Recurrent output gating on gfx1200

## Position in decode

The [archived trace](QWEN4_DECODE_BUDGET.md) identifies 13 recurrent projections on the first device and 17 on the second.
Each projection immediately follows per-head normalisation and sigmoid gating.
The [single-token runner](../src/herald/runner/Qwen4ExpForward.cpp) overwrites the state update output before projecting it.
The gate reads the trailing 4096 values of the combined input projection at offset 8192.

The archive reports the duration of the following projection separately.
It does not isolate the gate duration or establish that gating caused the slower recurrent projections.
No timing improvement follows directly from the instruction counts below.

## Reuse and reduction

A 128-wide head supplies exactly four values to each of 32 lanes.
The old vector path loaded each activation once for the sum of squares and again to scale the output.
Each lane now keeps its four values until the final write.
The gate uses scalar-aligned vector loads to support offsets between vector boundaries.

The existing sparse attention reduction preserves the butterfly partners at distances 16, 8, 4, 2 and 1.
The last four distances use row and quad permutations.
Every lane receives its ordered sum. The order of scaling and sigmoid multiplication stays the same.
Other widths and strided gates retain the original loops.

## Offline comparison

ROCm Clang 20 compiled both full profiles for gfx1200 using OpenCL C 1.2 with
`-O3 -cl-mad-enable -cl-no-signed-zeros -S`.
The instruction counts cover the executed contiguous 128-wide path.
The compiler reports register use and occupancy for the entire kernel.

| Measure | Original | Revised |
| --- | ---: | ---: |
| Vector loads per wave | 4 | 3 |
| General lane exchanges per wave | 5 | 1 |
| Vector registers per lane | 30 | 31 |
| Estimated occupancy in waves | 16 | 16 |
| Scratch bytes | 0 | 0 |

Across 30 layers and 32 heads this removes 960 wave load instructions and 3840 general lane exchanges per token.
The omitted reads cover 491520 activation bytes. Cache hits can reduce the effect on external memory traffic.
The launch count and number of state updates remain unchanged.

## Correctness checks

The bounded model checks lane ownership, the last gate address and the existing wave permutation partners.
The host tests check the embedded path and coverage of each output element.
The live test now compares separate and in-place outputs when a device is available.

A CPU replay used both kernel bodies under address and undefined behaviour sanitisers.
It simulated lane exchanges and tested zero, small and random activations plus saturated gates.
The 72 cases included separate and in-place outputs, strided gates and five head widths.
For the offset of one float, the reference used the same values in an aligned copy.
All 140800 output values matched bit for bit.
The replay cannot establish device parity or a decode rate.
