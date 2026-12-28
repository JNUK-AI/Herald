# Qwen4 expert down projection reduction

## Profile and scope

The [archived projection profile](QWEN4_PROJECTIONS.md) covers 31 long decode steps after a 5,319-token prompt with a 17 + 23 layer split.
The median summed duration of 32 Q5_K down projections was 1.189 ms per token.
The median for all 80 expert projections was 3.354 ms.
These measurements predate subsequent kernel changes. They identify a repeated cost but do not isolate the reduction time.

## Row sums on gfx1200

VictoriOS requirement `OCL-005-24` covers the 512-column Q5_K expert kernel.
Each 32-lane wave computes four rows. Each half computes two sums, and only lanes 0 and 16 store the results.
For offsets 8, 4, 2 and 1, every lane contributing to the leader has the corresponding offset bit clear at that step.
Adding the offset therefore selects the same partner as exclusive OR within the row.
Row shifts preserve the leader's addition tree. Other lanes can differ because their final values are unused.
The existing bounds checks exclude missing rows.

## Offline comparison

Clang compiled both complete OpenCL C 1.2 sources for gfx1200 with `-O3 -cl-mad-enable -cl-no-signed-zeros`.
Only the small Q5_K expert down kernel changed among 198 compiled entries.

| Full wave or compiler resource | Before | After |
| --- | ---: | ---: |
| General lane permutations | 8 | 0 |
| Data-share counter waits | 8 | 0 |
| Row shifts | 0 | 8 |
| Vector registers per lane | 51 | 50 |
| Estimated occupancy in waves | 16 | 16 |
| Scratch bytes | 0 | 0 |

Six shifts fold into additions. Two use separate moves. Arithmetic dependencies remain.
At 2,048 rows and eight experts, 32 calls issue 131,072 waves per token.
This replaces 1,048,576 general permutations and removes the same number of associated waits per token.
Instruction counts cannot predict elapsed time or the effect of weight traffic.

A CPU replay emulated lane exchanges in both kernel bodies under address and undefined behaviour sanitisers.
All 151,776 outputs matched bit for bit for 13 row counts and input sharing factors of 1, 2 and 8.
Cases included repeated expert indices, an extra work group and row counts from 2,047 to 2,049.
The replay does not verify device execution. A hardware comparison is still needed to measure progress towards 60 tokens per second.
