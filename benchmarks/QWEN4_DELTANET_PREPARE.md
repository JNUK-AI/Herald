# DeltaNet preparation on gfx1200

## Position in serial decode

The [archived profile](QWEN4_DECODE_BUDGET.md) identifies 13 recurrent layers on the first device and 17 on the second.
[Herald](../src/herald/runner/Qwen4ExpForward.cpp) prepares the query, key, value, decay and beta once per recurrent layer.
Each state update must wait for these inputs.
The [16.7 µs isolated measurement](QWEN4_SERIAL_DELTANET.md) covers the following state update only.
The archive gives no separate preparation time for this revision.

## Reduction order

The portable kernel uses 64 work items for each value head.
Each item adds the squares of two elements 64 positions apart.
The first reduction then combines pairs 32 positions apart.
One barrier publishes the partial sums and six barriers separate reduction levels.

The new width-128 path assigns four elements to each lane.
Lane $i$ handles the pairs $(i,i+64)$ and $(i+32,i+96)$ before adding the results.
The next five additions use distances 16, 8, 4, 2 and 1.
Lane zero broadcasts the completed sums to the wave.
Each lane reuses its original query and key elements when writing the normalised results.

The host checks all ten buffers and bounds the convolution and alpha indices before launch.
Other widths and generic devices keep the portable kernel.
The change leaves prefill, state storage, precision and cache placement unchanged.

## Offline evidence

ROCm Clang 20 compiled the complete profile for gfx1200 with OpenCL C 1.2 at optimisation level 3.
The options included `-cl-mad-enable -cl-no-signed-zeros`.

| Per value head | Portable | Single wave |
| --- | ---: | ---: |
| Work items | 64 | 32 |
| Workgroup barriers | 7 | 0 |
| Shared bytes | 512 | 0 |
| Vector registers per lane | 12 | 23 |
| Estimated occupancy in waves | 16 | 16 |
| Scratch bytes | 0 | 0 |

The change removes seven barrier rounds per layer, or 210 rounds across 30 launches per token.
Each round runs independently in every head group.
The number of launches stays the same.
Fewer waves per head can reduce latency hiding. Hardware measurements must establish the net effect.

The bounded model checks reduction order, index coverage, cyclic head mapping and launch selection.
A separate CPU replay used both kernel bodies with simulated wave operations and workgroup barriers.
It used address and undefined behaviour sanitisers with fused multiply and add enabled.
Tests included zero and small inputs, shared projection storage and the softplus threshold.
All 347400 outputs across 40 configurations matched bit for bit.
The replay cannot establish device parity or a decode rate.
