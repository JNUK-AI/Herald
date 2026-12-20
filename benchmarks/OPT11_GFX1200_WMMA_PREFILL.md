# OPT11: Native AMD `gfx1200` (RDNA 4) 16×16×16 WMMA Prefill & Register-Resident DeltaNet

**Requirements:** `REQ-008`, `REQ-009`, `OCL-005`  
**Hardware:** AMD Radeon RX 9060 XT (`gfx1200`, 16 WGPs, Wave32, 64 KiB LDS, `cl_khr_fp16`)  
**Runtime:** Local TheRock OpenCL (`libamdocl64.so`) loaded via `dlopen` (`OCL-001`)  
**Model:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf` (74.9% `Q4_K`, 17.9% `Q6_K`, 7.0% `Q5_K`)  
**Flags:** `--backend opencl --max-context 2048 --no-prefix-cache`, `temperature = 0.0`, `max_tokens = 1`

## Changes

Four native `gfx1200` overrides were added to `lib/opencl/kernels/amd/gfx1200/RDNA4.cl` (bringing the profile from 10 to 14 overrides and total embedded kernels from 60 to 64) while leaving all 50 portable OpenCL C 1.2 kernels under `generic/` untouched:

1. **`herald_amd_gfx1200_matmat_wmma_q4_k`** — `64×64×64` Wave32 WMMA batched GEMM (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`, 4 waves = 128 threads, bank-conflict-free `half` LDS stride 72, 32-bit `uint4` loads, 8 barriers per super-block vs 16 in `generic/Quant.cl`).
2. **`herald_amd_gfx1200_matmat_wmma_q5_k`** — Same `64×64×64` Wave32 WMMA layout; loads the 32-byte `qh` high-bit plane once per 176-byte super-block via `uint4`.
3. **`herald_amd_gfx1200_matmat_wmma_q6_k`** — Same `64×64×64` Wave32 WMMA layout; uses byte (`uchar`) loads for `ql`/`qh` to respect 210-byte `Q6_K` alignment.
4. **`herald_amd_gfx1200_gated_deltanet_batch`** — Register-resident `head_dim == 128` batched Gated DeltaNet (`local = 256`, `float s[64]` held in registers across the entire token chunk; loads and stores global `state` once per chunk instead of `2 × batch` times).

## Verified `gfx1200` Wave32 WMMA Fragment Mapping

Empirically verified on `gfx1200` (`lane = lid & 31u`, `lane16 = lane & 15u`, `hgrp = lane >> 4`):

- `a.s[0..7]` = `A[m = lane16, k = hgrp * 8 + 0..7]`
- `b.s[0..7]` = `B[n = lane16, k = hgrp * 8 + 0..7]`
- `c.s[0..7]` = `C[m = hgrp * 8 + 0..7, n = lane16]`

Mapping `mat` (tokens, M-axis) to `A` and `weights` (rows, N-axis) to `B` produces row-contiguous coalesced stores to `dst[t, r]`.

## Live Prefill Benchmark Results (Best of 2 Baseline / Best of 3 After)

| Prompt Tokens | Baseline (`generic` OpenCL 1.2) | RDNA 4 WMMA + Reg-DeltaNet | Throughput Gain |
|---:|---:|---:|---:|
| 30 | 85.5 ms (351.0 tok/s) | **55.4 ms (541.4 tok/s)** | **1.54×** |
| 52 | 125.2 ms (415.2 tok/s) | **58.8 ms (884.1 tok/s)** | **2.13×** |
| 96 | 174.1 ms (551.3 tok/s) | **75.8 ms (1,266.6 tok/s)** | **2.30×** |
| 187 | 323.5 ms (578.0 tok/s) | **125.1 ms (1,495.0 tok/s)** | **2.59×** |
| 366 | 605.7 ms (604.3 tok/s) | **211.5 ms (1,730.3 tok/s)** | **2.86×** |
| 721 | 1,163.2 ms (619.8 tok/s) | **420.2 ms (1,715.9 tok/s)** | **2.77×** |

## Parity Verification

- **Unit tests (`opencl_tests`):** Passed live on `gfx1200` under both `generic` and `amd/gfx1200` profiles, including `batch = 37` and multi-tile non-aligned `rows = 73, cols = 512, batch = 69` (`Q4_K`, `Q5_K`, `Q6_K`) and `heads = 4, headDim = 128, batch = 17` (`gatedDeltaNetBatch` output + final state), with zero leaked OpenCL buffers.
- **Greedy 24-token parity (`"Explain in one sentence why formal verification helps protocol servers."`):**
  - Baseline: `"Formal verification helps protocol servers by mathematically proving that their code is free from logical errors and security vulnerabilities before deployment"` (`371.5 ms`)
  - After: `"Formal verification helps protocol servers by mathematically proving that their code is free from logical errors and security vulnerabilities before deployment"` (`341.5 ms`, exact token-for-token match).
