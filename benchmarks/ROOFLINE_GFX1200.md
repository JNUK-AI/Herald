# Herald HAL Roofline Benchmark — AMD `gfx1200` (RDNA 4)

- **Date:** 2026-12-21
- **Tool:** `build/herald_bench` ([src/bench/HeraldBench.cpp](../src/bench/HeraldBench.cpp), links only `compute`, `opencl`, `gguf`)
- **Device:** AMD Radeon RX 9060 XT (`gfx1200`, Wave32, 16×16×16 WMMA)
- **Backend:** `opencl-1.2-dlopen` (`target_mib=256` for `amd/gfx1200`, `128` for `generic`)
- **DRAM Bandwidth Floor (`bw_max`):**
  - `copyBuffer` (64 MiB): `230.2 GB/s` (`amd/gfx1200`) vs `188.6 GB/s` (`generic`)
  - `add` (64 MiB): **`300.4 GB/s`** (`amd/gfx1200`) vs `298.9 GB/s` (`generic`)

## Key Findings (Ranked by End-to-End Impact)

1. **CRITICAL — CSR Dedup MoE Down (`B = 2..4`) is 9–13× slower than `B = 1` and 3–4× slower than WMMA `B = 8`.**
   - `tp_dn_2048x256` (`Q4_K`): `B=1` `17.9 us` (131.9 GB/s) → **`B=2` `222.8 us` (21.2 GB/s, 7.0% `bw_max`)**, **`B=4` `225.7 us` (13.9%)** → `B=8` WMMA **`73.5 us` (256.8 GB/s, 85.5% `bw_max`)**.
   - `pp_dn_2048x512` (`Q4_K`): `B=1` `25.6 us` (184.2 GB/s) → **`B=2` `237.4 us` (13.2%)**, **`B=4` `287.8 us` (21.8%)** → `B=8` WMMA **`184.4 us` (68.1%)**.
   - **Direct consequence:** Explains why MTP `drafts=2..3` (`B=3..4`) **slowed down PP decode (`35.98 → 29.25 tok/s`)** despite **65.5% acceptance**. Fixing `moeGroupedMatMul` dispatch for `B=2..4` (100% inside `lib/opencl/`) unlocks the real MTP speedup immediately.

2. **CRITICAL — QSA Prefill Scorer (`herald_qsa_score_pools`) is 81–92% of QSA Prefill Time.**
   - `tp_8q1kv`, `B=512`, `s=32768`: `qsa_pool_keys` = `0.028 ms`, `prefill_sparse_q4_0` = **`11.78 ms` (4.6× faster than dense `54.59 ms`)**, while **`qsa_score_topk_pre` = `133.14 ms`**.
   - `pp_16q2kv`, `B=512`, `s=32768`: `qsa_pool_keys` = `0.028 ms`, `prefill_sparse_q4_0` = **`22.26 ms` (5.0× faster than dense `110.57 ms`)**, while **`qsa_score_topk_pre` = `135.41 ms`**.
   - Replacing `herald_qsa_score_pools` with a **Wave32 16×16×16 WMMA** scorer (100% inside `RDNA4.cl`) eliminates ~120 ms/layer of prefill overhead at 32K context.

3. **HIGH — `Q8_0` `matmat` (`B = 4..8`) lacks an RDNA 4 `matmat_small` override.**
   - `32768×2048` `Q8_0`: `B=1` `333.4 us` (71.2% `bw_max`) → `B=4` `932.8 us` (25.4%) → **`B=8` `1,835.2 us` (12.9% `bw_max`)**.

4. **HIGH — Dense `Q4_K`/`Q5_K`/`Q6_K` `matvec` (`B = 1`) is already near the `300.4 GB/s` DRAM ceiling; GQA decode is not.**
   - `Q6_K_matvec` (`32768×2048`): **`313.6 GB/s` (104.4% `bw_max`, L2/Infinity Cache hit)**
   - `Q4_K_matvec` (`8192×2048`): **`234.6 GB/s` (78.1%)**
   - `Q5_K_matvec` (`32768×2048`): **`233.1 GB/s` (77.6%)**
   - `decode_dense_q4_0` (`pp_16q2kv_s32768`): `975.5 us` (`19.3 GB/s`, **6.4%**) vs `decode_sparse_q4_0`: **`142.6 us` (6.8× faster)**, plus `qsa_score_topk_dec` `147.1 us`.

5. **MEDIUM — Small PCIe Round-Trips (`8–32 KiB`) are latency-bound at `15–26 us` (`0.5–1.4 GB/s`).**
   - Explains why PP (`[28+12]`) beats TP=2 on `--no-mtp` decode (`35.98` vs `25.45 tok/s`, **+41%**).
   - Persistent pinned/mapped staging (`CL_MEM_ALLOC_HOST_PTR`) inside `OpenCLBackend` will cut TP All-Reduce latency with zero HAL changes.

---

## Dense Quantized GEMV / GEMM (`amd/gfx1200` vs `generic`, `bw_max = 300.4 GB/s`)

| Shape | Quant | B=1 (`amd/gfx1200`) | B=1 (`generic`) | B=4 (`amd/gfx1200`) | B=4 (`generic`) | B=32 (`amd/gfx1200`) | B=32 (`generic`) | B=128 (`amd/gfx1200`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `4096×2048` | `Q4_K` | `22.5 us` (69.7%) | `24.2 us` (65.1%) | `46.6 us` (33.7%) | `121.6 us` (13.0%) | `43.1 us` (36.5%) | `122.3 us` (12.9%) | `85.5 us` (25.1 TF/s) |
| `4096×2048` | `Q5_K` | `40.5 us` (47.4%) | `25.8 us` (74.8%) | `47.9 us` (40.1%) | `121.2 us` (15.9%) | `46.4 us` (41.4%) | `108.5 us` (17.8%) | `90.1 us` (23.8 TF/s) |
| `4096×2048` | `Q6_K` | `24.9 us` (91.9%) | `29.9 us` (77.0%) | `49.0 us` (46.8%) | `131.2 us` (17.5%) | `62.3 us` (36.8%) | `130.0 us` (17.7%) | `120.4 us` (17.8 TF/s) |
| `4096×2048` | `Q8_0` | `54.3 us` (54.6%) | `75.9 us` (39.3%) | `78.6 us` (37.7%) | `83.1 us` (35.9%) | `119.5 us` (24.8%) | `583.8 us` (5.1%) | `236.9 us` (9.1 TF/s) |
| `8192×2048` | `Q4_K` | `40.2 us` (78.1%) | `42.1 us` (75.0%) | `77.3 us` (40.6%) | `221.7 us` (14.2%) | `80.7 us` (38.9%) | `225.2 us` (14.0%) | `145.9 us` (29.4 TF/s) |
| `8192×2048` | `Q5_K` | `58.0 us` (66.2%) | `50.3 us` (76.6%) | `87.2 us` (44.0%) | `231.0 us` (16.7%) | `86.2 us` (44.5%) | `233.1 us` (16.6%) | `146.6 us` (29.3 TF/s) |
| `8192×2048` | `Q6_K` | `44.3 us` (103.3%) | `53.6 us` (85.9%) | — | `239.2 us` (19.2%) | — | `236.6 us` (19.5%) | — |
| `32768×2048` | `Q5_K` | `197.9 us` (77.6%) | `182.5 us` (84.6%) | `312.9 us` (49.1%) | `843.6 us` (18.3%) | `273.2 us` (56.2%) | `844.1 us` (18.3%) | `537.7 us` (32.0 TF/s) |
| `32768×2048` | `Q6_K` | `175.6 us` (104.4%) | `195.1 us` (94.4%) | `283.6 us` (64.6%) | `855.1 us` (21.5%) | `388.0 us` (47.2%) | `852.8 us` (21.6%) | `810.4 us` (21.2 TF/s) |
| `32768×2048` | `Q8_0` | `333.4 us` (71.2%) | `360.0 us` (66.3%) | `932.8 us` (25.4%) | `930.6 us` (25.6%) | `787.4 us` (30.1%) | `7188.1 us` (3.3%) | `1550.3 us` (11.1 TF/s) |

## Attention & QSA Stage Breakdown (`headDim = 256`, `q4_0` KV, `topK = 2048`)

| Config | Seq | Decode Dense | Decode QSA Score | Decode Sparse | Prefill Dense (`B=512`) | `qsa_pool_keys` | `qsa_score_topk_pre` | Prefill Sparse (`B=512`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pp_16q2kv` | 8K | `309.4 us` | `74.0 us` | `166.1 us` | `28.26 ms` | `0.02 ms` | **`21.85 ms`** | `22.30 ms` |
| `pp_16q2kv` | 16K | `493.3 us` | `86.3 us` | `145.6 us` | `55.47 ms` | `0.03 ms` | **`59.80 ms`** | `22.54 ms` |
| `pp_16q2kv` | 32K | `975.5 us` | `147.1 us` | **`142.6 us`** | `110.57 ms` | `0.03 ms` | **`135.41 ms`** | **`22.26 ms`** |
| `tp_8q1kv` | 8K | `198.3 us` | `74.6 us` | `155.3 us` | `14.04 ms` | `0.02 ms` | **`21.81 ms`** | `11.63 ms` |
| `tp_8q1kv` | 16K | `306.7 us` | `85.0 us` | `129.8 us` | `27.73 ms` | `0.03 ms` | **`49.24 ms`** | `11.72 ms` |
| `tp_8q1kv` | 32K | `600.4 us` | `144.5 us` | **`129.6 us`** | `54.59 ms` | `0.03 ms` | **`133.14 ms`** | **`11.78 ms`** |

## Gated DeltaNet & PCIe Transfer

- **DeltaNet (`headDim = 128`):** `32h` `B=1` `16.7 us` (83.5% `bw_max`), `B=4` `17.0 us` (82.0%), `B=64` `160.4 us`, `B=512` `1,117.5 us`; `16h` `B=1` `15.8 us`, `B=4` `14.2 us`, `B=512` `1,051.3 us`.
- **PCIe (`upload` / `download`):** `8 KiB`: `17.1 / 14.7 us` (`0.5 / 0.6 GB/s`); `32 KiB`: `26.4 / 23.4 us` (`1.2 / 1.4 GB/s`); `256 KiB`: `98.6 / 114.7 us` (`2.7 / 2.3 GB/s`); `16 MiB`: `5,427.7 / 7,047.2 us` (`3.1 / 2.4 GB/s`).

## Dual-`gfx1200` PP (`[28+12]`) vs TP=2 (`40×2`) MTP Check (`--max-context 8192`)

| Split Mode | Config | Prompt | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | MTP Accepted / Proposed |
|---|---|---|---:|---:|---:|---:|
| PP `[28+12]` | `--no-mtp` | `code` | `183.1` | `327.61` | **`35.98`** | — |
| PP `[28+12]` | `--mtp-drafts 2` | `code` | `180.9` | `331.61` | `29.25` | `72/110` (65.5%) |
| PP `[28+12]` | `--mtp-drafts 3` | `code` | `180.9` | `331.74` | `25.52` | `73/161` (45.3%) |
| PP `[28+12]` | `--no-mtp` | `tech` | `227.0` | `220.28` | **`28.26`** | — |
| PP `[28+12]` | `--mtp-drafts 2` | `tech` | `168.0` | `297.66` | `19.40` | `60/133` (45.1%) |
| PP `[28+12]` | `--mtp-drafts 3` | `tech` | `167.6` | `298.29` | `20.43` | `62/193` (32.1%) |
| TP=2 `[40×2]` | `--no-mtp` | `code` | `720.4` | `83.29` | `25.45` | — |
| TP=2 `[40×2]` | `--mtp-drafts 3` | `code` | `279.2` | `214.91` | `27.60` | `74/156` (47.4%) |

---

## Optimization A — 4-Wave CSR Dedup MoE Fix & Density-Aware Crossover (`lib/opencl/` only)

- **Root causes fixed:**
  1. Collapsed `524,288` single-wave workgroups (`global = (rows * 32, numExperts)`) into 4-wave multi-row workgroups (`rowsPerWg = 64 / 16 / 4`) with uniform empty-expert early-out.
  2. Replaced `float acc[4]` / `uint slots[4]` arrays with zero-spill scalar accumulators and a minimal-VGPR `cnt == 1` fast path, with `x` loaded in the inner row loop for L1 reuse.
  3. Changed `useDedup` crossover to density-aware (`activeCount < 64 || activeCount < numExperts * 2` for SwiGLU, `activeCount < 64 || activeCount < numExperts` for matvec).
  4. Fixed a pre-existing `Q6_K` scale/offset bug in `herald_amd_gfx1200_moe_dedup_matvec_q6_k` caught by expanding `OpenCLTest.cpp` to all 7 dedup kernels (`cnt = 0..5`, `rows = 67`, `numExperts = 64, rows = 260`).

### MoE Roofline Before vs After (`amd/gfx1200`, `bw_max = 300.7 GB/s`)

| Kernel | Shape | B | Before | After | Speedup | After `% bw_max` |
|---|---|---:|---:|---:|---:|---:|
| `Q4_K_down` | `tp_dn_2048x256` | 2 | `222.8 us` | **`31.8 us`** | **7.0×** | 49.4% |
| `Q4_K_down` | `tp_dn_2048x256` | 4 | `225.7 us` | **`52.3 us`** | **4.3×** | 60.0% |
| `Q5_K_down` | `tp_dn_2048x256` | 2 | `220.1 us` | **`32.9 us`** | **6.7×** | 58.2% |
| `Q5_K_down` | `tp_dn_2048x256` | 4 | `218.9 us` | **`57.8 us`** | **3.8×** | 66.4% |
| `Q6_K_down` | `tp_dn_2048x256` | 2 | `194.5 us` | **`33.0 us`** | **5.9×** | 69.4% |
| `Q6_K_down` | `tp_dn_2048x256` | 4 | `216.1 us` | **`57.2 us`** | **3.8×** | 80.1% |
| `IQ4_XS_down` | `tp_dn_2048x256` | 2 | `225.5 us` | **`24.8 us`** | **9.1×** | 59.7% |
| `IQ4_XS_down` | `tp_dn_2048x256` | 4 | `215.8 us` | **`40.4 us`** | **5.3×** | 73.4% |
| `Q4_K_down` | `pp_dn_2048x512` | 2 | `237.4 us` | **`48.9 us`** | **4.9×** | 64.2% |
| `Q4_K_down` | `pp_dn_2048x512` | 4 | `287.8 us` | **`86.8 us`** | **3.3×** | 72.3% |
| `Q5_K_down` | `pp_dn_2048x512` | 2 | `244.3 us` | **`61.3 us`** | **4.0×** | 62.6% |
| `Q5_K_down` | `pp_dn_2048x512` | 4 | `285.4 us` | **`115.5 us`** | **2.5×** | 66.4% |
| `Q6_K_down` | `pp_dn_2048x512` | 2 | `251.6 us` | **`55.8 us`** | **4.5×** | 82.0% |
| `Q6_K_down` | `pp_dn_2048x512` | 4 | `325.4 us` | **`101.6 us`** | **3.2×** | 90.1% |
| `IQ4_XS_down` | `pp_dn_2048x512` | 2 | `232.3 us` | **`40.7 us`** | **5.7×** | 72.8% |
| `IQ4_XS_down` | `pp_dn_2048x512` | 4 | `270.9 us` | **`68.3 us`** | **4.0×** | 86.8% |
| `Q4_K_swiglu` | `pp_gu_512x2048` | 8 | `705.3 us` | **`374.9 us`** | **1.9×** | 67.0% |
| `Q5_K_swiglu` | `pp_gu_512x2048` | 8 | `849.0 us` | **`395.1 us`** | **2.1×** | 77.7% |
| `IQ4_XS_swiglu` | `pp_gu_512x2048` | 8 | `705.2 us` | **`259.7 us`** | **2.7×** | 91.3% |
| `Q4_K_swiglu` | `tp_gu_256x2048` | 8 | `367.3 us` | **`144.7 us`** | **2.5×** | 86.8% |
| `Q5_K_swiglu` | `tp_gu_256x2048` | 8 | `460.0 us` | **`235.6 us`** | **2.0×** | 65.1% |
| `IQ4_XS_swiglu` | `tp_gu_256x2048` | 8 | `355.5 us` | **`91.1 us`** | **3.9×** | **130.1%** |

### Dual-`gfx1200` PP `[28+12]` MTP After Fix (`--max-context 8192`)

| Config | Prompt | TTFT (ms) | Prefill (tok/s) | Decode Before (tok/s) | Decode After (tok/s) | MTP Accepted / Proposed |
|---|---|---:|---:|---:|---:|---:|
| `--no-mtp` | `code` | `649.3` | `93.95` | `35.98` | `35.18` | — |
| `--mtp-drafts 2` | `code` | `561.6` | `108.62` | `29.25` | **`36.38`** (+24.4%) | `74/106` (69.8%) |
| `--mtp-drafts 3` | `code` | `557.4` | `109.44` | `25.52` | `30.80` (+20.7%) | `78/146` (53.4%) |
| `--no-mtp` | `tech` | `682.4` | `63.01` | `28.26` | `27.10` | — |
| `--mtp-drafts 2` | `tech` | `541.9` | `79.36` | `19.40` | **`27.11`** (+39.7%) | `64/124` (51.6%) |
| `--mtp-drafts 3` | `tech` | `537.3` | `80.03` | `20.43` | `23.43` (+14.7%) | `64/186` (34.4%) |

---

## Optimization B — RDNA 4 QSA WMMA Prefill & Wave32 Decode Scorers (`lib/opencl/` only)

- **Changes kept:**
  1. Added `herald_amd_gfx1200_qsa_score_pools_wmma` (`BT=32 × BP=64`, bank-conflict-free LDS stride `72`, workgroup-uniform causal tile skip, `batch >= 8 && (idxDim % 16) == 0`).
  2. Added `herald_amd_gfx1200_qsa_score_pools_wave32` (1 Wave32/pool, zero LDS/barriers, single `vload_half4` key reuse across heads when `idxDim == 128`, `batch < 8 && (idxDim % 128) == 0`).
  3. **Negative result reverted cleanly:** LDS `K_s[8][256]/V_s[8][256]` tiling in `herald_amd_gfx1200_gqa_batch_sparse` regressed `prefill_sparse_q4_0` by ~5–10% (`22.26 → 24.55 ms` on `pp_16q2kv`, `11.78 → 12.37 ms` on `tp_8q1kv`) due to per-tile barrier overhead vs RDNA 4 L1 reuse; reverted to the faster zero-LDS `local = (32, 1)` kernel while keeping the `groupSize = 8` parity test.

### QSA Attention Roofline Before vs After (`amd/gfx1200`, `headDim = 256`, `q4_0` KV, `topK = 2048`)

| Config | Seq | `qsa_score_topk_pre` Before | `qsa_score_topk_pre` After | Speedup | Total QSA Prefill Before | Total QSA Prefill After | vs Dense Prefill |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pp_16q2kv` | 8K | `21.85 ms` | **`0.325 ms`** | **67.2×** | `44.17 ms` | **`22.98 ms`** | 1.2× faster (`28.16 ms`) |
| `pp_16q2kv` | 16K | `59.80 ms` | **`0.639 ms`** | **93.6×** | `82.37 ms` | **`23.25 ms`** | 2.4× faster (`55.39 ms`) |
| `pp_16q2kv` | 32K | `135.41 ms` | **`1.071 ms`** | **126.4×** | `157.70 ms` | **`23.97 ms`** | **4.6× faster** (`111.12 ms`) |
| `tp_8q1kv` | 8K | `21.81 ms` | **`0.321 ms`** | **68.0×** | `33.46 ms` | **`12.16 ms`** | 1.2× faster (`14.40 ms`) |
| `tp_8q1kv` | 16K | `49.24 ms` | **`0.485 ms`** | **101.5×** | `60.99 ms` | **`12.37 ms`** | 2.3× faster (`28.24 ms`) |
| `tp_8q1kv` | 32K | `133.14 ms` | **`1.093 ms`** | **121.8×** | `144.95 ms` | **`13.11 ms`** | **4.3× faster** (`56.08 ms`) |

- **Decode scorer (`qsa_score_topk_dec`, `B = 1`, `s = 32768`):** `147.1 → 134.6 us` (`pp_16q2kv`), `144.5 → 132.7 us` (`tp_8q1kv`).

---

## Optimization C — RDNA 4 `Q8_0` `matmat_small` & 64 KiB Pinned PCIe Staging (`lib/opencl/` only)

- **Changes:**
  1. Added `herald_amd_gfx1200_matmat_small_q8_0` (1 Wave32/row, 4 `Q8_0` blocks/iter, 2-byte-aligned `vload_half` + `vload4`, 8-token scalar-accumulator tiles `a0..a7`, zero LDS/barriers) dispatched for `batch < 16` (or non-WMMA shapes). RDNA 4 overrides: `44 → 45` (`127` total OpenCL kernels).
  2. Added `clEnqueueMapBuffer` / `clEnqueueUnmapMemObject` to `OpenCL::ApiTable` (`21 → 25` entry points) and a persistent `64 KiB` `CL_MEM_ALLOC_HOST_PTR` mapped staging buffer for small transfers (`<= 64 KiB`). Larger transfers bypass host `memcpy` so ROCm DMA streams directly from the caller buffer without regression (a `16 MiB` staging test regressed `16 MiB` upload/download by ~20% due to uncached `memcpy` overhead and was capped to `64 KiB`).

### `Q8_0` Dense `matmat` Before vs After (`amd/gfx1200`)

| Shape | B | Before | After | Speedup | After `% bw_max` |
|---|---:|---:|---:|---:|---:|
| `4096×2048` | 2 | `72.3 us` | **`65.4 us`** | **1.1×** | 46.4% |
| `4096×2048` | 4 | `78.6 us` | **`77.2 us`** | **1.0×** | 39.3% |
| `4096×2048` | 8 | `154.1 us` | **`106.8 us`** | **1.4×** | 28.4% |
| `8192×2048` | 2 | `84.7 us` | **`76.2 us`** | **1.1×** | 79.6% |
| `8192×2048` | 4 | `153.2 us` | **`123.8 us`** | **1.2×** | 49.0% |
| `8192×2048` | 8 | `301.7 us` | **`187.3 us`** | **1.6×** | 32.4% |
| `32768×2048` | 2 | `480.5 us` | **`310.7 us`** | **1.5×** | 78.1% |
| `32768×2048` | 4 | `932.8 us` | **`423.3 us`** | **2.2×** | 57.3% |
| `32768×2048` | 8 | `1,835.2 us` | **`702.5 us`** | **2.6×** | 34.5% |

### PCIe Transfer Before vs After (`64 KiB` Pinned Staging)

| Size | Upload Before | Upload After | Download Before | Download After |
|---|---:|---:|---:|---:|
| `8 KiB` | `17.1 us` | **`16.0 us`** (-6.4%) | `14.7 us` | **`14.4 us`** (-2.0%) |
| `32 KiB` | `26.4 us` | **`24.5 us`** (-7.2%) | `23.4 us` | **`21.9 us`** (-6.4%) |
| `256 KiB` | `98.7 us` | `97.4 us` | `114.7 us` | `114.8 us` |
| `1 MiB` | `369.4 us` | `369.3 us` | `465.4 us` | `464.4 us` |
| `4 MiB` | `1,399.3 us` | `1,388.0 us` | `1,782.0 us` | `1,787.8 us` |
| `16 MiB` | `5,427.7 us` | `5,433.8 us` | `7,047.2 us` | `7,057.9 us` |
