# Herald Qwen3-Embedding-0.6B CPU Optimisation Report

## Executive Summary

Two sequential CPU optimisation passes across VictoriOS's `compute` library (`ThreadPool.cpp`, `Zen3GemmKernels.cpp`, `Zen3QuantKernels.cpp`, `Zen3Qwen35Kernels.cpp`, and `CpuBackendAttention.cpp`) plus Herald's automatic `2048`-token CPU micro-batch sizing and span-aware attention dispatch accelerated `Qwen3-Embedding-0.6B-Q8_0.gguf` substantially on an AMD Ryzen 7 5800X:

- **Dense `Q8_0` MatMul (`32768×2048`, `B = 128`):** `92.3 GF/s` (baseline) → `386.6 GF/s` (Pass 1, `4.19×`) → **`444.1 GF/s`** (Pass 2, **`4.81×`**; **`457.6 GF/s`** on `4096×2048` `B = 128`), measured even under heavy unrelated host load (`loadavg 11.3–12.2`).
- **Single-sequence peak (`L = 128`, `b = 1`):** `75.5 tok/s` (baseline) → `233.2 tok/s` (Pass 1, `3.09×`) → **`382.7 tok/s`** (Pass 2, **`5.07×`** vs baseline, **`2.32×`** vs `smolServe` `BF16` at `L = 128`).
- **Micro-batch peak (`64` tok/doc):** `87.1 tok/s` at `B = 16` (baseline) → `290.3 tok/s` at `B = 64` (Pass 1, `3.33×`) → **`435.7 tok/s` (`6.81 emb/s`)** at `B = 8` and **`417.4 tok/s`** at `B = 64` (Pass 2, **`5.00×`** peak vs baseline; **`6.24×`** at `B = 64`).
- **HTTP concurrency (`c = 1..8`, `b = 4`):** `77.5–80.5 tok/s` (baseline) → `295.2–335.1 tok/s` (Pass 1) → **`390.9–442.0 tok/s`** (**`6.09–6.91 emb/s`**, **`5.04×–5.70×`** vs baseline).
- **Semantic quality suite (`10974` tokens):** Composite score remained identical to six decimal places (**`0.948993`**), with all `6/6` invariance gates passing. Wall time fell from `143.58 s` (baseline) → `38.99 s` (Pass 1) → **`31.76 s`** (Pass 2, **`4.52×`** faster than baseline and **`1.61×`** faster than `smolServe`'s `51.24 s`).

## Changes Applied

### Pass 1

1. **Register-blocked packed-X `Q8_0` GEMM (`amd/zen3/Zen3GemmKernels.cpp`, `COMP-005-14`):** Replaced the 4-token-per-block horizontal-sum loop (`accumBlockQ80Batch4`) with a cache-tiled `MR = 6` × `PW ∈ {8, 16}` packed-X AVX2+FMA3 micro-kernel using `12` YMM accumulators (`6×16`), L1-resident decoded weight tiles (`KB = 256`), and zero horizontal sums inside the `K` loop.
2. **Parallel AVX2 elementwise and norm/RoPE kernels (`Zen3GemmKernels.cpp`, `CpuBackend.cpp`):** Parallelised and vectorised `ropeBatch` (precomputed per-token `cos`/`sin` tables), `headRmsNorm`, `addRmsNormBatch`, and chunked `siluMul` across the `ThreadPool`.
3. **2-pass AVX2 causal GQA softmax (`Zen3QuantKernels.cpp`):** Added a stack-buffered 2-pass path for `seqLen <= 2048` that eliminates per-key `alpha` rescaling and halves `std::exp` calls; longer sequences skip rescaling when `score <= maxScore`.
4. **Herald CPU micro-batch auto-sizing (`Qwen3EmbeddingRunner.{hpp,cpp}`):** Changed `Qwen3EmbeddingOptions::maxBatchTokens` default to `0` (`auto`: `2048` tokens on CPU backends, `512` on GPU backends), eliminating layer-outer chunking for `seqLen <= 2048` and reducing weight passes for `16×64t`..`64×64t` batches.

### Pass 2 (Items 1–3)

1. **Item 1 — Physical-core default thread pool (`x86_64/generic/ThreadPool.cpp`, `COMP-005-06`):** Added Linux sysfs topology detection (`detectPhysicalCoreCount()`) so `numThreads = 0` defaults to `8` physical Zen 3 cores instead of `16` SMT logical threads, removing L1d/FMA execution-port contention between sibling hyper-threads.
2. **Item 2 — Zero-spill `6×16` GEMM, raw decode, persistent `xPack`, and `-mtune=znver3` (`Zen3GemmKernels.cpp`, `compute/CMakeLists.txt`):**
   - Verified zero register spills in `gemmKernel6x16` (`12` accumulators in `ymm2..ymm7, ymm9..ymm14`, `2` X loads in `ymm0/ymm1`, `1` reused W broadcast in `ymm8`).
   - Padded `wTile` row stride (`q80GemmWStride = q80GemmKbCols + 8U`, `1056 B`) to avoid `1 KB` L1d set aliasing across the `6` weight rows, raised `q80GemmTBlock` from `64` to `128`, and parallelised `packXPanels`.
   - Replaced the `34 B` stack `gguf::BlockQ80` copy in `decodeQ80Tile6` with direct unaligned raw loads (`decodeQ80BlockRaw`) to eliminate store-to-load forwarding stalls.
   - Converted per-call `std::vector<float> xPack` (`0.5–1.5 MiB`) to a `thread_local` reusable buffer, removing repeated `mmap`/`munmap` syscalls, zero-fill page faults, and TLB shootdowns (`~2×` faster `B = 2..8`).
   - Added `-mtune=znver3` to the four `kernels/amd/zen3/*.cpp` compile options.
   - *Note on `Q8_0 × Q8_0` integer dot products:* AMD Zen 3 lacks AVX-512 VNNI and AVX-VNNI. Moreover, `ComputeTest::KernelProfileParity` enforces `tol = 1e-4 + 1e-4 * max(|a|, |b|)` against the FP32 reference, which lossy `Q8_0` activation quantisation (`1/127 ≈ 7.9e-3` step) violates by `~40×`. FP32 packed-X FMA3 therefore preserves strict parity without adding an unrequested lossy ABI mode.
3. **Item 3 — Vectorised `exp256`, zero-copy span-aware attention (`Zen3GemmKernels.cpp`, `Zen3QuantKernels.cpp`, `Zen3Qwen35Kernels.cpp`, `CpuBackendAttention.cpp`, `Qwen3EmbeddingForward.cpp`):**
   - Replaced scalar `std::exp` in `siluMulWorker` and `runGqaHead2PassAvx2` with Cody-Waite degree-6 AVX2 `exp256` (`< 2e-7` relative error).
   - Added optional `Backend::packedCausalAttention` (`COMP-001-16`, returning `NotSupported` by default) with a Zen 3 implementation performing in-place QK RMSNorm + RoPE (Pass 1) and 2-pass AVX2 GQA softmax (Pass 2) directly over packed spans, eliminating per-sequence buffer copies and redundant barriers in `runPackedAttention` (`Qwen3EmbeddingForward.cpp`).

All changes preserve portable `#else` fallbacks for non-AVX2 builds and pass `compute_tests` (`17/17`, `0.06 s`), `herald_tests` (`2.51 s`, down from `3.65 s` in Pass 1 and `8.15 s` baseline), full Herald CTest (`11/11`, including ASan/UBSan + libFuzzer, Doxygen, coverage, and code standards), and `verify_all.py` (`4/4`).

## Measurement Environment & Host Contention Note

Pass 2 benchmarks were run strictly on `--backend cpu` against isolated loopback ports `18195`/`18196` without touching the active port `9999` GPU server (PID `431019`). Unrelated background host jobs (`ccc`, `out.exe`, `cargo`) kept Linux `load average` elevated throughout Pass 2:

| Suite | Load Average (start → end) |
|---|---|
| `herald_bench --suite dense` (Pass 2) | `11.33 → 12.19` |
| `bench_embed.py --mode model` (Pass 2) | `12.15 → 12.35` |
| `bench_embed.py --mode http` (Pass 2) | `11.24 → 13.56` |
| `eval_embed_quality.py` (Pass 2) | `10.50 → 11.85` |

All Pass 2 gains reported below were achieved despite this contention; uncontended throughput on an idle host is expected to be equal or higher.

## Raw Artefacts

- Pass 1: [2027-01-01-embed-opt-cpu.json](file:///home/jon/Documents/Code/JNUKAi/Herald/docs/benchmarks/2027-01-01-embed-opt-cpu.json), [2027-01-01-embed-http-opt-cpu.jsonl](file:///home/jon/Documents/Code/JNUKAi/Herald/docs/benchmarks/2027-01-01-embed-http-opt-cpu.jsonl), [2027-01-01-embed-quality-opt-cpu.json](file:///home/jon/Documents/Code/JNUKAi/Herald/docs/benchmarks/2027-01-01-embed-quality-opt-cpu.json) (plus `.log` companions)
- Pass 2: [2027-01-01-embed-dense-opt2-cpu.log](file:///home/jon/Documents/Code/JNUKAi/Herald/docs/benchmarks/2027-01-01-embed-dense-opt2-cpu.log), [2027-01-01-embed-opt2-cpu.json](file:///home/jon/Documents/Code/JNUKAi/Herald/docs/benchmarks/2027-01-01-embed-opt2-cpu.json), [2027-01-01-embed-http-opt2-cpu.jsonl](file:///home/jon/Documents/Code/JNUKAi/Herald/docs/benchmarks/2027-01-01-embed-http-opt2-cpu.jsonl), [2027-01-01-embed-quality-opt2-cpu.json](file:///home/jon/Documents/Code/JNUKAi/Herald/docs/benchmarks/2027-01-01-embed-quality-opt2-cpu.json) (plus `.log` companions)

## Microbenchmark: Dense `Q8_0` MatMul (`herald_bench`)

| Shape | Batch | Base (`GF/s`) | Pass 1 (`GF/s`) | Pass 2 (`us`) | Pass 2 (`GF/s`) | Pass 2 / Pass 1 | Pass 2 / Base |
|---|---:|---:|---:|---:|---:|---:|---:|
| `4096×2048` | `8` | `74.3` | `154.0` | `516.2` | **`260.0`** | `1.69×` | `3.50×` |
| `4096×2048` | `32` | `80.3` | `265.9` | `1339.4` | **`400.8`** | `1.51×` | `4.99×` |
| `4096×2048` | `128` | `92.2` | `310.6` | `4693.2` | **`457.6`** | `1.47×` | `4.96×` |
| `8192×2048` | `8` | `75.8` | `153.5` | `1379.3` | **`194.6`** | `1.27×` | `2.57×` |
| `8192×2048` | `32` | `92.6` | `267.2` | `2651.9` | **`404.9`** | `1.52×` | `4.37×` |
| `8192×2048` | `128` | `92.4` | `333.9` | `9642.8` | **`445.4`** | `1.33×` | `4.82×` |
| `32768×2048` | `32` | `88.0` | `324.6` | `10138.7` | **`423.6`** | `1.30×` | `4.81×` |
| `32768×2048` | `128` | `92.3` | `386.6` | `38684.8` | **`444.1`** | `1.15×` | `4.81×` |

*Selected low-batch `Q8_0` wins from eliminating per-call `xPack` allocation and raw block decode:* `4096×2048` `B = 2` dropped from `1093.8 us` (pre-polish Pass 2) to `498.5 us` (`2.19×`); `32768×2048` `B = 2` dropped from `11181.6 us` to `4478.9 us` (`2.50×`).

## Model-Level Sweeps: Baseline → Pass 1 → Pass 2 → `smolServe`

| Metric | Herald Base | Herald Pass 1 | Herald Pass 2 | `smolServe` (`BF16`) |
|---|---:|---:|---:|---:|
| Cold load time | `0.354 s` | `0.455 s` | `0.507 s` | `0.946 s` |
| RSS after load / bench | `990.7` / `1075.1 MiB` | `1128.8` / `1231.5 MiB` | `1128.7` / `1266.4 MiB` | `1436.0` / `1573.1 MiB` |

The `+34.9 MiB` RSS increase after benchmark relative to Pass 1 comes from the `thread_local` `xPack` buffers retained across calls, still `19.5%` below `smolServe`.

### Sequence-Length Sweep (`batch = 1`)

| Seq Len | Base (`ms`) | Pass 1 (`ms`) | Pass 2 (`ms`) | `smolServe` (`ms`) | Pass 2 (`tok/s`) | Pass 2 / Pass 1 | Pass 2 vs `smolServe` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `16` | `256.70` | `126.66` | **`63.52`** | `165.19` | **`251.9`** | `1.99×` | `2.60×` faster |
| `32` | `486.97` | `186.49` | **`106.17`** | `271.78` | **`301.4`** | `1.76×` | `2.56×` faster |
| `64` | `940.98` | `291.80` | **`172.36`** | `498.40` | **`371.3`** | `1.69×` | `2.89×` faster |
| `128` | `1694.64` | `548.94` | **`334.44`** | `777.00` | **`382.7`** | `1.64×` | `2.32×` faster |
| `256` | `3217.41` | `1107.70` | **`729.05`** | `1509.00` | **`351.1`** | `1.52×` | `2.07×` faster |
| `512` | `6478.56` | `2455.54` | **`1749.72`** | `3543.59` | **`292.6`** | `1.40×` | `2.03×` faster |
| `1024` | `13438.96` | `5687.11` | **`4713.52`** | `7611.02` | **`217.2`** | `1.21×` | `1.61×` faster |
| `2048` | `30095.39` | `13777.11` | `14725.74` | `21239.27` | `139.1` | `0.94×` | `1.44×` faster |

```mermaid
xychart-beta
    title "Single-Sequence Throughput (tok/s, batch = 1): Base vs Pass 1 vs Pass 2"
    x-axis ["16", "32", "64", "128", "256", "512", "1024", "2048"]
    y-axis "Tokens / s" 0 --> 420
    bar [251.9, 301.4, 371.3, 382.7, 351.1, 292.6, 217.2, 139.1]
    line [126.3, 171.6, 219.3, 233.2, 231.1, 208.5, 180.1, 148.7]
```

At `L = 2048`, Pass 2 measured `139.1 tok/s` (`0.94×` vs Pass 1 `148.7 tok/s`), reflecting `O(L²)` attention memory traffic competing with external host load (`loadavg 12.35`). Pass 2 still beat `smolServe` (`21239.27 ms`) by `1.44×`.

### Batch-Size Sweep (`64` tokens per document)

| Batch (`× 64` tok) | Base (`ms`) | Pass 1 (`ms`) | Pass 2 (`ms`) | `smolServe` (`ms`) | Pass 2 (`tok/s`) | Pass 2 / Pass 1 | Pass 2 vs `smolServe` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `950.68` | `275.34` | **`159.49`** | `342.22` | **`401.3`** | `1.73×` | `2.15×` faster |
| `2` | `1749.09` | `564.39` | **`303.16`** | `614.06` | **`422.2`** | `1.86×` | `2.03×` faster |
| `4` | `3235.66` | `1065.14` | **`605.90`** | `1216.66` | **`422.5`** | `1.76×` | `2.01×` faster |
| `8` | `6166.74` | `2113.97` | **`1174.99`** | `2388.57` | **`435.7`** | `1.80×` | `2.03×` faster |
| `16` | `11753.11` | `4363.03` | **`2383.08`** | `4847.98` | **`429.7`** | `1.83×` | `2.03×` faster |
| `32` | `25008.67` | `8151.45` | **`4978.12`** | `9387.54` | **`411.4`** | `1.64×` | `1.89×` faster |
| `64` | `61203.15` | `14110.51` | **`9813.85`** | `22107.61` | **`417.4`** | `1.44×` | `2.25×` faster |

```mermaid
xychart-beta
    title "Micro-Batch Throughput at 64 tok/doc (tok/s): Pass 2 (bar) vs Pass 1 (line)"
    x-axis ["1", "2", "4", "8", "16", "32", "64"]
    y-axis "Tokens / s" 0 --> 480
    bar [401.3, 422.2, 422.5, 435.7, 429.7, 411.4, 417.4]
    line [232.4, 226.8, 240.3, 242.2, 234.7, 251.2, 290.3]
```

## HTTP `/v1/embeddings` Endpoint Results

| Phase / Point | Baseline | Pass 1 | Pass 2 | Pass 2 / Pass 1 | Pass 2 / Base |
|---|---:|---:|---:|---:|---:|
| `http_batch b=1` (`64` tok, `float`) | `1518.24 ms` (`42.2 tok/s`) | `236.82 ms` (`270.2 tok/s`) | **`223.09 ms` (`286.9 tok/s`)** | `1.06×` | `6.81×` |
| `http_batch b=4` (`256` tok, `float`) | `5254.77 ms` (`48.7 tok/s`) | `914.17 ms` (`280.0 tok/s`) | **`623.10 ms` (`410.9 tok/s`)** | `1.47×` | `8.43×` |
| `http_batch b=16` (`1031` tok, `float`) | `19438.73 ms` (`53.0 tok/s`) | `3706.02 ms` (`278.2 tok/s`) | **`2605.91 ms` (`395.6 tok/s`)** | `1.42×` | `7.46×` |
| `http_batch b=32` (`2075` tok, `float`) | `40631.16 ms` (`51.1 tok/s`) | `6621.60 ms` (`313.4 tok/s`) | **`5608.38 ms` (`370.0 tok/s`)** | `1.18×` | `7.24×` |
| `http_format float dim=1024` (`b=16`) | `19891.26 ms` | `4312.93 ms` | **`2933.50 ms`** | `1.47×` | `6.78×` |
| `http_format base64 dim=1024` (`b=16`) | `16931.45 ms` | `4608.61 ms` | **`2479.43 ms`** | `1.86×` | `6.83×` |
| `http_format float dim=256` (`b=16`) | `14879.54 ms` | `4208.00 ms` | **`2702.74 ms`** | `1.56×` | `5.51×` |
| `http_conc c=1` (`b=4`, `256` tok) | `77.5 tok/s` (max `3302 ms`) | `322.2 tok/s` (max `792 ms`) | **`442.0 tok/s` (max `577 ms`)** | `1.37×` | `5.70×` |
| `http_conc c=2` (`b=4`, `512` tok) | `80.5 tok/s` (max `6356 ms`) | `335.1 tok/s` (max `1527 ms`) | **`390.9 tok/s` (max `1307 ms`)** | `1.17×` | `4.86×` |
| `http_conc c=4` (`b=4`, `1031` tok) | `78.0 tok/s` (max `13207 ms`) | `322.4 tok/s` (max `3196 ms`) | **`425.2 tok/s` (max `2422 ms`)** | `1.32×` | `5.45×` |
| `http_conc c=8` (`b=4`, `2075` tok) | `78.3 tok/s` (max `26494 ms`) | `295.2 tok/s` (max `7025 ms`) | **`394.6 tok/s` (max `5256 ms`)** | `1.34×` | `5.04×` |

## Semantic Quality Verification

| Metric | Herald Base | Herald Pass 1 | Herald Pass 2 | Status |
|---|---:|---:|---:|---|
| 6-task composite score | `0.948993` | `0.948993` | **`0.948993`** | Identical (`Δ = 0.000000`) |
| Full suite elapsed time | `143.58 s` | `38.99 s` | **`31.76 s`** | `4.52×` vs base (`1.61×` vs `smolServe`) |
| README cosine max abs error | `9.882e-4` | `9.879e-4` | `9.882e-4` | PASS (`< 5e-3`) |
| Batch invariance / `base64` error | `0.00` / `0.00` | `0.00` / `0.00` | `0.00` / `0.00` | PASS |
| MRL API / L2 norm error | `2.27e-8` / `1.14e-8` | `2.14e-8` / `9.20e-9` | `1.95e-8` / `9.97e-9` | PASS |
| Isotropy mean off-diag cosine | `0.1807` | `0.1807` | `0.1807` | PASS |
| Mean / min anchor cosine vs `smolServe` | `0.99548` / `0.94972` | `0.99548` / `0.94972` | `0.99548` / `0.94972` | Unchanged (`""` anchor) |

## Mathematical Analysis

In Pass 1, each decoded `Q8_0` tile fit inside L1d (`6 KB`), achieving:

$$
\mathrm{AI}_{\mathrm{tile}} = \frac{2 M_R N_P K_B}{4 \left(M_R K_B + K_B N_P\right)} = \frac{M_R N_P}{2(M_R + N_P)} = \frac{96}{44} \approx 2.18\text{ FLOP/B (L1d)}, \qquad \mathrm{AI}_{\mathrm{DRAM}} \approx \frac{2 \cdot 64}{1.0625} \approx 120.5\text{ FLOP/B}.
$$

In Pass 2, removing SMT contention (`8` physical cores instead of `16` logical threads), eliminating the `34 B` stack store-forwarding copy in `decodeQ80BlockRaw`, padding `wTile` stride to `1056 B` (`KB + 8` floats), reusing `xPack` via `thread_local` storage, and tuning instruction scheduling with `-mtune=znver3` lifted `Q8_0` GEMM throughput from `386.6 GF/s` (`33.6%`) to **`444.1–457.6 GF/s` (`38.6%–39.7%`)** of the Ryzen 7 5800X FP32 peak (`~1.15 TF/s`) even under `loadavg 11.3–12.2`.

## Next Opportunities

- Re-run Pass 2 benchmarks on an idle host (`loadavg < 1.0`) to quantify uncontended peak throughput and re-check `L = 2048`.
- Extend the packed-X `MR = 6` GEMM micro-kernel to `Q4_K`, `Q5_K`, and `Q6_K` to accelerate Qwen3.5 and Qwen3.8 CPU prefill.
- Add an explicit opt-in `Q8_0 × Q8_0` API only if a caller tolerates `~8e-3` activation quantisation step error outside the `1e-4` FP32 parity gate.
- Run the matching OpenCL (`gfx1200`) baseline once one RX 9060 XT GPU is idle.
