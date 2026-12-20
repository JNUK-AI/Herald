# Herald Inference Baseline — CPU (`amd/zen3`)

- **Date (UTC):** 2026-12-20T13:36:52+00:00
- **Git Commit:** `fbdb674-dirty`
- **Model:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **Backend / Kernel Profile:** `cpu` / `amd/zen3`
- **Endpoint:** listening on http://127.0.0.1:18088/v1/chat/completions
- **Cold Model Load Time:** `1705.83 ms` (1.71 s)
- **Host Process RSS / Peak HWM:** `5817.29 MiB` / `5822.66 MiB`
- **VRAM After Load:** card0: 67.2 / 16304.0 MiB, card1: 3436.0 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 67.2 / 16304.0 MiB, card1: 3456.9 / 16304.0 MiB

## Suite A: Context Window & Prefill/Decode Decomposition (`temperature=0.0, top_p=1.0`)

| Case | Prompt Tok | Comp Tok | Total ms | TTFT / Step Notes | Finish |
|---|---:|---:|---:|---|---|
| `ctx_32_t1` | 26 | 1 | 1428.60 | 54.9 ms/fwd | `length` |
| `ctx_32_t17` | 26 | 17 | 3015.96 | 71.8 ms/fwd | `length` |
| `ctx_64_t1` | 61 | 1 | 3076.31 | 50.4 ms/fwd | `length` |
| `ctx_64_t9` | 61 | 9 | 3821.88 | 55.4 ms/fwd | `length` |
| `ctx_128_t1` | 105 | 1 | 5504.74 | 52.4 ms/fwd | `length` |

### Derived Prefill & Decode Rates

| Metric | Value |
|---|---:|
| `ctx_32_decode_ms_per_tok` | `99.21` |
| `ctx_32_decode_tok_per_s` | `10.0796` |
| `ctx_32_ttft_ms` | `1428.6` |
| `ctx_32_prefill_ms_per_tok_incl_lmhead` | `54.95` |
| `ctx_64_decode_ms_per_tok` | `93.2` |
| `ctx_64_decode_tok_per_s` | `10.73` |
| `ctx_64_ttft_ms` | `3076.31` |
| `ctx_64_prefill_ms_per_tok_incl_lmhead` | `50.43` |
| `prefill_slope_ctx_32_to_64_ms_per_tok` | `47.08` |
| `prefill_slope_ctx_32_to_64_tok_per_s` | `21.2416` |
| `prefill_slope_ctx_64_to_128_ms_per_tok` | `55.19` |
| `prefill_slope_ctx_64_to_128_tok_per_s` | `18.1187` |
| `prefill_slope_ctx_32_to_128_ms_per_tok` | `51.6` |
| `prefill_slope_ctx_32_to_128_tok_per_s` | `19.3811` |
| `estimated_lm_head_ms_per_step` | `52.13` |

## Suite B: Qwen3.5-4B Model-Card Sampling Profiles (`~32 prompt tok, max_tokens=16`)

| Profile | Mode | Temp / Top-P | Stream | Prompt | Comp | First Chunk ms | Total ms | Finish | Gaps vs Model Card |
|---|---|---|:---:|---:|---:|---:|---:|---|---|
| `instruct_general` | non-thinking (general) | 0.7 / 0.8 | no | 26 | 16 | 2805.64 | 2805.70 | `length` | `top_k, presence_penalty` |
| `instruct_general_sse` | non-thinking (general, SSE streaming) | 0.7 / 0.8 | yes | - | 16 | 1913.24 | 3689.26 | `length` | `top_k, presence_penalty` |
| `coding_precise` | thinking (precise coding / webdev) | 0.6 / 0.95 | no | 26 | 16 | 4284.07 | 4284.12 | `length` | `enable_thinking, top_k` |
| `reasoning_general` | thinking (general reasoning) | 1.0 / 0.95 | no | 26 | 16 | 3654.28 | 3654.34 | `length` | `enable_thinking, top_k, presence_penalty` |

## Suite C: Batch / Concurrency Sweep (`~32 prompt tok, max_tokens=8, temp=0.7, top_p=0.8`)

| Concurrency (batch) | HTTP 200 | HTTP 429 | Other | Wall ms | Agg Prompt tok/s | Agg Comp tok/s | p50 ms | p95 ms | max ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 2706.57 | 9.606 | 2.956 | 2705.20 | 2705.20 | 2705.20 |
| 2 | 2 | 0 | 0 | 5390.02 | 9.648 | 2.968 | 2676.84 | 5389.48 | 5389.48 |
| 4 | 4 | 0 | 0 | 11860.32 | 8.769 | 2.698 | 8510.55 | 11859.48 | 11859.48 |

## Known Gaps vs. Model Card & Production Serving

- **Missing request/sampler parameters:** `top_k` (`20` in all official Qwen3.5-4B modes), `presence_penalty` (`1.5` in general modes), and per-request `enable_thinking` toggle are not yet in `model/schemas/chat_completion_request.schema.json` or `Qwen35Runner.cpp`.
- **Context window cap:** `Qwen35RunnerOptions::maxContextTokens` defaults to `2048` tokens (vs. native `262144` in `Qwen3.5-4B`).
- **Sequential HTTP accept & single-request `m_execMutex`:** `src/main.cpp` uses a single-threaded `accept()` + single `recv(65536)` loop with no continuous batching; `maxConcurrent` defaults to `1` (`429` if concurrent requests ever overlap after `accept()`).
- **Unoptimized OpenCL kernels:** `herald_gqa_attention` has a triple-nested loop recomputing `Q·K` dot products `head_dim` (256) times per position inside 1 work-item per Q head (`O(seq_len² * head_dim²)`), causing `ctx_256_t1` to exceed `300 s` (timeout) on the unmodified baseline. Single-work-item reductions (`rmsNorm`, `softmax`), 1-thread-per-row `matVec` (`Q4_K`/`Q5_K`/`Q6_K`), and per-layer host<->GPU downloads/uploads in `Qwen35Runner.cpp` compound the overhead.

## CPU Progression Comparison (`Release`, Exact Greedy Parity Across All Tiers)

| Backend / Kernel Profile | Cold Load (ms) | `ctx_32_decode` (tok/s) | `ctx_64_decode` (tok/s) | Prefill Slope `32→64` (tok/s) | Est. `lm_head` (ms) | Suite C `batch=1/2/4` (tok/s) |
|---|---:|---:|---:|---:|---:|---|
| `cpu` / `x86_64/generic` (`BASELINE_X86_64`, unfused SSE2) | `1705.95` | `4.49` | `3.01` | `18.87` | `169.72` | `2.26 / 2.25 / 2.24` |
| `cpu` / `x86_64/generic` (fused SSE2 + 4-tok tile + hybrid `ThreadPool`) | `1706.33` | `6.33` (**1.41×**) | `5.94` (**1.97×**) | `13.72` | `85.03` (**2.00×**) | `2.65 / 2.64 / 2.71` |
| `cpu` / `amd/zen3` (fused AVX2+FMA3+F16C + 4-tok tile + hybrid `ThreadPool`) | `1705.83` | **`10.08`** (**2.24×** base, **1.59×** SSE2) | **`10.73`** (**3.56×** base) | **`21.24`** (**+12.6%**) | **`52.13`** (**3.26×**) | **`2.96 / 2.97 / 2.70`** |
| `opencl` / `amd/gfx1200` (`OPT9_MTP` OpenCL 1.2 + MTP reference) | `2606.46` | `80.12` | `72.75` | `922.27` | `11.40` | `43.34 / 44.54 / 44.49` |

All 5 Suite A greedy outputs match verbatim across all four profiles (`'Form'`, `'Formal verification helps protocol serve'`, `'In'`, `'In a serene setting beside a quiet river'`, `'The'`).
