# Herald Inference Baseline — CPU (`auto`)

- **Date (UTC):** 2026-12-20T13:08:54+00:00
- **Git Commit:** `dc6dd5d-dirty`
- **Model:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **Backend / Kernel Profile:** `cpu` / `auto`
- **Endpoint:** listening on http://127.0.0.1:18087/v1/chat/completions
- **Cold Model Load Time:** `1705.95 ms` (1.71 s)
- **Host Process RSS / Peak HWM:** `5817.27 MiB` / `5822.69 MiB`
- **VRAM After Load:** card0: 67.2 / 16304.0 MiB, card1: 3408.2 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 67.2 / 16304.0 MiB, card1: 3422.6 / 16304.0 MiB

## Suite A: Context Window & Prefill/Decode Decomposition (`temperature=0.0, top_p=1.0`)

| Case | Prompt Tok | Comp Tok | Total ms | TTFT / Step Notes | Finish |
|---|---:|---:|---:|---|---|
| `ctx_32_t1` | 26 | 1 | 1525.00 | 58.7 ms/fwd | `length` |
| `ctx_32_t17` | 26 | 17 | 5088.35 | 121.2 ms/fwd | `length` |
| `ctx_64_t1` | 61 | 1 | 3379.48 | 55.4 ms/fwd | `length` |
| `ctx_64_t9` | 61 | 9 | 6033.80 | 87.4 ms/fwd | `length` |
| `ctx_128_t1` | 105 | 1 | 6312.48 | 60.1 ms/fwd | `length` |

### Derived Prefill & Decode Rates

| Metric | Value |
|---|---:|
| `ctx_32_decode_ms_per_tok` | `222.71` |
| `ctx_32_decode_tok_per_s` | `4.4902` |
| `ctx_32_ttft_ms` | `1525.0` |
| `ctx_32_prefill_ms_per_tok_incl_lmhead` | `58.65` |
| `ctx_64_decode_ms_per_tok` | `331.79` |
| `ctx_64_decode_tok_per_s` | `3.014` |
| `ctx_64_ttft_ms` | `3379.48` |
| `ctx_64_prefill_ms_per_tok_incl_lmhead` | `55.4` |
| `prefill_slope_ctx_32_to_64_ms_per_tok` | `52.99` |
| `prefill_slope_ctx_32_to_64_tok_per_s` | `18.8732` |
| `prefill_slope_ctx_64_to_128_ms_per_tok` | `66.66` |
| `prefill_slope_ctx_64_to_128_tok_per_s` | `15.0017` |
| `prefill_slope_ctx_32_to_128_ms_per_tok` | `60.6` |
| `prefill_slope_ctx_32_to_128_tok_per_s` | `16.5014` |
| `estimated_lm_head_ms_per_step` | `169.72` |

## Suite B: Qwen3.5-4B Model-Card Sampling Profiles (`~32 prompt tok, max_tokens=16`)

| Profile | Mode | Temp / Top-P | Stream | Prompt | Comp | First Chunk ms | Total ms | Finish | Gaps vs Model Card |
|---|---|---|:---:|---:|---:|---:|---:|---|---|
| `instruct_general` | non-thinking (general) | 0.7 / 0.8 | no | 26 | 16 | 4477.5 | 4477.55 | `length` | `top_k, presence_penalty` |
| `instruct_general_sse` | non-thinking (general, SSE streaming) | 0.7 / 0.8 | yes | - | 16 | 1550.12 | 5043.99 | `length` | `top_k, presence_penalty` |
| `coding_precise` | thinking (precise coding / webdev) | 0.6 / 0.95 | no | 26 | 16 | 6775.59 | 6775.64 | `length` | `enable_thinking, top_k` |
| `reasoning_general` | thinking (general reasoning) | 1.0 / 0.95 | no | 26 | 16 | 5538.85 | 5538.91 | `length` | `enable_thinking, top_k, presence_penalty` |

## Suite C: Batch / Concurrency Sweep (`~32 prompt tok, max_tokens=8, temp=0.7, top_p=0.8`)

| Concurrency (batch) | HTTP 200 | HTTP 429 | Other | Wall ms | Agg Prompt tok/s | Agg Comp tok/s | p50 ms | p95 ms | max ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 3546.15 | 7.332 | 2.256 | 3544.75 | 3544.75 | 3544.75 |
| 2 | 2 | 0 | 0 | 7098.16 | 7.326 | 2.254 | 3569.94 | 7097.69 | 7097.69 |
| 4 | 4 | 0 | 0 | 14307.50 | 7.269 | 2.237 | 10745.30 | 14306.75 | 14306.75 |

## Known Gaps vs. Model Card & Production Serving

- **Missing request/sampler parameters:** `top_k` (`20` in all official Qwen3.5-4B modes), `presence_penalty` (`1.5` in general modes), and per-request `enable_thinking` toggle are not yet in `model/schemas/chat_completion_request.schema.json` or `Qwen35Runner.cpp`.
- **Context window cap:** `Qwen35RunnerOptions::maxContextTokens` defaults to `2048` tokens (vs. native `262144` in `Qwen3.5-4B`).
- **Sequential HTTP accept & single-request `m_execMutex`:** `src/main.cpp` uses a single-threaded `accept()` + single `recv(65536)` loop with no continuous batching; `maxConcurrent` defaults to `1` (`429` if concurrent requests ever overlap after `accept()`).
- **Unoptimized OpenCL kernels:** `herald_gqa_attention` has a triple-nested loop recomputing `Q·K` dot products `head_dim` (256) times per position inside 1 work-item per Q head (`O(seq_len² * head_dim²)`), causing `ctx_256_t1` to exceed `300 s` (timeout) on the unmodified baseline. Single-work-item reductions (`rmsNorm`, `softmax`), 1-thread-per-row `matVec` (`Q4_K`/`Q5_K`/`Q6_K`), and per-layer host<->GPU downloads/uploads in `Qwen35Runner.cpp` compound the overhead.

## Cross-Profile Comparison (`Release`, Exact Greedy Parity Across All 3)

| Backend / Kernel Profile | Cold Load (ms) | `ctx_32_decode` (tok/s) | `ctx_64_decode` (tok/s) | Prefill Slope `32→64` (tok/s) | Suite C `batch=1/2/4` (tok/s) |
|---|---:|---:|---:|---:|---|
| `cpu` / `x86_64/generic` (SSE2 + `std::thread`) | `1705.95` | `4.49` | `3.01` | `18.87` | `2.26 / 2.25 / 2.24` |
| `opencl` / `generic` (portable OpenCL 1.2) | `3811.48` | `39.83` (8.9×) | `37.50` | `963.66` | `33.65 / 33.93 / 33.64` |
| `opencl` / `amd/gfx1200` (`RDNA4.cl` overrides) | `4311.93` | **`80.06`** (**2.01×** generic, **17.8×** CPU) | **`71.97`** | `945.95` | **`48.16 / 48.60 / 48.49`** |

All 5 Suite A greedy outputs match verbatim across all three profiles (`'Form'`, `'Formal verification helps protocol serve'`, `'In'`, `'In a serene setting beside a quiet river'`, `'The'`).
