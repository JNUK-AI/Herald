# Herald Inference Baseline — AMD `gfx1200` (OpenCL 1.2 `dlopen`)

- **Date (UTC):** 2026-12-20T10:29:38+00:00
- **Git Commit:** `59f8ab5-dirty`
- **Model:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **OpenCL Backend:** listening on http://127.0.0.1:18085/v1/chat/completions
- **Cold Model Load Time:** `4011.51 ms` (4.01 s)
- **Host Process RSS / Peak HWM:** `2868.77 MiB` / `2870.89 MiB`
- **VRAM After Load:** card0: 3278.0 / 16304.0 MiB, card1: 5031.3 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 3278.0 / 16304.0 MiB, card1: 5027.3 / 16304.0 MiB

## Suite A: Context Window & Prefill/Decode Decomposition (`temperature=0.0, top_p=1.0`)

| Case | Prompt Tok | Comp Tok | Total ms | TTFT / Step Notes | Finish |
|---|---:|---:|---:|---|---|
| `ctx_32_t1` | 26 | 1 | 88.92 | 3.4 ms/fwd | `length` |
| `ctx_32_t17` | 26 | 17 | 305.14 | 7.3 ms/fwd | `length` |
| `ctx_64_t1` | 61 | 1 | 123.10 | 2.0 ms/fwd | `length` |
| `ctx_64_t9` | 61 | 9 | 236.84 | 3.4 ms/fwd | `length` |
| `ctx_128_t1` | 105 | 1 | 220.35 | 2.1 ms/fwd | `length` |

### Derived Prefill & Decode Rates

| Metric | Value |
|---|---:|
| `ctx_32_decode_ms_per_tok` | `13.51` |
| `ctx_32_decode_tok_per_s` | `73.9987` |
| `ctx_32_ttft_ms` | `88.92` |
| `ctx_32_prefill_ms_per_tok_incl_lmhead` | `3.42` |
| `ctx_64_decode_ms_per_tok` | `14.22` |
| `ctx_64_decode_tok_per_s` | `70.3359` |
| `ctx_64_ttft_ms` | `123.1` |
| `ctx_64_prefill_ms_per_tok_incl_lmhead` | `2.02` |
| `prefill_slope_ctx_32_to_64_ms_per_tok` | `0.98` |
| `prefill_slope_ctx_32_to_64_tok_per_s` | `1023.9906` |
| `prefill_slope_ctx_64_to_128_ms_per_tok` | `2.21` |
| `prefill_slope_ctx_64_to_128_tok_per_s` | `452.4422` |
| `prefill_slope_ctx_32_to_128_ms_per_tok` | `1.66` |
| `prefill_slope_ctx_32_to_128_tok_per_s` | `601.0804` |
| `estimated_lm_head_ms_per_step` | `12.53` |

## Suite B: Qwen3.5-4B Model-Card Sampling Profiles (`~32 prompt tok, max_tokens=16`)

| Profile | Mode | Temp / Top-P | Stream | Prompt | Comp | First Chunk ms | Total ms | Finish | Gaps vs Model Card |
|---|---|---|:---:|---:|---:|---:|---:|---|---|
| `instruct_general` | non-thinking (general) | 0.7 / 0.8 | no | 26 | 16 | 293.29 | 293.35 | `length` | `top_k, presence_penalty` |
| `instruct_general_sse` | non-thinking (general, SSE streaming) | 0.7 / 0.8 | yes | - | 16 | 294.98 | 295.05 | `length` | `top_k, presence_penalty` |
| `coding_precise` | thinking (precise coding / webdev) | 0.6 / 0.95 | no | 26 | 16 | 294.48 | 294.55 | `length` | `enable_thinking, top_k` |
| `reasoning_general` | thinking (general reasoning) | 1.0 / 0.95 | no | 26 | 16 | 310.93 | 310.99 | `length` | `enable_thinking, top_k, presence_penalty` |

## Suite C: Batch / Concurrency Sweep (`~32 prompt tok, max_tokens=8, temp=0.7, top_p=0.8`)

| Concurrency (batch) | HTTP 200 | HTTP 429 | Other | Wall ms | Agg Prompt tok/s | Agg Comp tok/s | p50 ms | p95 ms | max ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 184.32 | 141.055 | 43.402 | 182.76 | 182.76 | 182.76 |
| 2 | 2 | 0 | 0 | 363.71 | 142.969 | 43.991 | 181.79 | 363.16 | 363.16 |
| 4 | 4 | 0 | 0 | 727.64 | 142.928 | 43.978 | 544.84 | 726.80 | 726.80 |

## Known Gaps vs. Model Card & Production Serving

- **Missing request/sampler parameters:** `top_k` (`20` in all official Qwen3.5-4B modes), `presence_penalty` (`1.5` in general modes), and per-request `enable_thinking` toggle are not yet in `model/schemas/chat_completion_request.schema.json` or `Qwen35Runner.cpp`.
- **Context window cap:** `Qwen35RunnerOptions::maxContextTokens` defaults to `2048` tokens (vs. native `262144` in `Qwen3.5-4B`).
- **Sequential HTTP accept & single-request `m_execMutex`:** `src/main.cpp` uses a single-threaded `accept()` + single `recv(65536)` loop with no continuous batching; `maxConcurrent` defaults to `1` (`429` if concurrent requests ever overlap after `accept()`).
- **Unoptimized OpenCL kernels:** `herald_gqa_attention` has a triple-nested loop recomputing `Q·K` dot products `head_dim` (256) times per position inside 1 work-item per Q head (`O(seq_len² * head_dim²)`), causing `ctx_256_t1` to exceed `300 s` (timeout) on the unmodified baseline. Single-work-item reductions (`rmsNorm`, `softmax`), 1-thread-per-row `matVec` (`Q4_K`/`Q5_K`/`Q6_K`), and per-layer host<->GPU downloads/uploads in `Qwen35Runner.cpp` compound the overhead.
