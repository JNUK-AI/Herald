# Herald Inference Baseline — AMD `gfx1200` (OpenCL 1.2 `dlopen`)

- **Date (UTC):** 2026-12-20T10:34:43+00:00
- **Git Commit:** `3656b32-dirty`
- **Model:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **OpenCL Backend:** listening on http://127.0.0.1:18085/v1/chat/completions
- **Cold Model Load Time:** `4111.66 ms` (4.11 s)
- **Host Process RSS / Peak HWM:** `2868.65 MiB` / `2870.78 MiB`
- **VRAM After Load:** card0: 3298.0 / 16304.0 MiB, card1: 4197.4 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 3298.0 / 16304.0 MiB, card1: 4573.3 / 16304.0 MiB

## Suite A: Context Window & Prefill/Decode Decomposition (`temperature=0.0, top_p=1.0`)

| Case | Prompt Tok | Comp Tok | Total ms | TTFT / Step Notes | Finish |
|---|---:|---:|---:|---|---|
| `ctx_32_t1` | 26 | 1 | 89.81 | 3.5 ms/fwd | `length` |
| `ctx_32_t17` | 26 | 17 | 307.69 | 7.3 ms/fwd | `length` |
| `ctx_64_t1` | 61 | 1 | 124.78 | 2.0 ms/fwd | `length` |
| `ctx_64_t9` | 61 | 9 | 239.37 | 3.5 ms/fwd | `length` |
| `ctx_128_t1` | 105 | 1 | 208.11 | 2.0 ms/fwd | `length` |

### Derived Prefill & Decode Rates

| Metric | Value |
|---|---:|
| `ctx_32_decode_ms_per_tok` | `13.62` |
| `ctx_32_decode_tok_per_s` | `73.4349` |
| `ctx_32_ttft_ms` | `89.81` |
| `ctx_32_prefill_ms_per_tok_incl_lmhead` | `3.45` |
| `ctx_64_decode_ms_per_tok` | `14.32` |
| `ctx_64_decode_tok_per_s` | `69.8141` |
| `ctx_64_ttft_ms` | `124.78` |
| `ctx_64_prefill_ms_per_tok_incl_lmhead` | `2.05` |
| `prefill_slope_ctx_32_to_64_ms_per_tok` | `1.0` |
| `prefill_slope_ctx_32_to_64_tok_per_s` | `1000.8579` |
| `prefill_slope_ctx_64_to_128_ms_per_tok` | `1.89` |
| `prefill_slope_ctx_64_to_128_tok_per_s` | `528.0211` |
| `prefill_slope_ctx_32_to_128_ms_per_tok` | `1.5` |
| `prefill_slope_ctx_32_to_128_tok_per_s` | `667.7937` |
| `estimated_lm_head_ms_per_step` | `12.62` |

## Suite B: Qwen3.5-4B Model-Card Sampling Profiles (`~32 prompt tok, max_tokens=16`)

| Profile | Mode | Temp / Top-P | Stream | Prompt | Comp | First Chunk ms | Total ms | Finish | Gaps vs Model Card |
|---|---|---|:---:|---:|---:|---:|---:|---|---|
| `instruct_general` | non-thinking (general) | 0.7 / 0.8 | no | 26 | 16 | 299.78 | 299.84 | `length` | `top_k, presence_penalty` |
| `instruct_general_sse` | non-thinking (general, SSE streaming) | 0.7 / 0.8 | yes | - | 16 | 86.58 | 302.45 | `length` | `top_k, presence_penalty` |
| `coding_precise` | thinking (precise coding / webdev) | 0.6 / 0.95 | no | 26 | 16 | 297.03 | 297.11 | `length` | `enable_thinking, top_k` |
| `reasoning_general` | thinking (general reasoning) | 1.0 / 0.95 | no | 26 | 16 | 317.73 | 317.79 | `length` | `enable_thinking, top_k, presence_penalty` |

## Suite C: Batch / Concurrency Sweep (`~32 prompt tok, max_tokens=8, temp=0.7, top_p=0.8`)

| Concurrency (batch) | HTTP 200 | HTTP 429 | Other | Wall ms | Agg Prompt tok/s | Agg Comp tok/s | p50 ms | p95 ms | max ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 185.06 | 140.491 | 43.228 | 183.67 | 183.67 | 183.67 |
| 2 | 2 | 0 | 0 | 366.12 | 142.032 | 43.702 | 182.79 | 365.58 | 365.58 |
| 4 | 4 | 0 | 0 | 732.54 | 141.972 | 43.684 | 547.95 | 731.71 | 731.71 |

## Known Gaps vs. Model Card & Production Serving

- **Missing request/sampler parameters:** `top_k` (`20` in all official Qwen3.5-4B modes), `presence_penalty` (`1.5` in general modes), and per-request `enable_thinking` toggle are not yet in `model/schemas/chat_completion_request.schema.json` or `Qwen35Runner.cpp`.
- **Context window cap:** `Qwen35RunnerOptions::maxContextTokens` defaults to `2048` tokens (vs. native `262144` in `Qwen3.5-4B`).
- **Sequential HTTP accept & single-request `m_execMutex`:** `src/main.cpp` uses a single-threaded `accept()` + single `recv(65536)` loop with no continuous batching; `maxConcurrent` defaults to `1` (`429` if concurrent requests ever overlap after `accept()`).
- **Unoptimized OpenCL kernels:** `herald_gqa_attention` has a triple-nested loop recomputing `Q·K` dot products `head_dim` (256) times per position inside 1 work-item per Q head (`O(seq_len² * head_dim²)`), causing `ctx_256_t1` to exceed `300 s` (timeout) on the unmodified baseline. Single-work-item reductions (`rmsNorm`, `softmax`), 1-thread-per-row `matVec` (`Q4_K`/`Q5_K`/`Q6_K`), and per-layer host<->GPU downloads/uploads in `Qwen35Runner.cpp` compound the overhead.
