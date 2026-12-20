# Herald Inference Baseline — AMD `gfx1200` (OpenCL 1.2 `dlopen`)

- **Date (UTC):** 2026-12-20T09:49:42+00:00
- **Git Commit:** `3275522-dirty`
- **Model:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **OpenCL Backend:** listening on http://127.0.0.1:18084/v1/chat/completions
- **Cold Model Load Time:** `3009.20 ms` (3.01 s)
- **Host Process RSS / Peak HWM:** `2870.51 MiB` / `2874.7 MiB`
- **VRAM After Load:** card0: 3249.9 / 16304.0 MiB, card1: 3828.8 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 3249.9 / 16304.0 MiB, card1: 4801.7 / 16304.0 MiB

## Suite A: Context Window & Prefill/Decode Decomposition (`temperature=0.0, top_p=1.0`)

| Case | Prompt Tok | Comp Tok | Total ms | TTFT / Step Notes | Finish |
|---|---:|---:|---:|---|---|
| `ctx_32_t1` | 26 | 1 | 1610.00 | 61.9 ms/fwd | `length` |
| `ctx_32_t17` | 26 | 17 | 2619.42 | 62.4 ms/fwd | `length` |
| `ctx_64_t1` | 61 | 1 | 3736.52 | 61.3 ms/fwd | `length` |
| `ctx_64_t9` | 61 | 9 | 4288.05 | 62.1 ms/fwd | `length` |
| `ctx_128_t1` | 105 | 1 | 6430.22 | 61.2 ms/fwd | `length` |

### Derived Prefill & Decode Rates

| Metric | Value |
|---|---:|
| `ctx_32_decode_ms_per_tok` | `63.09` |
| `ctx_32_decode_tok_per_s` | `15.8507` |
| `ctx_32_ttft_ms` | `1610.0` |
| `ctx_32_prefill_ms_per_tok_incl_lmhead` | `61.92` |
| `ctx_64_decode_ms_per_tok` | `68.94` |
| `ctx_64_decode_tok_per_s` | `14.5051` |
| `ctx_64_ttft_ms` | `3736.52` |
| `ctx_64_prefill_ms_per_tok_incl_lmhead` | `61.25` |
| `prefill_slope_ctx_32_to_64_ms_per_tok` | `60.76` |
| `prefill_slope_ctx_32_to_64_tok_per_s` | `16.4588` |
| `prefill_slope_ctx_64_to_128_ms_per_tok` | `61.22` |
| `prefill_slope_ctx_64_to_128_tok_per_s` | `16.3344` |
| `prefill_slope_ctx_32_to_128_ms_per_tok` | `61.02` |
| `prefill_slope_ctx_32_to_128_tok_per_s` | `16.3893` |
| `estimated_lm_head_ms_per_step` | `2.33` |

## Suite B: Qwen3.5-4B Model-Card Sampling Profiles (`~32 prompt tok, max_tokens=16`)

| Profile | Mode | Temp / Top-P | Stream | Prompt | Comp | First Chunk ms | Total ms | Finish | Gaps vs Model Card |
|---|---|---|:---:|---:|---:|---:|---:|---|---|
| `instruct_general` | non-thinking (general) | 0.7 / 0.8 | no | 26 | 16 | 3759.54 | 3759.60 | `length` | `top_k, presence_penalty` |
| `instruct_general_sse` | non-thinking (general, SSE streaming) | 0.7 / 0.8 | yes | - | 16 | 3676.02 | 3676.08 | `length` | `top_k, presence_penalty` |
| `coding_precise` | thinking (precise coding / webdev) | 0.6 / 0.95 | no | 26 | 16 | 3705.8 | 3705.87 | `length` | `enable_thinking, top_k` |
| `reasoning_general` | thinking (general reasoning) | 1.0 / 0.95 | no | 26 | 16 | 3700.8 | 3700.86 | `length` | `enable_thinking, top_k, presence_penalty` |

## Suite C: Batch / Concurrency Sweep (`~32 prompt tok, max_tokens=8, temp=0.7, top_p=0.8`)

| Concurrency (batch) | HTTP 200 | HTTP 429 | Other | Wall ms | Agg Prompt tok/s | Agg Comp tok/s | p50 ms | p95 ms | max ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 2628.78 | 9.890 | 3.043 | 2627.21 | 2627.21 | 2627.21 |
| 2 | 2 | 0 | 0 | 5277.31 | 9.854 | 3.032 | 2635.53 | 5276.79 | 5276.79 |
| 4 | 4 | 0 | 0 | 10579.68 | 9.830 | 3.025 | 7914.02 | 10578.85 | 10578.85 |

## Known Gaps vs. Model Card & Production Serving

- **Missing request/sampler parameters:** `top_k` (`20` in all official Qwen3.5-4B modes), `presence_penalty` (`1.5` in general modes), and per-request `enable_thinking` toggle are not yet in `model/schemas/chat_completion_request.schema.json` or `Qwen35Runner.cpp`.
- **Context window cap:** `Qwen35RunnerOptions::maxContextTokens` defaults to `2048` tokens (vs. native `262144` in `Qwen3.5-4B`).
- **Sequential HTTP accept & single-request `m_execMutex`:** `src/main.cpp` uses a single-threaded `accept()` + single `recv(65536)` loop with no continuous batching; `maxConcurrent` defaults to `1` (`429` if concurrent requests ever overlap after `accept()`).
- **Unoptimized OpenCL kernels:** `herald_gqa_attention` has a triple-nested loop recomputing `Q·K` dot products `head_dim` (256) times per position inside 1 work-item per Q head (`O(seq_len² * head_dim²)`), causing `ctx_256_t1` to exceed `300 s` (timeout) on the unmodified baseline. Single-work-item reductions (`rmsNorm`, `softmax`), 1-thread-per-row `matVec` (`Q4_K`/`Q5_K`/`Q6_K`), and per-layer host<->GPU downloads/uploads in `Qwen35Runner.cpp` compound the overhead.
