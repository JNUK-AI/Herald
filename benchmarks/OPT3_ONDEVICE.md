# Herald Inference Baseline — AMD `gfx1200` (OpenCL 1.2 `dlopen`)

- **Date (UTC):** 2026-12-20T10:00:34+00:00
- **Git Commit:** `d00c0a2-dirty`
- **Model:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **OpenCL Backend:** listening on http://127.0.0.1:18085/v1/chat/completions
- **Cold Model Load Time:** `3009.66 ms` (3.01 s)
- **Host Process RSS / Peak HWM:** `2867.12 MiB` / `2869.25 MiB`
- **VRAM After Load:** card0: 3251.9 / 16304.0 MiB, card1: 4863.4 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 3251.9 / 16304.0 MiB, card1: 4858.4 / 16304.0 MiB

## Suite A: Context Window & Prefill/Decode Decomposition (`temperature=0.0, top_p=1.0`)

| Case | Prompt Tok | Comp Tok | Total ms | TTFT / Step Notes | Finish |
|---|---:|---:|---:|---|---|
| `ctx_32_t1` | 26 | 1 | 516.56 | 19.9 ms/fwd | `length` |
| `ctx_32_t17` | 26 | 17 | 852.84 | 20.3 ms/fwd | `length` |
| `ctx_64_t1` | 61 | 1 | 1169.87 | 19.2 ms/fwd | `length` |
| `ctx_64_t9` | 61 | 9 | 1350.65 | 19.6 ms/fwd | `length` |
| `ctx_128_t1` | 105 | 1 | 2037.63 | 19.4 ms/fwd | `length` |

### Derived Prefill & Decode Rates

| Metric | Value |
|---|---:|
| `ctx_32_decode_ms_per_tok` | `21.02` |
| `ctx_32_decode_tok_per_s` | `47.5794` |
| `ctx_32_ttft_ms` | `516.56` |
| `ctx_32_prefill_ms_per_tok_incl_lmhead` | `19.87` |
| `ctx_64_decode_ms_per_tok` | `22.6` |
| `ctx_64_decode_tok_per_s` | `44.2527` |
| `ctx_64_ttft_ms` | `1169.87` |
| `ctx_64_prefill_ms_per_tok_incl_lmhead` | `19.18` |
| `prefill_slope_ctx_32_to_64_ms_per_tok` | `18.67` |
| `prefill_slope_ctx_32_to_64_tok_per_s` | `53.5733` |
| `prefill_slope_ctx_64_to_128_ms_per_tok` | `19.72` |
| `prefill_slope_ctx_64_to_128_tok_per_s` | `50.7053` |
| `prefill_slope_ctx_32_to_128_ms_per_tok` | `19.25` |
| `prefill_slope_ctx_32_to_128_tok_per_s` | `51.9371` |
| `estimated_lm_head_ms_per_step` | `2.35` |

## Suite B: Qwen3.5-4B Model-Card Sampling Profiles (`~32 prompt tok, max_tokens=16`)

| Profile | Mode | Temp / Top-P | Stream | Prompt | Comp | First Chunk ms | Total ms | Finish | Gaps vs Model Card |
|---|---|---|:---:|---:|---:|---:|---:|---|---|
| `instruct_general` | non-thinking (general) | 0.7 / 0.8 | no | 26 | 16 | 1973.44 | 1973.51 | `length` | `top_k, presence_penalty` |
| `instruct_general_sse` | non-thinking (general, SSE streaming) | 0.7 / 0.8 | yes | - | 16 | 2075.01 | 2075.07 | `length` | `top_k, presence_penalty` |
| `coding_precise` | thinking (precise coding / webdev) | 0.6 / 0.95 | no | 26 | 16 | 2107.58 | 2107.63 | `length` | `enable_thinking, top_k` |
| `reasoning_general` | thinking (general reasoning) | 1.0 / 0.95 | no | 26 | 16 | 2078.66 | 2078.72 | `length` | `enable_thinking, top_k, presence_penalty` |

## Suite C: Batch / Concurrency Sweep (`~32 prompt tok, max_tokens=8, temp=0.7, top_p=0.8`)

| Concurrency (batch) | HTTP 200 | HTTP 429 | Other | Wall ms | Agg Prompt tok/s | Agg Comp tok/s | p50 ms | p95 ms | max ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 1247.43 | 20.843 | 6.413 | 1245.96 | 1245.96 | 1245.96 |
| 2 | 2 | 0 | 0 | 2594.64 | 20.041 | 6.167 | 1293.74 | 2594.10 | 2594.10 |
| 4 | 4 | 0 | 0 | 5123.32 | 20.299 | 6.246 | 3825.60 | 5122.45 | 5122.45 |

## Known Gaps vs. Model Card & Production Serving

- **Missing request/sampler parameters:** `top_k` (`20` in all official Qwen3.5-4B modes), `presence_penalty` (`1.5` in general modes), and per-request `enable_thinking` toggle are not yet in `model/schemas/chat_completion_request.schema.json` or `Qwen35Runner.cpp`.
- **Context window cap:** `Qwen35RunnerOptions::maxContextTokens` defaults to `2048` tokens (vs. native `262144` in `Qwen3.5-4B`).
- **Sequential HTTP accept & single-request `m_execMutex`:** `src/main.cpp` uses a single-threaded `accept()` + single `recv(65536)` loop with no continuous batching; `maxConcurrent` defaults to `1` (`429` if concurrent requests ever overlap after `accept()`).
- **Unoptimized OpenCL kernels:** `herald_gqa_attention` has a triple-nested loop recomputing `Q·K` dot products `head_dim` (256) times per position inside 1 work-item per Q head (`O(seq_len² * head_dim²)`), causing `ctx_256_t1` to exceed `300 s` (timeout) on the unmodified baseline. Single-work-item reductions (`rmsNorm`, `softmax`), 1-thread-per-row `matVec` (`Q4_K`/`Q5_K`/`Q6_K`), and per-layer host<->GPU downloads/uploads in `Qwen35Runner.cpp` compound the overhead.
