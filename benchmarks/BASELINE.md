# Herald Inference Baseline — AMD `gfx1200` (OpenCL 1.2 `dlopen`)

- **Date (UTC):** 2026-12-20T09:08:47+00:00
- **Git Commit:** `659386b-dirty`
- **Model:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **OpenCL Backend:** listening on http://127.0.0.1:18082/v1/chat/completions
- **Cold Model Load Time:** `2607.76 ms` (2.61 s)
- **Host Process RSS / Peak HWM:** `2818.87 MiB` / `2823.12 MiB`
- **VRAM After Load:** card0: 3249.9 / 16304.0 MiB, card1: 4454.5 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 3249.9 / 16304.0 MiB, card1: 4966.7 / 16304.0 MiB

## Suite A: Context Window & Prefill/Decode Decomposition (`temperature=0.0, top_p=1.0`)

| Case | Prompt Tok | Comp Tok | Total ms | TTFT / Step Notes | Finish |
|---|---:|---:|---:|---|---|
| `ctx_32_t1` | 26 | 1 | 16673.16 | 641.3 ms/fwd | `length` |
| `ctx_32_t17` | 26 | 17 | 36435.87 | 867.5 ms/fwd | `length` |
| `ctx_64_t1` | 61 | 1 | 67687.47 | 1109.6 ms/fwd | `length` |
| `ctx_64_t9` | 61 | 9 | 84986.75 | 1231.7 ms/fwd | `length` |
| `ctx_128_t1` | 105 | 1 | 179171.78 | 1706.4 ms/fwd | `length` |

### Derived Prefill & Decode Rates

| Metric | Value |
|---|---:|
| `ctx_32_decode_ms_per_tok` | `1235.17` |
| `ctx_32_decode_tok_per_s` | `0.8096` |
| `ctx_32_ttft_ms` | `16673.16` |
| `ctx_32_prefill_ms_per_tok_incl_lmhead` | `641.28` |
| `ctx_64_decode_ms_per_tok` | `2162.41` |
| `ctx_64_decode_tok_per_s` | `0.4624` |
| `ctx_64_ttft_ms` | `67687.47` |
| `ctx_64_prefill_ms_per_tok_incl_lmhead` | `1109.63` |
| `prefill_slope_ctx_32_to_64_ms_per_tok` | `1457.55` |
| `prefill_slope_ctx_32_to_64_tok_per_s` | `0.6861` |
| `prefill_slope_ctx_64_to_128_ms_per_tok` | `2533.73` |
| `prefill_slope_ctx_64_to_128_tok_per_s` | `0.3947` |
| `prefill_slope_ctx_32_to_128_ms_per_tok` | `2056.94` |
| `prefill_slope_ctx_32_to_128_tok_per_s` | `0.4862` |
| `estimated_lm_head_ms_per_step` | `-222.38` |

## Suite B: Qwen3.5-4B Model-Card Sampling Profiles (`~32 prompt tok, max_tokens=16`)

| Profile | Mode | Temp / Top-P | Stream | Prompt | Comp | First Chunk ms | Total ms | Finish | Gaps vs Model Card |
|---|---|---|:---:|---:|---:|---:|---:|---|---|
| `instruct_general` | non-thinking (general) | 0.7 / 0.8 | no | 26 | 16 | 37714.16 | 37714.24 | `length` | `top_k, presence_penalty` |
| `instruct_general_sse` | non-thinking (general, SSE streaming) | 0.7 / 0.8 | yes | - | 16 | 36661.87 | 36661.95 | `length` | `top_k, presence_penalty` |
| `coding_precise` | thinking (precise coding / webdev) | 0.6 / 0.95 | no | 26 | 16 | 36932.49 | 36932.55 | `length` | `enable_thinking, top_k` |
| `reasoning_general` | thinking (general reasoning) | 1.0 / 0.95 | no | 26 | 16 | 36560.39 | 36560.47 | `length` | `enable_thinking, top_k, presence_penalty` |

## Suite C: Batch / Concurrency Sweep (`~32 prompt tok, max_tokens=8, temp=0.7, top_p=0.8`)

| Concurrency (batch) | HTTP 200 | HTTP 429 | Other | Wall ms | Agg Prompt tok/s | Agg Comp tok/s | p50 ms | p95 ms | max ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 25394.57 | 1.024 | 0.315 | 25392.89 | 25392.89 | 25392.89 |
| 2 | 2 | 0 | 0 | 51073.11 | 1.018 | 0.313 | 25362.62 | 51072.60 | 51072.60 |
| 4 | 4 | 0 | 0 | 100640.29 | 1.033 | 0.318 | 75482.46 | 100639.41 | 100639.41 |

## Known Gaps vs. Model Card & Production Serving

- **Missing request/sampler parameters:** `top_k` (`20` in all official Qwen3.5-4B modes), `presence_penalty` (`1.5` in general modes), and per-request `enable_thinking` toggle are not yet in `model/schemas/chat_completion_request.schema.json` or `Qwen35Runner.cpp`.
- **Context window cap:** `Qwen35RunnerOptions::maxContextTokens` defaults to `2048` tokens (vs. native `262144` in `Qwen3.5-4B`).
- **Sequential HTTP accept & single-request `m_execMutex`:** `src/main.cpp` uses a single-threaded `accept()` + single `recv(65536)` loop with no continuous batching; `maxConcurrent` defaults to `1` (`429` if concurrent requests ever overlap after `accept()`).
- **Unoptimized OpenCL kernels:** `herald_gqa_attention` has a triple-nested loop recomputing `Q·K` dot products `head_dim` (256) times per position inside 1 work-item per Q head (`O(seq_len² * head_dim²)`), causing `ctx_256_t1` to exceed `300 s` (timeout) on the unmodified baseline. Single-work-item reductions (`rmsNorm`, `softmax`), 1-thread-per-row `matVec` (`Q4_K`/`Q5_K`/`Q6_K`), and per-layer host<->GPU downloads/uploads in `Qwen35Runner.cpp` compound the overhead.
