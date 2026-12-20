# Herald Inference Baseline — AMD `gfx1200` (OpenCL 1.2 `dlopen`)

- **Date (UTC):** 2026-12-20T12:17:23+00:00
- **Git Commit:** `dc6dd5d-dirty`
- **Model:** `/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **OpenCL Backend:** listening on http://127.0.0.1:18086/v1/chat/completions
- **Cold Model Load Time:** `2606.46 ms` (2.61 s)
- **Host Process RSS / Peak HWM:** `2893.96 MiB` / `2898.49 MiB`
- **VRAM After Load:** card0: 3510.2 / 16304.0 MiB, card1: 4447.7 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 3510.2 / 16304.0 MiB, card1: 4447.7 / 16304.0 MiB

## Suite A: Context Window & Prefill/Decode Decomposition (`temperature=0.0, top_p=1.0`)

| Case | Prompt Tok | Comp Tok | Total ms | TTFT / Step Notes | Finish |
|---|---:|---:|---:|---|---|
| `ctx_32_t1` | 26 | 1 | 93.14 | 3.6 ms/fwd | `length` |
| `ctx_32_t17` | 26 | 17 | 292.84 | 7.0 ms/fwd | `length` |
| `ctx_64_t1` | 61 | 1 | 131.09 | 2.1 ms/fwd | `length` |
| `ctx_64_t9` | 61 | 9 | 241.05 | 3.5 ms/fwd | `length` |
| `ctx_128_t1` | 105 | 1 | 219.64 | 2.1 ms/fwd | `length` |

### Derived Prefill & Decode Rates

| Metric | Value |
|---|---:|
| `ctx_32_decode_ms_per_tok` | `12.48` |
| `ctx_32_decode_tok_per_s` | `80.1202` |
| `ctx_32_ttft_ms` | `93.14` |
| `ctx_32_prefill_ms_per_tok_incl_lmhead` | `3.58` |
| `ctx_64_decode_ms_per_tok` | `13.75` |
| `ctx_64_decode_tok_per_s` | `72.7537` |
| `ctx_64_ttft_ms` | `131.09` |
| `ctx_64_prefill_ms_per_tok_incl_lmhead` | `2.15` |
| `prefill_slope_ctx_32_to_64_ms_per_tok` | `1.08` |
| `prefill_slope_ctx_32_to_64_tok_per_s` | `922.2661` |
| `prefill_slope_ctx_64_to_128_ms_per_tok` | `2.01` |
| `prefill_slope_ctx_64_to_128_tok_per_s` | `496.8944` |
| `prefill_slope_ctx_32_to_128_ms_per_tok` | `1.6` |
| `prefill_slope_ctx_32_to_128_tok_per_s` | `624.5059` |
| `estimated_lm_head_ms_per_step` | `11.4` |

## Suite B: Qwen3.5-4B Model-Card Sampling Profiles (`~32 prompt tok, max_tokens=16`)

| Profile | Mode | Temp / Top-P | Stream | Prompt | Comp | First Chunk ms | Total ms | Finish | Gaps vs Model Card |
|---|---|---|:---:|---:|---:|---:|---:|---|---|
| `instruct_general` | non-thinking (general) | 0.7 / 0.8 | no | 26 | 16 | 291.13 | 291.19 | `length` | `top_k, presence_penalty` |
| `instruct_general_sse` | non-thinking (general, SSE streaming) | 0.7 / 0.8 | yes | - | 16 | 87.21 | 291.89 | `length` | `top_k, presence_penalty` |
| `coding_precise` | thinking (precise coding / webdev) | 0.6 / 0.95 | no | 26 | 16 | 320.84 | 320.91 | `length` | `enable_thinking, top_k` |
| `reasoning_general` | thinking (general reasoning) | 1.0 / 0.95 | no | 26 | 16 | 418.1 | 418.16 | `length` | `enable_thinking, top_k, presence_penalty` |

## Suite C: Batch / Concurrency Sweep (`~32 prompt tok, max_tokens=8, temp=0.7, top_p=0.8`)

| Concurrency (batch) | HTTP 200 | HTTP 429 | Other | Wall ms | Agg Prompt tok/s | Agg Comp tok/s | p50 ms | p95 ms | max ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 184.59 | 140.853 | 43.339 | 183.04 | 183.04 | 183.04 |
| 2 | 2 | 0 | 0 | 359.23 | 144.755 | 44.540 | 180.78 | 358.77 | 358.77 |
| 4 | 4 | 0 | 0 | 719.33 | 144.578 | 44.486 | 538.90 | 718.34 | 718.34 |

## Known Gaps vs. Model Card & Production Serving

- **Missing request/sampler parameters:** `top_k` (`20` in all official Qwen3.5-4B modes), `presence_penalty` (`1.5` in general modes), and per-request `enable_thinking` toggle are not yet in `model/schemas/chat_completion_request.schema.json` or `Qwen35Runner.cpp`.
- **Context window cap:** `Qwen35RunnerOptions::maxContextTokens` defaults to `2048` tokens (vs. native `262144` in `Qwen3.5-4B`).
- **Sequential HTTP accept & single-request `m_execMutex`:** `src/main.cpp` uses a single-threaded `accept()` + single `recv(65536)` loop with no continuous batching; `maxConcurrent` defaults to `1` (`429` if concurrent requests ever overlap after `accept()`).
- **Unoptimized OpenCL kernels:** `herald_gqa_attention` has a triple-nested loop recomputing `Q·K` dot products `head_dim` (256) times per position inside 1 work-item per Q head (`O(seq_len² * head_dim²)`), causing `ctx_256_t1` to exceed `300 s` (timeout) on the unmodified baseline. Single-work-item reductions (`rmsNorm`, `softmax`), 1-thread-per-row `matVec` (`Q4_K`/`Q5_K`/`Q6_K`), and per-layer host<->GPU downloads/uploads in `Qwen35Runner.cpp` compound the overhead.

## Comparison vs. `OPT8_FLASHDECODE` & MTP Draft Sweep (`gfx1200`)

### `bench_herald.py` Delta (`OPT9_MTP` default `mtp-2` vs. `OPT8_FLASHDECODE`)

| Metric | `OPT8_FLASHDECODE` | `OPT9_MTP` (`mtp-2` default) | Delta |
|---|---:|---:|---:|
| `ctx_32_decode_tok_per_s` | `73.10` | `80.12` | **+9.6%** |
| `ctx_32_decode_ms_per_tok` | `13.68` | `12.48` | -1.20 ms/tok |
| `ctx_64_decode_tok_per_s` | `69.68` | `72.75` | **+4.4%** |
| `ctx_64_decode_ms_per_tok` | `14.35` | `13.75` | -0.60 ms/tok |
| Suite C `batch=1/2/4` agg comp tok/s | `43.0 / 43.4 / 43.6` | `43.3 / 44.5 / 44.5` | +0.7% to +2.5% |

All 5 Suite A greedy outputs match `OPT8_FLASHDECODE` verbatim:
- `ctx_32_t1`: `'Form'`
- `ctx_32_t17`: `'Formal verification helps protocol serve'`
- `ctx_64_t1`: `'In'`
- `ctx_64_t9`: `'In a serene setting beside a quiet river'`
- `ctx_128_t1`: `'The'`

### Live 64-Token Greedy Sweep (After Warmup, Exact Parity Across All 4)

| Configuration | Prose (tok/s) | Code (tok/s) | Structured / Repeat (tok/s) | Notes |
|---|---:|---:|---:|---|
| `--no-mtp` | `65.8` (972.4 ms) | `66.0` (970.0 ms) | `65.9` (971.1 ms) | Non-speculative baseline |
| `--mtp-drafts 1` | `57.5` (1113.2 ms) | `65.2` (982.1 ms) | `72.5` (882.2 ms) | `22/40` (`55%`) prose acceptance |
| `--mtp-drafts 2` (**default**) | `56.2` (1138.0 ms) | `65.6` (975.7 ms) | `82.2` (778.6 ms) | Best balanced default |
| `--mtp-drafts 3` | `51.7` (1237.8 ms) | `61.9` (1034.0 ms) | **`88.1`** (726.5 ms) | **+33.7%** on structured/numeric output |

Zero-copy fused snapshot kernels (`herald_causal_conv1d_silu_batch_snap`, `herald_gated_deltanet_batch_snap`) eliminated 456 `clEnqueueCopyBuffer` calls per verify step (`0.181 ms` + `0.677 ms` across all 24 recurrent layers on `gfx1200`).
