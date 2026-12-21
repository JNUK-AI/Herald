# Herald Formal Benchmark — Qwen4-35B-A3B-UD-Q4_K_M

- **Date (UTC):** 2026-12-21T05:44:07+00:00
- **Git Commit:** `e76c211-dirty`
- **Model:** `/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **Backend / Kernel Profile:** `opencl` / `auto`
- **Max Context / KV Cache:** `131074` / `q4_0`
- **Cold Model Load Time:** `12631.54 ms` (12.63 s)
- **Host Process RSS / Peak HWM:** `22007.3 MiB` / `22856.56 MiB`
- **VRAM After Load:** card0: 14840.1 / 16304.0 MiB, card1: 12665.3 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 15110.6 / 16304.0 MiB, card1: 12815.0 / 16304.0 MiB
- **Server Startup Log:** `listening on http://127.0.0.1:18084/v1/chat/completions`

## Suite A: Cold Context Window Scaling (`stream=true, temp=0.0, top_p=1.0, enable_thinking=false, max_tokens=64`)

| Case | Prompt Tok | Cached Tok | Comp Tok | TTFT (ms) | Total (ms) | Prefill (tok/s) | Decode (tok/s) | Finish |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctx_512_gen64` | 393 | 0 | 64 | 943.31 | 2756.64 | 416.62 | 34.74 | `length` |
| `ctx_2048_gen64` | 1467 | 13 | 64 | 1726.23 | 3585.09 | 849.83 | 33.89 | `length` |
| `ctx_8192_gen64` | 5755 | 13 | 64 | 7116.39 | 9169.00 | 808.70 | 30.69 | `length` |
| `ctx_16384_gen64` | 11472 | 13 | 64 | 18555.12 | 21009.50 | 618.27 | 25.67 | `length` |
| `ctx_32768_gen64` | 22909 | 13 | 64 | 58431.28 | 61333.64 | 392.07 | 21.71 | `length` |

## Suite B: Multi-Turn Prefix State Caching (`stream=true, temp=0.0, enable_thinking=false, max_tokens=64`)

| Turn | Prompt Tok | Cached Tok | Cache Hit % | Comp Tok | TTFT (ms) | Total (ms) | Eff. Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `turn1_cold` | 1475 | 13 | 0.9% | 64 | 1758.65 | 3623.68 | 838.71 | 33.78 |
| `turn2_warm` | 1647 | 1475 | 89.6% | 47 | 632.35 | 2190.64 | 2604.55 | 29.52 |
| `turn3_warm` | 1802 | 1647 | 91.4% | 35 | 592.43 | 1578.54 | 3041.71 | 34.48 |

## Suite C: Sampling Profiles & Streaming vs. Non-Streaming (`~512 prompt tok, max_tokens=64`)

| Profile | Stream | Prompt Tok | Cached Tok | Comp Tok | TTFT / First (ms) | Total (ms) | Decode (tok/s) | Finish |
|---|:---:|---:|---:|---:|---:|---:|---:|---|
| `qwen4_instruct_nonstream` | no | 393 | 0 | 58 | 2625.17 | 2625.25 | 22.09 | `stop` |
| `qwen4_instruct_stream` | yes | 392 | 13 | 64 | 857.41 | 2589.97 | 36.36 | `length` |
| `qwen4_reasoning_stream` | yes | 391 | 0 | 64 | 903.57 | 3015.15 | 29.84 | `length` |
| `qwen4_greedy_stream` | yes | 392 | 0 | 64 | 900.78 | 2637.09 | 36.28 | `length` |

## Suite D: Concurrency & Admission Queue Sweep (`~512 prompt tok, max_tokens=32, temp=0.7, top_p=0.8`)

| Concurrency | HTTP 200 | HTTP 429 | Other | Wall (ms) | Agg Prompt (tok/s) | Agg Comp (tok/s) | p50 (ms) | p95 (ms) | max (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 1591.61 | 243.15 | 20.11 | 1589.21 | 1589.21 | 1589.21 |
| 2 | 2 | 0 | 0 | 3264.55 | 237.09 | 19.60 | 1612.76 | 3264.01 | 3264.01 |
| 4 | 4 | 0 | 0 | 6436.41 | 240.51 | 19.89 | 4829.98 | 6435.59 | 6435.59 |
