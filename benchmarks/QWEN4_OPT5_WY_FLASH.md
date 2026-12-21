# Herald Formal Benchmark — Qwen4-35B-A3B-UD-Q4_K_M

- **Date (UTC):** 2026-12-21T09:22:14+00:00
- **Git Commit:** `75fc688-dirty`
- **Model:** `/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **Backend / Kernel Profile:** `opencl` / `auto`
- **Max Context / KV Cache:** `131074` / `q4_0`
- **Cold Model Load Time:** `20857.35 ms` (20.86 s)
- **Host Process RSS / Peak HWM:** `22008.51 MiB` / `23282.34 MiB`
- **VRAM After Load:** card0: 14840.2 / 16304.0 MiB, card1: 11271.6 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 15110.8 / 16304.0 MiB, card1: 11655.6 / 16304.0 MiB
- **Server Startup Log:** `listening on http://127.0.0.1:18080/v1/chat/completions`

## Suite A: Cold Context Window Scaling (`stream=true, temp=0.0, top_p=1.0, enable_thinking=false, max_tokens=64`)

| Case | Prompt Tok | Cached Tok | Comp Tok | TTFT (ms) | Total (ms) | Prefill (tok/s) | Decode (tok/s) | Finish |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctx_512_gen64` | 393 | 0 | 64 | 999.56 | 3180.23 | 393.17 | 28.89 | `length` |
| `ctx_2048_gen64` | 1467 | 13 | 64 | 1666.60 | 3446.98 | 880.23 | 35.39 | `length` |
| `ctx_8192_gen64` | 5755 | 13 | 64 | 5216.51 | 7063.65 | 1103.23 | 34.11 | `length` |
| `ctx_16384_gen64` | 11472 | 13 | 64 | 15807.04 | 17658.71 | 725.75 | 34.02 | `length` |
| `ctx_32768_gen64` | 22909 | 13 | 64 | 26101.39 | 28334.94 | 877.69 | 28.21 | `length` |

## Suite B: Multi-Turn Prefix State Caching (`stream=true, temp=0.0, enable_thinking=false, max_tokens=64`)

| Turn | Prompt Tok | Cached Tok | Cache Hit % | Comp Tok | TTFT (ms) | Total (ms) | Eff. Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `turn1_cold` | 1475 | 13 | 0.9% | 64 | 1552.22 | 3314.00 | 950.25 | 35.76 |
| `turn2_warm` | 1647 | 1475 | 89.6% | 64 | 615.46 | 3050.52 | 2676.06 | 25.87 |
| `turn3_warm` | 1819 | 1647 | 90.5% | 64 | 626.45 | 2622.66 | 2903.68 | 31.56 |

## Suite C: Sampling Profiles & Streaming vs. Non-Streaming (`~512 prompt tok, max_tokens=64`)

| Profile | Stream | Prompt Tok | Cached Tok | Comp Tok | TTFT / First (ms) | Total (ms) | Decode (tok/s) | Finish |
|---|:---:|---:|---:|---:|---:|---:|---:|---|
| `qwen4_instruct_nonstream` | no | 393 | 0 | 64 | 2655.76 | 2655.83 | 24.10 | `length` |
| `qwen4_instruct_stream` | yes | 392 | 13 | 64 | 748.60 | 2701.84 | 32.25 | `length` |
| `qwen4_reasoning_stream` | yes | 391 | 0 | 64 | 919.08 | 2720.99 | 34.96 | `length` |
| `qwen4_greedy_stream` | yes | 392 | 0 | 64 | 911.86 | 2693.29 | 35.36 | `length` |

## Suite D: Concurrency & Admission Queue Sweep (`~512 prompt tok, max_tokens=32, temp=0.7, top_p=0.8`)

| Concurrency | HTTP 200 | HTTP 429 | Other | Wall (ms) | Agg Prompt (tok/s) | Agg Comp (tok/s) | p50 (ms) | p95 (ms) | max (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 1663.11 | 232.70 | 19.24 | 1661.51 | 1661.51 | 1661.51 |
| 2 | 2 | 0 | 0 | 3258.34 | 237.54 | 19.64 | 1633.84 | 3257.78 | 3257.78 |
| 4 | 4 | 0 | 0 | 6801.17 | 227.61 | 18.82 | 5124.47 | 6800.28 | 6800.28 |
