# Herald Formal Benchmark — Qwen4-35B-A3B-UD-Q4_K_M

- **Date (UTC):** 2026-12-21T06:18:30+00:00
- **Git Commit:** `3677b18-dirty`
- **Model:** `/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **Backend / Kernel Profile:** `opencl` / `auto`
- **Max Context / KV Cache:** `131074` / `q4_0`
- **Cold Model Load Time:** `22653.57 ms` (22.65 s)
- **Host Process RSS / Peak HWM:** `22007.4 MiB` / `22874.78 MiB`
- **VRAM After Load:** card0: 14840.1 / 16304.0 MiB, card1: 11346.7 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 15110.6 / 16304.0 MiB, card1: 11592.2 / 16304.0 MiB
- **Server Startup Log:** `listening on http://127.0.0.1:18080/v1/chat/completions`

## Suite A: Cold Context Window Scaling (`stream=true, temp=0.0, top_p=1.0, enable_thinking=false, max_tokens=64`)

| Case | Prompt Tok | Cached Tok | Comp Tok | TTFT (ms) | Total (ms) | Prefill (tok/s) | Decode (tok/s) | Finish |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctx_512_gen64` | 393 | 0 | 64 | 895.49 | 2807.46 | 438.87 | 32.95 | `length` |
| `ctx_2048_gen64` | 1467 | 13 | 64 | 1760.70 | 3565.02 | 833.19 | 34.92 | `length` |
| `ctx_8192_gen64` | 5755 | 13 | 64 | 7111.54 | 11630.32 | 809.25 | 13.94 | `length` |
| `ctx_16384_gen64` | 11472 | 13 | 64 | 18532.07 | 20780.12 | 619.04 | 28.02 | `length` |
| `ctx_32768_gen64` | 22909 | 13 | 64 | 57509.21 | 60819.27 | 398.35 | 19.03 | `length` |

## Suite B: Multi-Turn Prefix State Caching (`stream=true, temp=0.0, enable_thinking=false, max_tokens=64`)

| Turn | Prompt Tok | Cached Tok | Cache Hit % | Comp Tok | TTFT (ms) | Total (ms) | Eff. Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `turn1_cold` | 1475 | 13 | 0.9% | 64 | 1714.70 | 4120.16 | 860.21 | 26.19 |
| `turn2_warm` | 1647 | 1475 | 89.6% | 58 | 712.72 | 2299.79 | 2310.88 | 35.92 |
| `turn3_warm` | 1813 | 1647 | 90.8% | 45 | 605.88 | 1781.43 | 2992.36 | 37.43 |

## Suite C: Sampling Profiles & Streaming vs. Non-Streaming (`~512 prompt tok, max_tokens=64`)

| Profile | Stream | Prompt Tok | Cached Tok | Comp Tok | TTFT / First (ms) | Total (ms) | Decode (tok/s) | Finish |
|---|:---:|---:|---:|---:|---:|---:|---:|---|
| `qwen4_instruct_nonstream` | no | 393 | 0 | 64 | 2541.62 | 2541.70 | 25.18 | `length` |
| `qwen4_instruct_stream` | yes | 392 | 13 | 64 | 749.41 | 2629.47 | 33.51 | `length` |
| `qwen4_reasoning_stream` | yes | 391 | 0 | 64 | 896.11 | 2842.23 | 32.37 | `length` |
| `qwen4_greedy_stream` | yes | 392 | 0 | 64 | 875.07 | 2562.34 | 37.34 | `length` |

## Suite D: Concurrency & Admission Queue Sweep (`~512 prompt tok, max_tokens=32, temp=0.7, top_p=0.8`)

| Concurrency | HTTP 200 | HTTP 429 | Other | Wall (ms) | Agg Prompt (tok/s) | Agg Comp (tok/s) | p50 (ms) | p95 (ms) | max (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 1613.37 | 239.87 | 19.83 | 1611.99 | 1611.99 | 1611.99 |
| 2 | 2 | 0 | 0 | 3040.87 | 254.53 | 21.05 | 1490.72 | 3040.34 | 3040.34 |
| 4 | 4 | 0 | 0 | 6271.94 | 246.81 | 20.41 | 4797.42 | 6271.07 | 6271.07 |
