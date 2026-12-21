# Herald Formal Benchmark — Qwen4-35B-A3B-UD-Q4_K_M

- **Date (UTC):** 2026-12-21T07:00:59+00:00
- **Git Commit:** `b3e5ba6-dirty`
- **Model:** `/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **Backend / Kernel Profile:** `opencl` / `auto`
- **Max Context / KV Cache:** `131074` / `q4_0`
- **Cold Model Load Time:** `47021.19 ms` (47.02 s)
- **Host Process RSS / Peak HWM:** `22019.15 MiB` / `23581.03 MiB`
- **VRAM After Load:** card0: 12224.5 / 16304.0 MiB, card1: 16064.4 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 12419.8 / 16304.0 MiB, card1: 16066.8 / 16304.0 MiB
- **Server Startup Log:** `listening on http://127.0.0.1:18080/v1/chat/completions`

## Suite A: Cold Context Window Scaling (`stream=true, temp=0.0, top_p=1.0, enable_thinking=false, max_tokens=64`)

| Case | Prompt Tok | Cached Tok | Comp Tok | TTFT (ms) | Total (ms) | Prefill (tok/s) | Decode (tok/s) | Finish |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctx_512_gen64` | 393 | 0 | 64 | 2423.14 | 4293.38 | 162.19 | 33.69 | `length` |
| `ctx_2048_gen64` | 1467 | 13 | 64 | 4758.91 | 6794.60 | 308.26 | 30.95 | `length` |
| `ctx_8192_gen64` | 5755 | 13 | 64 | 20262.79 | 22384.80 | 284.02 | 29.69 | `length` |
| `ctx_16384_gen64` | 11472 | 13 | 64 | 47981.12 | 50295.51 | 239.09 | 27.22 | `length` |
| `ctx_32768_gen64` | 22909 | 13 | 64 | 125225.77 | 127906.55 | 182.94 | 23.50 | `length` |

## Suite B: Multi-Turn Prefix State Caching (`stream=true, temp=0.0, enable_thinking=false, max_tokens=64`)

| Turn | Prompt Tok | Cached Tok | Cache Hit % | Comp Tok | TTFT (ms) | Total (ms) | Eff. Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `turn1_cold` | 1475 | 13 | 0.9% | 64 | 4728.62 | 6716.81 | 311.93 | 31.69 |
| `turn2_warm` | 1647 | 1475 | 89.6% | 64 | 1078.94 | 3029.04 | 1526.50 | 32.31 |
| `turn3_warm` | 1819 | 1647 | 90.5% | 64 | 1030.48 | 2921.77 | 1765.20 | 33.31 |

## Suite C: Sampling Profiles & Streaming vs. Non-Streaming (`~512 prompt tok, max_tokens=64`)

| Profile | Stream | Prompt Tok | Cached Tok | Comp Tok | TTFT / First (ms) | Total (ms) | Decode (tok/s) | Finish |
|---|:---:|---:|---:|---:|---:|---:|---:|---|
| `qwen4_instruct_nonstream` | no | 393 | 0 | 64 | 3530.61 | 3530.71 | 18.13 | `length` |
| `qwen4_instruct_stream` | yes | 392 | 13 | 64 | 1746.42 | 3627.56 | 33.49 | `length` |
| `qwen4_reasoning_stream` | yes | 391 | 0 | 64 | 1682.24 | 3595.63 | 32.93 | `length` |
| `qwen4_greedy_stream` | yes | 392 | 0 | 64 | 1690.54 | 3444.64 | 35.92 | `length` |

## Suite D: Concurrency & Admission Queue Sweep (`~512 prompt tok, max_tokens=32, temp=0.7, top_p=0.8`)

| Concurrency | HTTP 200 | HTTP 429 | Other | Wall (ms) | Agg Prompt (tok/s) | Agg Comp (tok/s) | p50 (ms) | p95 (ms) | max (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 2361.08 | 163.91 | 13.55 | 2359.62 | 2359.62 | 2359.62 |
| 2 | 2 | 0 | 0 | 4725.53 | 163.79 | 13.54 | 2380.22 | 4724.99 | 4724.99 |
| 4 | 4 | 0 | 0 | 9434.04 | 164.09 | 13.57 | 7023.04 | 9433.12 | 9433.12 |
