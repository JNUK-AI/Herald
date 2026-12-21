# Herald Formal Benchmark — Qwen4-35B-A3B-UD-Q4_K_M

- **Date (UTC):** 2026-12-21T08:58:53+00:00
- **Git Commit:** `89c6cfd-dirty`
- **Model:** `/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **Backend / Kernel Profile:** `opencl` / `auto`
- **Max Context / KV Cache:** `131074` / `q4_0`
- **Cold Model Load Time:** `92834.31 ms` (92.83 s)
- **Host Process RSS / Peak HWM:** `22006.6 MiB` / `23139.11 MiB`
- **VRAM After Load:** card0: 14840.1 / 16304.0 MiB, card1: 11347.3 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 15110.7 / 16304.0 MiB, card1: 11585.1 / 16304.0 MiB
- **Server Startup Log:** `listening on http://127.0.0.1:18080/v1/chat/completions`

## Suite A: Cold Context Window Scaling (`stream=true, temp=0.0, top_p=1.0, enable_thinking=false, max_tokens=64`)

| Case | Prompt Tok | Cached Tok | Comp Tok | TTFT (ms) | Total (ms) | Prefill (tok/s) | Decode (tok/s) | Finish |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctx_512_gen64` | 393 | 0 | 64 | 2154.05 | 5059.94 | 182.45 | 21.68 | `length` |
| `ctx_2048_gen64` | 1467 | 13 | 64 | 2170.07 | 4043.82 | 676.01 | 33.62 | `length` |
| `ctx_8192_gen64` | 5755 | 13 | 64 | 7572.42 | 9809.50 | 759.99 | 28.16 | `length` |
| `ctx_16384_gen64` | 11472 | 13 | 64 | 18924.74 | 21418.01 | 606.19 | 25.27 | `length` |
| `ctx_32768_gen64` | 22909 | 13 | 64 | 62187.71 | 65167.34 | 368.38 | 21.14 | `length` |

## Suite B: Multi-Turn Prefix State Caching (`stream=true, temp=0.0, enable_thinking=false, max_tokens=64`)

| Turn | Prompt Tok | Cached Tok | Cache Hit % | Comp Tok | TTFT (ms) | Total (ms) | Eff. Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `turn1_cold` | 1475 | 13 | 0.9% | 64 | 1963.63 | 4044.54 | 751.16 | 30.28 |
| `turn2_warm` | 1647 | 1475 | 89.6% | 62 | 882.04 | 2716.75 | 1867.27 | 33.25 |
| `turn3_warm` | 1817 | 1647 | 90.6% | 53 | 735.44 | 2276.31 | 2470.64 | 33.75 |

## Suite C: Sampling Profiles & Streaming vs. Non-Streaming (`~512 prompt tok, max_tokens=64`)

| Profile | Stream | Prompt Tok | Cached Tok | Comp Tok | TTFT / First (ms) | Total (ms) | Decode (tok/s) | Finish |
|---|:---:|---:|---:|---:|---:|---:|---:|---|
| `qwen4_instruct_nonstream` | no | 393 | 0 | 64 | 2919.15 | 2919.23 | 21.92 | `length` |
| `qwen4_instruct_stream` | yes | 392 | 13 | 64 | 793.74 | 2675.20 | 33.48 | `length` |
| `qwen4_reasoning_stream` | yes | 391 | 0 | 64 | 985.72 | 2956.28 | 31.97 | `length` |
| `qwen4_greedy_stream` | yes | 392 | 0 | 64 | 968.82 | 2804.50 | 34.32 | `length` |

## Suite D: Concurrency & Admission Queue Sweep (`~512 prompt tok, max_tokens=32, temp=0.7, top_p=0.8`)

| Concurrency | HTTP 200 | HTTP 429 | Other | Wall (ms) | Agg Prompt (tok/s) | Agg Comp (tok/s) | p50 (ms) | p95 (ms) | max (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 1699.80 | 227.67 | 18.83 | 1696.42 | 1696.42 | 1696.42 |
| 2 | 2 | 0 | 0 | 3180.25 | 243.38 | 20.12 | 1586.28 | 3179.66 | 3179.66 |
| 4 | 4 | 0 | 0 | 6424.19 | 240.96 | 19.92 | 4856.28 | 6423.21 | 6423.21 |
