# Herald Formal Benchmark — Qwen4-35B-A3B-UD-Q4_K_M

- **Date (UTC):** 2026-12-21T05:16:35+00:00
- **Git Commit:** `3495c06-dirty`
- **Model:** `/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
- **CPU:** AMD Ryzen 7 5800X 8-Core Processor
- **Backend / Kernel Profile:** `opencl` / `auto`
- **Max Context / KV Cache:** `131074` / `q4_0`
- **Cold Model Load Time:** `9225.65 ms` (9.23 s)
- **Host Process RSS / Peak HWM:** `21952.85 MiB` / `22988.18 MiB`
- **VRAM After Load:** card0: 14899.1 / 16304.0 MiB, card1: 11331.9 / 16304.0 MiB
- **VRAM After Benchmark:** card0: 14874.4 / 16304.0 MiB, card1: 11244.0 / 16304.0 MiB
- **Server Startup Log:** `listening on http://127.0.0.1:18084/v1/chat/completions`

## Suite A: Cold Context Window Scaling (`stream=true, temp=0.0, top_p=1.0, enable_thinking=false, max_tokens=64`)

| Case | Prompt Tok | Cached Tok | Comp Tok | TTFT (ms) | Total (ms) | Prefill (tok/s) | Decode (tok/s) | Finish |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ctx_512_gen64` | 393 | 0 | 64 | 2067.84 | 4224.82 | 190.05 | 29.21 | `length` |
| `ctx_2048_gen64` | 1467 | 13 | 64 | 3765.74 | 5837.38 | 389.56 | 30.41 | `length` |
| `ctx_8192_gen64` | 5755 | 13 | 64 | 15477.10 | 17876.01 | 371.84 | 26.26 | `length` |
| `ctx_16384_gen64` | 11472 | 13 | 64 | 36702.22 | 39195.28 | 312.57 | 25.27 | `length` |
| `ctx_32768_gen64` | 22909 | 13 | 64 | 97467.08 | 100348.57 | 235.04 | 21.86 | `length` |

## Suite B: Multi-Turn Prefix State Caching (`stream=true, temp=0.0, enable_thinking=false, max_tokens=64`)

| Turn | Prompt Tok | Cached Tok | Cache Hit % | Comp Tok | TTFT (ms) | Total (ms) | Eff. Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `turn1_cold` | 1475 | 13 | 0.9% | 64 | 3842.14 | 5946.75 | 383.90 | 29.93 |
| `turn2_warm` | 1647 | 1475 | 89.6% | 64 | 929.61 | 2907.68 | 1771.71 | 31.85 |
| `turn3_warm` | 1819 | 1647 | 90.5% | 52 | 893.58 | 2276.18 | 2035.64 | 36.89 |

## Suite C: Sampling Profiles & Streaming vs. Non-Streaming (`~512 prompt tok, max_tokens=64`)

| Profile | Stream | Prompt Tok | Cached Tok | Comp Tok | TTFT / First (ms) | Total (ms) | Decode (tok/s) | Finish |
|---|:---:|---:|---:|---:|---:|---:|---:|---|
| `qwen4_instruct_nonstream` | no | 393 | 0 | 64 | 3366.52 | 3366.60 | 19.01 | `length` |
| `qwen4_instruct_stream` | yes | 392 | 13 | 64 | 1215.32 | 3097.53 | 33.47 | `length` |
| `qwen4_reasoning_stream` | yes | 391 | 0 | 64 | 1381.79 | 3382.79 | 31.48 | `length` |
| `qwen4_greedy_stream` | yes | 392 | 0 | 64 | 1374.61 | 3107.05 | 36.36 | `length` |

## Suite D: Concurrency & Admission Queue Sweep (`~512 prompt tok, max_tokens=32, temp=0.7, top_p=0.8`)

| Concurrency | HTTP 200 | HTTP 429 | Other | Wall (ms) | Agg Prompt (tok/s) | Agg Comp (tok/s) | p50 (ms) | p95 (ms) | max (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 0 | 2132.92 | 181.44 | 15.00 | 2129.67 | 2129.67 | 2129.67 |
| 2 | 2 | 0 | 0 | 4108.87 | 188.37 | 15.58 | 2101.92 | 4108.07 | 4108.07 |
| 4 | 4 | 0 | 0 | 8195.50 | 188.88 | 15.62 | 6170.53 | 8194.49 | 8194.49 |
