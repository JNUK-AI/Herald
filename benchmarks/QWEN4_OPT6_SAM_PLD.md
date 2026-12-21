# Herald Opt6 Benchmark — Draftless SAM/PLD Speculative Decoding (`REQ-020`)

- **Date (UTC):** 2026-12-21
- **Model:** `/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
- **Config:** `temperature=0.0`, `kv_cache=q4_0`, `max_context=16384`, `prefix_cache=disabled`, `stream=false`
- **Speculative Config:** `--spec-type pld --spec-k 4 --spec-n 3 --spec-m 48` (online Suffix Automaton, `lib/speculative/`)

## Dual-GPU OpenCL (`amd/gfx1200`, `gpus=2 [28+12]`, `gpu_moe_layers=40/40`)

| Workload | Mode | Prompt Tok | Comp Tok | Wall (s) | E2E (tok/s) | Speedup | Proposed | Accepted | Examined | Acc/Exam | Exact Match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `code_quote_edit` | `off` | 276 | 221 | 6.46 | 34.23 | 1.00× | 0 | 0 | 0 | — | baseline |
| `code_quote_edit` | `pld` | 276 | 221 | 6.96 | 31.75 | 0.93× | 204 | 90 | 144 | 62.5% | **yes** |
| `free_prose` | `off` | 46 | 128 | 4.74 | 27.02 | 1.00× | 0 | 0 | 0 | — | baseline |
| `free_prose` | `pld` | 46 | 128 | 3.63 | 35.27 | **1.31×** | 216 | 99 | 154 | 64.3% | no¹ |

## Host CPU Fallback (`Zen 3`, `gpu_moe_layers=0/40`)

| Mode | Workload | Prompt Tok | Comp Tok | `off` Wall / TPS | `pld` Wall / TPS | Speedup | Acc/Exam | Exact Match |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| PP (`--split-mode layer`) | `code_quote_edit` | 276 | 201 | 110.26 s / 1.82 | 73.69 s / 2.73 | **1.50×** | 61.7% | **yes** |
| PP (`--split-mode layer`) | `free_prose` | 46 | 122 / 111 | 41.81 s / 2.92 | 31.42 s / 3.53 | **1.21×** | 64.2% | no¹ |
| TP (`--tensor-parallel`) | `code_quote_edit` | 276 | 201 | 140.88 s / 1.43 | 78.23 s / 2.57 | **1.80×** | 61.7% | **yes** |
| TP (`--tensor-parallel`) | `free_prose` | 46 | 122 / 111 | 43.35 s / 2.81 | 30.61 s / 3.63 | **1.29×** | 64.2% | no¹ |

## Notes

1. `code_quote_edit` matches **bit-for-bit** across all three runs (OpenCL `221/221`, CPU PP `201/201`, CPU TP `201/201`). On `free_prose`, slight divergence after the identical opening sentence (`724` vs `707` chars on OpenCL) comes from floating-point reduction-order differences between `batch=1` GEMV and `batch=2..4` batched verification / top-8 MoE routing on near-tie greedy logits. All deterministic synthetic CPU tests (`testDraftlessSpeculativeQwen35` for `Sam`/`MapK`/`Simple`, and `qwen4exp` PP & TP=2) match **verbatim**.
2. On dual `gfx1200` with `gpu_moe_layers=40/40`, `specK=4` (`<= 3` draft tokens) gives `~1.3` accepted drafts per round, which is already enough for **1.31×** on `free_prose` (`27.0 → 35.3 tok/s`) while slightly trailing on `code_quote_edit` (`34.2 → 31.8 tok/s`) due to `forwardBatchVerify` snapshot + LM-head (`248,320` vocab) overhead. On compute-bound CPU fallback, `pld` yields **1.50×–1.80×** on `code_quote_edit`.
3. `pld` remains **opt-in** (`--spec-type off` by default).
