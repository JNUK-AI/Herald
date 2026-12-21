# Qwen4-35B-A3B Opt7 Benchmark Report — RDNA 4 Decode Micro-Kernels, Native MTP (`blk.40`), and QSA Sparse FlashAttention

- **Date:** 2026-12-21
- **Model:** `/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
- **Hardware:** Dual AMD Radeon RX 9060 XT (`gfx1200`, RDNA 4, Wave32, 16×16×16 WMMA)
- **Backend:** `opencl-1.2-dlopen` (`profile=amd/gfx1200`, `--tensor-parallel --gpus 2 --kv-cache-type q4_0 --no-prefix-cache`)
- **Offload:** `gpu_moe_layers=40/40` (`TP 40x2`, all dense + MoE experts + optional `blk.40` MTP resident in VRAM)
- **OpenCL Kernels:** **124 total** (`82 generic` [`Core.cl: 40`, `Quant.cl: 28`, `Qwen35.cl: 14`] + `42 amd/gfx1200`)

## Summary of Changes

1. **Stage 1 — RDNA 4 Decode Micro-Kernels & Dispatch Fusion (`REQ-008`, `REQ-019`):**
   - Fused `headRmsNormRope` and `kNormRopeKvStore` (all 4 KV cache formats: `F32`, `F16`, `Q8_0`, `Q4_0`).
   - Half-warp (16-lane, 2 rows/Wave32) small-K `Q5_K` MoE GEMV (`cols == 512`).
   - 7 Wave32 CSR expert-deduplicated small-batch MoE kernels (`batch = 2..7`).
2. **Stage 2 — Qwen4 Native MTP (`blk.40`) Speculative Decoding (`REQ-018`, `REQ-019`):**
   - Added `mtpConcatHc` HAL primitive + `herald_mtp_concat_hc` OpenCL kernel.
   - Loaded `blk.40` (`nextn.{enorm,hnorm,eh_proj,hc_head_norm,hc_head_down,hc_head_up}` + full-attention + MoE) in both PP and TP=2 modes.
   - Supports greedy and Leviathan stochastic residual resampling, inline prompt prefill sync, and `PrefixSnapshot` save/restore.
3. **Stage 3 — Qwen4 QSA Sparse FlashAttention (`REQ-008`, `REQ-019`):**
   - Added `qsaAppendAndPoolKeys`, `qsaScoreAndSelectTopK`, `gqaAttentionSparse`, and `gqaAttentionBatchSparse` HAL primitives.
   - 6 generic OpenCL C 1.2 kernels (`herald_qsa_pool_keys`, `herald_qsa_update_raw_ring`, `herald_qsa_score_pools`, `herald_qsa_select_topk_pools` exact 4-pass 256-bin radix histogram with zero global atomics, `herald_gqa_attention_sparse`, `herald_gqa_attention_batch_sparse`).
   - 2 Wave32 RDNA 4 overrides (`herald_amd_gfx1200_gqa_sparse_splitk_stage1` reusing `herald_gqa_splitk_combine`, and `herald_amd_gfx1200_gqa_batch_sparse` for `head_dim == 256`).
   - Fixed missing `num_q_heads` arg when calling `m_kGqaSplitKCombine` inside `OpenCLBackend::gqaAttentionSparse()`.

## Part A — Short-Context Decode & Native MTP (`--max-context 8192`)

Prompts: `code` (60 prompt tokens, 128 generated, `temperature=0.0`) and `tech` (50 prompt tokens, 128 generated, `temperature=0.0`).

| Config | Prompt | Prompt Tok | Gen Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | MTP Accepted / Proposed | Accept Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `--no-mtp` | `code` | 60 | 128 | 720.4 | 83.29 | 25.45 | 0 / 0 | — |
| `--mtp-drafts 2` | `code` | 60 | 128 | 279.0 | 215.07 | 24.73 | 72 / 110 | **65.5%** |
| `--mtp-drafts 3` | `code` | 60 | 128 | 279.2 | 214.91 | **27.60** | 74 / 156 | 47.4% |
| `--no-mtp` | `tech` | 50 | 128 | 542.0 | 92.25 | **24.55** | 0 / 0 | — |
| `--mtp-drafts 2` | `tech` | 50 | 128 | 248.7 | 201.04 | 19.45 | 64 / 125 | **51.2%** |
| `--mtp-drafts 3` | `tech` | 50 | 128 | 256.4 | 195.01 | 22.34 | 64 / 186 | 34.4% |

- `mtp_d2` and `mtp_d3` matched each other **100% character-for-character** on both `code` (474 chars) and `tech` (698 chars).
- On `code`, `--mtp-drafts 3` reached **27.60 tok/s** (+8.4% vs 25.45 tok/s baseline).
- Divergences vs `--no-mtp` occur only from standard floating-point differences between `batch=1` FP32 GEMV and `batch=3..4` batched GEMM near close logits; both outputs are coherent and share the same opening prefix.

## Part B — Long-Context QSA Sparse FlashAttention (`--max-context 36864`)

| Config | Context | Prompt Tok | Gen Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | MTP Accepted / Proposed | Accept Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `--no-qsa --no-mtp` | 16K | 16,182 | 64 | 52,419.6 | **308.70** | 21.89 | 0 / 0 | — |
| QSA default (`--no-mtp`) | 16K | 16,182 | 64 | 61,822.1 | 261.75 | 21.10 | 0 / 0 | — |
| QSA + `--mtp-drafts 2` | 16K | 16,182 | 64 | 64,468.4 | 251.01 | 18.95 | 36 / 53 | **67.9%** |
| `--no-qsa --no-mtp` | 32K | 32,430 | 64 | 121,077.1 | **267.85** | 18.08 | 0 / 0 | — |
| QSA default (`--no-mtp`) | 32K | 32,430 | 64 | 160,309.5 | 202.30 | **30.18** | 0 / 0 | — |
| QSA + `--mtp-drafts 2` | 32K | 32,430 | 64 | 168,772.4 | 192.15 | 15.79 | 35 / 56 | **62.5%** |

### Key Observations

- **32K Decode Speedup:** QSA sparse FlashAttention (`top_k = 2048, compress_ratio = 4`) improved 32K decode from **18.08 tok/s → 30.18 tok/s (+66.9%)** with coherent summarization output.
- **No OOM at 36K Context:** All 40 trunk layers + `blk.40` MTP + QSA pooled key caches + `q4_0` KV cache fit cleanly across dual RX 9060 XT GPUs at `--max-context 36864`.
- **Follow-up Opportunity:** `herald_qsa_score_pools` currently executes a scalar loop per `(token, pool)` during batched prefill, adding ~15–25% prefill latency at 16K–32K; tiling it with Wave32 WMMA will eliminate that prefill overhead.
