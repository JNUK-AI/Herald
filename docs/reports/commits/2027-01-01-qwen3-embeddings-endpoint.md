# Add POST /v1/embeddings and Qwen3-Embedding support

## Executive Summary

Herald now implements the OpenAI-compatible `POST /v1/embeddings` endpoint backed by `Qwen3EmbeddingRunner` for `Qwen3-Embedding-0.6B-Q8_0.gguf`, formally modelled across SysML v2 (`REQ-025-01`..`REQ-025-06`), Draft-07 JSON Schemas, and `HeraldServer.tla`.
The runner executes causal grouped-query attention with per-head QK RMSNorm, split-half RoPE, last-token pooling, Matryoshka dimension truncation, double-precision L2 normalisation, and both `float` and RFC 4648 `base64` wire encodings.
Paired with automatic `2048`-token CPU micro-batching and optional span-aware packed causal attention dispatch, CPU batch peak throughput climbed from `87.1 tok/s` to `435.7 tok/s` (`6.81 emb/s`), HTTP `c = 1..8` reached `390.9–442.0 tok/s`, and semantic quality held steady at `0.948993` while dropping suite time from `143.58 s` to `31.76 s`.

## Architecture and behaviour

```mermaid
flowchart LR
    Req["POST /v1/embeddings"] --> Auth["ValidateAuth"]
    Auth --> Schema["Draft-07 Schema & Param Validation"]
    Schema --> Tok["BPE Tokenise + Conditional EOS"]
    Tok --> Batch["Packed Micro-Batch (2048t CPU)"]
    Batch --> Attn["Packed Causal GQA or Fallback KV"]
    Attn --> Pool["Last-Token Pool + MRL + L2 Norm"]
    Pool --> Resp["float / base64 JSON Response"]
```

Standalone embedding startup detects `general.architecture == "qwen3"` automatically, while `--embed-model`, `--embed-model-id`, and `--embed-backend` enable co-hosted chat and embedding serving on one HTTP listener.
`InferenceServer` enforces Bearer authentication, CORS preflight, bounded FIFO admission (`429`), pre-commit error handling (`400`/`404`/`405`/`500`), Prometheus route metrics, and clean slot release across all exit paths.
Review hardening validates `dimensions` bounds before integer casting, enforces `F32` on all per-layer norm tensors at load time, deduplicates trailing EOS tokens, splits `invalid_input_length` from `context_length_exceeded`, forwards `--max-context`, and lazily allocates fallback attention scratch buffers.

## Mathematical analysis

For a pooled hidden vector $h \in \mathbb{R}^D$ and optional Matryoshka truncation width $d \in [1, D]$, let $h_{1:d}$ be the leading $d$ components.
Herald computes the unit-norm output vector $\hat{e}$ in IEEE-754 double precision:

$$
\hat{e} = \frac{h_{1:d}}{\max\!\left(\lVert h_{1:d} \rVert_2,\ 10^{-12}\right)}
$$

For the two-pass CPU optimisation across the Ryzen 7 5800X, tile arithmetic intensity and end-to-end quality-suite speedup are:

$$
\mathrm{AI}_{\mathrm{tile}} = \frac{M_R N_P}{2(M_R + N_P)} = \frac{6 \times 16}{2(6 + 16)} \approx 2.18\text{ FLOP/B}, \qquad S_{\mathrm{qual}} = \frac{143.58\ \text{s}}{31.76\ \text{s}} \approx 4.52\times
$$

## Quantitative findings

```mermaid
xychart-beta
    title "CPU Embedding Throughput Progression (tok/s)"
    x-axis ["Baseline", "Pass 1", "Pass 2", "smolServe BF16"]
    y-axis "Tokens / s" 0 --> 480
    bar [87.1, 290.3, 435.7, 224.0]
```

| Metric | Baseline | Pass 1 | Pass 2 |
|---|---:|---:|---:|
| Single-seq peak (`L = 128`, `b = 1`) | `75.5 tok/s` | `233.2 tok/s` | `382.7 tok/s` |
| Micro-batch peak (`64` tok/doc) | `87.1 tok/s` (`B=16`) | `290.3 tok/s` (`B=64`) | `435.7 tok/s` (`B=8`) |
| HTTP concurrency (`c = 1..8`, `b = 4`) | `77.5–80.5 tok/s` | `295.2–335.1 tok/s` | `390.9–442.0 tok/s` |
| Semantic quality (`10974` tokens) | `0.948993` (`143.58 s`) | `0.948993` (`38.99 s`) | `0.948993` (`31.76 s`) |

All `6/6` quality invariance gates passed (`readme_err=9.88e-4`, `batch_inv=0.0`, `b64_err=0.0`, `mrl_err=1.95e-8`, `norm_err=9.97e-9`, `isotropy_mean=0.1807`).
Pass 2 measurements ran under elevated unrelated host load (`loadavg 10.5–13.6`); raw artefacts live under `docs/benchmarks/`.

## Verification and limits

- `python3 tools/verify_all.py`: `4/4` passed (`154` requirements, `0` code-standards findings with `MISRA-M23-044` and `CPP-TS-001` enabled, `76/76` pytest).
- `ctest --test-dir build --output-on-failure`: `11/11` passed in `129.36 s` (`herald_tests` in `1.95 s`, warm `doxygen_coverage_check` in `1.58 s`, warm `code_standards_check` in `2.01 s`, plus ASan/UBSan and libFuzzer).
- The OpenCL (`gfx1200`) embedding benchmark remains deferred until an RX 9060 XT GPU is idle, and the matching VictoriOS `compute` kernel changes reside on branch `bulldog` in `../victorios`.
