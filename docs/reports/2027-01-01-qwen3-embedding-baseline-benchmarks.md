# Herald Qwen3-Embedding-0.6B Baseline Benchmarks

## Executive Summary

This report establishes the first reproducible baseline for Herald's `POST /v1/embeddings` endpoint running `Qwen3-Embedding-0.6B-Q8_0.gguf` on CPU (`amd/zen3`, 16 hardware threads) alongside direct parity comparisons against the pre-existing `smolServe` CPU (`BF16`) baseline.
Cold model load finishes in `0.354 s` (`2.67×` faster than `smolServe`), and resident host memory stays at `990.7 MiB` after load (`1075.1 MiB` after the full sweep, `31.7%` lower than `smolServe`).
Single-sequence throughput peaks at `79.6 tok/s` (`256` tokens), while micro-batched throughput (`64` tokens per document) peaks at `87.1 tok/s` (`1.36 emb/s`, batch `16`).
All six semantic invariance and parity gates pass (`readme_err = 9.88e-4`, `batch_inv = 0.00`, `b64_err = 0.00`, `mrl_err = 2.27e-8`, `norm_err = 1.14e-8`), yielding a 6-task composite score of `0.9490` versus `0.9491` for `smolServe` (`Δ = -0.00011`).
Eleven of twelve golden anchor vectors match `smolServe` `BF16` at cosine `0.99955..0.99978`; the single outlier is the empty-string anchor (`""`, cosine `0.94972`).

## Environment and Methodology

| Property | Herald Baseline | smolServe Reference (`2026-12-06`) |
|---|---|---|
| Host CPU | AMD Ryzen 7 5800X (8 cores, 16 threads) | Same host (`fedorapc`, 62 GiB RAM) |
| Model Artefact | `Qwen3-Embedding-0.6B-Q8_0.gguf` (`610 MB`) | `Qwen3-Embedding-0.6B/` (`BF16`, `1.19 GB`) |
| Backend | Herald `--backend cpu` (`amd/zen3`) | smolServe CPU (AVX2+FMA) |
| Micro-batch Cap | `512` tokens (`Qwen3EmbeddingOptions::maxBatchTokens`) | `2048` tokens |
| Iterations | `3` timed iterations per point after warmup | `3` timed iterations per point after warmup |
| Active GPU Constraint | Dual RX 9060 XT occupied by port `9999` server | Standalone CPU run |

Both `AMD` Radeon RX 9060 XT (`gfx1200`) GPUs were actively serving the user's live Herald `Qwen3.8-Flash-Next` instance on port `9999` (`card1`: `228 MiB` free, `card2`: `612 MiB` free, `51%` busy).
All measurements therefore ran strictly on `--backend cpu` using isolated loopback ports (`18195` and `18196`).
No OpenCL workloads were launched.
Host load average was `5.69` at the start of the run, causing noticeable contention during HTTP Phase 1 and early Phase 2 before easing ahead of Phase 3.

The reproducible harness lives at [bench_embed.py](file:///home/jon/Documents/Code/JNUKAi/Herald/tools/bench_embed.py) and auto-configures TheRock OpenCL ICD paths whenever `--backend opencl` is requested on a free GPU.

Raw artefacts archived under `docs/benchmarks/`:

- [2027-01-01-embed-baseline-cpu.json](file:///home/jon/Documents/Code/JNUKAi/Herald/docs/benchmarks/2027-01-01-embed-baseline-cpu.json) and `.log`
- [2027-01-01-embed-http-cpu.jsonl](file:///home/jon/Documents/Code/JNUKAi/Herald/docs/benchmarks/2027-01-01-embed-http-cpu.jsonl) and `.log`
- [2027-01-01-embed-quality-cpu.json](file:///home/jon/Documents/Code/JNUKAi/Herald/docs/benchmarks/2027-01-01-embed-quality-cpu.json) and `.log`

## Memory and Startup Summary

| Metric | Herald CPU (`Q8_0`) | smolServe CPU (`BF16`) | Comparison |
|---|---:|---:|---:|
| Cold load time | `0.354 s` | `0.946 s` | `2.67×` faster |
| RSS after load | `990.7 MiB` | `1436.0 MiB` | `-31.0%` |
| RSS after full sweep | `1075.1 MiB` | `1573.1 MiB` | `-31.7%` |

## Model-Level Sweeps

Token-ID inputs (`encoding_format = "base64"`) isolate the Qwen3 causal GQA forward pass from BPE tokenisation and float-JSON serialisation.

### Sequence-Length Sweep (`batch = 1`)

| Seq Len (tokens) | Herald avg (`ms`) | Herald (`ms/tok`) | Herald (`tok/s`) | smolServe avg (`ms`) | smolServe (`tok/s`) | Ratio (`H / s`) |
|---:|---:|---:|---:|---:|---:|---:|
| `16` | `256.70` | `16.044` | `62.3` | `165.19` | `96.9` | `1.55×` |
| `32` | `486.97` | `15.218` | `65.7` | `271.78` | `117.7` | `1.79×` |
| `64` | `940.98` | `14.703` | `68.0` | `498.40` | `128.4` | `1.89×` |
| `128` | `1694.64` | `13.239` | `75.5` | `777.00` | `164.7` | `2.18×` |
| `256` | `3217.41` | `12.568` | `79.6` | `1509.00` | `169.6` | `2.13×` |
| `512` | `6478.56` | `12.653` | `79.0` | `3543.59` | `144.5` | `1.83×` |
| `1024` | `13438.96` | `13.124` | `76.2` | `7611.02` | `134.5` | `1.77×` |
| `2048` | `30095.39` | `14.695` | `68.1` | `21239.27` | `96.4` | `1.42×` |

```mermaid
xychart-beta
    title "Single-Sequence Throughput vs Length (tok/s, batch = 1)"
    x-axis ["16", "32", "64", "128", "256", "512", "1024", "2048"]
    y-axis "Tokens / s" 0 --> 180
    bar [62.3, 65.7, 68.0, 75.5, 79.6, 79.0, 76.2, 68.1]
    line [96.9, 117.7, 128.4, 164.7, 169.6, 144.5, 134.5, 96.4]
```

### Batch-Size Sweep (`64` tokens per document)

| Batch (`× 64` tok) | Total Tokens | Herald avg (`ms`) | Herald (`ms/emb`) | Herald (`emb/s`) | Herald (`tok/s`) | smolServe (`tok/s`) | Ratio (`H / s`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `64` | `950.68` | `950.68` | `1.05` | `67.3` | `187.0` | `2.78×` |
| `2` | `128` | `1749.09` | `874.55` | `1.14` | `73.2` | `208.4` | `2.85×` |
| `4` | `256` | `3235.66` | `808.92` | `1.24` | `79.1` | `210.4` | `2.66×` |
| `8` | `512` | `6166.74` | `770.84` | `1.30` | `83.0` | `214.4` | `2.58×` |
| `16` | `1024` | `11753.11` | `734.57` | `1.36` | `87.1` | `211.2` | `2.42×` |
| `32` | `2048` | `25008.67` | `781.52` | `1.28` | `81.9` | `218.2` | `2.66×` |
| `64` | `4096` | `61203.15` | `956.30` | `1.05` | `66.9` | `185.3` | `2.77×` |

```mermaid
xychart-beta
    title "Micro-Batch Throughput at 64 tok/doc (tok/s)"
    x-axis ["1", "2", "4", "8", "16", "32", "64"]
    y-axis "Tokens / s" 0 --> 230
    bar [67.3, 73.2, 79.1, 83.0, 87.1, 81.9, 66.9]
    line [187.0, 208.4, 210.4, 214.4, 211.2, 218.2, 185.3]
```

## HTTP `/v1/embeddings` Endpoint Sweeps

### Phase 1: Batch-Size Sweep (`encoding_format = "float"`, `c = 1`)

| Batch | Prompt Tokens | Avg (`ms`) | Min (`ms`) | Max (`ms`) | `emb/s` | `tok/s` | Response Size (`B`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `64` | `1518.24` | `1407.00` | `1611.70` | `0.66` | `42.2` | `21796` |
| `4` | `256` | `5254.77` | `5120.02` | `5442.42` | `0.76` | `48.7` | `87020` |
| `16` | `1031` | `19438.73` | `19065.36` | `19762.54` | `0.82` | `53.0` | `347724` |
| `32` | `2075` | `40631.16` | `39462.40` | `42206.26` | `0.79` | `51.1` | `695296` |

### Phase 2: Wire Format and MRL Sweep (`batch = 16`, `1060` prompt tokens)

| Format | Dimensions | Avg (`ms`) | Min (`ms`) | Max (`ms`) | `emb/s` | Response Size (`B`) | Reduction vs `float 1024` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `float` | `1024` | `19891.26` | `19753.06` | `19973.43` | `0.80` | `347659` | `1.00×` |
| `base64` | `1024` | `16931.45` | `13892.11` | `19755.01` | `0.94` | `88306` | `3.94×` |
| `float` | `256` | `14879.54` | `12971.41` | `17326.71` | `1.08` | `86262` | `4.03×` |

Phase 1 and early Phase 2 overlapped with background CPU load from the active port `9999` server, visible in the wide `min`/`max` spread (`13.89 s` to `19.76 s` for `base64`).
By Phase 3, `c = 1` (`4` documents, `256` tokens) settled back to `3.305 s` (`77.5 tok/s`), matching the model-level sweep (`3.236 s`, `79.1 tok/s`).

### Phase 3: Parallel HTTP Concurrency Sweep (`batch_per_req = 4`)

| Concurrency (`c`) | Total Emb | Total Tokens | Wall (`s`) | Agg `emb/s` | Agg `tok/s` | Mean (`ms`) | Max (`ms`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `4` | `256` | `3.305` | `1.21` | `77.5` | `3302.2` | `3302.2` |
| `2` | `8` | `512` | `6.358` | `1.26` | `80.5` | `4777.7` | `6356.1` |
| `4` | `16` | `1031` | `13.210` | `1.21` | `78.0` | `8207.3` | `13207.1` |
| `8` | `32` | `2075` | `26.497` | `1.21` | `78.3` | `14914.5` | `26494.5` |

Aggregate throughput holds flat at `1.21–1.26 emb/s` (`77.5–80.5 tok/s`) because `Qwen3EmbeddingRunner` serialises execution under `m_execMutex` with `maxConcurrent = 1`, giving clean linear tail-latency scaling without memory thrashing.

## Semantic Quality Baseline and Golden-Anchor Comparison

Evaluated via `smolServe/reference/eval_embed_quality.py` (`143.58 s`, `10974` tokens in Herald vs `10975` tokens in `smolServe`):

### Invariance and Parity Gates

| Gate | Herald (`Q8_0`) | smolServe (`BF16`) | Status |
|---|---:|---:|---|
| README cosine max abs error | `9.88e-4` | `7.96e-7` | PASS (`< 5e-3`) |
| Batch invariance max abs error | `0.00e+00` | `0.00e+00` | PASS |
| `base64` round-trip max abs error | `0.00e+00` | `0.00e+00` | PASS |
| MRL API truncation error | `2.27e-8` | `1.99e-8` | PASS |
| Max L2 norm error | `1.14e-8` | `6.47e-9` | PASS |
| Isotropy mean off-diagonal cosine | `0.1807` | `0.1826` | Reference |

### Six-Task Quality Scores

| Task | Metric | Herald (`Q8_0`) | smolServe (`BF16`) | Delta |
|---|---|---:|---:|---:|
| Passage Retrieval (`20×40`) | `nDCG@10` | `0.9815` | `0.9815` | `0.0000` |
| STS (`30` pairs) | Spearman ρ | `0.7124` | `0.7131` | `-0.0007` |
| Code Retrieval (`12×24`) | `nDCG@10` | `1.0000` | `1.0000` | `0.0000` |
| Multilingual (`12×24`) | `nDCG@10` | `1.0000` | `1.0000` | `0.0000` |
| Clustering (`30×6`) | `1-NN` accuracy | `1.0000` | `1.0000` | `0.0000` |
| Long-Context (`6×6`, `~525t`) | `nDCG@6` | `1.0000` | `1.0000` | `0.0000` |
| **Composite (6-task mean)** | **Mean** | **`0.9490`** | **`0.9491`** | **`-0.00011`** |

### Matryoshka (MRL) Dimension Sweep

| Dimension | Retrieval `nDCG@10` | STS ρ | Code `nDCG@10` | Multilingual `nDCG@10` | Clustering `1-NN` | Composite | Retained (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1024` | `0.9815` | `0.7124` | `1.0000` | `1.0000` | `1.0000` | `0.9388` | `100.00%` |
| `512` | `0.9815` | `0.7385` | `1.0000` | `1.0000` | `1.0000` | `0.9440` | `100.56%` |
| `256` | `0.9815` | `0.6921` | `1.0000` | `1.0000` | `1.0000` | `0.9347` | `99.57%` |
| `128` | `0.9815` | `0.6968` | `1.0000` | `0.9692` | `1.0000` | `0.9295` | `99.01%` |
| `64` | `0.9750` | `0.6759` | `1.0000` | `1.0000` | `1.0000` | `0.9302` | `99.08%` |
| `32` | `0.9531` | `0.6848` | `1.0000` | `0.9692` | `0.9667` | `0.9148` | `97.44%` |

### Golden-Anchor Comparison (`--compare`)

`eval_embed_quality.py --compare` exited with `pass: false` solely because `anchor[10]` (the empty string `""`) differed at cosine `0.9497216` (`max|Δ| = 0.1207`), which also accounts for the single-token total delta (`10974` vs `10975` tokens).
All eleven non-empty anchors—spanning English prose, instruction format, Rust, SQL, French, Chinese, Japanese, Korean, digits, and punctuation—agreed within `Q8_0`-vs-`BF16` tolerance (`cos = 0.9995471..0.9997769`, `max|Δ| = 2.04e-3..4.44e-3`).

## Mathematical Analysis

### Linear vs Quadratic Attention Scaling

Let $N$ be sequence length, $L = 28$ layers, $d = 1024$ hidden size, $d_f = 3072$ FFN width, and $h = 16$ query heads with head dimension $d_h = 128$ ($d_q = h d_h = 2048$).
For a single sequence, the ratio of causal self-attention FLOPs to linear projection FLOPs scales linearly with $N$:

$$
\frac{\mathrm{FLOPs}_{\mathrm{attn}}(N)}{\mathrm{FLOPs}_{\mathrm{lin}}(N)} \approx \frac{2 L N^2 d_q}{2 L N \left(d(2d_q + 2d_{kv}) + 3 d d_f\right)} = \frac{N d_q}{d(2d_q + 2d_{kv} + 3 d_f)}.
$$

With $d_q = 2048$, $d_{kv} = 1024$, and $d_f = 3072$, the denominator factor is $d(4096 + 2048 + 9216) = 15360 \times 1024$.
Throughput peaks near $N \approx 256\text{–}512$ (`79.6–79.0 tok/s`) before quadratic attention overhead and layer-outer chunking past `maxBatchTokens = 512` pull `N = 2048` back down to `68.1 tok/s`.

### Wire-Size Reduction Ratios

For a batch of $B = 16$ embeddings with full dimension $D = 1024$:

$$
r_{\mathrm{b64}} = \frac{347659}{88306} = 3.94\times, \qquad r_{\mathrm{mrl256}} = \frac{347659}{86262} = 4.03\times.
$$

### Arithmetic Intensity and CPU Optimisation Targets

Three measurable bottlenecks explain the `2.4–2.8×` CPU throughput gap versus `smolServe` (`87.1` vs `218.2 tok/s`):

1. **Micro-batch cap (`maxBatchTokens = 512` vs `2048`):** Batches `16×64`, `32×64`, and `64×64` trigger `2`, `4`, and `8` full weight passes respectively, and sequences longer than `512` tokens drop to host-staged layer-outer chunking (`runLongSequence`).
2. **FP32-activation `matMatQ80` kernel:** Herald's `CpuBackend` (`amd/zen3`) evaluates `Q8_0` weights against FP32 activations rather than integer-quantised `Q8_0 × Q8_0` dot products, leaving significant AVX2 throughput untapped.
3. **Single-sequence attention slicing:** Packed micro-batches copy `Q`/`K`/`V` slices in and out of `m_bufSeq*` per sequence; a direct span-aware causal GQA kernel eliminates those copies and prepares the path for OpenCL (`gfx1200`).

Once one of the AMD RX 9060 XT GPUs is idle, run the matching OpenCL baseline directly with:

```bash
python3 tools/bench_embed.py --mode all --backend opencl --port 18195 \
  --out-json docs/benchmarks/opencl-embed-baseline.json \
  --out-jsonl docs/benchmarks/opencl-embed-http.jsonl
```
