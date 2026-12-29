# Herald

![HMS Herald](docs/images/herald.webp)

Herald is a fast, local, OpenAI-compatible HTTP inference server for GGUF models. It compiles in C++23 with zero third-party C++ dependencies and runs on CPU or OpenCL GPUs.

## Features

- **Drop-in OpenAI API:** Serve `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, and `GET /metrics`.
- **Streaming responses:** Emit Server-Sent Events (`SSE`) tokens in real time with `stream: true`.
- **Tool calling:** Support native OpenAI `tools`, `tool_choice`, and `tool_calls` for Qwen3.5 and Qwen4 models.
- **Structured outputs:** Constrain token generation to match `json_object` or `json_schema` response formats.
- **Reasoning extraction:** Parse `<think>...</think>` blocks into the `reasoning_content` response field.
- **GGUF v3 models:** Run `Qwen3.5` and sharded `Qwen4` MoE models directly from disk.
- **Flexible hardware:** Auto-detect OpenCL GPUs (`amd/gfx1200` and generic profiles) or fall back to CPU.
- **Caching and speed:** Reuse conversation prefixes, quantise the KV cache, and enable speculative decoding.
- **Built-in observability:** Expose Prometheus metrics on `GET /metrics` and compact JSON request logs.

## Prerequisites

- **C++23 compiler:** `g++` or `clang++` supporting `ISO/IEC 14882:2024`.
- **Build tools:** `CMake >= 3.22`, `Ninja`, and `Python 3`.
- **VictoriOS libraries:** Check out `../victorios/userspace/libs` next to Herald, or pass `-DVICTORIOS_LIBS_DIR=<path>`.
- **OpenCL (optional):** Install a system `libOpenCL.so` runtime for GPU acceleration (Herald loads it via `dlopen`).

## Quick Start

### 1. Build

Configure and compile Herald in Release mode:

```bash
cmake -S . -B build -G Ninja
cmake --build build -j
```

Pass `-DVICTORIOS_LIBS_DIR=/path/to/victorios/userspace/libs` if VictoriOS lives outside the default sibling directory.

### 2. Start the server

Run Herald with any supported GGUF model:

```bash
./build/herald --model /path/to/model.gguf
```

Herald listens on `http://127.0.0.1:8080` and selects OpenCL automatically when available. Pass `--backend cpu` to force CPU execution.

### 3. Send a request

Send a chat completion request with `curl`:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [
      {"role": "user", "content": "Hello! Give me a one-line greeting."}
    ]
  }'
```

Add `"stream": true` to the JSON body to stream tokens over `SSE`. Point any OpenAI-compatible client or `SDK` at base URL `http://127.0.0.1:8080/v1`.

## Strict structured output

Set `response_format` in a chat completion request to constrain Qwen3.5 or Qwen4 to a JSON schema.

```json
{
  "model": "local",
  "messages": [{"role": "user", "content": "Is 17 prime?"}],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "primality",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"prime": {"type": "boolean"}},
        "required": ["prime"],
        "additionalProperties": false
      }
    }
  }
}
```

Read the JSON text from `choices[0].message.content`. For streaming, concatenate `delta.content` values. Parse the result only when `finish_reason` is `stop`. A `length` result can contain incomplete JSON.

- Use an object at the root. List every property in `required` and set `additionalProperties` to `false` on each object. Each object can have up to 64 properties.
- Use scalar types, nullable type pairs, nested objects, arrays with `items`, nested `anyOf` or local references to typed entries in the root `$defs`.
- Use `minimum` and `maximum` for numbers and `minItems` and `maxItems` for arrays. Single scalar types also accept `const` or `enum` with up to 64 values.
- Herald rejects unsupported assertions, active tools and custom stop sequences with HTTP 400. Strict decoding disables thinking and speculative decoding. Qwen4 filters vocabulary scores on the host, which can reduce throughput.

## HTTP Endpoints

| Method & Path | Purpose |
|---|---|
| `POST /v1/chat/completions` | Run chat completion (streaming or non-streaming). |
| `GET /v1/models` | List the active model identifier (`--model-id`). |
| `GET /health` | Return service health and readiness status. |
| `GET /metrics` | Expose Prometheus counters and latency histograms. |

## Common Recipes

### Multi-GPU and long context

Use all detected GPUs, expand context to 32768 tokens, and quantise the KV cache:

```bashv
./build/herald \
  --model /path/to/model.gguf \
  --gpus auto \
  --max-context 32768 \
  --kv-cache-type q4_0 \
  --ubatch 1024
```

### Reasoning models

Enable `<think>...</think>` reasoning mode by default for requests that omit thinking settings:

```bash
./build/herald --model /path/to/model.gguf --enable-thinking
```

### Speculative decoding

Enable draftless `SAM` speculative decoding, disable built-in MTP, or attach a DFlash2 draft model:

```bash
# Draftless Suffix Automaton (SAM) speculation
./build/herald --model /path/to/model.gguf --spec-type sam

# Disable built-in MTP heads
./build/herald --model /path/to/model.gguf --no-mtp

# Use an external DFlash2 draft GGUF model
./build/herald --model /path/to/model.gguf --dflash-model /path/to/dflash.gguf
```

### Authenticated network serving

Bind to all interfaces, require a Bearer token, and allow a browser origin via CORS:

```bash
./build/herald \
  --model /path/to/model.gguf \
  --host 0.0.0.0 \
  --port 8080 \
  --api-key change-me \
  --cors-origin http://localhost:3000
```

## Common CLI Options

| Flag | Default | Description |
|---|---|---|
| `--model <path>` | none | Load a GGUF v3 model file (or first shard). |
| `--host <ipv4>` | `127.0.0.1` | Set the IPv4 listen address. |
| `--port <port>` | `8080` | Set the TCP listen port. |
| `--api-key <token>` | none | Require `Authorization: Bearer <token>` on requests. |
| `--backend <mode>` | `auto` | Choose `auto`, `opencl`, or `cpu`. |
| `--gpus <auto\|N>` | `auto` | Select how many OpenCL GPUs to use. |
| `--split-mode <mode>` | `layer` | Split multi-GPU models by `layer` or `tensor`. |
| `--max-context <n>` | `2048` | Set maximum KV context length (`64..262144`). |
| `--kv-cache-type <fmt>` | `f16` | Store active KV cache as `f16`, `q8_0`, `q4_0`, or `f32`. |
| `--prefix-cache-slots <n>` | `4` | Cache up to `n` prefix snapshots (`0` disables). |
| `--ple-io <mode>` | `auto` | Select Qwen4 per-layer embedding storage with `auto`, `ram`, `mmap` or `pread`. |
| `--ubatch <n>` | `512` | Set prefill microbatch size (`64..2048`). |
| `--enable-thinking` | off | Enable thinking mode by default. |
| `--spec-type <mode>` | `off` | Set `off`, `pld`, `sam`, `prompt-lookup`, `ngram-simple`, or `ngram-map-k`. |
| `--no-mtp` | MTP on | Disable built-in Multi-Token Prediction heads. |
| `--log-requests` | on | Emit compact JSON access logs (`--no-log-requests` disables). |

Run `./build/herald --help` to list every supported flag and value range.

On OpenZFS, `--ple-io auto` checks available host memory after weight uploads.
If two table copies and a reserve of 8589934592 bytes exceed available memory, Herald uses positional reads.
Other file systems use mapped rows in automatic mode. Explicit modes override this decision.
Check the loaded model line for the selected mode. See `benchmarks/QWEN4_WEIGHT_LOADING.md` for startup measurements.

For the dual gfx1200 measurements, see `benchmarks/QWEN4_EMBEDDING_READS.md`.
Two runs with equal vocabulary partitions reached 55.04 and 54.95 tokens per second during decode.
Mean prefill throughput at 131072 tokens remained near 2319 tokens per second.
The private benchmark build enforced device memory limits. The standard binary does not enforce those benchmark limits.

## Architecture, Verification & Contributing

Run the test and verification suite with:

```bash
ctest --test-dir build --output-on-failure
```

Read these guides for deeper engineering details:

- **[ARCHITECTURE.md](ARCHITECTURE.md):** System design, formal models, standards citations, and module architecture.
- **`AGENTS.md`:** Model-first workflow, coding style, Doxygen rules, commit format, and verification commands.

## Why Herald?

The name continues a Royal Navy ship theme and honours HMS *Herald* ([HMS Herald](https://en.wikipedia.org/wiki/HMS_Herald_(1824))). A herald delivers news, and Herald returns the model reply.
