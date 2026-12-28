# Blocking transfers in Qwen4 decode

The [archived instrumented run](QWEN4_GFX1200_REGRESSION.md#decode-investigation-with-the-same-gguf-and-context)
covered 285 passes with an 18/22 layer split. The first stage and residual handoff took a median 9.418 ms.
The second stage, final mixing and hidden vector read took 11.147 ms.
These figures include dispatch and queue waits. Neither isolates transfer latency.

## Dependencies

The output device needs the first device's residual. The peer vocabulary projection needs the final hidden vector.
The devices have separate contexts. Each host read still waits for the producing queue.
Each destination can accept its write before Herald submits the dependent kernels on the same in-order queue.

| Handoff | Bytes per direction | Earlier blocking calls | Eligible staged path |
|---|---:|---:|---:|
| Residual | 32,768 | Read and write | Read |
| Hidden vector | 8,192 | Read and write | Read |

These counts exclude embedding, sampling, staging wraparound and any synchronous fallback.
The two handoffs still move 81,920 bytes per token. They use the same floating-point representation.
The projection flush still submits local work before the peer upload.

## Lifetime and validation

The existing asynchronous transfer can borrow a small source until completion.
Decode reuses host scratch and can exit early on error.
Under `REQ-019-19`, the staged transfer copies the input before returning.

The OpenCL backend appends to its existing 65,536-byte mapped allocation.
The latest event covers preceding writes on the same in-order queue.
An existing successful blocking read on that queue retires the window without another wait.
Wraparound and synchronous staging reuse require confirmed completion. A failed wait prevents reuse.

Oversized transfers, pinned destinations and unavailable staging or event support use the synchronous path.
The CPU backend also uses this fallback.
Library tests check caller mutation, failed enqueues, failed waits, bounds and release counts.

## Offline evidence

A sanitised CPU replay supplied 95 pairs of residual and hidden uploads to the staging helper.
The mock queue delayed consumption until a simulated blocking read on the corresponding queue.
The replay checked all 190 submitted spans after overwriting the caller's source.
It recorded 190 releases and zero explicit event waits for that sequence.

A further 20,000 trials varied size, injected failures and forced wraparound.
All 17,099 successful events across the two runs had matching releases.
These counts exclude device execution and driver timing.
The historical [decode budget](QWEN4_DECODE_BUDGET.md) leaves 4.902 ms per token to reach 60 tokens/s.
The replay cannot establish how much of that gap this change closes.
