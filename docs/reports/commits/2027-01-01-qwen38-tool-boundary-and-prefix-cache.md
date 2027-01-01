# Fix Qwen3.8 tool-call reasoning leak and turn-boundary prefix caching

## Executive Summary

Herald now terminates active think blocks upon confirmed `<tool_call>` headers and absorbs a single trailing stray `</think>` tag.
`RequestHandler` now preserves incoming `messages[].reasoning_content` for multi-turn tool replay.
`Qwen4ExpModelRunner` now detects Qwen3.8's native `<tool_response>` ChatML template from GGUF metadata instead of assuming Qwen4's `<|im_start|>tool` format.
It also captures pinned system and history prefix checkpoints at ChatML turn boundaries so `\n` versus `\n\n` BPE merges no longer invalidate multi-turn prefix reuse.

## Architecture and behaviour

```mermaid
flowchart LR
    A["System + tools boundary"] --> B["Pinned system snapshot"]
    B --> C["History turn boundary"]
    C --> D["History snapshot"]
    D --> E["Trailing think prompt"]
    E --> F["StreamingThinkingParser"]
    F --> G["Confirmed tool header exits think"]
    G --> H["StreamingToolCallParser"]
```

On `Qwen3.8-Flash-Next`, Turn 1 ends with `<think>\n` (`[248068, 198]`).
When Turn 2 omits `reasoning_content`, `appendQwen38AssistantMessage` emits `<think>\n\n</think>\n\n`, merging `\n\n` into token `271`.
Capturing snapshots at `systemPrefixChars` and `historyPrefixChars` stops that trailing token difference from invalidating the entire cached prompt prefix.
Confirmed `<tool_call><function=` or `<tool_call>{` headers inside `Phase::InThinking` route directly to `StreamingToolCallParser`, while plain `<tool_call>` prose stays inside reasoning.

## Mathematical analysis

Let $N_{\text{prompt}}$ be the total prompt token count and $N_{\text{hist}}$ the history checkpoint token count before the trailing generation prompt.
The multi-turn prefix-hit ratio $h$ and remaining uncached prefill fraction $r$ are:

$$
h = \frac{N_{\text{hist}}}{N_{\text{prompt}}}, \qquad r = 1 - h = \frac{N_{\text{prompt}} - N_{\text{hist}}}{N_{\text{prompt}}}
$$

For a `35589`-token follow-up turn extending a `35178`-token history checkpoint, $h \approx 0.9885$ and $r \approx 0.0115$.
Only the new turn delta requires prefill instead of reprocessing the full conversation history.

## Quantitative findings

```mermaid
xychart-beta
    x-axis ["Before (token 35179 miss)", "After (history checkpoint)"]
    y-axis "Tokens prefilled on 35589-token follow-up" 0 --> 40000
    bar [35589, 411]
```

On the reported multi-turn trace (`35180` to `36934` prompt tokens), prefix misses forced `37.8 s` to `39.5 s` prefill per turn at `~940` tokens per second.
Reusing the prior turn's history checkpoint eliminates roughly `98.8%` of redundant prefill work on subsequent turns.

## Verification and limits

`REQ-016-06` covers implicit tool-call think termination, stray `</think>` absorption, and incoming `reasoning_content` parsing.
`REQ-019-42` covers metadata-driven Qwen3.8 versus Qwen4 ChatML template selection.
`REQ-019-43` covers system and history turn-boundary prefix snapshots and system checkpoint preservation while free cache slots remain.
All `147` requirements, `549` traced symbols, `verify_all.py` (`4/4`), and all `11` parallel `CTest` gates passed in `83.87 s`.
Live multi-turn server runs should be rechecked after restarting Herald to confirm `cached_tokens > 0` on the deployed `Qwen3.8` checkpoint.
