# Engineering Report: Shutdown Cancellation, SSE Keep-Alive, and VRAM Budgeting

- **Date:** `2026-12-25`
- **Scope:** `21` non-report file(s), `+2581` / `-902` lines (`Delta = +1679` LOC)

## 1. Executive Summary

This commit hardens Herald against uninterruptible decode hangs, silent client disconnects inside buffered `<tool_call>` streams, unbounded default completion lengths, and asymmetric display-GPU VRAM exhaustion on dual AMD `gfx1200` systems. It wires cooperative `m_shutdownRequested` cancellation from `cancelQueuedSlots()` into every `Qwen4Exp` and `Qwen35` prefill and decode loop, adds non-blocking `POLLERR | POLLHUP` socket probes with `32`-token `WHATWG HTML §9.2` SSE keep-alive comments, replaces `O(N^2)` tag and stop-sequence scans with incremental tail offsets, adds `--default-max-tokens` (`16384` default), reserves `1536 MiB` display headroom on any GPU with under `90%` free VRAM, collapses cold-prefill caching to one end-of-prefill snapshot, and tightens the `DFlash2` Sparse-MoE circuit-breaker. It also integrates the `IQ*` / `TP` / `DFlash2` runner updates and syncs `vanguard.toml` and `fuzz_request_handler.cpp` with split sibling library translation units. All `11/11` `CTest` targets, `4/4` `verify_all.py` gates, and standalone `Doxygen` pass with zero warnings.

## 2. Architectural and Behavioural Analysis

```mermaid
flowchart LR
    Commit["Staged Diff (21 files)"]
    Run["runner (13 files): cancel, headroom, prefill, DFlash2, TP"]
    Srv["server (2 files): POLLERR/POLLHUP & SSE keep-alive"]
    Typ["types (2 files): O(1) closing-tag scan"]
    App["app (1 file): --default-max-tokens CLI"]
    Test["tests & model & config (3 files + fuzz)"]
    Commit --> Run
    Commit --> Srv
    Commit --> Typ
    Commit --> App
    Commit --> Test
    Gate["CTest 11/11 & Vanguard (0 Findings)"]
    Run --> Gate
    Srv --> Gate
    Typ --> Gate
    App --> Gate
    Test --> Gate
```

```mermaid
sequenceDiagram
    autonumber
    participant Client as HTTP/SSE Client
    participant Tcp as TcpServer
    participant Srv as InferenceServer
    participant Dec as Qwen4Exp / Qwen35
    Client->>Tcp: POST /v1/chat/completions (stream=true)
    Tcp->>Srv: handleRawRequestWithSink()
    Srv->>Dec: generateStreaming()
    Dec-->>Srv: Empty sentinel (token 1 buffered)
    Srv-->>Tcp: HTTP 200 text/event-stream + role delta
    Client--xTcp: TCP disconnect during <tool_call>
    Note over Dec: 32 silent buffered tokens elapsed
    Dec-->>Srv: Empty keep-alive probe
    Srv-->>Tcp: ": keep-alive\n\n"
    Tcp->>Tcp: isSocketErrorOrHangup(fd) == true
    Tcp-->>Srv: return false (sink broken)
    Dec->>Dec: cancelled=true, stop loop immediately
```

## 3. Mathematical and Scientific Formulation

Display-GPU headroom is now reserved on any device index $d$ whose reported free VRAM falls below `90%` of total device memory:

$$
H_{\text{disp}}(d) =
\begin{cases}
1536\ \text{MiB}, & 0 < F_d < 0.9 \cdot M_d \\
0, & \text{otherwise}
\end{cases}
$$

$$
B_d = \max\!\bigl(0,\; F_d - (R_{\text{base}} + H_{\text{disp}}(d))\bigr)
$$

Buffered `<tool_call>` keep-alive probing triggers every $N_{\text{ka}} = 32$ consecutive silent tokens once headers are committed, bounding undetected peer disconnects without flooding active streams:

$$
\text{emitKeepAlive} \iff \text{emittedStreamEvent} \land (c_{\text{silent}} \ge 32)
$$

The tightened `DFlash2` Sparse-MoE circuit-breaker warms up over $3$ blocks and trips a $96$-token cooldown after $2$ consecutive blocks exceeding the `102%` single-token latency floor:

$$
100 \cdot t_{\text{ema,blk}} > 102 \cdot t_{\text{ema,single}} \quad \lor \quad a_{\text{blk}} = 0
$$

Across the `21` non-report files, total line churn and net delta are:

$$
\Delta L = L_{\text{added}} - L_{\text{deleted}} = 2581 - 902 = 1679
$$

$$
C_{\text{total}} = L_{\text{added}} + L_{\text{deleted}} = 3483, \qquad \mu_C = \frac{3483}{21} \approx 165.86\ \text{LOC/file}
$$

## 4. Quantitative Findings and Visualisations

```mermaid
xychart-beta
    title "Total Line Churn by Subsystem (LOC)"
    x-axis ["src", "include", "model", "config_and_fuzz"]
    y-axis "Changed Lines" 0 --> 3500
    bar [3377, 83, 12, 11]
```

| Subsystem | Files | Added | Deleted | Total Churn |
| :--- | ---: | ---: | ---: | ---: |
| `src` | 14 | +2498 | -879 | 3377 |
| `include` | 4 | +66 | -17 | 83 |
| `model` | 1 | +6 | -6 | 12 |
| `vanguard.toml` & `verification` | 2 | +11 | -0 | 11 |
| **Total** | **21** | **+2581** | **-902** | **3483** |

## 5. Verification Evidence

| Gate / Artefact | Scope | Duration | Result |
| :--- | :--- | ---: | :--- |
| `herald_tests` | Unit, system, performance, and `3` new regression tests | `1.58 s` | `PASS` |
| `ctest --test-dir build` | Full `CTest` suite (`11/11`, incl. ASan/UBSan + fuzz) | `233.11 s` | `PASS` (`100%`) |
| `python3 tools/verify_all.py` | SysML v2, TLC, BFS (`8352` states), pytest (`42`), standards (`4/4`) | `65 s` | `PASS` (`findings=0`) |
| `doxygen Doxyfile` | Standalone strict `Doxygen` build | N/A | `PASS` (`0` warnings) |
| `bash -n run_herald_qwen4.sh` | Launcher script syntax check | N/A | `PASS` |

## 6. Risks, Limitations, and Trade-Offs

- **Graceful stop preserves HTTP `429`:** `writeClientChunk()` checks only `POLLERR | POLLHUP` rather than `m_stopRequested` so shutdown-woken queued requests still receive their `429 Too Many Requests` envelope while active generation loops exit via `m_shutdownRequested`.
- **Single end-of-prefill snapshot:** Dropping mid-prompt `sysEnd` and `histEnd` captures eliminates redundant blocking readbacks during cold prefill while preserving live linear continuation and prior-turn prefix reuse across all `4` LRU slots.
- **Uncommitted external and doc files:** Pre-existing edits in `Doxyfile`, `Doxyfile.in`, `README.md`, and `docs/images/` remain outside this commit. Companion `OpenCLBackend` fixes (`64 KiB` pinned staging cap and live `deviceTopology()` free-VRAM tracking) live in `../victorios/userspace/libs/opencl/` alongside unrelated WIP in that repository, and updated launcher defaults (`GSQ=0`, `SPLIT_MODE=auto`, `DFLASH_MODEL=none`, `DEFAULT_MAX_TOKENS=16384`) live in `~/Scripts/run_herald_qwen4.sh`.
