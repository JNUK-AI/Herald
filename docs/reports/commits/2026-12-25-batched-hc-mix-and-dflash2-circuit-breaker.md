# Engineering Report: Batched HC Fusion and DFlash2 Throughput Circuit-Breaker

- **Date:** `2026-12-25`
- **Scope:** `5` non-report file(s), `+127` / `-36` lines (`Delta = +91` LOC)

## 1. Executive Summary

This commit improves `Qwen4-35B-A3B` decode throughput and speculative stability on dual AMD `gfx1200` GPUs. It fuses `hcUpCombineQ80` inside `runHcMixPostNormBatch`, replacing three separate kernel launches per `Q8_0` Hyper-Connection mixer. It preserves the `DFlash2` sliding window with `128`-token amortised compaction slack instead of halving `m_kvCap`. It also adds `tailPMin` so slot `0` stays retained when `pMin == 0`. Finally, it adds an online wall-clock EMA circuit-breaker that bypasses `DFlash2` during low-gain Sparse-MoE stretches. All `11/11` `CTest` targets and `4/4` `verify_all.py` gates pass with zero findings.

## 2. Architectural and Behavioural Analysis

```mermaid
flowchart LR
    Commit["Staged Diff (5 files)"]
    B["Qwen4ExpBatch.cpp: hcUpCombineQ80 fusion"]
    D["DFlash2Drafter: KV slack & tailPMin (2 files)"]
    L["Qwen4ExpDecode.cpp: EMA circuit-breaker"]
    T["HeraldServerTest.cpp: unit tests"]
    Commit --> B
    Commit --> D
    Commit --> L
    Commit --> T
    Gate["CTest 11/11 & Vanguard (0 Findings)"]
    B --> Gate
    D --> Gate
    L --> Gate
    T --> Gate
```

```mermaid
sequenceDiagram
    autonumber
    participant Loop as runDflashLoop
    participant Draft as DFlash2Drafter
    participant Trunk as Qwen4ExpModelRunner
    Loop->>Draft: draftBlock(pMin=0, tailPMin=0.12)
    Draft-->>Loop: Slot 0 retained + pruned tail drafts
    Loop->>Trunk: forwardBatchVerify(fused hcUpCombineQ80)
    Trunk-->>Loop: Verified tokens + block duration
    Loop->>Loop: Compare tokUs against emaSingleUs * 1.02
    Loop->>Trunk: Bypass DFlash2 for 16..48 steps when slow
```

## 3. Mathematical and Scientific Formulation

With compaction slack $S_{\text{slack}} = 128$, `ensureKvSpace()` keeps nearly the full sliding window before shifting:

$$
K_{\text{max}} = \max(0,\, C_{\text{kv}} - N_{\text{in}} - B_{\text{blk}})
$$

$$
K_{\text{keep}} = \min\!\left(L_{\text{kv}},\, \max(0,\, K_{\text{max}} - S_{\text{slack}})\right)
$$

Slot pruning applies `pMin` to slot `0` and raises the floor on tail slots:

$$
p_{\text{eff}}(s) =
\begin{cases}
p_{\min}, & s = 0 \\
\max(p_{\min},\, p_{\text{tail}}), & s \ge 1
\end{cases}
$$

The Sparse-MoE circuit-breaker measures per-token block duration $t_{\text{tok}} = t_{\text{blk}} / (a + 1)$ against the single-token EMA $t_{\text{ema}}$:

$$
100 \cdot t_{\text{tok}} > 102 \cdot t_{\text{ema}}
$$

Two consecutive low-gain blocks trip a bypass cooldown of $16$ to $48$ single-token steps while keeping the feature tap warm.

Across the `5` non-report files, net line delta and per-file dispersion are:

$$
\Delta L = L_{\text{added}} - L_{\text{deleted}} = 127 - 36 = 91
$$

$$
\mu_L = 32.60\ \text{LOC/file}, \qquad \sigma_L = 36.84\ \text{LOC/file}
$$

## 4. Quantitative Findings and Visualisations

![Subsystem diff profile for batched-hc-mix-and-dflash2-circuit-breaker](figures/2026-12-25-batched-hc-mix-and-dflash2-circuit-breaker-diff-profile.svg)

```mermaid
xychart-beta
    title "Total Line Churn by Subsystem (LOC)"
    x-axis ["src", "include"]
    y-axis "Changed Lines" 0 --> 180
    bar [162, 1]
```

| Subsystem | Files | Added | Deleted | Total Churn |
| :--- | ---: | ---: | ---: | ---: |
| `src` | 4 | +126 | -36 | 162 |
| `include` | 1 | +1 | -0 | 1 |

## 5. Verification Evidence

| Gate / Artefact | Scope | Duration | Result |
| :--- | :--- | ---: | :--- |
| `herald_tests` | Unit, system, and performance suites | `2.17 s` | `PASS` |
| `ctest --test-dir build` | Full `CTest` suite (`11/11`) | `238.63 s` | `PASS` (`100%`) |
| `python3 tools/verify_all.py` | SysML v2, TLC, BFS, pytest, standards (`4/4`) | `56.22 s` | `PASS` (`findings=0`) |
| `doxygen Doxyfile` | Standalone strict `Doxygen` build | N/A | `PASS` (`0` warnings) |
| `opencl_tests` (`../victorios`) | Live `gfx1200` parity (`4/4`, commit `4ef6e65`) | `7.83 s` | `PASS` |

## 6. Risks, Limitations, and Trade-Offs

- **Cooldown hysteresis:** The circuit-breaker probes `DFlash2` again after `16` to `48` steps, keeping the feature tap active so predictable code spans recover acceleration.
- **Uncommitted documentation files:** Pre-existing edits in `Doxyfile`, `Doxyfile.in`, `README.md`, and `docs/images/` remain outside this commit as requested.
- **Sibling dependency:** Companion `64 kB` pinned download cap and Wave32 `head_dim` `128`/`256` `GQA` batch overrides live in commit `4ef6e65` inside `../victorios`.
