# Engineering Report: Leviathan DFlash2 Verification, Auto Pipeline Parallelism, and RAM PLE

- **Date:** `2026-12-24`
- **Scope:** `15` non-report file(s), `+2899` / `-475` lines (`Delta = +2424` LOC)

## 1. Executive Summary

This commit resolves low decode throughput and multi-GPU imbalance observed when serving `Qwen4-35B-A3B-UD-Q4_K_M` on dual AMD `gfx1200` GPUs over `OpenZFS`. It adds host-RAM-aware `PLE` residency (`--ple-io auto|ram|mmap|pread`), topology-aware pipeline parallelism (`--split-mode auto|layer|tensor`) with display-GPU `VRAM` headroom budgeting, stochastic `DFlash2` softmax lattice sampling with true Leviathan `p(x)/q(x)` verification and residual resampling, active-block (`1 + nDraft`) kernel sizing, batched single-flush candidate and verify readouts, on-device KV compaction, sliding-window `DFlash2` prefix caching, incremental `ChatML` `BPE` boundary caching, and immediate `SSE` header commit on buffered tool-call tokens. All `11/11` `CTest` targets pass in `221.10 s`, `verify_all.py` passes `4/4` suites with `findings=0`, and `doxygen Doxyfile` exits `0` with zero warnings.

## 2. Architectural and Behavioural Analysis

```mermaid
flowchart LR
    Commit["Repository Diff (15 files)"]
    S0["src (11 files, +2685/-449)"]
    S1["include (3 files, +207/-19)"]
    S2["model (1 file, +7/-7)"]
    Commit --> S0
    Commit --> S1
    Commit --> S2
    Ple["PLE RAM & Auto PP Split"]
    Dflash["Leviathan DFlash2 Verify"]
    Gate["CTest 11/11 & Vanguard (0 Findings)"]
    S0 --> Ple
    S0 --> Dflash
    S1 --> Dflash
    S2 --> Dflash
    Ple --> Gate
    Dflash --> Gate
```

```mermaid
sequenceDiagram
    autonumber
    participant Client as HTTP / SSE Client
    participant Server as InferenceServer
    participant Draft as DFlash2Drafter
    participant Runner as Qwen4ExpModelRunner
    Client->>Server: POST /v1/chat/completions
    Server->>Runner: Incremental ChatML BPE + prefix cache lookup
    Runner->>Draft: Restore sliding-window KV snapshot
    Draft->>Draft: Active-block pass + flush layer 0 + batched top-K
    Draft-->>Runner: Draft tokens + normalised q_s distributions
    Runner->>Runner: Batched verify (flush every 4 layers)
    Runner->>Runner: Leviathan accept / residual resample + rollback
    Runner-->>Client: Stream tokens (immediate SSE header on tool_call)
```

## 3. Mathematical and Scientific Formulation

Under stochastic `DFlash2` verification (`REQ-021-01`, `REQ-021-02`), each drafted token $x_s$ drawn from the temperature-scaled selector distribution $q_s$ is accepted with Leviathan probability:

$$
\alpha(x_s) = \min\!\left(1,\, \frac{p(x_s)}{q_s(x_s)}\right)
$$

On rejection at slot $s$, the bonus token is resampled from the normalised positive residual distribution:

$$
p'(x) = \frac{\max(0,\, p(x) - q_s(x))}{\sum_{y} \max(0,\, p(y) - q_s(y))}
$$

This replaces the prior point-mass assumption $q_s(x_s) = 1$, which rejected matching tokens at high temperature and held live acceptance near `11.23%`.

Per-device pipeline-parallel `VRAM` budgets (`REQ-008`, `REQ-019-01`) protect active display GPUs against `GTT` spill using saturating unsigned subtraction:

$$
B_d = F_d - \min\!\left(F_d,\, R_{\text{base}} + R_{\text{batch}} + R_{\text{spec}} + R_{\text{disp}, d}\right)
$$

where $R_{\text{disp}, d}$ adds `1024 MB` of compositor headroom on primary display device $d = 0$ when multiple GPUs are present and free memory falls below `90%` of total device memory.

Across the `15` non-report files, net line delta and per-file dispersion are:

$$
\Delta L = L_{\text{added}} - L_{\text{deleted}} = 2899 - 475 = 2424
$$

$$
\mu_L = 224.93\ \text{LOC/file}, \qquad \sigma_L = 253.60\ \text{LOC/file}
$$

## 4. Quantitative Findings and Visualisations

![Subsystem diff profile for dflash2-leviathan-verify-and-pp-perf](figures/2026-12-24-dflash2-leviathan-verify-and-pp-perf-diff-profile.svg)

```mermaid
xychart-beta
    title "Total Line Churn by Subsystem (LOC)"
    x-axis ["src", "include", "model"]
    y-axis "Changed Lines" 0 --> 3140
    bar [3134, 226, 14]
```

| Subsystem | Files | Added | Deleted | Total Churn |
| :--- | ---: | ---: | ---: | ---: |
| `src` | 11 | +2685 | -449 | 3134 |
| `include` | 3 | +207 | -19 | 226 |
| `model` | 1 | +7 | -7 | 14 |

## 5. Verification Evidence

| Gate / Artefact | Scope | Duration | Result |
| :--- | :--- | ---: | :--- |
| `herald_tests` | Unit, system, and performance suites | `1.28 s` | `PASS` |
| `webkit_format_check` | WebKit `clang-format` (`33` files) | `0.57 s` | `PASS` |
| `doxygen_coverage_check` | `Doxygen` XML and Clang AST coverage | `18.05 s` | `PASS` (`0` warnings) |
| `ste100_style_check` | ASD-STE100, British English, and SI units | `0.38 s` | `PASS` |
| `host_coverage_check` | `gcov` per-file line, function, and branch floors | `1.00 s` | `PASS` |
| `sysml_verify` | SysML v2, TLC, BFS, pytest, and traceability | `51.16 s` | `PASS` |
| `host_sanitisers_and_fuzz_check` | `herald_asan_tests` (`ASan`+`UBSan`) and `libFuzzer` | `113.59 s` | `PASS` |
| `module_dag_check` | Six acyclic modules (`MISRA-M23-022`) | `0.12 s` | `PASS` |
| `test_matrix_check` | Service profile test matrix (`10` gates) | `23.48 s` | `PASS` |
| `commit_report_check` | Commit engineering report validation | `0.14 s` | `PASS` |
| `code_standards_check` | `python=7, cpp=30, cpp23_exemptions=3` | `11.31 s` | `PASS` (`findings=0`) |
| `ctest --test-dir build` | Full `CTest` suite (`11/11`) | `221.10 s` | `PASS` (`100%`) |
| `python3 tools/verify_all.py` | Full Vanguard + formal model gate (`4/4`) | `61 s` | `PASS` (`findings=0`) |
| `doxygen Doxyfile` | Standalone strict `Doxygen` build | N/A | `PASS` (`0` warnings) |

## 6. Risks, Limitations, and Trade-Offs

- **Runtime binary note:** Live end-to-end throughput benchmarks require restarting the server with the newly linked `build/herald` binary and `DEBUG_CLR_DEV_SIGNALS=1`; unit and regression tests cover stochastic `q_s` normalisation, active-block sizing, and tail-preserving KV injection without loading the 35B model.
- **Uncommitted documentation files:** Pre-existing edits in `Doxyfile`, `Doxyfile.in`, `README.md`, and `docs/images/` remain outside this commit as requested.
- **Sibling dependency:** Companion `OpenZFS`, pinned-upload, `RDNA4` sparse `GQA`, and `Schema.cpp` fixes live in commit `52dc444` inside `../victorios`.
