# Engineering Report: Qwen4Exp Long-Context Optimisations and Vanguard 1705c03 Adherence

- **Date:** `2026-12-23`
- **Scope:** `50` non-report file(s), `+3848` / `-1044` lines (`Delta = +2804` LOC)
- **Subsystem:** `model/`, `src/`, `include/`, `tools/`, `verification/`, `CMakeLists.txt`, `vanguard.toml`
- **Requirements Impacted:** `REQ-001`..`REQ-021-03` (primary focus: `REQ-007-01`, `REQ-019-01`, `REQ-019-02`)
- **Status:** Verified (`10/10` CTest targets green, `verify_all.py` `4/4` suites green, `code-standards` `0` findings, `ste100` `0` violations, Doxygen `0` warnings)

## 1. Executive Summary

This commit resolves long-context Qwen4Exp stalls above `32768` tokens and brings Herald into adherence with Vanguard `1705c03`. Previously, a hardcoded `32768`-token `VRAM` cap spilled the entire `KV` cache onto `PCIe`, every turn re-uploaded and re-downloaded full prefix snapshots inside prefill timing, and Layer-1 `PLE` batch uploads blocked mid-queue. This change replaces the hardcoded cap with free-`VRAM`-aware geometric `KV` growth and `--no-kv-streaming`, adds live post-decode prefix continuation, skips append-only `KV`/`QSA` uploads on partial rollback, extends prefix snapshots in place or by delta slice, unpacks `FP16` recurrent state on-`GPU`, hoists parallel `PLE` batch pre-uploads, and enables adaptive dual-`GPU` micro-chunking (`REQ-019-01`, `REQ-019-02`). Alongside those runtime improvements, this commit bumps `tools/vanguard` to `https://github.com/JNUK-AI/Vanguard.git` at `1705c03`, decomposes all `21` coarse requirements into `76` traceable parent and atomic leaf requirements (`REQ-001`..`REQ-021-03`), adds a self-contained `libFuzzer` harness (`fuzz_request_handler`), closes the pre-existing `DFlash2Drafter.cpp` sanitiser omission (`11/11` `src/[A-Z]*.cpp` files), activates per-file `gcov` floors, enables incremental Clang-AST Clean Code and `MISRA C++:2023` enforcement (`Types.cpp`, `ResponseSerializer.cpp`, `vanguard_hooks.py`), configures the `service` test matrix (`9/11` categories plus `2` explicit waivers), and installs both `pre-commit` and `commit-msg` hooks. Across `50` files (`+3848` / `-1044`, net `+2804` `LOC`), every verification gate passes with zero modifications to `../victorios`.

## 2. Architectural and Behavioural Analysis

The Qwen4Exp execution path now preserves resident `VRAM` `KV` allocations whenever headroom permits and eliminates redundant full-history transfers across consecutive turns. Vanguard `1705c03` gates wrap every model, formatting, documentation, fuzzing, sanitiser, coverage, test-matrix, and code-standards stage.

```mermaid
flowchart LR
    Req["Incoming Turn Prompt"] --> Live{"Live Tokens Strict Prefix?"}
    Live -- "Yes (non-MTP/DFlash)" --> Cont["Zero-Restore Direct Continuation"]
    Live -- "No" --> Best["Longest Cached Snapshot P_k"]
    Best --> Part{"P_k Prefix of Live Tokens?"}
    Part -- "Yes" --> SkipKV["Restore Recurrent State Only (Skip KV/QSA)"]
    Part -- "No" --> Full["Full Snapshot Restore (On-GPU F16->F32 SSM)"]
    Cont --> Prefill["Batched Prefill (Hoisted Parallel PLE + Flush)"]
    SkipKV --> Prefill
    Full --> Prefill
    Prefill --> Snap["Delta / In-Place Snapshot Capture"]
```

For commit verification, the installed Git hooks invoke Vanguard checks sequentially before accepting changes:

```mermaid
sequenceDiagram
    autonumber
    participant Dev as Developer or Agent
    participant Pre as pre-commit Hook
    participant Msg as commit-msg Hook
    participant VG as Vanguard 1705c03
    Dev->>Pre: Run git commit
    Pre->>VG: Run format, dag, ste100, code-standards, doxygen, sysml-verify
    VG-->>Pre: Return PASS verdict
    Pre->>Msg: Invoke commit-msg check
    Msg->>VG: Run commit-report --staged --commit-msg-file
    VG-->>Msg: Return PASS verdict
    Msg-->>Dev: Record commit
```

## 3. Mathematical and Scientific Formulation

Let $M_{\text{free}}$ denote queried free device `VRAM` in bytes, $R_{\text{safe}} = 512 \times 1024^2\ \text{B}$ the safety reserve, and $B_{\text{kv}}(N_{\text{cap}}) = 2 \cdot N_{\text{cap}} \cdot r_{\text{kv}}$ the peak per-layer `KV` allocation bytes for capacity $N_{\text{cap}}$. The tier selector keeps `KV` storage in device-local `VRAM` whenever:

$$
\bigl(\neg \text{isCpu}\bigr) \land \bigl(M_{\text{free}} \ge B_{\text{kv}}(N_{\text{cap}}) + R_{\text{safe}}\bigr) \implies \text{tier} = \text{DeviceLocal}
$$

When extending a cached prefix snapshot of length $L_p$ to target length $L_t > L_p$ under append-only `KV` semantics (`AppendOnlyKvPrefixSoundnessInv` in `PrefixCacheSync.tla`), snapshot capture transfers only the delta slice rather than the full prefix:

$$
B_{\text{delta}}(L_p, L_t) = (L_t - L_p) \cdot b_{\text{row}} + B_{\text{rec}} \ll L_t \cdot b_{\text{row}} + B_{\text{rec}}
$$

where $b_{\text{row}}$ is the per-token `KV`/`QSA` row size across layers and $B_{\text{rec}}$ is the fixed recurrent state (`convState`, `ssmState`, `pleConvHistory`, `idxKRawRing`).

For Vanguard Clean Code compliance across enrolled Python and C++23 modules, each function $f$ satisfies:

$$
M(f) = \bigl(\ell(f), p(f), d(f), c(f)\bigr) \preceq (50, 5, 4, 12)
$$

bounding body length $\ell(f)$, parameter count $p(f)$, nesting depth $d(f)$, and McCabe cyclomatic complexity $c(f)$.

Across the `50` staged non-report files spanning `6` top-level directories:

$$
\Delta L = L_{\text{added}} - L_{\text{deleted}} = 3848 - 1044 = +2804\ \text{LOC}
$$

$$
\mu_L = \frac{4892}{50} = 97.84\ \text{LOC/file}, \qquad \sigma_L = 214.26\ \text{LOC/file}
$$

## 4. Quantitative Findings and Visualisations

The companion vector `SVG` chart summarises staged churn across the `6` subsystems (`40.5%` in `model/`, `31.2%` in `src/`, `14.3%` in `include/`).

![Subsystem diff profile for qwen4exp-long-context-and-vanguard-1705c03](figures/2026-12-23-qwen4exp-long-context-and-vanguard-1705c03-diff-profile.svg)

```mermaid
xychart-beta
    title "Total Line Churn by Subsystem (LOC)"
    x-axis ["model", "src", "include", "(root)", "tools", "verification"]
    y-axis "Changed Lines" 0 --> 2000
    bar [1980, 1526, 702, 319, 183, 182]
```

| Gate ID | Category | Driver | Checks | Duration (`s`) | Peak `RSS` (`kB`) | Result |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `unit_ctest` | `unit` | `ctest` | 1 | `0.732` | `485262` | `PASS` |
| `unit_pytest` | `unit` | `command` | 42 | `6.563` | `485262` | `PASS` |
| `smoke_cli` | `smoke` | `command` | 1 | `0.002` | `485262` | `PASS` |
| `int_schemas` | `integration` | `command` | 10 | `0.287` | `485262` | `PASS` |
| `sys_e2e` | `system` | `ctest` | 1 | `0.693` | `485262` | `PASS` |
| `cov_cpp` | `coverage` | `cpp_coverage` | 2 | `0.995` | `485262` | `PASS` |
| `fuzz_request` | `fuzz` | `cpp_sanitisers` | 1 | `8.784` | `485262` | `PASS` |
| `perf_budget` | `performance` | `ctest` | 1 | `0.686` | `485262` | `PASS` |
| `sec_static` | `security` | `static_security` | 34 | `0.120` | `485262` | `PASS` |
| `resilience_tla_bfs` | `resilience` | `command` | 1 | `0.152` | `485262` | `PASS` |

| Subsystem | Files | Added (`LOC`) | Deleted (`LOC`) | Total Churn (`LOC`) |
| :--- | ---: | ---: | ---: | ---: |
| `model` | 8 | +1861 | -119 | 1980 |
| `src` | 15 | +1027 | -499 | 1526 |
| `include` | 11 | +369 | -333 | 702 |
| `(root)` | 6 | +308 | -11 | 319 |
| `tools` | 7 | +103 | -80 | 183 |
| `verification` | 3 | +180 | -2 | 182 |

## 5. Verification Evidence

- **Formal models and granularity (`python3 tools/verify_all.py`):** Exited `0` with `4/4` suites passing. `sysml-v2-lsp` and `syster` reported `0` errors across `6` files; `76/76` requirements carried `@NormativeRef` and `dependency` links; `0` orphan implementation files; `PrefixCacheSync.tla` (`0.709 s`), `HeraldServer.tla` (`1.659 s`), and `ToolCallParser.tla` (`0.712 s`) passed `TLC`; Python `BFS`/`SCC` verified `8352` states, `10440` transitions, `8/8` invariants, and `3/3` temporal properties.
- **CTest suite (`ctest --test-dir build --output-on-failure`):** `10/10` passed in `192.33 s` (`herald_tests` `0.81 s`, `webkit_format_check` `0.52 s`, `doxygen_coverage_check` `15.22 s`, `ste100_style_check` `0.17 s`, `host_coverage_check` `0.96 s`, `sysml_verify` `49.03 s`, `host_sanitisers_and_fuzz_check` `93.56 s`, `module_dag_check` `0.13 s`, `test_matrix_check` `19.35 s`, `code_standards_check` `12.59 s`).
- **Sanitisers, fuzzing, and coverage:** `fuzz_request_handler` (`libFuzzer`+`ASan`+`UBSan`, `-runs=2000`, `10 s` cap) and `herald_asan_tests` (`11/11` `src/[A-Z]*.cpp` files) both passed. Coverage reached `95.9%` lines (`94/98`), `100.0%` functions (`8/8`), and `57.9%` branches (`77/133`).
- **Clean Code, `MISRA C++:2023`, and documentation:** `code-standards` passed with `python=4`, `cpp=5`, `cpp23_exemptions=0`, `findings=0` (with real Clang `AST` enabled). `ste100` passed across `11` files (`13` sentences). Standalone `doxygen Doxyfile` exited `0` with zero warnings.
- **New runtime regressions:** `testQwen4ExpLongContextAndPrefixCacheOpts()` verified `selectKvCacheTier` decisions plus multi-turn parity (`QSA` off/on, single/dual device) for live continuation, partial rollback, and delta snapshot extension/restore. `build/herald --help` confirmed `--kv-streaming|--no-kv-streaming`.

## 6. Risks, Limitations, and Trade-Offs

- **Deferred `../victorios` kernel tuning:** The optional OpenCL `herald_amd_gfx1200_gqa_batch_sparse` 8-head `GQA` tiling optimisation lives in sibling repository `../victorios` and remains deferred.
- **Incremental `code-standards` and `ste100` rollout:** Legacy C++ runners (`Qwen4ExpRunner`, `Qwen35Runner`, `RequestHandler`, `TcpServer`, `InferenceServer`, `ToolCalling`, `DFlash2Drafter`, `ModelRunner`, `Schemas.cpp`), directory-aligned namespaces (`enforce_namespace_matches_directory = false`), and top-level prose docs (`README.md`, `AGENTS.md`, `ARCHITECTURE.md`) migrate incrementally in follow-up changes.
- **Headless service waivers:** `usability` and `accessibility` are explicitly waived in `vanguard.toml` because Herald is a headless `HTTP/1.1` inference service without a graphical or interactive user interface; `CLI` usage output is verified by `smoke_cli`.
- **Single-`TU` fuzz harness trade-off:** `verification/fuzz/fuzz_request_handler.cpp` includes required implementation units directly relative to the harness path so Vanguard's single-source `libFuzzer` invocation succeeds from any working directory.
- **Rollback path:** Pass `--no-kv-streaming` to forbid pinned-host `KV` fallback, or revert this commit atomically; `ENABLE_COMMIT_REPORT` activates from this commit onward so `HEAD` stays compliant.
