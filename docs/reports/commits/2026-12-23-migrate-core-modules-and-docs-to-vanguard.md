# Engineering Report: Migrate Core Modules and Docs to Vanguard Gates

- **Date:** `2026-12-23`
- **Scope:** `12` non-report file(s), `+1382` / `-1243` lines (`Delta = +139` LOC)
- **Subsystem:** `src/`, `include/`, `tools/`, `verification/`, `(root)` (`vanguard.toml`, `README.md`, `ARCHITECTURE.md`, `AGENTS.md`)
- **Requirements Impacted:** `REQ-001-01`, `REQ-001-03`, `REQ-002-01`, `REQ-006-02`, `REQ-014-01`
- **Status:** Verified (`11/11` CTest targets green, `verify_all.py` `4/4` suites green, `code-standards` `0` findings, `ste100` `0` violations, Doxygen `0` warnings)

## 1. Executive Summary

This commit executes Stage B of Herald's incremental migration to strict Vanguard `1705c03` enforcement across core C++23 runtime modules, the Python `TLA+` checker, and top-level project documentation. Seven additional C++23 files (`src/Schemas.cpp`, `include/herald/RequestHandler.hpp`, `src/RequestHandler.cpp`, `include/herald/TcpServer.hpp`, `src/TcpServer.cpp`, `include/herald/ModelRunner.hpp`, and `src/ModelRunner.cpp`) are refactored for Clean Code and `MISRA C++:2023` compliance, eliminating raw `new`, `reinterpret_cast`, missing Rule-of-Five declarations, implicit types, and oversized functions while preserving runtime semantics (`REQ-001-01`, `REQ-001-03`, `REQ-002-01`, `REQ-006-02`, `REQ-014-01`). In Python, `tools/check_tla.py` is decomposed into bounded helpers for `BFS` state generation, invariant evaluation, and `SCC` liveness verification. Top-level Markdown guides (`README.md`, `ARCHITECTURE.md`, `AGENTS.md`) are rewritten into active British English with `SI` units under `ASD-STE100`, with `12` verified domain acronyms registered in `verification/acronym-allowlist.json`. Coverage expands from `5` to `12` C++23 files, `4` to `5` Python files, and `1` to `4` Markdown documents (`15` `STE100` files and `274` checked sentences total). Across `12` changed files (`+1382` / `-1243`, net `+139` `LOC`), all `11/11` CTest targets and `4/4` `verify_all.py` suites pass with zero edits to `../victorios` or `tools/vanguard/`.

## 2. Architectural and Behavioural Analysis

This refactor preserves every observable `HTTP/1.1`, `JSON Schema`, `TLA+`, and admission-queue contract while tightening internal ownership, type explicitness, and helper boundaries across the enrolled modules.

```mermaid
flowchart LR
    Commit["Stage B Refactor Diff"]
    S0["src (4 files, +932/-863)"]
    Commit --> S0
    S1["tools (1 file, +313/-294)"]
    Commit --> S1
    S2["(root) (4 files, +80/-71)"]
    Commit --> S2
    S3["include (2 files, +44/-14)"]
    Commit --> S3
    S4["verification (1 file, +13/-1)"]
    Commit --> S4
    Gate["Vanguard 1705c03 Gates"]
    S0 --> Gate
    S1 --> Gate
    S2 --> Gate
    S3 --> Gate
    S4 --> Gate
```

In `TcpServer`, ownership and socket binding now route exclusively through a `PassKey`-protected constructor, `SocketHandles`, and `std::make_unique`, while `UniqueFd` explicitly implements the Rule of Five and `ModelRunner` isolates admission state behind `AdmissionQueue::configure()`.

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

For every enrolled C++23 and Python function $f$, Vanguard Clean Code enforcement checks the component-wise metric bound:

$$
M(f) = \bigl(\ell(f), p(f), d(f), c(f)\bigr) \preceq (50, 5, 4, 12)
$$

where $\ell(f)$ is function body length in lines, $p(f)$ is parameter count, $d(f)$ is maximum control-flow nesting depth, and $c(f)$ is McCabe cyclomatic complexity.

Enrollment expansion from Stage A to Stage B strictly increases verified surface area across every gate domain:

$$
\Delta N_{\text{cpp}} = 12 - 5 = +7, \qquad \Delta N_{\text{py}} = 5 - 4 = +1, \qquad \Delta N_{\text{md}} = 4 - 1 = +3
$$

$$
\Delta S_{\text{ste100}} = 274 - 13 = +261\ \text{checked sentences across } 15\ \text{files}
$$

Across the `12` staged non-report files spanning `5` top-level subsystems (`src`, `tools`, `(root)`, `include`, `verification`):

$$
\Delta L = L_{\text{added}} - L_{\text{deleted}} = 1382 - 1243 = +139\ \text{LOC}
$$

$$
\mu_L = \frac{1382 + 1243}{12} = 218.75\ \text{LOC/file}, \qquad \sigma_L = 318.59\ \text{LOC/file}
$$

## 4. Quantitative Findings and Visualisations

The companion vector `SVG` chart summarises staged churn across the `5` subsystems (`68.4%` in `src/`, `23.1%` in `tools/`, `5.8%` in `(root)`, `2.2%` in `include/`, and `0.5%` in `verification/`).

![Subsystem diff profile for migrate-core-modules-and-docs-to-vanguard](figures/2026-12-23-migrate-core-modules-and-docs-to-vanguard-diff-profile.svg)

```mermaid
xychart-beta
    title "Total Line Churn by Subsystem (LOC)"
    x-axis ["src", "tools", "(root)", "include", "verification"]
    y-axis "Changed Lines" 0 --> 1800
    bar [1795, 607, 151, 58, 14]
```

| Verification Suite | Target Scope | Duration (`s`) | Result |
| :--- | :--- | ---: | :--- |
| `herald_tests` | Unit, system, and performance checks | `0.95` | `PASS` |
| `webkit_format_check` | WebKit C++23 formatting | `0.51` | `PASS` |
| `doxygen_coverage_check` | Strict Doxygen warnings-as-errors | `15.68` | `PASS` |
| `ste100_style_check` | `15` files, `274` sentences (`ASD-STE100`) | `0.25` | `PASS` |
| `host_coverage_check` | Per-file `gcov` line and branch floors | `1.13` | `PASS` |
| `sysml_verify` | SysML v2, `TLA+`, `BFS`/`SCC`, and traceability | `196.22` | `PASS` |
| `host_sanitisers_and_fuzz_check` | `herald_asan_tests` (`11/11`) and `fuzz_request_handler` | `112.50` | `PASS` |
| `module_dag_check` | Acyclic dependency graph | `0.09` | `PASS` |
| `test_matrix_check` | `profile=service`, `10` gates, `9/11` categories, `2` waivers | `27.16` | `PASS` |
| `commit_report_check` | Head commit engineering report check | `0.12` | `PASS` |
| `code_standards_check` | `python=5`, `cpp=12`, `0` findings | `145.10` | `PASS` |

| Subsystem | Files | Added (`LOC`) | Deleted (`LOC`) | Total Churn (`LOC`) |
| :--- | ---: | ---: | ---: | ---: |
| `src` | 4 | +932 | -863 | 1795 |
| `tools` | 1 | +313 | -294 | 607 |
| `(root)` | 4 | +80 | -71 | 151 |
| `include` | 2 | +44 | -14 | 58 |
| `verification` | 1 | +13 | -1 | 14 |

## 5. Verification Evidence

- **Full verification gate (`python3 tools/verify_all.py`):** Exited `0` with `4/4` suites passing (`377 s`). `76/76` requirements cited with `0` orphan files; `syster` and `sysml-v2-lsp` reported `0` errors; Python `BFS`/`SCC` checked `8352` states, `10440` transitions, `8/8` invariants, and `3/3` temporal properties; `pytest` passed `42` tests; `TLC` passed `HeraldServer.tla` (`2.057 s`), `PrefixCacheSync.tla` (`0.728 s`), and `ToolCallParser.tla` (`0.783 s`).
- **CTest suite (`ctest --test-dir build --output-on-failure`):** `11/11` targets passed in `499.72 s` (`commit_report_check` now active alongside the Stage A gates).
- **Clean Code and `MISRA C++:2023`:** `code-standards` passed with `python=5`, `cpp=12`, `cpp23_exemptions=0`, and `findings=0` using Clang `AST` inspection.
- **Documentation and prose (`ASD-STE100` and Doxygen):** `python3 tools/vanguard/vanguard.py ste100 .` passed across `15` files and `274` sentences (`0` violations). Standalone `doxygen Doxyfile` exited `0` with zero warnings, and `clang-format -i` left all modified C++23 files clean.
- **Sanitisers, fuzzing, and coverage:** `fuzz_request_handler` and `herald_asan_tests` (`11/11` `src/[A-Z]*.cpp` files) passed. Coverage held at `95.9%` lines (`94/98`), `100.0%` functions (`8/8`), and `57.9%` branches (`77/133`). Test matrix passed (`profile=service`, `gates=10`, `categories=9/11`, `waivers=2`).

## 6. Risks, Limitations, and Trade-Offs

- **Remaining migration waves:** C++23 modules (`InferenceServer`, `ToolCalling`, `DFlash2Drafter`, `Qwen35Runner`, `Qwen4ExpRunner`, `main.cpp`, tests, and benchmarks), directory-aligned namespace enforcement (`enforce_namespace_matches_directory = false`), and Python tools (`tools/check_sysml.py`, `tools/bench_herald.py`) remain for subsequent stages.
- **Vanguard analyser workarounds:** `ModelRunner.cpp` invokes `this->m_mappedFile.emplace(...)` and `this->m_ggufView.emplace(...)` so `_check_const_method` recognises mutation of `std::optional` members, and scalar constructor assignments reside in constructor bodies because the lexical parameter counter splits on commas inside member-initialiser lists. Neither workaround modifies `tools/vanguard/`.
- **External repository boundary:** No changes were made to `../victorios` or `tools/vanguard/`.
- **Rollback path:** This commit is self-contained and behaviour-preserving; reverting it restores Stage A (`90cfdf8`) atomically while keeping all formal models and runtime semantics unchanged.
