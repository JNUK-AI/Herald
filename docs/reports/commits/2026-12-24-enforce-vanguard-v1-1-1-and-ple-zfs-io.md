# Engineering Report: Enforce Vanguard v1.1.1 and Optimise PLE I/O

- **Date:** `2026-12-24`
- **Scope:** `.clang-format`, `vanguard.toml`, `tools/vanguard`, `include/herald/<mod>/`, `src/herald/<mod>/`, `src/tests/`
- **Subsystem:** All six Herald modules (`types`, `protocol`, `runner`, `server`, `app`, `bench`)
- **Requirements Impacted:** `REQ-001`, `REQ-004-01`, `REQ-005-04`, `REQ-007-01`, `REQ-008`, `REQ-013-05`, `REQ-014-01`, `REQ-016-05`, `REQ-018-05`, `REQ-019-01`, `REQ-019-03`..`REQ-019-07`, `REQ-020-02`, `REQ-021-02`
- **Status:** Verified (`11/11` `CTest` targets passed in `223.91 s`, `code-standards` `python=7, cpp=30, cpp23_exemptions=3, findings=0`, `doxygen Doxyfile` `0` warnings)

## 1. Executive Summary

This commit updates the `tools/vanguard` submodule from `v1.1.0` to `v1.1.1` (`eae7e342a2ea447452ddf55796b77f170fc13114`) and brings all `30` enrolled Herald C++23 files and `7` Python scripts to zero `code-standards` findings with zero `clean-allow` waivers. Earlier remediation against `v1.1.0` resolved all genuine `CC-001`..`CC-008` and `MISRA-M23-*` findings (`2366` down to `98`), leaving only the `v1.1.0` `CXXStaticCastExpr` false positives. Updating to `v1.1.1` eliminated all `98` false positives and surfaced `6` initial plus `3` cascading non-mutating `MISRA-M23-019` member functions, which are now `const`-qualified in both declarations and definitions. In addition, this change adds `OpenZFS`-aware `PLE` table I/O (routing `OpenZFS` shards through `pread()` to avoid double-caching while keeping non-`ZFS` shards on zero-copy `MADV_RANDOM` `mmap`), registers the split `CpuBackend*.cpp` translation units in `herald_asan_tests` inside `vanguard.toml`, adds `AlignConsecutiveAssignments: Consecutive` to `.clang-format`, and fixes zero-duration decode-rate reporting inside `computeDecodeRate` in `InferenceServer.cpp`.

## 2. Architectural and Remediation Flow

The `PLE` embedding lookup path in `Qwen4ExpRunner.cpp` selects its host I/O strategy based on filesystem detection (`isShardZfs`) so `OpenZFS` deployments hit the `ARC` directly without duplicating pages in the `VFS` page cache:

```mermaid
flowchart LR
    Shard["PLE GGUF Shard"] --> Detect{"isShardZfs(shardIndex)"}
    Detect -->|"true (OpenZFS)"| Pread["Enable pread() direct ARC lookup"]
    Detect -->|"false (non-ZFS)"| Mmap["Retain zero-copy mmap + MADV_RANDOM"]
    Pread --> Run["Herald Inference Runner"]
    Mmap --> Run
    Run --> Gates["Vanguard v1.1.1 (format, dag, ste100, code-standards, doxygen, sysml-verify)"]
```

Remediation progressed monotonically from `2366` findings under Vanguard `v1.1.0` to `0` findings under Vanguard `v1.1.1` with zero exemptions added:

```mermaid
xychart-beta
    title "Vanguard code-standards Findings Across Remediation Passes"
    x-axis ["v1.1.0 Initial", "Post-Remediation", "v1.1.1 First Pass", "After 6 const Fixes", "Final Verified"]
    y-axis "Findings" 0 --> 2500
    bar [2366, 98, 6, 3, 0]
```

## 3. Mathematical Formulation

Every enrolled C++23 and Python function $f$ satisfies the four-dimensional Vanguard Clean Code bound with zero `clean-allow` waivers:

$$
M(f) = \bigl(\ell(f), p(f), d(f), V(G)(f)\bigr) \preceq (50, 5, 4, 12)
$$

where $\ell(f)$ is function body line count, $p(f)$ is parameter count, $d(f)$ is maximum nesting depth, and $V(G)(f) = E - N + 2P$ is McCabe cyclomatic complexity.

Across all `30` enrolled C++23 translation units and headers under `include/` and `src/`, the final finding density is:

$$
R_{\text{finding}} = \frac{0}{30} = 0.0\ \text{findings/file}
$$

When `logDecodeUs` is present with a value of `0`, `computeDecodeRate` enforces the safe boundary condition:

$$
r_{\text{decode}}(\Delta t) =
\begin{cases}
0.0 & \text{if } \Delta t = 0 \\
\dfrac{n_{\text{tok}}}{\Delta t \times 10^{-6}} & \text{if } \Delta t > 0
\end{cases}
$$

preventing division by zero or fallback to stale timing values.

## 4. Quantitative Verification Summary

| Gate / Artefact | Scope | Duration | Result |
|---|---|---|---|
| `herald_tests` | Unit, system, and performance suites | `0.72 s` | `PASS` |
| `webkit_format_check` | WebKit `clang-format` across enrolled targets | `0.54 s` | `PASS` |
| `doxygen_coverage_check` | `Doxygen` XML and Clang AST coverage | `18.12 s` | `PASS` (`0` warnings) |
| `ste100_style_check` | ASD-STE100, British English, and SI units | `0.35 s` | `PASS` |
| `host_coverage_check` | `gcov` per-file line, function, and branch floors | `1.00 s` | `PASS` |
| `sysml_verify` | SysML v2, TLC, BFS, pytest, and traceability | `49.63 s` | `PASS` |
| `host_sanitisers_and_fuzz_check` | `herald_asan_tests` (`ASan`+`UBSan`) and `libFuzzer` | `114.96 s` | `PASS` |
| `module_dag_check` | Six acyclic modules (`MISRA-M23-022`) | `0.12 s` | `PASS` |
| `test_matrix_check` | Service profile test matrix | `26.85 s` | `PASS` |
| `commit_report_check` | Commit engineering report validation | `0.21 s` | `PASS` |
| `code_standards_check` | `python=7, cpp=30, cpp23_exemptions=3` | `11.40 s` | `PASS` (`findings=0`) |
| `doxygen Doxyfile` | Standalone strict `Doxygen` build | N/A | `PASS` (`0` warnings) |
| `ctest --test-dir build` | Full `CTest` verification suite (`11/11`) | `223.91 s` | `PASS` (`100%`) |

## 5. Summary of Key Changes

1. **Vanguard `v1.1.1` upgrade and zero-finding compliance:** Pinned `tools/vanguard` to `v1.1.1` (`eae7e34`), resolving all `98` `MISRA-M23-023` `CXXStaticCastExpr` false positives. Added `AlignConsecutiveAssignments: Consecutive` to `.clang-format` and remediated `CC-001`..`CC-008`, `MISRA-M23-019`, `MISRA-M23-023`, `MISRA-M23-024`, `MISRA-M23-027`, and `MISRA-M23-037` across `include/` and `src/` with zero waivers.
2. **Runner `const`-qualification (`MISRA-M23-019`):** Qualified `downloadAndPackTensor`, `downloadRawKvTensor`, and `snapshotTrunkLayers` (`Qwen35Runner`), `runHcMixPostNormBatch` and `runHcMixBatch` (`Qwen4ExpBatch`), `runHcMixPostNormDevice` and `runHcMixDevice` (`Qwen4ExpForward`), and `runMoeFfnShard` and `runMoeFfnBatchShard` (`Qwen4ExpTp`) as `const`.
3. **Filesystem-aware `PLE` I/O (`REQ-019-01`):** Configured `Qwen4ExpRunner.cpp` to enable `pread()` on `OpenZFS`-backed shards (`isShardZfs`) and retain zero-copy `mmap` with `MADV_RANDOM` on non-`ZFS` filesystems.
4. **Sanitiser manifest alignment and bug fix:** Added the split `CpuBackendAttention.cpp`, `CpuBackendMatMul.cpp`, and `CpuBackendRouting.cpp` sources from `../victorios` to `herald_asan_tests` in `vanguard.toml`, and ensured `computeDecodeRate` in `InferenceServer.cpp` returns `0.0` when `logDecodeUs` is present and equals `0`.
5. **Sibling repository boundary:** Changes inside the sibling `../victorios` repository remain separate and are excluded from this commit.
