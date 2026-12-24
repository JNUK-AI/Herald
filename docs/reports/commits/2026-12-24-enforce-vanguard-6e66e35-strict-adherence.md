# Engineering Report: Enforce Strict Vanguard 6e66e35 Adherence Across Herald

- **Date:** `2026-12-24`
- **Scope:** `model/sysml/`, `include/herald/<mod>/`, `src/herald/<mod>/`, `src/tests/`, `tools/`, `verification/`, `CMakeLists.txt`, `vanguard.toml`, `AGENTS.md`, `README.md`
- **Subsystem:** Six acyclic Herald modules (`types`, `protocol`, `runner`, `server`, `app`, `bench`)
- **Requirements Impacted:** `REQ-001`..`REQ-021-03` (including `REQ-007-01`, `REQ-008`, `REQ-019-01`, `REQ-019-03`..`REQ-019-07`, `REQ-020-02`, `REQ-021-02`)
- **Status:** Verified (`11/11` CTest targets passed, `verify_all.py` `4/4` suites passed, `code-standards` `python=7, cpp=30, cpp23_exemptions=3, findings=0`, `ste100` `0` violations, Doxygen `0` warnings)

## 1. Executive Summary

This change brings Herald into maximum strict adherence with Vanguard `6e66e35` without adding a single `clean-allow` waiver or modifying `tools/vanguard/`. All Herald C++23 headers and translation units are reorganised into six acyclic modules (`types`, `protocol`, `runner`, `server`, `app`, `bench`) under `include/herald/<mod>/` and `src/herald/<mod>/` matching lowercase namespaces `herald::<mod>` (`MISRA-M23-022`, `enforce_namespace_matches_directory = true`, `namespace_strip_prefix = "herald"`). The `model/sysml/` artefacts declare the module DAG (`ModuleDagSpec`) and bind the split `Qwen4Exp*.cpp` translation units cleanly to atomic leaf requirements (`REQ-019-03`..`REQ-019-07`). The former monolithic `Qwen4ExpRunner.cpp` is decomposed into seven cohesive translation units (`Qwen4ExpRunner.cpp`, `Qwen4ExpState.cpp`, `Qwen4ExpForward.cpp`, `Qwen4ExpBatch.cpp`, `Qwen4ExpTp.cpp`, `Qwen4ExpSpec.cpp`, and `Qwen4ExpDecode.cpp`), while `RunnerInitOps` deduplicates buffer allocation, release, tensor-parallel sharding, and pipeline-parallel loading. During refactoring, `herald_tests` caught and confirmed a fix for a duplicate Hyper-Connection scratch allocation inside `allocPpDeviceScratch`. All `29/29` C++23 files, all `7` Herald Python scripts, `clang-format`, and standalone `doxygen Doxyfile` pass with zero errors and zero warnings.

## 2. Architectural and Behavioural Analysis

Herald now enforces strict one-way module layering validated by Vanguard's `[dag]` gate and mirrored by the SysML v2 `ModuleDagSpec`:

```mermaid
flowchart TD
    app["herald::app (main.cpp)"] --> server["herald::server (TcpServer, InferenceServer)"]
    app --> runner["herald::runner (ModelRunner, Qwen35, Qwen4Exp, DFlash2)"]
    bench["herald::bench (HeraldBench.cpp)"] --> runner
    server --> protocol["herald::protocol (RequestHandler, ResponseSerializer)"]
    server --> runner
    protocol --> types["herald::types (Types, Schemas, ToolCalling)"]
    runner --> types
```

To stay cleanly within Clang AST analysis limits and McCabe complexity budgets without altering `tools/vanguard/`, `Qwen4ExpModelRunner` is partitioned by responsibility into seven cohesive translation units sharing `include/herald/runner/Qwen4ExpRunner.hpp` and TU-local friend `*Ops` helper structs:

```mermaid
flowchart LR
    Hdr["Qwen4ExpRunner.hpp"] --> Init["Qwen4ExpRunner.cpp (RunnerInitOps, REQ-019-01)"]
    Hdr --> State["Qwen4ExpState.cpp (StateOps, REQ-019-03)"]
    Hdr --> Fwd["Qwen4ExpForward.cpp (ForwardOps, REQ-019-04)"]
    Hdr --> Batch["Qwen4ExpBatch.cpp (BatchOps, REQ-019-05)"]
    Hdr --> Tp["Qwen4ExpTp.cpp (TpOps, REQ-019-06)"]
    Hdr --> Spec["Qwen4ExpSpec.cpp (SpecOps, REQ-020-02, REQ-021-02)"]
    Hdr --> Dec["Qwen4ExpDecode.cpp (DecodeOps, REQ-019-07)"]
```

Every `detail::releaseComputeBuffer*` helper in `Qwen4ExpRunner.cpp` now delegates to `herald::runner::releaseComputeBuffer*` in `ModelRunner.hpp`, eliminating duplicate HAL deallocation calls and keeping `MISRA-M23-004` exemptions centralised in one location.

## 3. Mathematical and Scientific Formulation

Every enrolled C++23 function and Python function $f$ satisfies the four-dimensional Vanguard Clean Code bound with zero `clean-allow` exemptions:

$$
M(f) = \bigl(\ell(f), p(f), d(f), V(G)(f)\bigr) \preceq (50, 5, 4, 12)
$$

where $\ell(f)$ is function body line length, $p(f)$ is parameter count, $d(f)$ is maximum nesting depth, and $V(G)(f) = E - N + 2P$ is McCabe cyclomatic complexity.

For multi-device pipeline-parallel placement in `planPipelineLayerPlacement`, each device slot $d \in \{0, \dots, D-1\}$ receives an overflow-safe proportional byte share computed in extended floating-point precision:

$$
S(d) = \left\lfloor A \cdot \frac{w_d}{\sum_{j=0}^{D-1} w_j} \right\rfloor, \qquad 0 \le S(d) \le A
$$

avoiding 64-bit unsigned multiplication wraparound across multi-GB `VRAM` budgets (`ISO/IEC 14882:2024 [basic.fundamental]`).

Across the `29` enrolled C++23 files verified by Clang AST and static checks, the defect rate is:

$$
R_{\text{finding}} = \frac{0}{29} = 0.0\ \text{findings/file}
$$

## 4. Quantitative Verification Summary

Line counts across the seven decomposed `Qwen4Exp*.cpp` translation units (`10654` lines total):

```mermaid
xychart-beta
    title "Qwen4ExpModelRunner Translation Unit Sizes (lines)"
    x-axis ["Runner", "Decode", "Batch", "Spec", "Forward", "Tp", "State"]
    y-axis "Lines" 0 --> 3500
    bar [3155, 1675, 1553, 1219, 1042, 1006, 1004]
```

| Gate / Artefact | Scope | Result |
|---|---|---|
| Clean Code & MISRA C++:2023 (`code-standards`) | `python=7`, `cpp=30`, `cpp23_exemptions=3` | `PASS` (`0` findings, `0` waivers) |
| WebKit Format (`format`) | `33` files | `PASS` |
| Namespace & DAG (`dag`, `MISRA-M23-022`) | `6` modules (`types`, `protocol`, `runner`, `server`, `app`, `bench`) | `PASS` (`0` violations) |
| ASD-STE100 / British English (`ste100`) | `17` files, `275` sentences | `PASS` (`0` violations) |
| `doxygen` & `doxygen Doxyfile` | `224` HTML, `175` XML, `1424` declarations | `PASS` (`0` errors, `0` warnings) |
| Coverage (`coverage`) | `src/tests/TypesCoverageTest.cpp` | `PASS` (`95.9%` lines, `100.0%` functions, `57.9%` branches) |
| Sanitisers & Fuzz (`sanitisers`) | `17/17` files, `herald_asan_tests`, `fuzz_request_handler` | `PASS` (`ASan+UBSan`, `libFuzzer` `2000` runs) |
| Test Matrix (`test-matrix`) | `profile=service`, `10` gates, `9/11` categories, `2` waivers | `PASS` |
| `python3 tools/verify_all.py` | `sysml-verify` (`81` requirements), `dag`, `ste100`, `code-standards`, TLC (`3/3`), BFS (`8352` states), `pytest` (`42/42`) | `PASS` (`4/4` suites) |
| `ctest --test-dir build` | `11/11` CTest targets | `PASS` (`100%`, `951.93 s`) |
| `tools/vanguard/` submodule | Upstream pinned commit `6e66e35` | Unmodified |

## 5. Key Refactoring Findings

1. **Duplicate scratch allocation eliminated:** Refactoring `allocPpDeviceScratch` initially allocated the six core Hyper-Connection scratch buffers twice before calling `allocHcAndMoeScratch`. The `uncached qwen4exp frees all buffers` test detected the leaked handles immediately; splitting `allocHcOnlyScratch` and `allocMoeOnlyScratch` restored exact zero-leak cleanup.
2. **Const-correctness across runner helpers:** `ensureBatchBuffers`, `syncPleRingToHost`, and `syncPleRingToDevice` are genuinely `const` with respect to `Qwen4ExpModelRunner` and are now `const`-qualified in both declaration and definition (`MISRA-M23-019`).
3. **Centralised HAL buffer release:** Delegating `detail::releaseComputeBuffer*` in `Qwen4ExpRunner.cpp` to `herald::runner::releaseComputeBuffer*` removes raw `backend.free()` calls across runner splits and consolidates the `MISRA-M23-004` rationale in `ModelRunner.hpp`.
4. **Doxygen hygiene for TU-local friend structs:** Marking TU-local friend `*Ops` implementation structs with `/// @cond INTERNAL` / `/// @endcond`, fixing stale `Herald::` `@copydoc` references in `HeraldServerTest.cpp`, removing duplicate `detail::` parameter blocks in `Qwen4ExpRunner.cpp`, and documenting `SteadyClock` in `HeraldBench.cpp` reduced Doxygen errors from `610` to `0`.
5. **Documentation, hook & traceability alignment:** Updated `AGENTS.md` from `1705c03` to `6e66e35`, refreshed stale flat paths in `README.md` (`REQ-013`, `REQ-014`, `REQ-016`), fixed stale relative includes in `TypesCoverageTest.cpp` and `fuzz_request_handler.cpp`, preserved `// sec-allow` on line `838` of `src/herald/app/main.cpp` after `clang-format`, moved `cmake` before `code-standards` in `tools/hooks/pre-commit` so `compile_commands.json` exists for Clang AST, and added `Qwen4ExpDecode.cpp` / `Qwen4ExpSpec.cpp` to their parent verification entries in `model/sysml/HeraldVerification.sysml`.
