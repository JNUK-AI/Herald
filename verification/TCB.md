# Herald Trusted Computing Base

This document defines the Trusted Computing Base (`TCB`) boundary for Herald formal verification with Vanguard.

## External Trusted Components

Herald trusts these external tools during verification runs:

- The Python 3.11+ interpreter and standard library modules.
- The `POSIX` host kernel, filesystem semantics, and socket interfaces.
- `syster` (`0.5.1-alpha`) for `SysML` v2 parsing and semantic checks.
- OpenJDK and `TLC` (`2026.12.16.022133`) for `TLA+` state-space model checking.
- `clang++` (`22.1.8`) and `g++` for C++23 compilation, sanitisers, and coverage.
- `doxygen` for API documentation and `XML` extraction.

## Internal Trusted Files

These files form the thin executable bootstrap boundary outside the library and protocol core:

- TCB_FILE: `src/herald/app/main.cpp` — `CLI` argument parser and signal bootstrap entry point that starts `TcpServer`.
- TCB_FILE: `src/herald/bench/HeraldBench.cpp` — Standalone `HAL` microbenchmark executable that measures `Compute::Backend` throughput.

## Known Soundness Limits

Vanguard verifies model invariants, traceability closure, library isolation, formatting, documentation coverage, sanitisers, and fuzz harnesses. It does not produce a machine-checked proof of the entire compiled C++23 runtime binary.
