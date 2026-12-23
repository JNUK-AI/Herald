#!/usr/bin/env python3
"""Run the complete Herald formal verification suite via Vanguard."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQ_FILE = ROOT / "model" / "sysml" / "HeraldRequirements.sysml"
VANGUARD = ROOT / "tools" / "vanguard" / "vanguard.py"


def run_step(label: str, cmd: list[str]) -> bool:
    """Execute one verification command and return whether it exited zero."""
    print(f"\n=== {label} ===")
    proc = subprocess.run(cmd, cwd=ROOT, check=False)
    return proc.returncode == 0


def main() -> int:
    """Run all Herald Vanguard verification gates and print a summary."""
    if not VANGUARD.is_file():
        print(f"ERROR: Vanguard submodule missing at {VANGUARD}", file=sys.stderr)
        return 1

    steps = [
        ("1. Vanguard sysml-verify (SysML v2, Granularity, Test Matrix, Code Standards, TLC, BFS, pytest)", [sys.executable, str(VANGUARD), "sysml-verify", ".", "build"]),
        ("2. Vanguard DAG & Library Isolation", [sys.executable, str(VANGUARD), "dag", "."]),
        ("3. Vanguard ASD-STE100, British English & SI Units", [sys.executable, str(VANGUARD), "ste100", "."]),
        ("4. Vanguard Clean Code & MISRA C++:2023", [sys.executable, str(VANGUARD), "code-standards", ".", "build"]),
    ]

    results: list[tuple[str, bool]] = []
    for label, cmd in steps:
        ok = run_step(label, cmd)
        results.append((label, ok))

    print("\n=== Verification Summary ===")
    all_ok = True
    for label, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {label}")
        if not ok:
            all_ok = False

    if all_ok:
        reqs = sorted(
            set(re.findall(r"requirement\s+def\s+<'([^']+)'>", REQ_FILE.read_text(encoding="utf-8")))
        )
        print(f"\nRequirements Covered: {len(reqs)} ({reqs[0]}..{reqs[-1]})")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
