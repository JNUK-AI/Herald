#!/usr/bin/env python3
"""Run the complete Herald formal verification suite."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQ_FILE = ROOT / "model" / "sysml" / "HeraldRequirements.sysml"


def run_step(label: str, cmd: list[str]) -> bool:
    print(f"\n=== {label} ===")
    proc = subprocess.run(cmd, cwd=ROOT, check=False)
    return proc.returncode == 0


def main() -> int:
    steps = [
        ("1. SysML v2 Model Validation", [sys.executable, "tools/check_sysml.py"]),
        ("2. TLA+ / Exhaustive Model Checking", [sys.executable, "tools/check_tla.py"]),
        ("3. JSON Schema & Traceability Tests", [sys.executable, "-m", "pytest", "-v", "tools/tests"]),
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
        print(f"\nRequirements Covered: {', '.join(reqs)}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
