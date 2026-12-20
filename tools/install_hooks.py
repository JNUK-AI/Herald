#!/usr/bin/env python3
"""Install Herald's tracked Git pre-commit hook into .git/hooks/pre-commit."""

from __future__ import annotations

import shutil
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_HOOK = ROOT / "tools" / "hooks" / "pre-commit"
DST_HOOK = ROOT / ".git" / "hooks" / "pre-commit"


def main() -> int:
    if not SRC_HOOK.is_file():
        print(f"ERROR: hook template missing at {SRC_HOOK}", file=sys.stderr)
        return 1
    if not DST_HOOK.parent.is_dir():
        print(f"ERROR: Git hooks directory missing at {DST_HOOK.parent}", file=sys.stderr)
        return 1

    shutil.copy2(SRC_HOOK, DST_HOOK)
    mode = DST_HOOK.stat().st_mode
    DST_HOOK.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Installed pre-commit hook: {DST_HOOK} -> copied from {SRC_HOOK}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
