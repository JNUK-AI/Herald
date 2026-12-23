#!/usr/bin/env python3
"""Install Herald's tracked Git pre-commit and Vanguard commit-msg hooks."""

from __future__ import annotations

import shutil
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOOKS = (
    (ROOT / "tools" / "hooks" / "pre-commit", ROOT / ".git" / "hooks" / "pre-commit"),
    (ROOT / "tools" / "vanguard" / "templates" / "commit-msg", ROOT / ".git" / "hooks" / "commit-msg"),
)


def install_hook(src_hook: Path, dst_hook: Path) -> bool:
    """Copy one hook template into .git/hooks and mark it executable."""
    if not src_hook.is_file():
        print(f"ERROR: hook template missing at {src_hook}", file=sys.stderr)
        return False
    if not dst_hook.parent.is_dir():
        print(f"ERROR: Git hooks directory missing at {dst_hook.parent}", file=sys.stderr)
        return False
    shutil.copy2(src_hook, dst_hook)
    mode = dst_hook.stat().st_mode
    dst_hook.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Installed {dst_hook.name} hook: {dst_hook} -> copied from {src_hook}")
    return True


def main() -> int:
    """Install all configured Git hook scripts."""
    for src_hook, dst_hook in HOOKS:
        if not install_hook(src_hook, dst_hook):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
