#!/usr/bin/env python3
"""Provision local Herald verification tools into VANGUARD_TOOLS_DIR and write toolchain.lock."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_TOOLS_DIR = ROOT / ".cache" / "verify-tools"
DEFAULT_LOCK_PATH = ROOT / "verification" / "toolchain.lock"
DEFAULT_TLC_JAR = ROOT / ".tools" / "tla2tools.jar"
DEFAULT_CLANGXX = pathlib.Path("/usr/bin/clang++")


def sha256_file(path: pathlib.Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def first_line(cmd: list[str]) -> str:
    """Run a command and return its first stdout or stderr line."""
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    text = (proc.stdout or proc.stderr).strip()
    return text.splitlines()[0].strip() if text else ""


def ensure_symlink(target: pathlib.Path, link_path: pathlib.Path) -> None:
    """Create or replace a symlink at link_path pointing to target."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    link_path.symlink_to(target.resolve())


def provision_syster(tools_dir: pathlib.Path) -> dict[str, str]:
    """Symlink syster into tools_dir/bin/syster and return its lock entry."""
    syster_raw = shutil.which("syster")
    if not syster_raw:
        raise RuntimeError("syster not found on PATH. Install syster first.")
    syster_dst = tools_dir / "bin" / "syster"
    ensure_symlink(pathlib.Path(syster_raw), syster_dst)
    version = first_line([str(syster_dst), "--version"])
    sha = sha256_file(syster_dst.resolve())
    print(f"[OK] syster: {version} ({sha[:12]}...)")
    return {
        "executable": "${VANGUARD_TOOLS_DIR}/bin/syster",
        "version": version,
        "sha256": sha,
    }


def provision_tlc(tools_dir: pathlib.Path) -> dict[str, str]:
    """Symlink java and .tools/tla2tools.jar into tools_dir and return the TLC lock entry."""
    java_raw = shutil.which("java")
    if not java_raw:
        raise RuntimeError("java not found on PATH. Install OpenJDK first.")
    if not DEFAULT_TLC_JAR.is_file():
        raise RuntimeError(f"Missing TLC jar at {DEFAULT_TLC_JAR}.")
    java_dst = tools_dir / "bin" / "java"
    jar_dst = tools_dir / "tlc" / "tla2tools.jar"
    ensure_symlink(pathlib.Path(java_raw), java_dst)
    ensure_symlink(DEFAULT_TLC_JAR, jar_dst)

    sha = sha256_file(jar_dst.resolve())
    help_proc = subprocess.run(
        [str(java_dst), "-cp", str(jar_dst), "tlc2.TLC", "-help"],
        capture_output=True,
        text=True,
        check=False,
    )
    help_text = help_proc.stdout + "\n" + help_proc.stderr
    ver_match = re.search(r"Version\s+([0-9][0-9A-Za-z._-]*)", help_text)
    if not ver_match:
        raise RuntimeError(f"Could not detect TLC version from -help output:\n{help_text[:400]}")
    version = ver_match.group(1)
    print(f"[OK] tlc: {version} ({sha[:12]}...)")
    return {
        "java": "${VANGUARD_TOOLS_DIR}/bin/java",
        "jar": "${VANGUARD_TOOLS_DIR}/tlc/tla2tools.jar",
        "version": version,
        "sha256": sha,
    }


def provision_clangxx(tools_dir: pathlib.Path) -> dict[str, str]:
    """Symlink the real /usr/bin/clang++ binary (bypassing ccache wrapper) into tools_dir."""
    clang_src = DEFAULT_CLANGXX if DEFAULT_CLANGXX.is_file() else None
    if clang_src is None:
        raw = shutil.which("clang++")
        if not raw:
            raise RuntimeError("clang++ not found.")
        clang_src = pathlib.Path(raw)
    clang_dst = tools_dir / "bin" / "clang++"
    ensure_symlink(clang_src, clang_dst)
    version = first_line([str(clang_dst), "--version"])
    sha = sha256_file(clang_dst.resolve())
    print(f"[OK] clangxx: {version} ({sha[:12]}...)")
    return {
        "executable": "${VANGUARD_TOOLS_DIR}/bin/clang++",
        "version": version,
        "sha256": sha,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Provision Herald verification tools for Vanguard")
    parser.add_argument(
        "--tools-dir",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("VANGUARD_TOOLS_DIR", str(DEFAULT_TOOLS_DIR))),
    )
    parser.add_argument("--lock-file", type=pathlib.Path, default=DEFAULT_LOCK_PATH)
    parser.add_argument("--write-lock", action="store_true", help="Write verification/toolchain.lock")
    args = parser.parse_args(argv)

    tools_dir = args.tools_dir.resolve()
    tools_dir.mkdir(parents=True, exist_ok=True)

    tools = {
        "sysml_validator": provision_syster(tools_dir),
        "tlc": provision_tlc(tools_dir),
        "clangxx": provision_clangxx(tools_dir),
    }

    if args.write_lock:
        payload = {
            "schema_version": 1,
            "tools_dir_env": "VANGUARD_TOOLS_DIR",
            "tools": tools,
        }
        args.lock_file.parent.mkdir(parents=True, exist_ok=True)
        args.lock_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Wrote {args.lock_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
