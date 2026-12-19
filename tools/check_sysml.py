#!/usr/bin/env python3
"""Lightweight static validator for Herald's OMG SysML v2.0 textual model."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSML_DIR = ROOT / "model" / "sysml"
EXPECTED_REQS = {f"REQ-{i:03d}" for i in range(1, 7)}
FORBIDDEN_PATTERNS = [
    (re.compile(r"\bblock\s+\w+"), "sketch/SysML v1 keyword 'block' (use 'part def')"),
    (re.compile(r"\bstate\s+machine\s+\w+"), "sketch keyword 'state machine' (use 'state def')"),
    (re.compile(r"\bstruct\s+\w+"), "sketch keyword 'struct' (use 'item def' or 'attribute def')"),
]


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//.*", "", text)
    return text


def check_delimiters(path: Path, text: str) -> list[str]:
    errors: list[str] = []
    stack: list[tuple[str, int]] = []
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = {v: k for k, v in pairs.items()}
    in_string = False
    i = 0
    line = 1
    while i < len(text):
        ch = text[i]
        if ch == "\n":
            line += 1
        elif ch == '"' and (i == 0 or text[i - 1] != "\\"):
            in_string = not in_string
        elif not in_string:
            if ch in pairs:
                stack.append((ch, line))
            elif ch in closing:
                if not stack or stack[-1][0] != closing[ch]:
                    errors.append(f"{path.name}:{line}: unmatched '{ch}'")
                else:
                    stack.pop()
        i += 1
    if in_string:
        errors.append(f"{path.name}: unterminated string literal")
    for opener, oline in stack:
        errors.append(f"{path.name}:{oline}: unclosed '{opener}'")
    return errors


def parse_packages(files: list[Path]) -> tuple[dict[str, str], list[str]]:
    packages: dict[str, str] = {}
    errors: list[str] = []
    for path in files:
        cleaned = strip_comments(path.read_text(encoding="utf-8"))
        errors.extend(check_delimiters(path, cleaned))
        for regex, desc in FORBIDDEN_PATTERNS:
            if regex.search(cleaned):
                errors.append(f"{path.name}: forbidden {desc}")
        match = re.search(r"\bpackage\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", cleaned)
        if not match:
            errors.append(f"{path.name}: missing top-level 'package <Name> {{'")
            continue
        packages[match.group(1)] = cleaned
    return packages, errors


def check_imports(packages: dict[str, str]) -> list[str]:
    stdlib = {"ScalarValues", "ISQ", "SI", "Base"}
    known = set(packages) | stdlib
    errors: list[str] = []
    for pkg, body in packages.items():
        for imp in re.findall(r"\bprivate\s+import\s+([A-Za-z_][A-Za-z0-9_]*)::\*\s*;", body):
            if imp not in known:
                errors.append(f"package {pkg}: unresolved import '{imp}::*'")
    return errors


def check_requirements_traceability(packages: dict[str, str]) -> list[str]:
    errors: list[str] = []
    req_body = packages.get("HeraldRequirements", "")
    blocks_body = packages.get("HeraldBlocks", "")
    verif_body = packages.get("HeraldVerification", "")

    declared = set(re.findall(r"requirement\s+def\s+<'([^']+)'>", req_body))
    missing_decl = sorted(EXPECTED_REQS - declared)
    if missing_decl:
        errors.append(f"HeraldRequirements: missing requirement defs for {missing_decl}")

    satisfied = set(re.findall(r"satisfy\s+requirement\s+(req\d{3})\s+by\s+[A-Za-z_][A-Za-z0-9_]*\s*;", blocks_body))
    expected_usages = {f"req{i:03d}" for i in range(1, 7)}
    missing_sat = sorted(expected_usages - satisfied)
    if missing_sat:
        errors.append(f"HeraldBlocks: missing satisfy bindings for {missing_sat}")

    verified = set(re.findall(r"verify\s+server\.(req\d{3})\s*;", verif_body))
    missing_ver = sorted(expected_usages - verified)
    if missing_ver:
        errors.append(f"HeraldVerification: missing verification objectives for {missing_ver}")

    return errors


def check_state_machine(packages: dict[str, str]) -> tuple[list[str], list[str], list[tuple[str, str, str]]]:
    errors: list[str] = []
    beh_body = packages.get("HeraldBehavior", "")
    states = re.findall(r"^\s*state\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", beh_body, flags=re.MULTILINE)
    state_set = set(states)
    if len(states) != len(state_set):
        errors.append("HeraldBehavior: duplicate state declaration found")

    transitions = re.findall(
        r"transition\s+([A-Za-z_][A-Za-z0-9_]*)\s+first\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+if\s+.*?)\s+then\s+([A-Za-z_][A-Za-z0-9_]*)\s*;"
        r"|transition\s+([A-Za-z_][A-Za-z0-9_]*)\s+first\s+([A-Za-z_][A-Za-z0-9_]*)\s+then\s+([A-Za-z_][A-Za-z0-9_]*)\s*;",
        beh_body,
        flags=re.DOTALL,
    )
    parsed_transitions: list[tuple[str, str, str]] = []
    for t in transitions:
        name, src, dst = (t[0], t[1], t[2]) if t[0] else (t[3], t[4], t[5])
        parsed_transitions.append((name, src, dst))
        if src not in state_set:
            errors.append(f"HeraldBehavior: transition '{name}' references undeclared source state '{src}'")
        if dst not in state_set:
            errors.append(f"HeraldBehavior: transition '{name}' references undeclared target state '{dst}'")

    if not parsed_transitions:
        errors.append("HeraldBehavior: no transitions parsed")

    entry_match = re.search(r"\bentry\s*;\s*then\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", beh_body)
    if not entry_match:
        errors.append("HeraldBehavior: missing initial 'entry; then <State>;'")
    elif entry_match.group(1) not in state_set:
        errors.append(f"HeraldBehavior: initial state '{entry_match.group(1)}' not declared")

    return errors, states, parsed_transitions


def main() -> int:
    files = sorted(SYSML_DIR.glob("*.sysml"))
    if not files:
        print(f"ERROR: no .sysml files found in {SYSML_DIR}", file=sys.stderr)
        return 1

    packages, errors = parse_packages(files)
    errors.extend(check_imports(packages))
    errors.extend(check_requirements_traceability(packages))
    sm_errors, states, transitions = check_state_machine(packages)
    errors.extend(sm_errors)

    if errors:
        print("SysML v2 validation FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(
        f"SysML v2 validation PASSED: {len(files)} files, {len(packages)} packages, "
        f"{len(EXPECTED_REQS)} requirements traced, {len(states)} states, {len(transitions)} transitions."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
