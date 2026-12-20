#!/usr/bin/env python3
"""Lightweight static validator for Herald's OMG SysML v2.0 textual model."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSML_DIR = ROOT / "model" / "sysml"
DEFAULT_STDLIB_DIR = ROOT / ".tools" / "sysml.library"
EXPECTED_REQS = {f"REQ-{i:03d}" for i in range(1, 12)}
CPP_EXTENSIONS = {".h", ".hpp", ".cpp", ".cc"}
FORBIDDEN_PATTERNS = [
    (re.compile(r"\bblock\s+\w+"), "sketch/SysML v1 keyword 'block' (use 'part def')"),
    (re.compile(r"\bstate\s+machine\s+\w+"), "sketch keyword 'state machine' (use 'state def')"),
    (re.compile(r"\bstruct\s+\w+"), "sketch keyword 'struct' (use 'item def' or 'attribute def')"),
]


TOKEN_PATTERN = re.compile(r'"(?:\\.|[^"\\])*"|/\*.*?\*/|//[^\n]*', flags=re.DOTALL)


def strip_comments(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return token if token.startswith('"') else ""

    return TOKEN_PATTERN.sub(_replace, text)


def extract_brace_blocks(text: str, header_pattern: str) -> list[tuple[re.Match[str], str]]:
    """Extract (match, body) pairs for blocks delimited by balanced braces."""
    results: list[tuple[re.Match[str], str]] = []
    for match in re.finditer(header_pattern, text):
        open_idx = text.find("{", match.end() - 1)
        if open_idx == -1:
            continue
        depth = 0
        in_string = False
        i = open_idx
        while i < len(text):
            ch = text[i]
            if ch == '"' and (i == 0 or text[i - 1] != "\\"):
                in_string = not in_string
            elif not in_string:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        results.append((match, text[open_idx + 1 : i]))
                        break
            i += 1
    return results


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


def check_requirements_traceability(packages: dict[str, str]) -> tuple[list[str], set[str]]:
    errors: list[str] = []
    req_body = packages.get("HeraldRequirements", "")
    blocks_body = packages.get("HeraldBlocks", "")
    verif_body = packages.get("HeraldVerification", "")

    declared = set(re.findall(r"requirement\s+def\s+<'([^']+)'>", req_body))
    missing_decl = sorted(EXPECTED_REQS - declared)
    if missing_decl:
        errors.append(f"HeraldRequirements: missing requirement defs for {missing_decl}")

    expected_usages = {
        f"req{req_id.split('-')[1]}"
        for req_id in declared
        if re.fullmatch(r"REQ-\d{3}", req_id)
    }

    satisfied = set(
        re.findall(
            r"satisfy\s+requirement\s+(req\d{3})\s*:\s*[A-Za-z_][A-Za-z0-9_]*\s+by\s+[^;]+;",
            blocks_body,
        )
    )
    missing_sat = sorted(expected_usages - satisfied)
    if missing_sat:
        errors.append(f"HeraldBlocks: missing satisfy bindings for {missing_sat}")

    verified = set(
        re.findall(r"verify\s+(req\d{3})\s*:\s*[A-Za-z_][A-Za-z0-9_]*\s*;", verif_body)
    )
    missing_ver = sorted(expected_usages - verified)
    if missing_ver:
        errors.append(f"HeraldVerification: missing verification objectives for {missing_ver}")

    return errors, declared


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


def check_standards_linkage(packages: dict[str, str]) -> tuple[list[str], int, int]:
    errors: list[str] = []
    std_body = packages.get("HeraldStandards", "")
    req_body = packages.get("HeraldRequirements", "")

    if not std_body:
        return ["HeraldStandards: package missing"], 0, 0

    catalog: set[str] = set()
    for match, body in extract_brace_blocks(
        std_body, r"\bitem\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*NormativeSpecification\s*\{"
    ):
        name = match.group(1)
        catalog.add(name)
        for field in ("identifier", "title", "version", "uri"):
            fmatch = re.search(rf':>>\s*{field}\s*=\s*"([^"]+)"\s*;', body)
            if not fmatch or not fmatch.group(1).strip():
                errors.append(f"HeraldStandards: '{name}' missing non-empty '{field}'")
            elif field == "uri" and not fmatch.group(1).startswith("https://"):
                errors.append(f"HeraldStandards: '{name}' uri must start with 'https://'")

    if not catalog:
        errors.append("HeraldStandards: no NormativeSpecification items declared")

    dep_map: dict[str, list[str]] = {}
    for dep_name, src, targets_raw in re.findall(
        r"\bdependency\s+([A-Za-z_][A-Za-z0-9_]*)\s+from\s+([A-Za-z_][A-Za-z0-9_]*)\s+to\s+([^;]+);",
        req_body,
    ):
        targets = [t.strip() for t in targets_raw.split(",") if t.strip()]
        if not targets:
            errors.append(f"HeraldRequirements: dependency '{dep_name}' has no targets")
        for target in targets:
            if target not in catalog:
                errors.append(
                    f"HeraldRequirements: dependency '{dep_name}' targets unknown standard '{target}'"
                )
        dep_map.setdefault(src, []).extend(targets)

    req_blocks = extract_brace_blocks(
        req_body, r"\brequirement\s+def\s+<'([^']+)'>\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{"
    )
    referenced_standards: set[str] = set()
    for match, body in req_blocks:
        req_id, req_name = match.group(1), match.group(2)
        citations = extract_brace_blocks(body, r"@NormativeRef\s*\{")
        if not citations:
            errors.append(
                f"HeraldRequirements: {req_id} ({req_name}) missing @NormativeRef annotation"
            )
        for _, cbody in citations:
            for field in ("spec_name", "clause", "uri"):
                fmatch = re.search(rf'\b{field}\s*=\s*"([^"]+)"\s*;', cbody)
                if not fmatch or not fmatch.group(1).strip():
                    errors.append(
                        f"HeraldRequirements: {req_id} ({req_name}) @NormativeRef missing '{field}'"
                    )
                elif field == "uri" and not fmatch.group(1).startswith("https://"):
                    errors.append(
                        f"HeraldRequirements: {req_id} ({req_name}) @NormativeRef uri must start with 'https://'"
                    )

        targets = dep_map.get(req_name, [])
        if not targets:
            errors.append(
                f"HeraldRequirements: {req_id} ({req_name}) missing dependency link to HeraldStandards"
            )
        referenced_standards.update(targets)

    unused = sorted(catalog - referenced_standards)
    if unused:
        errors.append(f"HeraldStandards: unreferenced catalog item(s): {unused}")

    return errors, len(catalog), len(req_blocks)


def check_with_syster() -> tuple[list[str], int | None]:
    syster = shutil.which("syster")
    if not syster:
        return [], None

    stdlib_env = os.environ.get("SYSTER_STDLIB_PATH")
    stdlib_dir = Path(stdlib_env) if stdlib_env else DEFAULT_STDLIB_DIR
    if not stdlib_dir.is_dir():
        return [
            f"syster: sysml.library not found at {stdlib_dir}; refusing to skip semantic checks"
        ], None

    proc = subprocess.run(
        [syster, "--stdlib-path", str(stdlib_dir), "--json", str(SYSML_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    errors: list[str] = []
    combined = proc.stdout + "\n" + proc.stderr
    for line in combined.splitlines():
        stripped = line.strip()
        if stripped.startswith("parse error:") or stripped.startswith("error:"):
            errors.append(f"syster: {stripped}")

    json_start = proc.stdout.find("{")
    symbol_count: int | None = None
    if json_start == -1:
        errors.append("syster: missing JSON summary output")
    else:
        try:
            payload = json.loads(proc.stdout[json_start:])
        except json.JSONDecodeError as exc:
            errors.append(f"syster: invalid JSON output: {exc}")
        else:
            symbol_count = payload.get("symbol_count")
            diagnostics = payload.get("diagnostics", [])
            herald_diags: list[dict] = []
            for diag in diagnostics:
                dfile = str(diag.get("file", "")).replace("\\", "/")
                if dfile.startswith("model/") or "/model/" in dfile:
                    herald_diags.append(diag)
            for diag in herald_diags:
                errors.append(
                    f"syster: {diag.get('file')}:{diag.get('line')}:{diag.get('col')} "
                    f"[{diag.get('severity')}] {diag.get('code', '')} {diag.get('message')}"
                )
            # Fail only on Herald diagnostics (upstream sysml.library ShapeItems.sysml
            # has known E0001 refs inside syster 0.5.1-alpha's own resolver).
            if not herald_diags and proc.returncode != 0 and not diagnostics:
                errors.append(f"syster: exited with status {proc.returncode}")

    return errors, symbol_count


def check_cpp_feature_traceability(
    declared_reqs: set[str], search_dirs: list[Path] | None = None
) -> tuple[list[str], int]:
    """Ensure every C++ implementation file cites at least one declared REQ-XXX ID."""
    dirs = (
        search_dirs
        if search_dirs is not None
        else [ROOT / "lib", ROOT / "include", ROOT / "src"]
    )
    errors: list[str] = []
    checked = 0
    for base in dirs:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in CPP_EXTENSIONS:
                continue
            checked += 1
            text = path.read_text(encoding="utf-8")
            cited = set(re.findall(r"\bREQ-\d{3}\b", text))
            if not cited:
                errors.append(
                    f"{path}: unallocated feature — missing REQ-XXX requirement citation"
                )
                continue
            unknown = sorted(cited - declared_reqs)
            if unknown:
                errors.append(
                    f"{path}: cites undeclared requirement(s): {unknown}"
                )
    return errors, checked


INCLUDE_PATTERN = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', flags=re.MULTILINE)
FORBIDDEN_LIB_INCLUDE_PREFIXES = ("herald/", "include/", "src/", "../include/", "../src/", "../../include/", "../../src/")


def check_library_isolation(lib_dir: Path | None = None) -> tuple[list[str], int]:
    """Enforce REQ-010: reusable sub-libraries under lib/ must not include Herald app headers."""
    base = lib_dir if lib_dir is not None else ROOT / "lib"
    if not base.exists():
        return [], 0

    errors: list[str] = []
    checked = 0
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix not in CPP_EXTENSIONS:
            continue
        checked += 1
        text = path.read_text(encoding="utf-8")
        for inc in INCLUDE_PATTERN.findall(text):
            normalized = inc.replace("\\", "/")
            if (
                normalized.startswith(FORBIDDEN_LIB_INCLUDE_PREFIXES)
                or "/include/" in normalized
                or "/src/" in normalized
                or "/herald/" in normalized.lower()
                or Path(normalized).name.startswith("Herald")
            ):
                errors.append(
                    f"{path}: REQ-010 violation — reusable library includes Herald-specific header '{inc}'"
                )
    return errors, checked


def check_library_formal_verification(
    declared_reqs: set[str], lib_dir: Path | None = None
) -> tuple[list[str], int]:
    """Enforce REQ-011: each lib/<name>/ has its own formal model scoped to Herald REQs."""
    base = lib_dir if lib_dir is not None else ROOT / "lib"
    if not base.exists():
        return [], 0

    errors: list[str] = []
    checked = 0
    for sublib in sorted(p for p in base.iterdir() if p.is_dir()):
        has_cpp = any(
            f.is_file() and f.suffix in CPP_EXTENSIONS for f in sublib.rglob("*")
        )
        if not has_cpp:
            continue
        checked += 1
        model_dir = sublib / "model"
        if not model_dir.is_dir():
            errors.append(
                f"{sublib}: REQ-011 violation — missing standalone formal model directory 'model/'"
            )
            continue
        tla_files = sorted(model_dir.rglob("*.tla"))
        sysml_files = sorted(model_dir.rglob("*.sysml"))
        model_files = tla_files + sysml_files
        if not model_files:
            errors.append(
                f"{model_dir}: REQ-011 violation — no .tla or .sysml formal model found"
            )
            continue
        for tla in tla_files:
            if not tla.with_suffix(".cfg").exists():
                errors.append(
                    f"{tla}: REQ-011 violation — missing sibling TLC config '{tla.with_suffix('.cfg').name}'"
                )
        for mfile in model_files:
            text = mfile.read_text(encoding="utf-8")
            cited = set(re.findall(r"\bREQ-\d{3}\b", text))
            if not cited:
                errors.append(
                    f"{mfile}: REQ-011 violation — formal model must cite governing Herald REQ-XXX scope"
                )
                continue
            unknown = sorted(cited - declared_reqs)
            if unknown:
                errors.append(
                    f"{mfile}: REQ-011 violation — cites undeclared requirement(s): {unknown}"
                )
    return errors, checked


def main() -> int:
    files = sorted(SYSML_DIR.glob("*.sysml"))
    if not files:
        print(f"ERROR: no .sysml files found in {SYSML_DIR}", file=sys.stderr)
        return 1

    packages, errors = parse_packages(files)
    errors.extend(check_imports(packages))
    req_errors, declared_reqs = check_requirements_traceability(packages)
    errors.extend(req_errors)
    std_errors, num_standards, num_linked_reqs = check_standards_linkage(packages)
    errors.extend(std_errors)
    sm_errors, states, transitions = check_state_machine(packages)
    errors.extend(sm_errors)
    cpp_errors, cpp_checked = check_cpp_feature_traceability(declared_reqs)
    errors.extend(cpp_errors)
    lib_errors, lib_checked = check_library_isolation()
    errors.extend(lib_errors)
    libv_errors, libv_checked = check_library_formal_verification(declared_reqs)
    errors.extend(libv_errors)
    syster_errors, symbol_count = check_with_syster()
    errors.extend(syster_errors)

    if errors:
        print("SysML v2 validation FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    syster_note = (
        f", syster: {symbol_count} symbols, 0 errors, 0 warnings"
        if symbol_count is not None
        else ""
    )
    cpp_note = f", {cpp_checked} C++ files traced" if cpp_checked else ""
    lib_note = f", {lib_checked} lib files isolated" if lib_checked else ""
    libv_note = f", {libv_checked} lib models verified" if libv_checked else ""
    print(
        f"SysML v2 validation PASSED: {len(files)} files, {len(packages)} packages, "
        f"{len(declared_reqs)} requirements traced, {num_linked_reqs} linked to "
        f"{num_standards} standards, {len(states)} states, {len(transitions)} transitions"
        f"{cpp_note}{lib_note}{libv_note}{syster_note}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
