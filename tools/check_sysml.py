#!/usr/bin/env python3
"""Lightweight static validator for Herald's OMG SysML v2.0 textual model."""

from __future__ import annotations

import json
import os
import re
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSML_DIR = ROOT / "model" / "sysml"
DEFAULT_STDLIB_DIR = ROOT / ".tools" / "sysml.library"
EXPECTED_REQS = {f"REQ-{i:03d}" for i in range(1, 12)}
CPP_EXTENSIONS = {".h", ".hpp", ".cpp", ".cc", ".cl"}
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


def _check_library_sysml_normative_grounding(
    model_dir: Path, sysml_files: list[Path]
) -> list[str]:
    """Ensure every requirement in a library's SysML v2 model has @NormativeRef and dependency links."""
    errors: list[str] = []
    combined = "\n".join(
        strip_comments(path.read_text(encoding="utf-8")) for path in sysml_files
    )
    catalog = set(
        re.findall(
            r"\bitem\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*NormativeSpecification\s*\{",
            combined,
        )
    )
    req_blocks = extract_brace_blocks(
        combined,
        r"\brequirement\s+def\s+<'([^']+)'>\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{",
    )
    if not req_blocks:
        return errors

    dep_map: dict[str, list[str]] = {}
    for src, targets_raw in re.findall(
        r"\bdependency\s+[A-Za-z_][A-Za-z0-9_]*\s+from\s+([A-Za-z_][A-Za-z0-9_]*)\s+to\s+([^;]+);",
        combined,
    ):
        targets = [t.strip() for t in targets_raw.split(",") if t.strip()]
        for target in targets:
            if target not in catalog:
                errors.append(
                    f"{model_dir}: dependency from '{src}' references unknown NormativeSpecification '{target}'"
                )
        dep_map.setdefault(src, []).extend(targets)

    referenced_standards: set[str] = set()
    for match, body in req_blocks:
        req_id, req_name = match.group(1), match.group(2)
        citations = extract_brace_blocks(body, r"@NormativeRef\s*\{")
        if not citations:
            errors.append(
                f"{model_dir}: {req_id} ({req_name}) missing @NormativeRef citation annotation"
            )
        for _, cbody in citations:
            for field in ("spec_name", "clause", "uri"):
                fmatch = re.search(rf'\b{field}\s*=\s*"([^"]+)"', cbody)
                if not fmatch or not fmatch.group(1).strip():
                    errors.append(
                        f"{model_dir}: {req_id} ({req_name}) @NormativeRef missing non-empty '{field}'"
                    )
                elif field == "uri" and not fmatch.group(1).startswith("https://"):
                    errors.append(
                        f"{model_dir}: {req_id} ({req_name}) @NormativeRef uri must start with 'https://'"
                    )

        targets = dep_map.get(req_name, [])
        if not targets:
            errors.append(
                f"{model_dir}: {req_id} ({req_name}) missing dependency link to NormativeSpecification"
            )
        referenced_standards.update(targets)

    unused = sorted(catalog - referenced_standards)
    if unused:
        errors.append(
            f"{model_dir}: unreferenced NormativeSpecification catalog item(s): {unused}"
        )
    return errors


def _check_library_dir_with_syster(model_dir: Path) -> list[str]:
    """Run syster on a library's model/ directory when syster is available."""
    syster = shutil.which("syster")
    if not syster:
        return []

    stdlib_env = os.environ.get("SYSTER_STDLIB_PATH")
    stdlib_dir = Path(stdlib_env) if stdlib_env else DEFAULT_STDLIB_DIR
    if not stdlib_dir.is_dir():
        return [
            f"syster: sysml.library not found at {stdlib_dir}; refusing to skip semantic checks for {model_dir}"
        ]

    proc = subprocess.run(
        [syster, "--stdlib-path", str(stdlib_dir), "--json", str(model_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    errors: list[str] = []
    combined = proc.stdout + "\n" + proc.stderr
    for line in combined.splitlines():
        stripped = line.strip()
        if stripped.startswith("parse error:") or stripped.startswith("error:"):
            errors.append(f"syster ({model_dir}): {stripped}")

    json_start = proc.stdout.find("{")
    if json_start == -1:
        errors.append(f"syster ({model_dir}): missing JSON summary output")
        return errors

    try:
        payload = json.loads(proc.stdout[json_start:])
    except json.JSONDecodeError as exc:
        errors.append(f"syster ({model_dir}): invalid JSON output: {exc}")
        return errors

    model_dir_str = str(model_dir.resolve()).replace("\\", "/")
    try:
        rel_model_dir = str(model_dir.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        rel_model_dir = ""

    lib_diags: list[dict] = []
    for diag in payload.get("diagnostics", []):
        dfile = str(diag.get("file", "")).replace("\\", "/")
        if (
            dfile.startswith(model_dir_str)
            or (rel_model_dir and dfile.startswith(rel_model_dir))
            or "/model/" in dfile
        ):
            lib_diags.append(diag)

    for diag in lib_diags:
        errors.append(
            f"syster ({model_dir}): {diag.get('file')}:{diag.get('line')}:{diag.get('col')} "
            f"[{diag.get('severity')}] {diag.get('code', '')} {diag.get('message')}"
        )
    if not lib_diags and proc.returncode != 0 and not payload.get("diagnostics"):
        errors.append(f"syster ({model_dir}): exited with status {proc.returncode}")
    return errors


SCALAR_VALUE_TYPES = (
    "Boolean",
    "String",
    "Integer",
    "Natural",
    "Positive",
    "Real",
    "Complex",
    "Rational",
)
RESERVED_FEATURE_NAMES = ("state", "frame", "standard", "message", "done")


def check_sysml_hygiene(files: list[Path]) -> list[str]:
    """Enforce project-wide Zero SysML v2 Problems hygiene rules on a set of .sysml files."""
    errors: list[str] = []
    cleaned_files: list[tuple[Path, str]] = []
    item_defs: set[str] = set()
    attr_defs: set[str] = set()
    def_header_pattern = re.compile(
        r"\b(?:enum|item|attribute|port|part|state|requirement|verification|metadata)\s+def\s+(?:<'[^']+'>\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\{"
    )

    for path in files:
        raw_text = path.read_text(encoding="utf-8")
        # Check missing-doc on raw text because strip_comments removes `/* ... */` inside `doc /* ... */`.
        for def_match, def_body in extract_brace_blocks(raw_text, def_header_pattern.pattern):
            def_name = def_match.group(1)
            if not re.search(r"\bdoc\s*/\*", def_body):
                errors.append(
                    f"{path.name}: missing-doc — definition '{def_name}' has no 'doc /* ... */' documentation"
                )

        cleaned = strip_comments(raw_text)
        cleaned_files.append((path, cleaned))
        errors.extend(check_delimiters(path, cleaned))
        for regex, desc in FORBIDDEN_PATTERNS:
            if regex.search(cleaned):
                errors.append(f"{path.name}: forbidden {desc}")
        item_defs.update(
            re.findall(r"\bitem\s+def\s+([A-Za-z_][A-Za-z0-9_]*)\b", cleaned)
        )
        attr_defs.update(
            re.findall(r"\battribute\s+def\s+([A-Za-z_][A-Za-z0-9_]*)\b", cleaned)
        )

    reserved_pattern = re.compile(
        r"\b(?:in\s+|out\s+)?(?:attribute|item|subject)\s+("
        + "|".join(RESERVED_FEATURE_NAMES)
        + r")\s*:"
    )
    attr_usage_pattern = re.compile(
        r"\b(?:in\s+|out\s+)?attribute\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*~?([A-Za-z_][A-Za-z0-9_]*)"
    )
    item_usage_pattern = re.compile(
        r"\b(?:in\s+|out\s+)?item\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*~?([A-Za-z_][A-Za-z0-9_]*)"
    )
    scalar_type_pattern = re.compile(r"\b(?:" + "|".join(SCALAR_VALUE_TYPES) + r")\b")
    satisfy_pattern = re.compile(r"\bsatisfy\s+requirement\s+([A-Za-z_][A-Za-z0-9_]*)")

    seen_packages: dict[str, str] = {}
    for path, cleaned in cleaned_files:
        for match in reserved_pattern.finditer(cleaned):
            errors.append(
                f"{path.name}: reserved SysML v2 keyword '{match.group(1)}' used as feature/subject identifier"
            )
        for match in satisfy_pattern.finditer(cleaned):
            prefix = cleaned[: match.start()].rstrip()
            if not re.search(r"\bassert$", prefix):
                errors.append(
                    f"{path.name}: satisfy-without-assert — 'satisfy requirement {match.group(1)}' must be preceded by 'assert' (SysML 8.2.2.21.2)"
                )
        for match in attr_usage_pattern.finditer(cleaned):
            usage_name, type_name = match.group(1), match.group(2)
            if type_name in item_defs:
                errors.append(
                    f"{path.name}: metaclass mismatch — attribute '{usage_name}' cannot be typed by item def '{type_name}' (use 'item')"
                )
        for match in item_usage_pattern.finditer(cleaned):
            usage_name, type_name = match.group(1), match.group(2)
            if type_name in attr_defs:
                errors.append(
                    f"{path.name}: metaclass mismatch — item '{usage_name}' cannot be typed by attribute def '{type_name}' (use 'attribute')"
                )
        for _, constraint_body in extract_brace_blocks(cleaned, r"\brequire\s+constraint\s*\{"):
            for qual_match in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*::[A-Za-z_][A-Za-z0-9_]*)\b", constraint_body):
                errors.append(
                    f"{path.name}: unresolved-constraint-reference — qualified reference '{qual_match.group(1)}' in require constraint (use a boolean/attribute predicate)"
                )
        for pkg_match, pkg_body in extract_brace_blocks(
            cleaned, r"\bpackage\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{"
        ):
            pkg_name = pkg_match.group(1)
            if pkg_name in seen_packages:
                errors.append(
                    f"{path.name}: duplicate-definition — package '{pkg_name}' is already declared in {seen_packages[pkg_name]}"
                )
            else:
                seen_packages[pkg_name] = path.name
            seen_defs: set[str] = set()
            seen_short_names: set[str] = set()
            for def_match in def_header_pattern.finditer(pkg_body):
                def_name = def_match.group(1)
                if def_name in seen_defs:
                    errors.append(
                        f"{path.name}: duplicate-definition — '{def_name}' is defined multiple times in package '{pkg_name}'"
                    )
                seen_defs.add(def_name)
                short_match = re.search(r"<'([^']+)'>", def_match.group(0))
                if short_match:
                    short_name = short_match.group(1)
                    if short_name in seen_short_names:
                        errors.append(
                            f"{path.name}: duplicate-definition — short name '{short_name}' is defined multiple times in package '{pkg_name}'"
                        )
                    seen_short_names.add(short_name)
            if re.search(r"\bprivate\s+import\s+ScalarValues::\*\s*;", pkg_body):
                if not scalar_type_pattern.search(pkg_body):
                    errors.append(
                        f"{path.name}: package '{pkg_name}' has unused 'private import ScalarValues::*'"
                    )

    return errors


def _find_sysml_lsp_server() -> Path | None:
    """Locate the installed sysml-v2-lsp server.js used by VS Code."""
    env_path = os.environ.get("SYSML_LSP_SERVER")
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate
        return None

    home = Path.home()
    candidates: list[Path] = []
    for ext_root in (
        home / ".vscode" / "extensions",
        home / ".vscode-insiders" / "extensions",
        home / ".antigravity" / "extensions",
    ):
        try:
            if not ext_root.is_dir():
                continue
            candidates.extend(
                ext_root.glob(
                    "jamied.sysml-v2-support-*/node_modules/sysml-v2-lsp/dist/server/server.js"
                )
            )
        except OSError:
            continue

    readable = [p for p in candidates if p.is_file() and os.access(p, os.R_OK)]
    if not readable:
        return None
    return sorted(readable)[-1]


def check_with_sysml_lsp(files: list[Path]) -> tuple[list[str], int | None]:
    """Run sysml-v2-lsp over project .sysml files and fail on Error/Warning/Info diagnostics.

    LSP severity 4 (Hint, e.g. naming-convention on PascalCase/ALL_CAPS identifiers aligned with
    TLA+ state names) is ignored because it does not appear as a VS Code problem.
    """
    node = shutil.which("node")
    server = _find_sysml_lsp_server()
    if not node or not server or not files:
        return [], None

    proc = subprocess.Popen(
        [node, str(server), "--stdio"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def send(payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        proc.stdin.write(header + raw)
        proc.stdin.flush()

    def drain(
        expected_uris: set[str] | None, max_wait: float, settle: float = 0.6
    ) -> dict[str, list[dict]]:
        diags: dict[str, list[dict]] = {}
        buf = b""
        deadline = time.monotonic() + max_wait
        settled_at: float | None = None
        while time.monotonic() < deadline:
            if settled_at is not None and time.monotonic() >= settled_at:
                break
            timeout = 0.15
            ready, _, _ = select.select([proc.stdout], [], [], timeout)
            if not ready:
                continue
            chunk = proc.stdout.read1(65536)
            if not chunk:
                break
            buf += chunk
            while b"\r\n\r\n" in buf:
                hdr, rest = buf.split(b"\r\n\r\n", 1)
                clen: int | None = None
                for line in hdr.decode("ascii", errors="replace").split("\r\n"):
                    if line.lower().startswith("content-length:"):
                        try:
                            clen = int(line.split(":", 1)[1].strip())
                        except ValueError:
                            clen = None
                if clen is None or len(rest) < clen:
                    break
                body = rest[:clen]
                buf = rest[clen:]
                try:
                    msg = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if msg.get("method") == "textDocument/publishDiagnostics":
                    params = msg.get("params", {})
                    uri = params.get("uri")
                    if uri:
                        diags[uri] = params.get("diagnostics", [])
                        if expected_uris and expected_uris.issubset(diags.keys()):
                            settled_at = time.monotonic() + settle
        return diags

    try:
        send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "processId": None,
                    "rootUri": ROOT.as_uri(),
                    "workspaceFolders": [{"uri": ROOT.as_uri(), "name": ROOT.name}],
                    "capabilities": {},
                },
            }
        )
        drain(None, 2.0, settle=0.2)
        send({"jsonrpc": "2.0", "method": "initialized", "params": {}})
        drain(None, 1.5, settle=0.2)

        opened_uris: set[str] = set()
        for path in files:
            uri = path.resolve().as_uri()
            opened_uris.add(uri)
            send(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didOpen",
                    "params": {
                        "textDocument": {
                            "uri": uri,
                            "languageId": "sysml",
                            "version": 1,
                            "text": path.read_text(encoding="utf-8"),
                        }
                    },
                }
            )

        diags_by_uri = drain(opened_uris, 8.0, settle=0.8)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)

    errors: list[str] = []
    for uri, ds in sorted(diags_by_uri.items()):
        for d in ds:
            sev = int(d.get("severity", 4))
            if sev <= 3:
                ln = int(d.get("range", {}).get("start", {}).get("line", 0)) + 1
                code = d.get("code", "")
                msg = d.get("message", "")
                errors.append(
                    f"sysml-v2-lsp: {uri}:{ln} [sev={sev}] {code} {msg}"
                )
    return errors, len(opened_uris)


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
        if sysml_files:
            errors.extend(check_sysml_hygiene(sysml_files))
            errors.extend(_check_library_sysml_normative_grounding(model_dir, sysml_files))
            errors.extend(_check_library_dir_with_syster(model_dir))
    return errors, checked


def main() -> int:
    files = sorted(SYSML_DIR.glob("*.sysml"))
    if not files:
        print(f"ERROR: no .sysml files found in {SYSML_DIR}", file=sys.stderr)
        return 1

    packages, errors = parse_packages(files)
    errors.extend(check_sysml_hygiene(files))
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
    all_project_sysml = sorted(
        list(files) + list((ROOT / "lib").glob("*/model/*.sysml"))
    )
    lsp_errors, lsp_count = check_with_sysml_lsp(all_project_sysml)
    errors.extend(lsp_errors)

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
    lsp_note = (
        f", sysml-v2-lsp: {lsp_count} files, 0 errors/warnings/info"
        if lsp_count is not None
        else ""
    )
    cpp_note = f", {cpp_checked} C++ files traced" if cpp_checked else ""
    lib_note = f", {lib_checked} lib files isolated" if lib_checked else ""
    libv_note = f", {libv_checked} lib models verified" if libv_checked else ""
    print(
        f"SysML v2 validation PASSED: {len(files)} files, {len(packages)} packages, "
        f"{len(declared_reqs)} requirements traced, {num_linked_reqs} linked to "
        f"{num_standards} standards, {len(states)} states, {len(transitions)} transitions"
        f"{cpp_note}{lib_note}{libv_note}{syster_note}{lsp_note}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
