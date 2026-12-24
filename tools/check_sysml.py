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
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SYSML_DIR = ROOT / "model" / "sysml"
DEFAULT_STDLIB_DIR = ROOT / ".tools" / "sysml.library"
EXPECTED_REQS = {f"REQ-{i:03d}" for i in range(1, 21)}
CPP_EXTENSIONS = {".h", ".hpp", ".cpp", ".cc", ".cl"}
FORBIDDEN_PATTERNS = [
    (re.compile(r"\bblock\s+\w+"), "sketch/SysML v1 keyword 'block' (use 'part def')"),
    (re.compile(r"\bstate\s+machine\s+\w+"), "sketch keyword 'state machine' (use 'state def')"),
    (re.compile(r"\bstruct\s+\w+"), "sketch keyword 'struct' (use 'item def' or 'attribute def')"),
]
TOKEN_PATTERN = re.compile(r'"(?:\\.|[^"\\])*"|/\*.*?\*/|//[^\n]*', flags=re.DOTALL)
INCLUDE_PATTERN = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', flags=re.MULTILINE)
FORBIDDEN_LIB_INCLUDE_PREFIXES = ("herald/", "include/", "src/")
SCALAR_VALUE_TYPES = ("Boolean", "String", "Integer", "Natural", "Positive", "Real", "Complex", "Rational")
RESERVED_FEATURE_NAMES = ("state", "frame", "standard", "message", "done")
DEF_HEADER_RE = re.compile(
    r"\b(?:enum|item|attribute|port|part|state|requirement|verification|metadata)\s+def\s+(?:<'[^']+'>\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\{"
)


def strip_comments(text: str) -> str:
    """Remove line and block comments while keeping quoted string literals intact."""
    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return token if token.startswith('"') else ""

    return TOKEN_PATTERN.sub(_replace, text)


def _find_matching_brace(text: str, open_idx: int) -> int:
    """Return the index of the closing brace matching text[open_idx], or -1 if unmatched."""
    depth = 0
    in_string = False
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == '"' and (idx == 0 or text[idx - 1] != "\\"):
            in_string = not in_string
            continue
        if in_string:
            continue
        depth += 1 if ch == "{" else (-1 if ch == "}" else 0)
        if depth == 0:
            return idx
    return -1


def extract_brace_blocks(text: str, header_pattern: str) -> list[tuple[re.Match[str], str]]:
    """Extract (match, body) pairs for blocks delimited by balanced braces."""
    results: list[tuple[re.Match[str], str]] = []
    for match in re.finditer(header_pattern, text):
        open_idx = text.find("{", match.end() - 1)
        if open_idx == -1:
            continue
        close_idx = _find_matching_brace(text, open_idx)
        if close_idx != -1:
            results.append((match, text[open_idx + 1 : close_idx]))
    return results


def _process_delimiter_char(
    path: Path, ch: str, line: int, stack: list[tuple[str, int]]
) -> list[str]:
    """Update delimiter nesting stack for one non-string character."""
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = {v: k for k, v in pairs.items()}
    if ch in pairs:
        stack.append((ch, line))
        return []
    if ch not in closing:
        return []
    if not stack or stack[-1][0] != closing[ch]:
        return [f"{path.name}:{line}: unmatched '{ch}'"]
    stack.pop()
    return []


def check_delimiters(path: Path, text: str) -> list[str]:
    """Verify balanced braces, parentheses, brackets, and string literals."""
    errors: list[str] = []
    stack: list[tuple[str, int]] = []
    in_string = False
    line = 1
    for idx, ch in enumerate(text):
        if ch == "\n":
            line += 1
        elif ch == '"' and (idx == 0 or text[idx - 1] != "\\"):
            in_string = not in_string
        elif not in_string:
            errors.extend(_process_delimiter_char(path, ch, line, stack))
    if in_string:
        errors.append(f"{path.name}: unterminated string literal")
    errors.extend(f"{path.name}:{oline}: unclosed '{opener}'" for opener, oline in stack)
    return errors


def parse_packages(files: list[Path]) -> tuple[dict[str, str], list[str]]:
    """Parse top-level SysML package bodies and report lexical delimiter errors."""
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
    """Ensure every private wildcard import references a declared or standard package."""
    known = set(packages) | {"ScalarValues", "ISQ", "SI", "Base"}
    errors: list[str] = []
    for pkg, body in packages.items():
        for imp in re.findall(r"\bprivate\s+import\s+([A-Za-z_][A-Za-z0-9_]*)::\*\s*;", body):
            if imp not in known:
                errors.append(f"package {pkg}: unresolved import '{imp}::*'")
    return errors


def check_requirements_traceability(packages: dict[str, str]) -> tuple[list[str], set[str]]:
    """Verify every declared top-level requirement has satisfy and verify bindings."""
    errors: list[str] = []
    req_body = packages.get("HeraldRequirements", "")
    blocks_body = packages.get("HeraldBlocks", "")
    verif_body = packages.get("HeraldVerification", "")
    declared = set(re.findall(r"requirement\s+def\s+<'([^']+)'>", req_body))
    missing_decl = sorted(EXPECTED_REQS - declared)
    if missing_decl:
        errors.append(f"HeraldRequirements: missing requirement defs for {missing_decl}")
    expected_usages = {f"req{rid.split('-')[1]}" for rid in declared if re.fullmatch(r"REQ-\d{3}", rid)}
    satisfied = set(re.findall(r"satisfy\s+requirement\s+(req\d{3})\s*:\s*[A-Za-z_][A-Za-z0-9_]*\s+by\s+[^;]+;", blocks_body))
    if expected_usages - satisfied:
        errors.append(f"HeraldBlocks: missing satisfy bindings for {sorted(expected_usages - satisfied)}")
    verified = set(re.findall(r"verify\s+(req\d{3})\s*:\s*[A-Za-z_][A-Za-z0-9_]*\s*;", verif_body))
    if expected_usages - verified:
        errors.append(f"HeraldVerification: missing verification objectives for {sorted(expected_usages - verified)}")
    return errors, declared


def check_state_machine(packages: dict[str, str]) -> tuple[list[str], list[str], list[tuple[str, str, str]]]:
    """Validate HeraldBehavior state declarations, transition endpoints, and entry state."""
    errors: list[str] = []
    beh_body = packages.get("HeraldBehavior", "")
    states = re.findall(r"^\s*state\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", beh_body, flags=re.MULTILINE)
    state_set = set(states)
    if len(states) != len(state_set):
        errors.append("HeraldBehavior: duplicate state declaration found")
    pattern = (
        r"transition\s+([A-Za-z_][A-Za-z0-9_]*)\s+first\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+if\s+.*?)\s+then\s+([A-Za-z_][A-Za-z0-9_]*)\s*;"
        r"|transition\s+([A-Za-z_][A-Za-z0-9_]*)\s+first\s+([A-Za-z_][A-Za-z0-9_]*)\s+then\s+([A-Za-z_][A-Za-z0-9_]*)\s*;"
    )
    parsed: list[tuple[str, str, str]] = []
    for t in re.findall(pattern, beh_body, flags=re.DOTALL):
        name, src, dst = (t[0], t[1], t[2]) if t[0] else (t[3], t[4], t[5])
        parsed.append((name, src, dst))
        if src not in state_set or dst not in state_set:
            errors.append(f"HeraldBehavior: transition '{name}' references undeclared state ('{src}' -> '{dst}')")
    if not parsed:
        errors.append("HeraldBehavior: no transitions parsed")
    entry_match = re.search(r"\bentry\s*;\s*then\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", beh_body)
    if not entry_match or entry_match.group(1) not in state_set:
        errors.append("HeraldBehavior: missing or undeclared initial 'entry; then <State>;'")
    return errors, states, parsed


def _validate_normative_catalogue(std_body: str) -> tuple[set[str], list[str]]:
    """Collect NormativeSpecification items and validate their required fields."""
    errors: list[str] = []
    catalogue: set[str] = set()
    for match, body in extract_brace_blocks(std_body, r"\bitem\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*NormativeSpecification\s*\{"):
        name = match.group(1)
        catalogue.add(name)
        for field in ("identifier", "title", "version", "uri"):
            fmatch = re.search(rf':>>\s*{field}\s*=\s*"([^"]+)"\s*;', body)
            if not fmatch or not fmatch.group(1).strip():
                errors.append(f"HeraldStandards: '{name}' missing non-empty '{field}'")
            elif field == "uri" and not fmatch.group(1).startswith("https://"):
                errors.append(f"HeraldStandards: '{name}' uri must start with 'https://'")
    if not catalogue:
        errors.append("HeraldStandards: no NormativeSpecification items declared")
    return catalogue, errors


def _collect_dependency_map(text: str, catalogue: set[str], label: str) -> tuple[dict[str, list[str]], list[str]]:
    """Extract dependency edges from requirement definitions to normative specifications."""
    errors: list[str] = []
    dep_map: dict[str, list[str]] = {}
    for dep_name, src, targets_raw in re.findall(r"\bdependency\s+([A-Za-z_][A-Za-z0-9_]*)\s+from\s+([A-Za-z_][A-Za-z0-9_]*)\s+to\s+([^;]+);", text):
        targets = [t.strip() for t in targets_raw.split(",") if t.strip()]
        if not targets:
            errors.append(f"{label}: dependency '{dep_name}' has no targets")
        for target in targets:
            if target not in catalogue:
                errors.append(f"{label}: dependency from '{src}' references unknown NormativeSpecification '{target}'")
        dep_map.setdefault(src, []).extend(targets)
    return dep_map, errors


def _validate_requirement_citations(
    label: str, req_blocks: list[tuple[re.Match[str], str]], dep_map: dict[str, list[str]], require_semi: bool
) -> tuple[set[str], list[str]]:
    """Validate @NormativeRef annotations and dependency links on requirement blocks."""
    errors: list[str] = []
    referenced: set[str] = set()
    semi = r"\s*;" if require_semi else ""
    for match, body in req_blocks:
        req_id, req_name = match.group(1), match.group(2)
        citations = extract_brace_blocks(body, r"@NormativeRef\s*\{")
        if not citations:
            errors.append(f"{label}: {req_id} ({req_name}) missing @NormativeRef citation annotation")
        errors.extend(_check_citation_fields(label, req_id, req_name, citations, semi))
        targets = dep_map.get(req_name, [])
        if not targets:
            errors.append(f"{label}: {req_id} ({req_name}) missing dependency link to NormativeSpecification")
        referenced.update(targets)
    return referenced, errors


def _check_citation_fields(
    label: str, req_id: str, req_name: str, citations: list[tuple[re.Match[str], str]], semi: str
) -> list[str]:
    """Check spec_name, clause, and https URI fields inside @NormativeRef blocks."""
    errors: list[str] = []
    for _, cbody in citations:
        for field in ("spec_name", "clause", "uri"):
            fmatch = re.search(rf'\b{field}\s*=\s*"([^"]+)"{semi}', cbody)
            if not fmatch or not fmatch.group(1).strip():
                errors.append(f"{label}: {req_id} ({req_name}) @NormativeRef missing non-empty '{field}'")
            elif field == "uri" and not fmatch.group(1).startswith("https://"):
                errors.append(f"{label}: {req_id} ({req_name}) @NormativeRef uri must start with 'https://'")
    return errors


def check_standards_linkage(packages: dict[str, str]) -> tuple[list[str], int, int]:
    """Verify full bidirectional linkage between HeraldRequirements and HeraldStandards."""
    std_body = packages.get("HeraldStandards", "")
    req_body = packages.get("HeraldRequirements", "")
    if not std_body:
        return ["HeraldStandards: package missing"], 0, 0
    catalogue, errors = _validate_normative_catalogue(std_body)
    dep_map, dep_errors = _collect_dependency_map(req_body, catalogue, "HeraldRequirements")
    errors.extend(dep_errors)
    req_blocks = extract_brace_blocks(req_body, r"\brequirement\s+def\s+<'([^']+)'>\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*:>\s*[A-Za-z_][A-Za-z0-9_]*)?\s*\{")
    referenced, cite_errors = _validate_requirement_citations("HeraldRequirements", req_blocks, dep_map, True)
    errors.extend(cite_errors)
    if catalogue - referenced:
        errors.append(f"HeraldStandards: unreferenced catalogue item(s): {sorted(catalogue - referenced)}")
    return errors, len(catalogue), len(req_blocks)


def _run_syster_json(target_dir: Path, label: str) -> tuple[dict[str, Any] | None, int, list[str]]:
    """Invoke syster with JSON output and return parsed payload, return code, and errors."""
    syster = shutil.which("syster")
    if not syster:
        return None, 0, []
    stdlib_env = os.environ.get("SYSTER_STDLIB_PATH")
    stdlib_dir = Path(stdlib_env) if stdlib_env else DEFAULT_STDLIB_DIR
    if not stdlib_dir.is_dir():
        return None, 1, [f"{label}: sysml.library not found at {stdlib_dir}; refusing to skip semantic checks"]
    proc = subprocess.run([syster, "--stdlib-path", str(stdlib_dir), "--json", str(target_dir)], capture_output=True, text=True, check=False)
    errors = [f"{label}: {line.strip()}" for line in (proc.stdout + "\n" + proc.stderr).splitlines() if line.strip().startswith(("parse error:", "error:"))]
    json_start = proc.stdout.find("{")
    if json_start == -1:
        errors.append(f"{label}: missing JSON summary output")
        return None, proc.returncode, errors
    try:
        return json.loads(proc.stdout[json_start:]), proc.returncode, errors
    except json.JSONDecodeError as exc:
        errors.append(f"{label}: invalid JSON output: {exc}")
        return None, proc.returncode, errors


def check_with_syster() -> tuple[list[str], int | None]:
    """Run syster over Herald's top-level SysML directory and return project diagnostics."""
    if not shutil.which("syster"):
        return [], None
    payload, rc, errors = _run_syster_json(SYSML_DIR, "syster")
    if payload is None:
        return errors, None
    diagnostics = payload.get("diagnostics", [])
    scoped = [d for d in diagnostics if (df := str(d.get("file", "")).replace("\\", "/")).startswith("model/") or "/model/" in df]
    errors.extend(f"syster: {d.get('file')}:{d.get('line')}:{d.get('col')} [{d.get('severity')}] {d.get('code', '')} {d.get('message')}" for d in scoped)
    if not scoped and rc != 0 and not diagnostics:
        errors.append(f"syster: exited with status {rc}")
    return errors, payload.get("symbol_count")


def check_cpp_feature_traceability(declared_reqs: set[str], search_dirs: list[Path] | None = None) -> tuple[list[str], int]:
    """Ensure every C++ implementation file cites at least one declared REQ-XXX ID."""
    dirs = search_dirs if search_dirs is not None else [ROOT / "lib", ROOT / "include", ROOT / "src"]
    errors: list[str] = []
    checked = 0
    for base in dirs:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix not in CPP_EXTENSIONS:
                continue
            checked += 1
            cited = set(re.findall(r"\bREQ-\d{3}(?:-\d{2})?\b", path.read_text(encoding="utf-8")))
            if not cited:
                errors.append(f"{path}: unallocated feature — missing REQ-XXX requirement citation")
            elif cited - declared_reqs:
                errors.append(f"{path}: cites undeclared requirement(s): {sorted(cited - declared_reqs)}")
    return errors, checked


def check_library_isolation(lib_dir: Path | None = None) -> tuple[list[str], int]:
    """Enforce REQ-010: reusable sub-libraries must not include Herald app headers."""
    base = lib_dir if lib_dir is not None else ROOT / "lib"
    if not base.exists():
        return [], 0
    errors: list[str] = []
    checked = 0
    for path in sorted(base.rglob("*")):
        if not path.is_file() or path.suffix not in CPP_EXTENSIONS:
            continue
        checked += 1
        for inc in INCLUDE_PATTERN.findall(path.read_text(encoding="utf-8")):
            norm = inc.replace("\\", "/")
            if norm.startswith(FORBIDDEN_LIB_INCLUDE_PREFIXES) or "/include/herald/" in norm or "/herald/" in norm.lower() or Path(norm).name.startswith("Herald"):
                errors.append(f"{path}: REQ-010 violation — reusable library includes Herald-specific header '{inc}'")
    return errors, checked


def _check_library_sysml_normative_grounding(model_dir: Path, sysml_files: list[Path]) -> list[str]:
    """Ensure every requirement in a library's SysML v2 model has @NormativeRef and dependency links."""
    combined = "\n".join(strip_comments(path.read_text(encoding="utf-8")) for path in sysml_files)
    catalogue = set(re.findall(r"\bitem\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*NormativeSpecification\s*\{", combined))
    req_blocks = extract_brace_blocks(combined, r"\brequirement\s+def\s+<'([^']+)'>\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{")
    if not req_blocks:
        return []
    dep_map, errors = _collect_dependency_map(combined, catalogue, str(model_dir))
    referenced, cite_errors = _validate_requirement_citations(str(model_dir), req_blocks, dep_map, False)
    errors.extend(cite_errors)
    if catalogue - referenced:
        errors.append(f"{model_dir}: unreferenced NormativeSpecification catalogue item(s): {sorted(catalogue - referenced)}")
    return errors


def _check_library_dir_with_syster(model_dir: Path) -> list[str]:
    """Run syster on a library's model/ directory when syster is available."""
    if not shutil.which("syster"):
        return []
    payload, rc, errors = _run_syster_json(model_dir, f"syster ({model_dir})")
    if payload is None:
        return errors
    model_dir_str = str(model_dir.resolve()).replace("\\", "/")
    try:
        rel_model_dir = str(model_dir.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        rel_model_dir = ""
    scoped = [
        d for d in payload.get("diagnostics", [])
        if (df := str(d.get("file", "")).replace("\\", "/")).startswith(model_dir_str)
        or (rel_model_dir and df.startswith(rel_model_dir))
        or "/model/" in df
    ]
    errors.extend(f"syster ({model_dir}): {d.get('file')}:{d.get('line')}:{d.get('col')} [{d.get('severity')}] {d.get('code', '')} {d.get('message')}" for d in scoped)
    if not scoped and rc != 0 and not payload.get("diagnostics"):
        errors.append(f"syster ({model_dir}): exited with status {rc}")
    return errors


def _collect_hygiene_defs(files: list[Path]) -> tuple[list[tuple[Path, str]], set[str], set[str], list[str]]:
    """Scan SysML files for missing docs, delimiter errors, forbidden keywords, and def names."""
    errors: list[str] = []
    cleaned_files: list[tuple[Path, str]] = []
    item_defs: set[str] = set()
    attr_defs: set[str] = set()
    for path in files:
        raw_text = path.read_text(encoding="utf-8")
        for def_match, def_body in extract_brace_blocks(raw_text, DEF_HEADER_RE.pattern):
            if not re.search(r"\bdoc\s*/\*", def_body):
                errors.append(f"{path.name}: missing-doc — definition '{def_match.group(1)}' has no 'doc /* ... */' documentation")
        cleaned = strip_comments(raw_text)
        cleaned_files.append((path, cleaned))
        errors.extend(check_delimiters(path, cleaned))
        for regex, desc in FORBIDDEN_PATTERNS:
            if regex.search(cleaned):
                errors.append(f"{path.name}: forbidden {desc}")
        item_defs.update(re.findall(r"\bitem\s+def\s+([A-Za-z_][A-Za-z0-9_]*)\b", cleaned))
        attr_defs.update(re.findall(r"\battribute\s+def\s+([A-Za-z_][A-Za-z0-9_]*)\b", cleaned))
    return cleaned_files, item_defs, attr_defs, errors


def _check_package_hygiene(
    path: Path, cleaned: str, seen_packages: dict[str, str]
) -> list[str]:
    """Check duplicate packages, definitions, short names, and unused ScalarValues imports."""
    errors: list[str] = []
    scalar_re = re.compile(r"\b(?:" + "|".join(SCALAR_VALUE_TYPES) + r")\b")
    for pkg_match, pkg_body in extract_brace_blocks(cleaned, r"\bpackage\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{"):
        pkg_name = pkg_match.group(1)
        if pkg_name in seen_packages:
            errors.append(f"{path.name}: duplicate-definition — package '{pkg_name}' is already declared in {seen_packages[pkg_name]}")
        else:
            seen_packages[pkg_name] = path.name
        errors.extend(_check_duplicate_defs(path.name, pkg_name, pkg_body))
        if re.search(r"\bprivate\s+import\s+ScalarValues::\*\s*;", pkg_body) and not scalar_re.search(pkg_body):
            errors.append(f"{path.name}: package '{pkg_name}' has unused 'private import ScalarValues::*'")
    return errors


def _check_duplicate_defs(filename: str, pkg_name: str, pkg_body: str) -> list[str]:
    """Report duplicate definition names or short names within one package."""
    errors: list[str] = []
    seen_defs: set[str] = set()
    seen_shorts: set[str] = set()
    for def_match in DEF_HEADER_RE.finditer(pkg_body):
        def_name = def_match.group(1)
        if def_name in seen_defs:
            errors.append(f"{filename}: duplicate-definition — '{def_name}' is defined multiple times in package '{pkg_name}'")
        seen_defs.add(def_name)
        short_match = re.search(r"<'([^']+)'>", def_match.group(0))
        if short_match:
            short_name = short_match.group(1)
            if short_name in seen_shorts:
                errors.append(f"{filename}: duplicate-definition — short name '{short_name}' is defined multiple times in package '{pkg_name}'")
            seen_shorts.add(short_name)
    return errors


def _check_file_hygiene(
    path: Path, cleaned: str, item_defs: set[str], attr_defs: set[str], seen_packages: dict[str, str]
) -> list[str]:
    """Apply reserved keyword, assert-satisfy, metaclass, and constraint checks to one file."""
    reserved_re = re.compile(r"\b(?:in\s+|out\s+)?(?:attribute|item|subject)\s+(" + "|".join(RESERVED_FEATURE_NAMES) + r")\s*:")
    attr_re = re.compile(r"\b(?:in\s+|out\s+)?attribute\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*~?([A-Za-z_][A-Za-z0-9_]*)")
    item_re = re.compile(r"\b(?:in\s+|out\s+)?item\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*~?([A-Za-z_][A-Za-z0-9_]*)")
    errors = [f"{path.name}: reserved SysML v2 keyword '{m.group(1)}' used as feature/subject identifier" for m in reserved_re.finditer(cleaned)]
    for m in re.finditer(r"\bsatisfy\s+requirement\s+([A-Za-z_][A-Za-z0-9_]*)", cleaned):
        if not re.search(r"\bassert$", cleaned[: m.start()].rstrip()):
            errors.append(f"{path.name}: satisfy-without-assert — 'satisfy requirement {m.group(1)}' must be preceded by 'assert' (SysML 8.2.2.21.2)")
    errors.extend(f"{path.name}: metaclass mismatch — attribute '{m.group(1)}' cannot be typed by item def '{m.group(2)}' (use 'item')" for m in attr_re.finditer(cleaned) if m.group(2) in item_defs)
    errors.extend(f"{path.name}: metaclass mismatch — item '{m.group(1)}' cannot be typed by attribute def '{m.group(2)}' (use 'attribute')" for m in item_re.finditer(cleaned) if m.group(2) in attr_defs)
    for _, cbody in extract_brace_blocks(cleaned, r"\brequire\s+constraint\s*\{"):
        errors.extend(f"{path.name}: unresolved-constraint-reference — qualified reference '{qm.group(1)}' in require constraint (use a boolean/attribute predicate)" for qm in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*::[A-Za-z_][A-Za-z0-9_]*)\b", cbody))
    errors.extend(_check_package_hygiene(path, cleaned, seen_packages))
    return errors


def check_sysml_hygiene(files: list[Path]) -> list[str]:
    """Enforce project-wide Zero SysML v2 Problems hygiene rules on a set of .sysml files."""
    cleaned_files, item_defs, attr_defs, errors = _collect_hygiene_defs(files)
    seen_packages: dict[str, str] = {}
    for path, cleaned in cleaned_files:
        errors.extend(_check_file_hygiene(path, cleaned, item_defs, attr_defs, seen_packages))
    return errors


def _find_sysml_lsp_server() -> Path | None:
    """Locate the installed sysml-v2-lsp server.js used by VS Code."""
    env_path = os.environ.get("SYSML_LSP_SERVER")
    if env_path:
        candidate = Path(env_path)
        return candidate if candidate.is_file() else None
    home = Path.home()
    candidates: list[Path] = []
    for ext_root in (home / ".vscode" / "extensions", home / ".vscode-insiders" / "extensions", home / ".antigravity" / "extensions"):
        try:
            if ext_root.is_dir():
                candidates.extend(ext_root.glob("jamied.sysml-v2-support-*/node_modules/sysml-v2-lsp/dist/server/server.js"))
        except OSError:
            continue
    readable = [p for p in candidates if p.is_file() and os.access(p, os.R_OK)]
    return sorted(readable)[-1] if readable else None


def _lsp_send(proc: subprocess.Popen[bytes], payload: dict[str, Any]) -> None:
    """Send one JSON-RPC message framed with Content-Length."""
    raw = json.dumps(payload).encode("utf-8")
    assert proc.stdin is not None
    proc.stdin.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    proc.stdin.flush()


def _parse_lsp_buffer(buf: bytes, diags: dict[str, list[dict[str, Any]]]) -> tuple[bytes, bool]:
    """Drain complete Content-Length JSON-RPC frames from buf into diags."""
    updated = False
    while b"\r\n\r\n" in buf:
        hdr, rest = buf.split(b"\r\n\r\n", 1)
        clen = _parse_content_length(hdr)
        if clen is None or len(rest) < clen:
            break
        body, buf = rest[:clen], rest[clen:]
        updated = _record_lsp_diagnostics(body, diags) or updated
    return buf, updated


def _parse_content_length(hdr: bytes) -> int | None:
    """Extract numeric Content-Length from an LSP header block."""
    for line in hdr.decode("ascii", errors="replace").split("\r\n"):
        if line.lower().startswith("content-length:"):
            try:
                return int(line.split(":", 1)[1].strip())
            except ValueError:
                return None
    return None


def _record_lsp_diagnostics(body: bytes, diags: dict[str, list[dict[str, Any]]]) -> bool:
    """Store publishDiagnostics payloads from one decoded LSP JSON message."""
    try:
        msg = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if msg.get("method") != "textDocument/publishDiagnostics":
        return False
    uri = msg.get("params", {}).get("uri")
    if not uri:
        return False
    diags[uri] = msg["params"].get("diagnostics", [])
    return True


def _lsp_drain(
    proc: subprocess.Popen[bytes], expected_uris: set[str] | None, max_wait: float, settle: float
) -> dict[str, list[dict[str, Any]]]:
    """Read LSP diagnostics until expected URIs settle or max_wait expires."""
    assert proc.stdout is not None
    diags: dict[str, list[dict[str, Any]]] = {}
    buf = b""
    deadline = time.monotonic() + max_wait
    settled_at: float | None = None
    while time.monotonic() < deadline:
        if settled_at is not None and time.monotonic() >= settled_at:
            break
        ready, _, _ = select.select([proc.stdout], [], [], 0.15)
        if not ready:
            continue
        chunk = proc.stdout.read1(65536)  # type: ignore[attr-defined]
        if not chunk:
            break
        buf, _ = _parse_lsp_buffer(buf + chunk, diags)
        if expected_uris and expected_uris.issubset(diags.keys()):
            settled_at = time.monotonic() + settle
    return diags


def check_with_sysml_lsp(files: list[Path]) -> tuple[list[str], int | None]:
    """Run sysml-v2-lsp over project .sysml files and fail on Error/Warning/Info diagnostics."""
    node = shutil.which("node")
    server = _find_sysml_lsp_server()
    if not node or not server or not files:
        return [], None
    proc = subprocess.Popen([node, str(server), "--stdio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    opened_uris: set[str] = set()
    try:
        _lsp_send(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"processId": None, "rootUri": ROOT.as_uri(), "workspaceFolders": [{"uri": ROOT.as_uri(), "name": ROOT.name}], "capabilities": {}}})
        _lsp_drain(proc, None, 2.0, 0.2)
        _lsp_send(proc, {"jsonrpc": "2.0", "method": "initialized", "params": {}})
        _lsp_drain(proc, None, 1.5, 0.2)
        for path in files:
            uri = path.resolve().as_uri()
            opened_uris.add(uri)
            _lsp_send(proc, {"jsonrpc": "2.0", "method": "textDocument/didOpen", "params": {"textDocument": {"uri": uri, "languageId": "sysml", "version": 1, "text": path.read_text(encoding="utf-8")}}})
        diags_by_uri = _lsp_drain(proc, opened_uris, 8.0, 0.8)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)
    return _format_lsp_errors(diags_by_uri), len(opened_uris)


def _format_lsp_errors(diags_by_uri: dict[str, list[dict[str, Any]]]) -> list[str]:
    """Convert LSP diagnostics with severity <= 3 into readable error strings."""
    errors: list[str] = []
    for uri, ds in sorted(diags_by_uri.items()):
        for d in ds:
            sev = int(d.get("severity", 4))
            if sev <= 3:
                ln = int(d.get("range", {}).get("start", {}).get("line", 0)) + 1
                errors.append(f"sysml-v2-lsp: {uri}:{ln} [sev={sev}] {d.get('code', '')} {d.get('message', '')}")
    return errors


def _validate_single_library_models(sublib: Path, declared_reqs: set[str]) -> list[str]:
    """Check formal models inside one reusable library directory."""
    model_dir = sublib / "model"
    if not model_dir.is_dir():
        return [f"{sublib}: REQ-011 violation — missing standalone formal model directory 'model/'"]
    tla_files = sorted(model_dir.rglob("*.tla"))
    sysml_files = sorted(model_dir.rglob("*.sysml"))
    model_files = tla_files + sysml_files
    if not model_files:
        return [f"{model_dir}: REQ-011 violation — no .tla or .sysml formal model found"]
    errors = [f"{tla}: REQ-011 violation — missing sibling TLC config '{tla.with_suffix('.cfg').name}'" for tla in tla_files if not tla.with_suffix(".cfg").exists()]
    for mfile in model_files:
        cited = set(re.findall(r"\bREQ-\d{3}(?:-\d{2})?\b", mfile.read_text(encoding="utf-8")))
        if not cited:
            errors.append(f"{mfile}: REQ-011 violation — formal model must cite governing Herald REQ-XXX scope")
        elif cited - declared_reqs:
            errors.append(f"{mfile}: REQ-011 violation — cites undeclared requirement(s): {sorted(cited - declared_reqs)}")
    if sysml_files:
        errors.extend(check_sysml_hygiene(sysml_files))
        errors.extend(_check_library_sysml_normative_grounding(model_dir, sysml_files))
        errors.extend(_check_library_dir_with_syster(model_dir))
    return errors


def check_library_formal_verification(declared_reqs: set[str], lib_dir: Path | None = None) -> tuple[list[str], int]:
    """Enforce REQ-011: each lib/<name>/ has its own formal model scoped to Herald REQs."""
    base = lib_dir if lib_dir is not None else ROOT / "lib"
    if not base.exists():
        return [], 0
    errors: list[str] = []
    checked = 0
    for sublib in sorted(p for p in base.iterdir() if p.is_dir()):
        if not any(f.is_file() and f.suffix in CPP_EXTENSIONS for f in sublib.rglob("*")):
            continue
        checked += 1
        errors.extend(_validate_single_library_models(sublib, declared_reqs))
    return errors, checked


def _print_validation_summary(counts: dict[str, int | None]) -> None:
    """Print a concise summary line for a passing SysML v2 validation run."""
    syster_note = f", syster: {counts['symbols']} symbols, 0 errors, 0 warnings" if counts["symbols"] is not None else ""
    lsp_note = f", sysml-v2-lsp: {counts['lsp']} files, 0 errors/warnings/info" if counts["lsp"] is not None else ""
    print(
        f"SysML v2 validation PASSED: {counts['files']} files, {counts['packages']} packages, "
        f"{counts['reqs']} requirements traced, {counts['linked']} linked to {counts['standards']} standards, "
        f"{counts['states']} states, {counts['transitions']} transitions"
        f"{syster_note}{lsp_note}."
    )


def main() -> int:
    """Run all static, semantic, traceability, and LSP checks on Herald's SysML v2 model."""
    files = sorted(SYSML_DIR.glob("*.sysml"))
    if not files:
        print(f"ERROR: no .sysml files found in {SYSML_DIR}", file=sys.stderr)
        return 1
    packages, errors = parse_packages(files)
    errors.extend(check_sysml_hygiene(files))
    errors.extend(check_imports(packages))
    req_errors, declared_reqs = check_requirements_traceability(packages)
    std_errors, num_standards, num_linked_reqs = check_standards_linkage(packages)
    sm_errors, states, transitions = check_state_machine(packages)
    errors.extend(req_errors + std_errors + sm_errors)
    errors.extend(check_cpp_feature_traceability(declared_reqs)[0])
    errors.extend(check_library_isolation()[0])
    errors.extend(check_library_formal_verification(declared_reqs)[0])
    syster_errors, symbol_count = check_with_syster()
    lsp_errors, lsp_count = check_with_sysml_lsp(sorted([*files, *(ROOT / "lib").glob("*/model/*.sysml")]))
    errors.extend(syster_errors + lsp_errors)
    if errors:
        print("SysML v2 validation FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1
    _print_validation_summary({"files": len(files), "packages": len(packages), "reqs": len(declared_reqs), "linked": num_linked_reqs, "standards": num_standards, "states": len(states), "transitions": len(transitions), "symbols": symbol_count, "lsp": lsp_count})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
