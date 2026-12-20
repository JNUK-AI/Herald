"""Project-local Vanguard verification hooks for Herald."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
from typing import Any


def _import_check_sysml(source_root: pathlib.Path) -> Any:
    tools_dir = str(source_root / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import check_sysml  # noqa: E402

    return check_sysml


def _extract_enum_body(text: str, enum_name: str) -> str:
    match = re.search(rf"\benum\s+class\s+{enum_name}\b[^{{]*\{{(.*?)\}};", text, flags=re.DOTALL)
    if not match:
        raise RuntimeError(f"Missing C++ enum class '{enum_name}'")
    return match.group(1)


def extra_abi_checks(source_root: pathlib.Path, abi_counts: dict[str, int]) -> None:
    """Verify Herald C++ enum and GGUF block layout alignment with SysML v2 and TLA+."""
    errors: list[str] = []
    checks = 0

    # 1. Http::StatusCode vs HeraldServer.tla ValidStatuses
    http_types = (source_root / "lib" / "http" / "include" / "http" / "Types.hpp").read_text(encoding="utf-8")
    tla_text = (source_root / "model" / "tla" / "HeraldServer.tla").read_text(encoding="utf-8")
    status_body = _extract_enum_body(http_types, "StatusCode")
    cpp_statuses = {int(v) for v in re.findall(r"=\s*(\d+)", status_body)}
    expected_statuses = {200, 204, 400, 401, 404, 405, 429, 500}
    if cpp_statuses != expected_statuses:
        errors.append(f"Http::StatusCode mismatch: C++={sorted(cpp_statuses)} vs expected={sorted(expected_statuses)}")
    for st in sorted(expected_statuses):
        if str(st) not in tla_text:
            errors.append(f"HeraldServer.tla missing HTTP status {st}")
    checks += 1

    # 2. Herald::FinishReason exact 5 enumerators matching HeraldTypes.sysml
    herald_types = (source_root / "include" / "herald" / "Types.hpp").read_text(encoding="utf-8")
    sysml_types = (source_root / "model" / "sysml" / "HeraldTypes.sysml").read_text(encoding="utf-8")
    sysml_fr_match = re.search(r"enum\s+def\s+FinishReason\s*\{([^}]+)\}", sysml_types, flags=re.DOTALL)
    if not sysml_fr_match:
        errors.append("HeraldTypes.sysml missing enum def FinishReason")
    else:
        sysml_reasons = {r.replace("_", "").lower() for r in re.findall(r"\benum\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", sysml_fr_match.group(1))}
        fr_body = _extract_enum_body(herald_types, "FinishReason")
        cpp_reasons = {r.lower() for r in re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[,/]", fr_body, flags=re.MULTILINE)}
        if cpp_reasons != sysml_reasons or len(cpp_reasons) != 5:
            errors.append(f"Herald::FinishReason mismatch: C++={sorted(cpp_reasons)} vs SysML={sorted(sysml_reasons)}")
    checks += 1

    # 3. Herald::RequestState exact 13 states matching HeraldBehavior.sysml and HeraldServer.tla
    sysml_beh = (source_root / "model" / "sysml" / "HeraldBehavior.sysml").read_text(encoding="utf-8")
    sysml_states = set(re.findall(r"^\s*state\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", sysml_beh, flags=re.MULTILINE))
    rs_body = _extract_enum_body(herald_types, "RequestState")
    cpp_states = set(re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[,/]", rs_body, flags=re.MULTILINE))
    if cpp_states != sysml_states or len(cpp_states) != 13:
        errors.append(f"Herald::RequestState mismatch: C++={sorted(cpp_states)} vs SysML={sorted(sysml_states)}")
    checks += 1

    # 4. GGUF block sizeof static_asserts (Q8_0=34, Q4_K=144, Q5_K=176, Q6_K=210)
    gguf_quant = (source_root / "lib" / "gguf" / "include" / "gguf" / "Quant.hpp").read_text(encoding="utf-8")
    gguf_types = (source_root / "lib" / "gguf" / "include" / "gguf" / "Types.hpp").read_text(encoding="utf-8")
    expected_blocks = {
        "BlockQ40": ("q40BlockBytes", 18),
        "BlockQ80": ("q80BlockBytes", 34),
        "BlockQ4K": ("q4KBlockBytes", 144),
        "BlockQ5K": ("q5KBlockBytes", 176),
        "BlockQ6K": ("q6KBlockBytes", 210),
    }
    for struct_name, (const_name, expected_size) in expected_blocks.items():
        if f"static_assert(sizeof({struct_name}) == {const_name}" not in gguf_quant:
            errors.append(f"Missing static_assert(sizeof({struct_name}) == {const_name}) in lib/gguf/include/gguf/Quant.hpp")
        cm = re.search(rf"\b{const_name}\s*(?:=\s*|\{{\s*)(\d+)\s*\}}?;", gguf_types)
        if not cm or int(cm.group(1)) != expected_size:
            errors.append(f"GGUF constant {const_name} mismatch: expected {expected_size}")
    checks += 1

    if errors:
        for err in errors:
            print(f"[FAIL] Herald ABI check: {err}", file=sys.stderr)
        raise RuntimeError(f"Herald extra ABI checks failed ({len(errors)} issues)")

    abi_counts["herald_abi_checks"] = checks
    print(f"[PASS] Herald ABI checks verified ({checks} cross-artifact checks)")


def post_traceability_audit(
    source_root: pathlib.Path,
    trace_rows: list[dict[str, Any]],
    orphan_audit: dict[str, Any],
) -> None:
    """Invoke Herald-specific SysML v2 traceability, standards, state machine, and isolation checks."""
    del trace_rows, orphan_audit
    check_sysml = _import_check_sysml(source_root)
    sysml_dir = source_root / "model" / "sysml"
    files = sorted(sysml_dir.glob("*.sysml"))
    packages, errors = check_sysml.parse_packages(files)
    errors.extend(check_sysml.check_imports(packages))
    req_errors, declared_reqs = check_sysml.check_requirements_traceability(packages)
    errors.extend(req_errors)
    std_errors, _, _ = check_sysml.check_standards_linkage(packages)
    errors.extend(std_errors)
    sm_errors, _, _ = check_sysml.check_state_machine(packages)
    errors.extend(sm_errors)
    lib_errors, _ = check_sysml.check_library_isolation(source_root / "lib")
    errors.extend(lib_errors)

    # Check per-library TLA+/.cfg/REQ-scope and SysML normative grounding without redundantly
    # spawning syster per library (Vanguard already validates all 13 .sysml files together).
    lib_dir = source_root / "lib"
    for sublib in sorted(p for p in lib_dir.iterdir() if p.is_dir()):
        has_cpp = any(f.is_file() and f.suffix in check_sysml.CPP_EXTENSIONS for f in sublib.rglob("*"))
        if not has_cpp:
            continue
        model_dir = sublib / "model"
        if not model_dir.is_dir():
            errors.append(f"{sublib}: REQ-011 violation — missing model/ directory")
            continue
        tla_files = sorted(model_dir.rglob("*.tla"))
        sysml_files = sorted(model_dir.rglob("*.sysml"))
        model_files = tla_files + sysml_files
        if not model_files:
            errors.append(f"{model_dir}: REQ-011 violation — no .tla or .sysml model found")
            continue
        for tla in tla_files:
            if not tla.with_suffix(".cfg").exists():
                errors.append(f"{tla}: REQ-011 violation — missing sibling TLC config")
        for mfile in model_files:
            cited = set(re.findall(r"\bREQ-\d{3}\b", mfile.read_text(encoding="utf-8")))
            if not cited:
                errors.append(f"{mfile}: REQ-011 violation — missing governing REQ-XXX citation")
            elif cited - declared_reqs:
                errors.append(f"{mfile}: REQ-011 violation — undeclared REQ(s): {sorted(cited - declared_reqs)}")
        if sysml_files:
            errors.extend(check_sysml._check_library_sysml_normative_grounding(model_dir, sysml_files))

    if errors:
        for err in errors:
            print(f"[FAIL] Herald hook: {err}", file=sys.stderr)
        raise RuntimeError(f"Herald post-traceability audit failed ({len(errors)} issues)")

    print("[PASS] Herald domain traceability, standards linkage, state machine, and REQ-010/011 checks passed")


def extra_sysml_audits(
    source_root: pathlib.Path,
    trace_rows: list[dict[str, Any]],
    orphan_audit: dict[str, Any],
) -> dict[str, Any]:
    """Run Herald's Python exhaustive BFS/SCC model checker and pytest schema/traceability tests."""
    del trace_rows, orphan_audit

    bfs_proc = subprocess.run(
        [sys.executable, str(source_root / "tools" / "check_tla.py"), "--skip-tlc"],
        cwd=source_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if bfs_proc.returncode != 0:
        sys.stderr.write(bfs_proc.stdout + bfs_proc.stderr)
        raise RuntimeError("Herald Python BFS/SCC model check failed")
    for line in bfs_proc.stdout.splitlines():
        if line.strip():
            print(f"[PASS] {line.strip()}")

    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tools/tests"],
        cwd=source_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if pytest_proc.returncode != 0:
        sys.stderr.write(pytest_proc.stdout + pytest_proc.stderr)
        raise RuntimeError("Herald pytest schema and traceability suite failed")
    summary = pytest_proc.stdout.strip().splitlines()[-1] if pytest_proc.stdout.strip() else "passed"
    print(f"[PASS] pytest tools/tests ({summary})")

    return {
        "herald_python_bfs": "PASS",
        "herald_pytest": summary,
    }
