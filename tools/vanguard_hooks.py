"""Project-local Vanguard verification hooks for Herald."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
from typing import Any


def _import_check_sysml(source_root: pathlib.Path) -> Any:
    """Import Herald's domain SysML verification helper module."""
    tools_dir = str(source_root / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import check_sysml  # noqa: E402

    return check_sysml


def _extract_enum_body(text: str, enum_name: str) -> str:
    """Extract the enumerator body of a C++ enum class declaration."""
    match = re.search(rf"\benum\s+class\s+{enum_name}\b[^{{]*\{{(.*?)\}};", text, flags=re.DOTALL)
    if not match:
        raise RuntimeError(f"Missing C++ enum class '{enum_name}'")
    return match.group(1)


def _check_http_status_abi(libs_root: pathlib.Path, source_root: pathlib.Path, errors: list[str]) -> None:
    """Verify Http::StatusCode values match HeraldServer.tla."""
    http_types = (libs_root / "http" / "include" / "http" / "Types.hpp").read_text(encoding="utf-8")
    tla_text = (source_root / "model" / "tla" / "HeraldServer.tla").read_text(encoding="utf-8")
    status_body = _extract_enum_body(http_types, "StatusCode")
    cpp_statuses = {int(v) for v in re.findall(r"=\s*(\d+)", status_body)}
    expected_statuses = {200, 204, 400, 401, 404, 405, 429, 500}
    if cpp_statuses != expected_statuses:
        errors.append(f"Http::StatusCode mismatch: C++={sorted(cpp_statuses)} vs expected={sorted(expected_statuses)}")
    for st in sorted(expected_statuses):
        if str(st) not in tla_text:
            errors.append(f"HeraldServer.tla missing HTTP status {st}")


def _check_finish_reason_abi(source_root: pathlib.Path, errors: list[str]) -> None:
    """Verify Herald::FinishReason matches HeraldTypes.sysml."""
    herald_types = (source_root / "include" / "herald" / "types" / "Types.hpp").read_text(encoding="utf-8")
    sysml_types = (source_root / "model" / "sysml" / "HeraldTypes.sysml").read_text(encoding="utf-8")
    sysml_fr_match = re.search(r"enum\s+def\s+FinishReason\s*\{([^}]+)\}", sysml_types, flags=re.DOTALL)
    if not sysml_fr_match:
        errors.append("HeraldTypes.sysml missing enum def FinishReason")
        return
    sysml_reasons = {
        r.replace("_", "").lower()
        for r in re.findall(r"\benum\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", sysml_fr_match.group(1))
    }
    fr_body = _extract_enum_body(herald_types, "FinishReason")
    cpp_reasons = {r.lower() for r in re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[,/]", fr_body, flags=re.MULTILINE)}
    if cpp_reasons != sysml_reasons or len(cpp_reasons) != 5:
        errors.append(f"Herald::FinishReason mismatch: C++={sorted(cpp_reasons)} vs SysML={sorted(sysml_reasons)}")


def _check_request_state_abi(source_root: pathlib.Path, errors: list[str]) -> None:
    """Verify Herald::RequestState matches HeraldBehavior.sysml."""
    herald_types = (source_root / "include" / "herald" / "types" / "Types.hpp").read_text(encoding="utf-8")
    sysml_beh = (source_root / "model" / "sysml" / "HeraldBehavior.sysml").read_text(encoding="utf-8")
    sysml_states = set(re.findall(r"^\s*state\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", sysml_beh, flags=re.MULTILINE))
    rs_body = _extract_enum_body(herald_types, "RequestState")
    cpp_states = set(re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*[,/]", rs_body, flags=re.MULTILINE))
    if cpp_states != sysml_states or len(cpp_states) != 13:
        errors.append(f"Herald::RequestState mismatch: C++={sorted(cpp_states)} vs SysML={sorted(sysml_states)}")


def _check_gguf_block_sizes(libs_root: pathlib.Path, errors: list[str]) -> None:
    """Verify GGUF quantisation block sizeof static_asserts and constants."""
    gguf_quant = (libs_root / "gguf" / "include" / "gguf" / "Quant.hpp").read_text(encoding="utf-8")
    gguf_types = (libs_root / "gguf" / "include" / "gguf" / "Types.hpp").read_text(encoding="utf-8")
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


def extra_abi_checks(source_root: pathlib.Path, abi_counts: dict[str, int]) -> None:
    """Verify Herald C++ enum and GGUF block layout alignment with SysML v2 and TLA+."""
    errors: list[str] = []
    libs_root = source_root.parent / "victorios" / "userspace" / "libs"
    _check_http_status_abi(libs_root, source_root, errors)
    _check_finish_reason_abi(source_root, errors)
    _check_request_state_abi(source_root, errors)
    _check_gguf_block_sizes(libs_root, errors)
    if errors:
        for err in errors:
            print(f"[FAIL] Herald ABI check: {err}", file=sys.stderr)
        raise RuntimeError(f"Herald extra ABI checks failed ({len(errors)} issues)")
    abi_counts["herald_abi_checks"] = 4
    print("[PASS] Herald ABI checks verified (4 cross-artifact checks)")


def _check_migrated_library_models(lib_dir: pathlib.Path, errors: list[str]) -> None:
    """Verify each migrated VictoriOS library contains SysML v2 and TLA+ models."""
    expected_libs = ("sse", "json", "http", "gguf", "tokenizer", "speculative", "compute", "opencl")
    for name in expected_libs:
        sublib = lib_dir / name
        if not sublib.is_dir():
            errors.append(f"{sublib}: REQ-010 violation — missing migrated library directory")
            continue
        sysml_dir_lib = sublib / "models" / "sysml"
        tla_dir_lib = sublib / "verification" / "tla"
        if not sysml_dir_lib.is_dir() or not any(sysml_dir_lib.glob("*.sysml")):
            errors.append(f"{sublib}: REQ-011 violation — missing models/sysml/*.sysml")
        tla_files = sorted(tla_dir_lib.glob("*.tla")) if tla_dir_lib.is_dir() else []
        if not tla_files:
            errors.append(f"{sublib}: REQ-011 violation — missing verification/tla/*.tla")
        for tla in tla_files:
            if not tla.with_suffix(".cfg").exists():
                errors.append(f"{tla}: REQ-011 violation — missing sibling TLC config")


def post_traceability_audit(
    source_root: pathlib.Path,
    trace_rows: list[dict[str, Any]],
    orphan_audit: dict[str, Any],
) -> None:
    """Invoke Herald-specific SysML v2 traceability, standards, state machine, and isolation checks."""
    del trace_rows, orphan_audit
    check_sysml = _import_check_sysml(source_root)
    files = sorted((source_root / "model" / "sysml").glob("*.sysml"))
    packages, errors = check_sysml.parse_packages(files)
    errors.extend(check_sysml.check_imports(packages))
    req_errors, _ = check_sysml.check_requirements_traceability(packages)
    errors.extend(req_errors)
    std_errors, _, _ = check_sysml.check_standards_linkage(packages)
    errors.extend(std_errors)
    sm_errors, _, _ = check_sysml.check_state_machine(packages)
    errors.extend(sm_errors)
    lib_dir = source_root.parent / "victorios" / "userspace" / "libs"
    lib_errors, _ = check_sysml.check_library_isolation(lib_dir)
    errors.extend(lib_errors)
    _check_migrated_library_models(lib_dir, errors)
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
    return {"herald_python_bfs": "PASS", "herald_pytest": summary}
