"""Cross-artifact traceability tests across SysML v2, TLA+, and JSON Schemas."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import check_sysml  # noqa: E402
SYSML_DIR = ROOT / "model" / "sysml"
TLA_FILE = ROOT / "model" / "tla" / "HeraldServer.tla"
CFG_FILE = ROOT / "model" / "tla" / "HeraldServer.cfg"
SCHEMA_DIR = ROOT / "model" / "schemas"


def extract_sysml_states() -> set[str]:
    text = (SYSML_DIR / "HeraldBehavior.sysml").read_text(encoding="utf-8")
    return set(re.findall(r"^\s*state\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", text, flags=re.MULTILINE))


def extract_tla_set(name: str) -> set[str]:
    text = TLA_FILE.read_text(encoding="utf-8")
    match = re.search(rf"{name}\s*==\s*\{{([^}}]+)\}}", text, flags=re.DOTALL)
    assert match, f"Could not find TLA+ set '{name}'"
    return set(re.findall(r'"([^"]+)"', match.group(1)))


def extract_sysml_enum(enum_name: str) -> set[str]:
    text = (SYSML_DIR / "HeraldTypes.sysml").read_text(encoding="utf-8")
    match = re.search(rf"enum\s+def\s+{enum_name}\s*\{{([^}}]+)\}}", text, flags=re.DOTALL)
    assert match, f"Could not find SysML enum '{enum_name}'"
    return set(re.findall(r"\benum\s+([A-Za-z_][A-Za-z0-9_]*)\s*;", match.group(1)))


def test_states_match_between_sysml_and_tla():
    sysml_states = extract_sysml_states()
    tla_states = extract_tla_set("States")
    assert len(sysml_states) == 13
    assert sysml_states == tla_states


def test_finish_reasons_aligned_across_all_artifacts():
    sysml_reasons = extract_sysml_enum("FinishReason")
    tla_reasons = extract_tla_set("FinishReasons")

    resp_schema = json.loads((SCHEMA_DIR / "chat_completion_response.schema.json").read_text(encoding="utf-8"))
    resp_reasons = set(resp_schema["properties"]["choices"]["items"]["properties"]["finish_reason"]["enum"])

    chunk_schema = json.loads((SCHEMA_DIR / "chat_completion_chunk.schema.json").read_text(encoding="utf-8"))
    chunk_anyof = chunk_schema["properties"]["choices"]["items"]["properties"]["finish_reason"]["anyOf"]
    chunk_reasons = set(next(item["enum"] for item in chunk_anyof if "enum" in item))

    assert len(sysml_reasons) == 5
    assert sysml_reasons == tla_reasons == resp_reasons == chunk_reasons


def _extract_brace_blocks(text: str, header_pattern: str) -> list[tuple[re.Match[str], str]]:
    results: list[tuple[re.Match[str], str]] = []
    for match in re.finditer(header_pattern, text):
        open_idx = text.find("{", match.end() - 1)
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


def test_all_requirements_linked_to_normative_standards():
    std_path = SYSML_DIR / "HeraldStandards.sysml"
    assert std_path.exists(), "HeraldStandards.sysml catalog is required"
    std_text = std_path.read_text(encoding="utf-8")
    req_text = (SYSML_DIR / "HeraldRequirements.sysml").read_text(encoding="utf-8")

    catalog = set(
        re.findall(r"\bitem\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*NormativeSpecification\s*\{", std_text)
    )
    assert catalog, "Expected at least one NormativeSpecification item"

    dep_map: dict[str, set[str]] = {}
    for src, targets_raw in re.findall(
        r"\bdependency\s+[A-Za-z_][A-Za-z0-9_]*\s+from\s+([A-Za-z_][A-Za-z0-9_]*)\s+to\s+([^;]+);",
        req_text,
    ):
        dep_map.setdefault(src, set()).update(t.strip() for t in targets_raw.split(",") if t.strip())

    req_blocks = _extract_brace_blocks(
        req_text,
        r"\brequirement\s+def\s+<'([^']+)'>\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*:>\s*[A-Za-z_][A-Za-z0-9_]*)?\s*\{",
    )
    assert len(req_blocks) >= 11
    assert len(catalog) == 27
    assert dep_map["Qwen4PipelinePageAdvice"] == {"LinuxPageAdvice"}

    used_standards: set[str] = set()
    for match, body in req_blocks:
        req_id, req_name = match.group(1), match.group(2)
        citations = _extract_brace_blocks(body, r"@NormativeRef\s*\{")
        assert citations, f"{req_id} ({req_name}) must declare at least one @NormativeRef"
        for _, cbody in citations:
            assert re.search(r'\bspec_name\s*=\s*"[^"]+"', cbody)
            assert re.search(r'\bclause\s*=\s*"[^"]+"', cbody)
            assert re.search(r'\buri\s*=\s*"https://[^"]+"', cbody)

        targets = dep_map.get(req_name, set())
        assert targets, f"{req_id} ({req_name}) must link to HeraldStandards via dependency"
        assert targets <= catalog, f"{req_id} ({req_name}) references unknown standard(s): {targets - catalog}"
        used_standards |= targets

    assert used_standards == catalog, f"Unreferenced standard(s) in catalog: {catalog - used_standards}"


def test_all_requirements_traced_in_sysml_and_tla():
    req_text = (SYSML_DIR / "HeraldRequirements.sysml").read_text(encoding="utf-8")
    blocks_text = (SYSML_DIR / "HeraldBlocks.sysml").read_text(encoding="utf-8")
    verif_text = (SYSML_DIR / "HeraldVerification.sysml").read_text(encoding="utf-8")
    cfg_text = CFG_FILE.read_text(encoding="utf-8")

    for i in range(1, 21):
        req_id = f"REQ-{i:03d}"
        req_usage = f"req{i:03d}"
        assert f"<'{req_id}'>" in req_text
        assert f"satisfy requirement {req_usage} :" in blocks_text
        assert f"verify {req_usage} :" in verif_text

    for expected_cfg_entry in (
        "INVARIANT REQ002_ResponseSchemaInv",
        "INVARIANT REQ003_SSESyntaxInv",
        "INVARIANT REQ004_ErrorSchemaInv",
        "INVARIANT REQ005_UsageAccountingInv",
        "INVARIANT REQ006_FinishReasonInv",
        "INVARIANT NoErrorAfterSSECommitInv",
        "INVARIANT TerminalCleanInv",
        "PROPERTY AlwaysTerminates",
        "PROPERTY REQ003_StreamCommitLiveness",
        "PROPERTY REQ003_DispatchedStreamLiveness",
    ):
        assert expected_cfg_entry in cfg_text


def test_syster_reports_zero_problems():
    syster = shutil.which("syster")
    if not syster:
        return
    stdlib_env = os.environ.get("SYSTER_STDLIB_PATH")
    stdlib_dir = Path(stdlib_env) if stdlib_env else ROOT / ".tools" / "sysml.library"
    assert stdlib_dir.is_dir(), f"sysml.library not found at {stdlib_dir}"
    proc = subprocess.run(
        [syster, "--stdlib-path", str(stdlib_dir), "--json", str(SYSML_DIR)],
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert "parse error:" not in combined, combined
    assert "error:" not in combined, combined
    payload = json.loads(proc.stdout[proc.stdout.find("{") :])
    herald_diags = [
        d
        for d in payload.get("diagnostics", [])
        if str(d.get("file", "")).replace("\\", "/").startswith("model/")
        or "/model/" in str(d.get("file", "")).replace("\\", "/")
    ]
    assert herald_diags == [], f"Herald SysML diagnostics found: {herald_diags}"


def test_cpp_feature_traceability_gate(tmp_path: Path):
    declared = {f"REQ-{i:03d}" for i in range(1, 10)}
    inc = tmp_path / "include"
    inc.mkdir()

    good = inc / "runtime.hpp"
    good.write_text("// REQ-007: C++23 stdlib only.\n", encoding="utf-8")
    errs, count = check_sysml.check_cpp_feature_traceability(declared, [inc])
    assert count == 1
    assert errs == []

    unallocated = inc / "extra.cpp"
    unallocated.write_text("// No requirement reference here.\n", encoding="utf-8")
    errs, count = check_sysml.check_cpp_feature_traceability(declared, [inc])
    assert count == 2
    assert any("unallocated feature" in e for e in errs)

    unallocated.unlink()
    unallocated_cl = inc / "kernel.cl"
    unallocated_cl.write_text("__kernel void foo(void) {}\n", encoding="utf-8")
    errs, count = check_sysml.check_cpp_feature_traceability(declared, [inc])
    assert count == 2
    assert any("unallocated feature" in e and "kernel.cl" in e for e in errs)

    unallocated_cl.unlink()
    phantom = inc / "stale.cpp"
    phantom.write_text("// REQ-999: phantom requirement.\n", encoding="utf-8")
    errs, count = check_sysml.check_cpp_feature_traceability(declared, [inc])
    assert count == 2
    assert any("REQ-999" in e for e in errs)


def test_library_isolation_gate(tmp_path: Path):
    lib = tmp_path / "lib"
    json_dir = lib / "json"
    http_dir = lib / "http"
    json_dir.mkdir(parents=True)
    http_dir.mkdir(parents=True)

    clean = json_dir / "json.hpp"
    clean.write_text(
        '#pragma once\n#include <string_view>\n// REQ-010, REQ-002\n',
        encoding="utf-8",
    )
    errs, count = check_sysml.check_library_isolation(lib)
    assert count == 1
    assert errs == []

    bad = json_dir / "bad.cpp"
    bad.write_text('#include "herald/server.hpp"\n', encoding="utf-8")
    errs, count = check_sysml.check_library_isolation(lib)
    assert count == 2
    assert any("REQ-010 violation" in e for e in errs)

    bad.unlink()
    bad_cl = json_dir / "bad.cl"
    bad_cl.write_text('#include "herald/server.hpp"\n', encoding="utf-8")
    errs, count = check_sysml.check_library_isolation(lib)
    assert count == 2
    assert any("REQ-010 violation" in e and "bad.cl" in e for e in errs)

    bad_cl.unlink()
    escape = http_dir / "escape.cpp"
    escape.write_text('#include "../../include/herald/types.hpp"\n', encoding="utf-8")
    errs, count = check_sysml.check_library_isolation(lib)
    assert count == 2
    assert any("REQ-010 violation" in e for e in errs)


def test_library_formal_verification_gate(tmp_path: Path):
    declared = {f"REQ-{i:03d}" for i in range(1, 12)}
    lib = tmp_path / "lib"

    json_dir = lib / "json"
    (json_dir / "model").mkdir(parents=True)
    (json_dir / "json.hpp").write_text("// REQ-002, REQ-010, REQ-011\n", encoding="utf-8")
    (json_dir / "model" / "JsonParser.tla").write_text(
        "(* Scoped to REQ-002, REQ-011 *)\n", encoding="utf-8"
    )
    (json_dir / "model" / "JsonParser.cfg").write_text("SPECIFICATION Spec\n", encoding="utf-8")
    errs, count = check_sysml.check_library_formal_verification(declared, lib)
    assert count == 1
    assert errs == []

    sse_dir = lib / "sse"
    sse_dir.mkdir()
    (sse_dir / "sse.hpp").write_text("// REQ-003\n", encoding="utf-8")
    errs, count = check_sysml.check_library_formal_verification(declared, lib)
    assert count == 2
    assert any("REQ-011 violation" in e and "model/" in e for e in errs)

    (sse_dir / "model").mkdir()
    (sse_dir / "model" / "SSE.tla").write_text("(* No REQ cited *)\n", encoding="utf-8")
    errs, count = check_sysml.check_library_formal_verification(declared, lib)
    assert any("missing sibling TLC config" in e for e in errs)
    assert any("governing Herald REQ-XXX scope" in e for e in errs)


def test_library_sysml_normative_grounding_gate(tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    sysml_file = model_dir / "Lib.sysml"

    sysml_file.write_text(
        """
package LibStandards {
    private import ScalarValues::*;
    item def NormativeSpecification {
        attribute identifier : String;
        attribute title : String;
        attribute version : String;
        attribute uri : String;
    }
    metadata def NormativeRef {
        attribute spec_name : String;
        attribute clause : String;
        attribute uri : String;
    }
    item SpecA : NormativeSpecification {
        :>> identifier = "Spec A";
        :>> title = "Title A";
        :>> version = "1.0";
        :>> uri = "https://example.org/spec-a";
    }
}
package LibReqs {
    private import LibStandards::*;
    requirement def <'LIB-001'> SampleReq {
        @NormativeRef {
            spec_name = "Spec A";
            clause = "§1";
            uri = "https://example.org/spec-a#s1";
        }
    }
    dependency lib001_std from SampleReq to SpecA;
}
""",
        encoding="utf-8",
    )
    assert check_sysml._check_library_sysml_normative_grounding(model_dir, [sysml_file]) == []

    # Missing @NormativeRef, missing dependency, and unreferenced NormativeSpecification.
    sysml_file.write_text(
        """
package LibStandards {
    item SpecA : NormativeSpecification {
        :>> identifier = "Spec A";
    }
}
package LibReqs {
    requirement def <'LIB-001'> SampleReq {
        doc /* Missing @NormativeRef and dependency. */
    }
}
""",
        encoding="utf-8",
    )
    errs = check_sysml._check_library_sysml_normative_grounding(model_dir, [sysml_file])
    assert any("missing @NormativeRef" in e for e in errs)
    assert any("missing dependency link" in e for e in errs)
    assert any("unreferenced NormativeSpecification" in e for e in errs)


def test_sysml_hygiene_gate(tmp_path: Path):
    bad = tmp_path / "Bad.sysml"
    bad.write_text(
        """
package BadPkg {
    private import ScalarValues::*;
    item def SomeItem {
        attribute label : String;
    }
    part def Holder {
        doc /* Holder doc. */
        attribute x : SomeItem;
        attribute state : Boolean;
        satisfy requirement req001 : SomeReq by x;
        require constraint {
            mode == Mode::a
        }
    }
}
package EmptyImportPkg {
    private import ScalarValues::*;
    enum def Mode {
        doc /* Mode doc. */
        enum a;
    }
}
""",
        encoding="utf-8",
    )
    errs = check_sysml.check_sysml_hygiene([bad])
    assert any("metaclass mismatch" in e and "SomeItem" in e for e in errs)
    assert any("reserved SysML v2 keyword 'state'" in e for e in errs)
    assert any("EmptyImportPkg" in e and "unused 'private import ScalarValues::*'" in e for e in errs)
    assert any("satisfy-without-assert" in e for e in errs)
    assert any("missing-doc" in e and "SomeItem" in e for e in errs)
    assert any("unresolved-constraint-reference" in e and "Mode::a" in e for e in errs)

    top_level_files = sorted(SYSML_DIR.glob("*.sysml"))
    assert check_sysml.check_sysml_hygiene(top_level_files) == []

    sse_files = sorted((ROOT.parent / "victorios" / "userspace" / "libs" / "sse" / "models" / "sysml").glob("*.sysml"))
    assert sse_files
    assert check_sysml.check_sysml_hygiene(sse_files) == []

    dup = tmp_path / "Dup.sysml"
    dup.write_text(
        """
package DupPkg {
    item def Thing {
        doc /* First definition. */
    }
    item def Thing {
        doc /* Duplicate definition. */
    }
    requirement def <'DUP-001'> FirstReq {
        doc /* First req. */
    }
    requirement def <'DUP-001'> SecondReq {
        doc /* Duplicate short name. */
    }
}
""",
        encoding="utf-8",
    )
    dup_errs = check_sysml.check_sysml_hygiene([dup])
    assert any("duplicate-definition" in e and "Thing" in e for e in dup_errs)
    assert any("duplicate-definition" in e and "DUP-001" in e for e in dup_errs)


def test_sysml_lsp_reports_zero_problems():
    all_files = sorted(SYSML_DIR.glob("*.sysml"))
    errs, count = check_sysml.check_with_sysml_lsp(all_files)
    if count is None:
        return
    assert count == len(all_files)
    assert errs == [], f"sysml-v2-lsp diagnostics found: {errs}"
