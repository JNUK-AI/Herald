"""Cross-artifact traceability tests across SysML v2, TLA+, and JSON Schemas."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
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


def test_all_requirements_traced_in_sysml_and_tla():
    req_text = (SYSML_DIR / "HeraldRequirements.sysml").read_text(encoding="utf-8")
    blocks_text = (SYSML_DIR / "HeraldBlocks.sysml").read_text(encoding="utf-8")
    verif_text = (SYSML_DIR / "HeraldVerification.sysml").read_text(encoding="utf-8")
    cfg_text = CFG_FILE.read_text(encoding="utf-8")

    for i in range(1, 7):
        req_id = f"REQ-{i:03d}"
        req_usage = f"req{i:03d}"
        assert f"<'{req_id}'>" in req_text
        assert f"satisfy requirement {req_usage} by" in blocks_text
        assert f"verify server.{req_usage};" in verif_text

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
