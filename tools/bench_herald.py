#!/usr/bin/env python3
"""Reproducible, zero-dependency HTTP benchmark harness for Herald.

Measures cold model load, VRAM/RSS footprint, prefill/decode decomposition across
context windows, official Qwen3.5-4B model-card sampling profiles, and concurrent
client batch scaling against `POST /v1/chat/completions`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = ROOT / "build" / "herald"
DEFAULT_MODEL = Path("/models/unsloth/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_K_M.gguf")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18080

# Official Qwen3.5-4B model-card reference settings (all supported natively).
MODEL_CARD_PROFILES: dict[str, dict[str, Any]] = {
    "instruct_general": {
        "mode": "non-thinking (general)",
        "card_temperature": 0.7,
        "card_top_p": 0.8,
        "card_top_k": 20,
        "card_min_p": 0.0,
        "card_presence_penalty": 1.5,
        "card_repetition_penalty": 1.0,
        "card_enable_thinking": False,
        "server_gaps": [],
    },
    "instruct_general_sse": {
        "mode": "non-thinking (general, SSE streaming)",
        "card_temperature": 0.7,
        "card_top_p": 0.8,
        "card_top_k": 20,
        "card_min_p": 0.0,
        "card_presence_penalty": 1.5,
        "card_repetition_penalty": 1.0,
        "card_enable_thinking": False,
        "server_gaps": [],
    },
    "coding_precise": {
        "mode": "thinking (precise coding / webdev)",
        "card_temperature": 0.6,
        "card_top_p": 0.95,
        "card_top_k": 20,
        "card_min_p": 0.0,
        "card_presence_penalty": 0.0,
        "card_repetition_penalty": 1.0,
        "card_enable_thinking": True,
        "server_gaps": [],
    },
    "reasoning_general": {
        "mode": "thinking (general reasoning)",
        "card_temperature": 1.0,
        "card_top_p": 0.95,
        "card_top_k": 20,
        "card_min_p": 0.0,
        "card_presence_penalty": 1.5,
        "card_repetition_penalty": 1.0,
        "card_enable_thinking": True,
        "server_gaps": [],
    },
}

FILLER_SENTENCE = (
    "The quick brown fox jumps over the lazy dog near the quiet river bank "
    "while scientists measure optical diffraction patterns across crystal lattices. "
)


def build_prompt_for_target_tokens(target_prompt_tokens: int) -> str:
    """Construct a deterministic prompt whose Qwen3.5 ChatML length approximates target_prompt_tokens.

    ChatML wrapper adds ~13 tokens. Each repetition of FILLER_SENTENCE is ~22 tokens.
    """
    if target_prompt_tokens <= 36:
        return "Summarise in one short sentence why formal verification helps protocol servers."
    content_budget_chars = max(64, (target_prompt_tokens - 16) * 4)
    chunks: list[str] = []
    cur = 0
    while cur < content_budget_chars:
        chunks.append(FILLER_SENTENCE)
        cur += len(FILLER_SENTENCE)
    body = "".join(chunks)[:content_budget_chars].rstrip()
    return f"{body}\nQuestion: Summarise the passage above in two detailed sentences."


def build_salted_prompt(salt: str, target_prompt_tokens: int) -> str:
    """Construct a unique deterministic prompt of ~target_prompt_tokens to bypass prefix caching."""
    base = build_prompt_for_target_tokens(max(36, target_prompt_tokens - 16))
    return f"[Benchmark case: {salt}]\n{base}"


def run_cmd_capture(cmd: list[str]) -> str:
    """Run a short diagnostic command and return stripped stdout, or empty on failure."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        return (proc.stdout or "").strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def get_git_commit() -> str:
    """Return the short Git HEAD SHA with '-dirty' when uncommitted edits exist."""
    sha = run_cmd_capture(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"])
    dirty = run_cmd_capture(["git", "-C", str(ROOT), "status", "--porcelain"])
    if not sha:
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def get_cpu_model() -> str:
    """Read the host CPU model name from /proc/cpuinfo when accessible."""
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return "unknown"
    return "unknown"


def get_vram_snapshot() -> list[dict[str, Any]]:
    """Read per-GPU VRAM usage via `rocm-smi --showmeminfo vram --json`."""
    out = run_cmd_capture(["rocm-smi", "--showmeminfo", "vram", "--json"])
    start = out.find("{") if out else -1
    if start == -1:
        return []
    try:
        data = json.loads(out[start:])
    except json.JSONDecodeError:
        return []
    gpus: list[dict[str, Any]] = []
    for card, info in sorted(data.items()):
        parsed = _parse_gpu_vram_entry(card, info)
        if parsed is not None:
            gpus.append(parsed)
    return gpus


def _parse_gpu_vram_entry(card: str, info: Any) -> dict[str, Any] | None:
    """Convert one rocm-smi card JSON record into MB values."""
    if not isinstance(info, dict):
        return None
    try:
        total_mb = round(int(info.get("VRAM Total Memory (B)")) / (1000 * 1000), 1)
        used_mb = round(int(info.get("VRAM Total Used Memory (B)")) / (1000 * 1000), 1)
    except (TypeError, ValueError):
        return None
    return {"card": card, "used_mb": used_mb, "total_mb": total_mb}


def get_proc_memory_mb(pid: int) -> dict[str, float]:
    """Read VmRSS and VmHWM (peak RSS) in MB from /proc/<pid>/status."""
    result: dict[str, float] = {}
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return result
    for key in ("VmRSS", "VmHWM"):
        match = re.search(rf"^{key}:\s+(\d+)\s+kB", text, flags=re.MULTILINE)
        if match:
            result[key] = round(int(match.group(1)) / 1000.0, 2)
    return result


def _build_http_post(host: str, port: int, payload: dict[str, Any]) -> bytes:
    """Encode a JSON payload as a single HTTP/1.1 POST request frame."""
    body_bytes = json.dumps(payload).encode("utf-8")
    header = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Connection: close\r\n"
        f"Content-Length: {len(body_bytes)}\r\n\r\n"
    ).encode("ascii")
    return header + body_bytes


def _read_http_response(
    host: str, port: int, raw_req: bytes, timeout_s: float
) -> tuple[bytes, float | None, float, str | None]:
    """Send raw_req over TCP and return body bytes, first-chunk ms, total ms, and optional error."""
    t_start = time.perf_counter()
    first_chunk_ms: float | None = None
    chunks: list[bytes] = []
    try:
        with socket.create_connection((host, port), timeout=timeout_s) as sock:
            sock.settimeout(timeout_s)
            sock.sendall(raw_req)
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - t_start) * 1000.0
                chunks.append(data)
    except (TimeoutError, OSError) as exc:
        return b"", first_chunk_ms, (time.perf_counter() - t_start) * 1000.0, str(exc)
    return b"".join(chunks), first_chunk_ms, (time.perf_counter() - t_start) * 1000.0, None


def _parse_sse_stream_body(body_text: str) -> dict[str, Any]:
    """Decode an SSE text/event-stream body into usage, content, and finish metadata."""
    saw_done = False
    sse_chunks = 0
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    usage_obj: dict[str, Any] | None = None
    for block in body_text.split("\n\n"):
        if not block.startswith("data: "):
            continue
        item = block[6:].strip()
        if item == "[DONE]":
            saw_done = True
            continue
        parsed = _safe_json_loads(item)
        if parsed is None:
            continue
        sse_chunks += 1
        if isinstance(parsed.get("usage"), dict):
            usage_obj = parsed["usage"]
        finish_reason = _collect_sse_delta(parsed, text_parts, reasoning_parts, finish_reason)
    return {
        "saw_done": saw_done,
        "sse_chunks": sse_chunks,
        "finish_reason": finish_reason,
        "content": "".join(text_parts),
        "reasoning_content": "".join(reasoning_parts),
        "usage_obj": usage_obj,
    }


def _safe_json_loads(raw: str) -> dict[str, Any] | None:
    """Parse a JSON object string, returning None on syntax errors."""
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _collect_sse_delta(
    parsed: dict[str, Any],
    text_parts: list[str],
    reasoning_parts: list[str],
    finish_reason: str | None,
) -> str | None:
    """Append delta content and reasoning tokens from one parsed SSE chunk."""
    choices = parsed.get("choices") or []
    if not choices:
        return finish_reason
    delta = choices[0].get("delta") or {}
    if delta.get("reasoning_content"):
        reasoning_parts.append(delta["reasoning_content"])
    if delta.get("content"):
        text_parts.append(delta["content"])
    if choices[0].get("finish_reason") is not None:
        return str(choices[0]["finish_reason"])
    return finish_reason


def _compute_sse_metrics(
    sse_info: dict[str, Any], first_chunk_ms: float | None, total_ms: float
) -> dict[str, Any]:
    """Compute token totals and prefill/decode rates from parsed SSE data."""
    usage_obj = sse_info.pop("usage_obj")
    if usage_obj is not None:
        prompt_tokens = int(usage_obj.get("prompt_tokens", 0))
        completion_tokens = int(usage_obj.get("completion_tokens", 0))
        total_tokens = int(usage_obj.get("total_tokens", 0))
        details = usage_obj.get("prompt_tokens_details") or {}
        cached_tokens = int(details.get("cached_tokens", 0))
    else:
        prompt_tokens = 0
        completion_tokens = max(0, sse_info["sse_chunks"] - 1)
        total_tokens = completion_tokens
        cached_tokens = 0
    prefill_tps = (
        round(prompt_tokens / (first_chunk_ms / 1000.0), 2)
        if first_chunk_ms and first_chunk_ms > 0 and prompt_tokens > 0
        else 0.0
    )
    decode_tps = 0.0
    if first_chunk_ms is not None and total_ms > first_chunk_ms and completion_tokens > 0:
        decode_toks = completion_tokens - 1 if completion_tokens > 1 else completion_tokens
        decode_tps = round(decode_toks / ((total_ms - first_chunk_ms) / 1000.0), 2)
    sse_info.update({
        "stream": True,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "prefill_tok_per_s": prefill_tps,
        "decode_tok_per_s": decode_tps,
    })
    return sse_info


def _parse_json_response_body(status: int, body_text: str) -> dict[str, Any]:
    """Extract completion or error fields from a non-streaming JSON HTTP body."""
    try:
        parsed = json.loads(body_text)
    except json.JSONDecodeError as exc:
        return {"error": f"invalid JSON body: {exc}"}
    if status != 200:
        err_obj = parsed.get("error") or {}
        return {"error": err_obj.get("message", body_text[:200])}
    usage = parsed.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    choices = parsed.get("choices") or []
    content = (choices[0].get("message") or {}).get("content", "") if choices else ""
    finish_reason = choices[0].get("finish_reason") if choices else None
    return {
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "cached_tokens": int(details.get("cached_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0)),
        "finish_reason": finish_reason,
        "content": content,
    }


def send_chat_request(
    host: str,
    port: int,
    payload: dict[str, Any],
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    """Send one raw HTTP/1.1 POST /v1/chat/completions in a single sendall() call."""
    raw_req = _build_http_post(host, port, payload)
    raw_resp, first_chunk_ms, total_ms, err = _read_http_response(host, port, raw_req, timeout_s)
    fc_rounded = round(first_chunk_ms, 2) if first_chunk_ms is not None else None
    if err is not None:
        return {"status": 0, "timed_out": True, "total_ms": round(total_ms, 2), "first_chunk_ms": fc_rounded, "error": err}
    sep = raw_resp.find(b"\r\n\r\n")
    if sep == -1:
        return {"status": 0, "total_ms": round(total_ms, 2), "first_chunk_ms": fc_rounded, "error": "malformed HTTP response (missing header terminator)"}
    head_text = raw_resp[:sep].decode("ascii", errors="replace")
    body_text = raw_resp[sep + 4 :].decode("utf-8", errors="replace")
    parts = (head_text.splitlines()[0] if head_text else "").split()
    status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    result: dict[str, Any] = {"status": status, "total_ms": round(total_ms, 2), "first_chunk_ms": fc_rounded}
    if payload.get("stream"):
        result.update(_compute_sse_metrics(_parse_sse_stream_body(body_text), first_chunk_ms, total_ms))
    else:
        result.update(_parse_json_response_body(status, body_text))
    return result


def wait_for_server_ready(
    proc: subprocess.Popen[str],
    host: str,
    port: int,
    timeout_s: float = 180.0,
) -> tuple[float, list[str]]:
    """Wait until Herald accepts TCP connections on (host, port)."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout is not None else ""
            raise RuntimeError(f"herald exited prematurely with code {proc.returncode}: {out.strip()}")
        try:
            with socket.create_connection((host, port), timeout=0.25):
                return round((time.perf_counter() - t0) * 1000.0, 2), [f"listening on http://{host}:{port}/v1/chat/completions"]
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for herald to listen on {host}:{port} after {timeout_s} s")


def percentile(values: list[float], pct: float) -> float:
    """Compute the nearest-rank percentile of a list of numeric latencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def _both_ok(results: dict[str, dict[str, Any]], k1: str, k2: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Return both result records when present with HTTP 200 status."""
    r1, r2 = results.get(k1), results.get(k2)
    if not r1 or not r2 or r1.get("status") != 200 or r2.get("status") != 200:
        return None
    return r1, r2


def compute_decomposition(ctx_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Derive prefill/decode ms/tok and tok/s from matched t=1 and t=N runs."""
    derived: dict[str, Any] = {}
    for label, k1, kn in (("ctx_32", "ctx_32_t1", "ctx_32_t17"), ("ctx_64", "ctx_64_t1", "ctx_64_t9")):
        pair = _both_ok(ctx_results, k1, kn)
        if pair is None or pair[1]["completion_tokens"] <= pair[0]["completion_tokens"]:
            continue
        r1, rn = pair
        ms_per_tok = (rn["total_ms"] - r1["total_ms"]) / (rn["completion_tokens"] - r1["completion_tokens"])
        derived[f"{label}_decode_ms_per_tok"] = round(ms_per_tok, 2)
        derived[f"{label}_decode_tok_per_s"] = round(1000.0 / ms_per_tok, 4) if ms_per_tok > 0 else 0.0
        derived[f"{label}_ttft_ms"] = round(r1["total_ms"], 2)
        derived[f"{label}_prefill_ms_per_tok_incl_lmhead"] = round(r1["total_ms"] / max(1, r1["prompt_tokens"]), 2)
    for pair_label, ka, kb in (("ctx_32_to_64", "ctx_32_t1", "ctx_64_t1"), ("ctx_64_to_128", "ctx_64_t1", "ctx_128_t1"), ("ctx_32_to_128", "ctx_32_t1", "ctx_128_t1")):
        pair = _both_ok(ctx_results, ka, kb)
        if pair is None or pair[1]["prompt_tokens"] <= pair[0]["prompt_tokens"]:
            continue
        ra, rb = pair
        ms_per_tok = (rb["total_ms"] - ra["total_ms"]) / (rb["prompt_tokens"] - ra["prompt_tokens"])
        derived[f"prefill_slope_{pair_label}_ms_per_tok"] = round(ms_per_tok, 2)
        derived[f"prefill_slope_{pair_label}_tok_per_s"] = round(1000.0 / ms_per_tok, 4) if ms_per_tok > 0 else 0.0
    if "ctx_32_decode_ms_per_tok" in derived and "prefill_slope_ctx_32_to_64_ms_per_tok" in derived:
        derived["estimated_lm_head_ms_per_step"] = round(
            derived["ctx_32_decode_ms_per_tok"] - derived["prefill_slope_ctx_32_to_64_ms_per_tok"], 2
        )
    return derived


def _format_vram_lines(mem: dict[str, Any]) -> list[str]:
    """Format VRAM snapshot entries for Markdown report headers."""
    lines: list[str] = []
    for key, label in (("vram_after_load", "VRAM After Load"), ("vram_after_bench", "VRAM After Benchmark")):
        snaps = mem.get(key)
        if snaps:
            parts = [f"{g['card']}: {g['used_mb']} / {g['total_mb']} MB" for g in snaps]
            lines.append(f"- **{label}:** {', '.join(parts)}")
    return lines


def _render_baseline_header(report: dict[str, Any]) -> list[str]:
    """Render header metadata lines for the baseline Markdown report."""
    hw, mem = report["environment"], report["memory"]
    backend = hw.get("backend", "auto")
    profile = hw.get("kernel_profile", "auto")
    target = f"CPU (`{profile}`)" if backend == "cpu" else f"OpenCL (`{profile}`)"
    lines = [
        f"# Herald Inference Baseline — {target}",
        "",
        f"- **Date (UTC):** {report['timestamp_utc']}",
        f"- **Git Commit:** `{hw['git_commit']}`",
        f"- **Model:** `{hw['model_path']}`",
        f"- **CPU:** {hw['cpu_model']}",
        f"- **Backend / Kernel Profile:** `{backend}` / `{profile}`",
        f"- **Endpoint:** {hw['startup_lines'][0] if hw['startup_lines'] else 'unknown'}",
        f"- **Cold Model Load Time:** `{mem['cold_load_ms']:.2f} ms` ({mem['cold_load_ms'] / 1000.0:.2f} s)",
        f"- **Host Process RSS / Peak HWM:** `{mem['proc_after_load'].get('VmRSS', 0)} MB` / `{mem['proc_peak'].get('VmHWM', 0)} MB`",
    ]
    lines.extend(_format_vram_lines(mem))
    return lines


def _render_baseline_suites(report: dict[str, Any]) -> list[str]:
    """Render Suites A, B, and C tables for the baseline Markdown report."""
    lines = [
        "", "## Suite A: Context Window & Prefill/Decode Decomposition (`temperature=0.0, top_p=1.0`)", "",
        "| Case | Prompt Tok | Comp Tok | Total ms | TTFT / Step Notes | Finish |", "|---|---:|---:|---:|---|---|",
    ]
    for name, r in report["suite_a_context"].items():
        if r.get("status") != 200:
            lines.append(f"| `{name}` | - | - | {r.get('total_ms', 0)} | HTTP {r.get('status')} | error |")
        else:
            step_ms = r["total_ms"] / max(1, r["prompt_tokens"] + r["completion_tokens"] - 1)
            lines.append(f"| `{name}` | {r['prompt_tokens']} | {r['completion_tokens']} | {r['total_ms']:.2f} | {step_ms:.1f} ms/fwd | `{r['finish_reason']}` |")
    lines.extend(["", "### Derived Prefill & Decode Rates", "", "| Metric | Value |", "|---|---:|"])
    lines.extend(f"| `{k}` | `{v}` |" for k, v in report["derived"].items())
    lines.extend([
        "", "## Suite B: Qwen3.5-4B Model-Card Sampling Profiles (`~32 prompt tok, max_tokens=16`)", "",
        "| Profile | Mode | Temp / Top-P | Stream | Prompt | Comp | First Chunk ms | Total ms | Finish | Gaps vs Model Card |",
        "|---|---|---|:---:|---:|---:|---:|---:|---|---|",
    ])
    for name, r in report["suite_b_sampling"].items():
        meta = MODEL_CARD_PROFILES[name]
        gaps = ", ".join(meta["server_gaps"]) or "none"
        lines.append(
            f"| `{name}` | {meta['mode']} | {meta['card_temperature']} / {meta['card_top_p']} | "
            f"{'yes' if r.get('stream') else 'no'} | {r.get('prompt_tokens', '-')} | {r.get('completion_tokens', '-')} | "
            f"{r.get('first_chunk_ms', '-')} | {r.get('total_ms', 0):.2f} | `{r.get('finish_reason')}` | `{gaps}` |"
        )
    lines.extend(_render_concurrency_table(report["suite_c_concurrency"], "## Suite C: Batch / Concurrency Sweep (`~32 prompt tok, max_tokens=8, temp=0.7, top_p=0.8`)"))
    return lines


def _render_concurrency_table(entries: list[dict[str, Any]], heading: str) -> list[str]:
    """Render a concurrency sweep Markdown table."""
    lines = [
        "", heading, "",
        "| Concurrency | HTTP 200 | HTTP 429 | Other | Wall (ms) | Agg Prompt (tok/s) | Agg Comp (tok/s) | p50 (ms) | p95 (ms) | max (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in entries:
        lines.append(
            f"| {e['batch_size']} | {e['status_200']} | {e['status_429']} | {e['status_other']} | "
            f"{e['wall_ms']:.2f} | {e['agg_prompt_tok_per_s']:.3f} | {e['agg_comp_tok_per_s']:.3f} | "
            f"{e['latency_p50_ms']:.2f} | {e['latency_p95_ms']:.2f} | {e['latency_max_ms']:.2f} |"
        )
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    """Render the baseline Qwen3.5 benchmark report as Markdown."""
    lines = _render_baseline_header(report)
    lines.extend(_render_baseline_suites(report))
    lines.extend(["", "## Known Gaps vs. Model Card & Production Serving", "", "- **Single-request `m_execMutex`:** `TcpServer` handles concurrent HTTP/1.1 connections with immediate `429` overload rejection, but `Qwen35ModelRunner` executes one request at a time.", ""])
    return "\n".join(lines)


def _render_qwen4_header(report: dict[str, Any]) -> list[str]:
    """Render header metadata lines for the Qwen4 Markdown report."""
    hw, mem = report["environment"], report["memory"]
    lines = [
        f"# Herald Formal Benchmark — {hw.get('model_id', 'Qwen4-35B-A3B')}", "",
        f"- **Date (UTC):** {report['timestamp_utc']}",
        f"- **Git Commit:** `{hw['git_commit']}`",
        f"- **Model:** `{hw['model_path']}`",
        f"- **CPU:** {hw['cpu_model']}",
        f"- **Backend / Kernel Profile:** `{hw.get('backend', 'auto')}` / `{hw.get('kernel_profile', 'auto')}`",
        f"- **Max Context / KV Cache:** `{hw.get('max_context', 'default')}` / `{hw.get('kv_cache_type', 'default')}`",
        f"- **Cold Model Load Time:** `{mem['cold_load_ms']:.2f} ms` ({mem['cold_load_ms'] / 1000.0:.2f} s)",
        f"- **Host Process RSS / Peak HWM:** `{mem['proc_after_load'].get('VmRSS', 0)} MB` / `{mem['proc_peak'].get('VmHWM', 0)} MB`",
    ]
    lines.extend(_format_vram_lines(mem))
    if hw.get("startup_lines"):
        lines.append(f"- **Server Startup Log:** `{' | '.join(hw['startup_lines'][:3])}`")
    return lines


def _render_qwen4_context_and_prefix(report: dict[str, Any]) -> list[str]:
    """Render Qwen4 Suite A (context scaling) and Suite B (prefix cache) tables."""
    lines = [
        "", "## Suite A: Cold Context Window Scaling (`stream=true, temp=0.0, top_p=1.0, enable_thinking=false, max_tokens=64`)", "",
        "| Case | Prompt Tok | Cached Tok | Comp Tok | TTFT (ms) | Total (ms) | Prefill (tok/s) | Decode (tok/s) | Finish |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in report["suite_a_context"].items():
        if r.get("status") != 200:
            lines.append(f"| `{name}` | - | - | - | - | {r.get('total_ms', 0):.2f} | - | - | HTTP {r.get('status')} |")
        else:
            lines.append(f"| `{name}` | {r['prompt_tokens']} | {r.get('cached_tokens', 0)} | {r['completion_tokens']} | {r.get('first_chunk_ms', 0):.2f} | {r['total_ms']:.2f} | {r.get('prefill_tok_per_s', 0):.2f} | {r.get('decode_tok_per_s', 0):.2f} | `{r.get('finish_reason')}` |")
    lines.extend([
        "", "## Suite B: Multi-Turn Prefix State Caching (`stream=true, temp=0.0, enable_thinking=false, max_tokens=64`)", "",
        "| Turn | Prompt Tok | Cached Tok | Cache Hit % | Comp Tok | TTFT (ms) | Total (ms) | Eff. Prefill (tok/s) | Decode (tok/s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, r in report["suite_b_prefix_cache"].items():
        if r.get("status") != 200:
            lines.append(f"| `{name}` | - | - | - | - | - | {r.get('total_ms', 0):.2f} | - | HTTP {r.get('status')} |")
        else:
            pct = (100.0 * r.get("cached_tokens", 0)) / max(1, r.get("prompt_tokens", 0))
            lines.append(f"| `{name}` | {r['prompt_tokens']} | {r.get('cached_tokens', 0)} | {pct:.1f}% | {r['completion_tokens']} | {r.get('first_chunk_ms', 0):.2f} | {r['total_ms']:.2f} | {r.get('prefill_tok_per_s', 0):.2f} | {r.get('decode_tok_per_s', 0):.2f} |")
    return lines


def _render_qwen4_sampling(report: dict[str, Any]) -> list[str]:
    """Render Qwen4 Suite C sampling profile results."""
    lines = [
        "", "## Suite C: Sampling Profiles & Streaming vs. Non-Streaming (`~512 prompt tok, max_tokens=64`)", "",
        "| Profile | Stream | Prompt Tok | Cached Tok | Comp Tok | TTFT / First (ms) | Total (ms) | Decode (tok/s) | Finish |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in report["suite_c_sampling"].items():
        stream_str = "yes" if r.get("stream") else "no"
        if r.get("status") != 200:
            lines.append(f"| `{name}` | {stream_str} | - | - | - | - | {r.get('total_ms', 0):.2f} | - | HTTP {r.get('status')} |")
            continue
        decode_tps = r.get("decode_tok_per_s", 0.0)
        if not r.get("stream") and r.get("total_ms", 0) > 0:
            decode_tps = round(r.get("completion_tokens", 0) / (r["total_ms"] / 1000.0), 2)
        lines.append(f"| `{name}` | {stream_str} | {r.get('prompt_tokens', '-')} | {r.get('cached_tokens', 0)} | {r.get('completion_tokens', '-')} | {r.get('first_chunk_ms', 0):.2f} | {r['total_ms']:.2f} | {decode_tps:.2f} | `{r.get('finish_reason')}` |")
    return lines


def render_qwen4_markdown(report: dict[str, Any]) -> str:
    """Render the formal Qwen4 benchmark report as Markdown."""
    lines = _render_qwen4_header(report)
    lines.extend(_render_qwen4_context_and_prefix(report))
    lines.extend(_render_qwen4_sampling(report))
    lines.extend(_render_concurrency_table(report["suite_d_concurrency"], "## Suite D: Concurrency & Admission Queue Sweep (`~512 prompt tok, max_tokens=32, temp=0.7, top_p=0.8`)"))
    lines.append("")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Herald HTTP benchmark harness."""
    parser = argparse.ArgumentParser(description="Benchmark Herald POST /v1/chat/completions.")
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY, help="Path to herald binary.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to GGUF v3 model.")
    parser.add_argument("--model-id", default=None, help="Model ID string passed in requests.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind/connect host.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind/connect port.")
    parser.add_argument("--opencl-icd", default=os.environ.get("OCL_ICD_FILENAMES", ""), help="OCL_ICD_FILENAMES value.")
    parser.add_argument("--ld-library-path", default=os.environ.get("LD_LIBRARY_PATH", ""), help="LD_LIBRARY_PATH value.")
    parser.add_argument("--backend", choices=("auto", "opencl", "cpu"), default="auto", help="Compute backend selection.")
    parser.add_argument("--kernel-profile", choices=("auto", "generic", "x86_64/generic", "amd/zen3", "amd/gfx1200"), default="auto", help="Kernel hierarchy selection.")
    parser.add_argument("--gpus", type=int, default=None, help="Number of OpenCL GPUs to use.")
    parser.add_argument("--tensor-parallel", action="store_true", help="Enable multi-GPU tensor parallelism.")
    parser.add_argument("--gpu-moe-layers", type=int, default=None, help="MoE layers offloaded to GPU.")
    parser.add_argument("--no-mtp", action="store_true", help="Disable MTP speculative decoding.")
    parser.add_argument("--mtp-drafts", type=int, choices=(1, 2, 3), default=None, help="MTP draft count (1..3).")
    parser.add_argument("--max-context", type=int, default=None, help="Max context window length.")
    parser.add_argument("--kv-cache-type", choices=("f16", "q8_0", "q4_0", "f32"), default=None, help="Active KV cache format.")
    parser.add_argument("--prefix-cache-type", choices=("f16", "q8_0", "q4_0", "f32"), default=None, help="Prefix cache precision.")
    parser.add_argument("--prefix-cache-slots", type=int, default=None, help="Max cached prefix snapshots.")
    parser.add_argument("--suite", choices=("baseline", "extended", "qwen4"), default="baseline", help="Benchmark suite size.")
    parser.add_argument("--json-out", type=Path, default=None, help="Output JSON report path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Output Markdown report path.")
    return parser.parse_args()


def _build_server_cmd(args: argparse.Namespace) -> list[str]:
    """Build the Herald server command line from parsed benchmark arguments."""
    cmd = [str(args.binary), "--host", args.host, "--port", str(args.port), "--model", str(args.model), "--backend", args.backend, "--kernel-profile", args.kernel_profile]
    opt_pairs = [
        ("--gpus", args.gpus), ("--gpu-moe-layers", args.gpu_moe_layers),
        ("--mtp-drafts", args.mtp_drafts), ("--max-context", args.max_context),
        ("--kv-cache-type", args.kv_cache_type), ("--prefix-cache-type", args.prefix_cache_type),
        ("--prefix-cache-slots", args.prefix_cache_slots),
    ]
    for flag, val in opt_pairs:
        if val is not None:
            cmd.extend([flag, str(val)])
    if args.tensor_parallel:
        cmd.append("--tensor-parallel")
    if args.no_mtp:
        cmd.append("--no-mtp")
    return cmd


def _run_concurrency_batch(
    host: str, port: int, batch_size: int, payload_fn: Any, timeout_s: float
) -> dict[str, Any]:
    """Execute one concurrent request wave and return summary latency and throughput metrics."""
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as pool:
        results = list(pool.map(lambda idx: send_chat_request(host, port, payload_fn(idx), timeout_s=timeout_s), range(batch_size)))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    s200 = [r for r in results if r.get("status") == 200]
    s429 = [r for r in results if r.get("status") == 429]
    lats = [float(r["total_ms"]) for r in results]
    wall_s = max(wall_ms / 1000.0, 1e-6)
    return {
        "batch_size": batch_size,
        "status_200": len(s200),
        "status_429": len(s429),
        "status_other": len(results) - len(s200) - len(s429),
        "wall_ms": round(wall_ms, 2),
        "agg_prompt_tok_per_s": round(sum(int(r.get("prompt_tokens", 0)) for r in s200) / wall_s, 2),
        "agg_comp_tok_per_s": round(sum(int(r.get("completion_tokens", 0)) for r in s200) / wall_s, 2),
        "latency_min_ms": round(min(lats), 2) if lats else 0.0,
        "latency_p50_ms": percentile(lats, 50),
        "latency_p95_ms": percentile(lats, 95),
        "latency_max_ms": round(max(lats), 2) if lats else 0.0,
    }


def _run_qwen4_context_suite(host: str, port: int, model_id: str) -> dict[str, dict[str, Any]]:
    """Run Qwen4 Suite A cold context window scaling."""
    results: dict[str, dict[str, Any]] = {}
    print("\n=== Suite A: Qwen4 Cold Context Window Scaling ===", flush=True)
    for name, target_tok, max_tok in (("ctx_512_gen64", 512, 64), ("ctx_2048_gen64", 2048, 64), ("ctx_8192_gen64", 8192, 64), ("ctx_16384_gen64", 16384, 64), ("ctx_32768_gen64", 32768, 64)):
        payload = {"model": model_id, "messages": [{"role": "user", "content": build_salted_prompt(f"qwen4-cold-{name}", target_tok)}], "temperature": 0.0, "top_p": 1.0, "enable_thinking": False, "max_tokens": max_tok, "stream": True}
        res = send_chat_request(host, port, payload, timeout_s=600.0)
        results[name] = res
        print(f"  {name:<16} HTTP {res.get('status')} | total={res.get('total_ms'):.2f} ms | decode={res.get('decode_tok_per_s')} tok/s", flush=True)
    return results


def _run_qwen4_prefix_suite(host: str, port: int, model_id: str) -> dict[str, dict[str, Any]]:
    """Run Qwen4 Suite B multi-turn prefix cache benchmark."""
    results: dict[str, dict[str, Any]] = {}
    print("\n=== Suite B: Qwen4 Multi-Turn Prefix State Caching ===", flush=True)
    messages: list[dict[str, Any]] = [{"role": "system", "content": build_salted_prompt("qwen4-prefix-sys", 2048)}, {"role": "user", "content": "Identify the three most important themes in the passage above."}]
    turns = (("turn1_cold", build_salted_prompt("qwen4-prefix-t2", 128)), ("turn2_warm", build_salted_prompt("qwen4-prefix-t3", 128)), ("turn3_warm", None))
    for turn_name, next_user in turns:
        payload = {"model": model_id, "messages": messages, "temperature": 0.0, "top_p": 1.0, "enable_thinking": False, "max_tokens": 64, "stream": True}
        res = send_chat_request(host, port, payload, timeout_s=600.0)
        results[turn_name] = res
        print(f"  {turn_name:<12} HTTP {res.get('status')} | cached={res.get('cached_tokens')} | total={res.get('total_ms'):.2f} ms", flush=True)
        if next_user is not None and res.get("status") == 200:
            messages = [*messages, {"role": "assistant", "content": res.get("content", "Understood.")}, {"role": "user", "content": next_user}]
    return results


def _run_qwen4_sampling_suite(host: str, port: int, model_id: str) -> dict[str, dict[str, Any]]:
    """Run Qwen4 Suite C sampling profile comparison."""
    profiles = (
        ("qwen4_instruct_nonstream", {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "enable_thinking": False, "stream": False}),
        ("qwen4_instruct_stream", {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "enable_thinking": False, "stream": True}),
        ("qwen4_reasoning_stream", {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "enable_thinking": True, "reasoning_effort": "medium", "stream": True}),
        ("qwen4_greedy_stream", {"temperature": 0.0, "top_p": 1.0, "enable_thinking": False, "stream": True}),
    )
    results: dict[str, dict[str, Any]] = {}
    print("\n=== Suite C: Qwen4 Sampling Profiles ===", flush=True)
    for name, opts in profiles:
        payload = {"model": model_id, "messages": [{"role": "user", "content": build_salted_prompt(f"qwen4-samp-{name}", 512)}], "max_tokens": 64, **opts}
        res = send_chat_request(host, port, payload, timeout_s=600.0)
        results[name] = res
        print(f"  {name:<24} HTTP {res.get('status')} | total={res.get('total_ms'):.2f} ms", flush=True)
    return results


def _run_qwen4_suites(args: argparse.Namespace, model_id: str) -> dict[str, Any]:
    """Execute all four Qwen4 benchmark suites."""
    sa = _run_qwen4_context_suite(args.host, args.port, model_id)
    sb = _run_qwen4_prefix_suite(args.host, args.port, model_id)
    sc = _run_qwen4_sampling_suite(args.host, args.port, model_id)
    print("\n=== Suite D: Qwen4 Concurrency & Admission Sweep ===", flush=True)
    sd = [
        _run_concurrency_batch(
            args.host, args.port, bs,
            lambda idx, size=bs: {"model": model_id, "messages": [{"role": "user", "content": build_salted_prompt(f"qwen4-conc-{size}-{idx}", 512)}], "temperature": 0.7, "top_p": 0.8, "enable_thinking": False, "max_tokens": 32, "stream": False},
            600.0,
        )
        for bs in (1, 2, 4)
    ]
    return {"suite_a_context": sa, "suite_b_prefix_cache": sb, "suite_c_sampling": sc, "suite_d_concurrency": sd}


def _run_baseline_suites(args: argparse.Namespace) -> dict[str, Any]:
    """Execute baseline or extended Qwen3.5 benchmark suites."""
    ctx_cases = [("ctx_32_t1", 32, 1), ("ctx_32_t17", 32, 17), ("ctx_64_t1", 64, 1), ("ctx_64_t9", 64, 9), ("ctx_128_t1", 128, 1)]
    if args.suite == "extended":
        ctx_cases.extend([("ctx_256_t1", 256, 1), ("ctx_512_t1", 512, 1), ("ctx_1024_t1", 1024, 1), ("ctx_2048_t1", 2048, 1)])
    suite_a: dict[str, dict[str, Any]] = {}
    for name, target_tok, max_tok in ctx_cases:
        payload = {"model": "qwen3.5-4b", "messages": [{"role": "user", "content": build_prompt_for_target_tokens(target_tok)}], "temperature": 0.0, "top_p": 1.0, "max_tokens": max_tok, "stream": False}
        suite_a[name] = send_chat_request(args.host, args.port, payload)
    base_prompt = build_prompt_for_target_tokens(32)
    suite_b = {
        name: send_chat_request(args.host, args.port, {"model": "qwen3.5-4b", "messages": [{"role": "user", "content": base_prompt}], "temperature": meta["card_temperature"], "top_p": meta["card_top_p"], "top_k": meta["card_top_k"], "presence_penalty": meta["card_presence_penalty"], "enable_thinking": meta["card_enable_thinking"], "max_tokens": 16, "stream": name.endswith("_sse")})
        for name, meta in MODEL_CARD_PROFILES.items()
    }
    suite_c = [
        _run_concurrency_batch(
            args.host, args.port, bs,
            lambda _idx: {"model": "qwen3.5-4b", "messages": [{"role": "user", "content": base_prompt}], "temperature": 0.7, "top_p": 0.8, "max_tokens": 8, "stream": False},
            240.0,
        )
        for bs in (1, 2, 4)
    ]
    return {"suite_a_context": suite_a, "derived": compute_decomposition(suite_a), "suite_b_sampling": suite_b, "suite_c_concurrency": suite_c}


def _write_reports(args: argparse.Namespace, report: dict[str, Any], is_qwen4: bool) -> None:
    """Persist JSON and Markdown benchmark reports when output paths are supplied."""
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {args.json_out}", flush=True)
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        rendered = render_qwen4_markdown(report) if is_qwen4 else render_markdown(report)
        args.md_out.write_text(rendered, encoding="utf-8")
        print(f"Wrote Markdown report: {args.md_out}", flush=True)


def _shutdown_server(proc: subprocess.Popen[str], startup_lines: list[str]) -> list[str]:
    """Terminate the benchmarked server process cleanly and capture trailing stdout."""
    proc.terminate()
    try:
        remaining_out, _ = proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        remaining_out, _ = proc.communicate(timeout=5)
    extra = [line.strip() for line in (remaining_out or "").splitlines() if line.strip()]
    return extra or startup_lines


def main() -> int:
    """Launch Herald, execute the selected benchmark suite, and write requested reports."""
    args = _parse_args()
    if not args.binary.is_file() or not args.model.is_file():
        print(f"ERROR: binary or model not found: {args.binary}, {args.model}", file=sys.stderr)
        return 1
    env = os.environ.copy()
    if args.backend != "cpu" and args.opencl_icd:
        env["OCL_ICD_FILENAMES"] = args.opencl_icd
    if args.backend != "cpu" and args.ld_library_path:
        env["LD_LIBRARY_PATH"] = args.ld_library_path
    cmd = _build_server_cmd(args)
    vram_before = get_vram_snapshot()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    startup_lines: list[str] = []
    try:
        cold_load_ms, startup_lines = wait_for_server_ready(proc, args.host, args.port, timeout_s=180.0)
        proc_after_load, vram_after_load = get_proc_memory_mb(proc.pid), get_vram_snapshot()
        model_id = args.model_id or ("Qwen4-35B-A3B-UD-Q4_K_M" if args.suite == "qwen4" else "qwen3.5-4b")
        suites = _run_qwen4_suites(args, model_id) if args.suite == "qwen4" else _run_baseline_suites(args)
        proc_peak, vram_after_bench = get_proc_memory_mb(proc.pid), get_vram_snapshot()
    finally:
        startup_lines = _shutdown_server(proc, startup_lines)
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {"git_commit": get_git_commit(), "model_path": str(args.model), "model_id": model_id, "binary_path": str(args.binary), "cpu_model": get_cpu_model(), "backend": args.backend, "kernel_profile": args.kernel_profile, "max_context": args.max_context, "kv_cache_type": args.kv_cache_type, "suite": args.suite, "startup_lines": startup_lines},
        "memory": {"cold_load_ms": cold_load_ms, "proc_after_load": proc_after_load, "proc_peak": proc_peak, "vram_before": vram_before, "vram_after_load": vram_after_load, "vram_after_bench": vram_after_bench},
        **suites,
    }
    _write_reports(args, report, args.suite == "qwen4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
