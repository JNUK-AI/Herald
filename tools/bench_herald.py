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

    ChatML wrapper adds ~13 tokens (`<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`).
    Each repetition of FILLER_SENTENCE is ~22 tokens.
    """
    if target_prompt_tokens <= 36:
        return "Summarize in one short sentence why formal verification helps protocol servers."
    content_budget_chars = max(64, (target_prompt_tokens - 16) * 4)
    chunks: list[str] = []
    cur = 0
    while cur < content_budget_chars:
        chunks.append(FILLER_SENTENCE)
        cur += len(FILLER_SENTENCE)
    body = "".join(chunks)[:content_budget_chars].rstrip()
    return f"{body}\nQuestion: Summarize the passage above in two detailed sentences."


def run_cmd_capture(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        return (proc.stdout or "").strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def get_git_commit() -> str:
    sha = run_cmd_capture(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"])
    dirty = run_cmd_capture(["git", "-C", str(ROOT), "status", "--porcelain"])
    if not sha:
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def get_cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def get_vram_snapshot() -> list[dict[str, Any]]:
    """Read per-GPU VRAM usage via `rocm-smi --showmeminfo vram --json`."""
    out = run_cmd_capture(["rocm-smi", "--showmeminfo", "vram", "--json"])
    if not out:
        return []
    start = out.find("{")
    if start == -1:
        return []
    try:
        data = json.loads(out[start:])
    except json.JSONDecodeError:
        return []
    gpus: list[dict[str, Any]] = []
    for card, info in sorted(data.items()):
        if not isinstance(info, dict):
            continue
        total_b = info.get("VRAM Total Memory (B)")
        used_b = info.get("VRAM Total Used Memory (B)")
        try:
            total_mib = round(int(total_b) / (1024 * 1024), 1)
            used_mib = round(int(used_b) / (1024 * 1024), 1)
        except (TypeError, ValueError):
            continue
        gpus.append({"card": card, "used_mib": used_mib, "total_mib": total_mib})
    return gpus


def get_proc_memory_mib(pid: int) -> dict[str, float]:
    """Read VmRSS and VmHWM (peak RSS) in MiB from /proc/<pid>/status."""
    result: dict[str, float] = {}
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return result
    for key in ("VmRSS", "VmHWM"):
        match = re.search(rf"^{key}:\s+(\d+)\s+kB", text, flags=re.MULTILINE)
        if match:
            result[key] = round(int(match.group(1)) / 1024.0, 2)
    return result


def send_chat_request(
    host: str,
    port: int,
    payload: dict[str, Any],
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    """Send one raw HTTP/1.1 POST /v1/chat/completions in a single sendall() call."""
    body_bytes = json.dumps(payload).encode("utf-8")
    header = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Connection: close\r\n"
        f"Content-Length: {len(body_bytes)}\r\n\r\n"
    ).encode("ascii")
    raw_req = header + body_bytes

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
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "status": 0,
            "timed_out": True,
            "total_ms": round(total_ms, 2),
            "first_chunk_ms": round(first_chunk_ms, 2) if first_chunk_ms is not None else None,
            "error": str(exc),
        }

    total_ms = (time.perf_counter() - t_start) * 1000.0
    raw_resp = b"".join(chunks)
    sep = raw_resp.find(b"\r\n\r\n")
    if sep == -1:
        return {
            "status": 0,
            "total_ms": round(total_ms, 2),
            "first_chunk_ms": round(first_chunk_ms, 2) if first_chunk_ms is not None else None,
            "error": "malformed HTTP response (missing header terminator)",
        }

    head_text = raw_resp[:sep].decode("ascii", errors="replace")
    body_text = raw_resp[sep + 4 :].decode("utf-8", errors="replace")
    first_line = head_text.splitlines()[0] if head_text else ""
    parts = first_line.split()
    status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0

    result: dict[str, Any] = {
        "status": status,
        "total_ms": round(total_ms, 2),
        "first_chunk_ms": round(first_chunk_ms, 2) if first_chunk_ms is not None else None,
    }

    if payload.get("stream"):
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
            try:
                parsed = json.loads(item)
            except json.JSONDecodeError:
                continue
            sse_chunks += 1
            if isinstance(parsed.get("usage"), dict):
                usage_obj = parsed["usage"]
            choices = parsed.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning_parts.append(delta["reasoning_content"])
                if delta.get("content"):
                    text_parts.append(delta["content"])
                if choices[0].get("finish_reason") is not None:
                    finish_reason = choices[0]["finish_reason"]
        if usage_obj is not None:
            prompt_tokens = int(usage_obj.get("prompt_tokens", 0))
            completion_tokens = int(usage_obj.get("completion_tokens", 0))
            total_tokens = int(usage_obj.get("total_tokens", 0))
            details = usage_obj.get("prompt_tokens_details") or {}
            cached_tokens = int(details.get("cached_tokens", 0))
        else:
            prompt_tokens = 0
            completion_tokens = max(0, sse_chunks - 1)
            total_tokens = completion_tokens
            cached_tokens = 0
        prefill_tok_per_s = 0.0
        if first_chunk_ms and first_chunk_ms > 0 and prompt_tokens > 0:
            prefill_tok_per_s = round(prompt_tokens / (first_chunk_ms / 1000.0), 2)
        decode_tok_per_s = 0.0
        if first_chunk_ms is not None and total_ms > first_chunk_ms and completion_tokens > 0:
            decode_toks = completion_tokens - 1 if completion_tokens > 1 else completion_tokens
            decode_tok_per_s = round(decode_toks / ((total_ms - first_chunk_ms) / 1000.0), 2)
        result.update(
            {
                "stream": True,
                "saw_done": saw_done,
                "sse_chunks": sse_chunks,
                "finish_reason": finish_reason,
                "content": "".join(text_parts),
                "reasoning_content": "".join(reasoning_parts),
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "prefill_tok_per_s": prefill_tok_per_s,
                "decode_tok_per_s": decode_tok_per_s,
            }
        )
        return result

    try:
        parsed = json.loads(body_text)
    except json.JSONDecodeError as exc:
        result["error"] = f"invalid JSON body: {exc}"
        return result

    if status == 200:
        usage = parsed.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        choices = parsed.get("choices") or []
        content = ""
        finish_reason = None
        if choices:
            content = (choices[0].get("message") or {}).get("content", "")
            finish_reason = choices[0].get("finish_reason")
        result.update(
            {
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "cached_tokens": int(details.get("cached_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
                "finish_reason": finish_reason,
                "content": content,
            }
        )
    else:
        err_obj = parsed.get("error") or {}
        result["error"] = err_obj.get("message", body_text[:200])
    return result


def wait_for_server_ready(
    proc: subprocess.Popen[str],
    host: str,
    port: int,
    timeout_s: float = 180.0,
) -> tuple[float, list[str]]:
    """Wait until Herald accepts TCP connections on (host, port).

    Polls TCP connect instead of reading stdout because C++ `std::cout` is
    block-buffered when piped to a non-TTY file descriptor.
    """
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out = ""
            if proc.stdout is not None:
                try:
                    out = proc.stdout.read()
                except OSError:
                    out = ""
            raise RuntimeError(f"herald exited prematurely with code {proc.returncode}: {out.strip()}")
        try:
            with socket.create_connection((host, port), timeout=0.25):
                load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return load_ms, [f"listening on http://{host}:{port}/v1/chat/completions"]
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"Timed out waiting for herald to listen on {host}:{port} after {timeout_s}s")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def compute_decomposition(ctx_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Derive prefill/decode ms/tok and tok/s from matched t=1 and t=N runs."""
    derived: dict[str, Any] = {}

    for label, k1, kn in (("ctx_32", "ctx_32_t1", "ctx_32_t17"), ("ctx_64", "ctx_64_t1", "ctx_64_t9")):
        r1 = ctx_results.get(k1)
        rn = ctx_results.get(kn)
        if not r1 or not rn or r1.get("status") != 200 or rn.get("status") != 200:
            continue
        dc = rn["completion_tokens"] - r1["completion_tokens"]
        if dc > 0:
            dt_ms = rn["total_ms"] - r1["total_ms"]
            ms_per_tok = dt_ms / dc
            derived[f"{label}_decode_ms_per_tok"] = round(ms_per_tok, 2)
            derived[f"{label}_decode_tok_per_s"] = round(1000.0 / ms_per_tok, 4) if ms_per_tok > 0 else 0.0
            derived[f"{label}_ttft_ms"] = round(r1["total_ms"], 2)
            derived[f"{label}_prefill_ms_per_tok_incl_lmhead"] = round(r1["total_ms"] / max(1, r1["prompt_tokens"]), 2)

    # Pure prefill slope between t=1 runs at different context sizes (cancels LM head & fixed overhead).
    for pair_label, ka, kb in (
        ("ctx_32_to_64", "ctx_32_t1", "ctx_64_t1"),
        ("ctx_64_to_128", "ctx_64_t1", "ctx_128_t1"),
        ("ctx_32_to_128", "ctx_32_t1", "ctx_128_t1"),
    ):
        ra = ctx_results.get(ka)
        rb = ctx_results.get(kb)
        if not ra or not rb or ra.get("status") != 200 or rb.get("status") != 200:
            continue
        dp = rb["prompt_tokens"] - ra["prompt_tokens"]
        if dp > 0:
            dt_ms = rb["total_ms"] - ra["total_ms"]
            ms_per_tok = dt_ms / dp
            derived[f"prefill_slope_{pair_label}_ms_per_tok"] = round(ms_per_tok, 2)
            derived[f"prefill_slope_{pair_label}_tok_per_s"] = round(1000.0 / ms_per_tok, 4) if ms_per_tok > 0 else 0.0

    if "ctx_32_decode_ms_per_tok" in derived and "prefill_slope_ctx_32_to_64_ms_per_tok" in derived:
        est_lm_head_ms = derived["ctx_32_decode_ms_per_tok"] - derived["prefill_slope_ctx_32_to_64_ms_per_tok"]
        derived["estimated_lm_head_ms_per_step"] = round(est_lm_head_ms, 2)

    return derived


def render_markdown(report: dict[str, Any]) -> str:
    hw = report["environment"]
    mem = report["memory"]
    dec = report["derived"]
    backend_label = hw.get("backend", "auto")
    profile_label = hw.get("kernel_profile", "auto")
    title_target = (
        f"CPU (`{profile_label}`)"
        if backend_label == "cpu"
        else f"OpenCL (`{profile_label}`)"
    )
    lines: list[str] = [
        f"# Herald Inference Baseline — {title_target}",
        "",
        f"- **Date (UTC):** {report['timestamp_utc']}",
        f"- **Git Commit:** `{hw['git_commit']}`",
        f"- **Model:** `{hw['model_path']}`",
        f"- **CPU:** {hw['cpu_model']}",
        f"- **Backend / Kernel Profile:** `{backend_label}` / `{profile_label}`",
        f"- **Endpoint:** {hw['startup_lines'][0] if hw['startup_lines'] else 'unknown'}",
        f"- **Cold Model Load Time:** `{mem['cold_load_ms']:.2f} ms` ({mem['cold_load_ms'] / 1000.0:.2f} s)",
        f"- **Host Process RSS / Peak HWM:** `{mem['proc_after_load'].get('VmRSS', 0)} MiB` / `{mem['proc_peak'].get('VmHWM', 0)} MiB`",
    ]
    if mem.get("vram_after_load"):
        vram_parts = [f"{g['card']}: {g['used_mib']} / {g['total_mib']} MiB" for g in mem["vram_after_load"]]
        lines.append(f"- **VRAM After Load:** {', '.join(vram_parts)}")
    if mem.get("vram_after_bench"):
        vram_parts = [f"{g['card']}: {g['used_mib']} / {g['total_mib']} MiB" for g in mem["vram_after_bench"]]
        lines.append(f"- **VRAM After Benchmark:** {', '.join(vram_parts)}")

    lines.extend([
        "",
        "## Suite A: Context Window & Prefill/Decode Decomposition (`temperature=0.0, top_p=1.0`)",
        "",
        "| Case | Prompt Tok | Comp Tok | Total ms | TTFT / Step Notes | Finish |",
        "|---|---:|---:|---:|---|---|",
    ])
    for name, r in report["suite_a_context"].items():
        if r.get("status") != 200:
            lines.append(f"| `{name}` | - | - | {r.get('total_ms', 0)} | HTTP {r.get('status')} | error |")
        else:
            lines.append(
                f"| `{name}` | {r['prompt_tokens']} | {r['completion_tokens']} | "
                f"{r['total_ms']:.2f} | {r['total_ms'] / max(1, r['prompt_tokens'] + r['completion_tokens'] - 1):.1f} ms/fwd | `{r['finish_reason']}` |"
            )

    lines.extend([
        "",
        "### Derived Prefill & Decode Rates",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ])
    for k, v in dec.items():
        lines.append(f"| `{k}` | `{v}` |")

    lines.extend([
        "",
        "## Suite B: Qwen3.5-4B Model-Card Sampling Profiles (`~32 prompt tok, max_tokens=16`)",
        "",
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

    lines.extend([
        "",
        "## Suite C: Batch / Concurrency Sweep (`~32 prompt tok, max_tokens=8, temp=0.7, top_p=0.8`)",
        "",
        "| Concurrency (batch) | HTTP 200 | HTTP 429 | Other | Wall ms | Agg Prompt tok/s | Agg Comp tok/s | p50 ms | p95 ms | max ms |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for entry in report["suite_c_concurrency"]:
        lines.append(
            f"| {entry['batch_size']} | {entry['status_200']} | {entry['status_429']} | {entry['status_other']} | "
            f"{entry['wall_ms']:.2f} | {entry['agg_prompt_tok_per_s']:.3f} | {entry['agg_comp_tok_per_s']:.3f} | "
            f"{entry['latency_p50_ms']:.2f} | {entry['latency_p95_ms']:.2f} | {entry['latency_max_ms']:.2f} |"
        )

    lines.extend([
        "",
        "## Known Gaps vs. Model Card & Production Serving",
        "",
        "- **Single-request `m_execMutex`:** `Herald::TcpServer` handles concurrent HTTP/1.1 connections with immediate `429` overload rejection, but `Qwen35ModelRunner` executes one request at a time without continuous batching (`maxConcurrent` defaults to `1`).",
        "- **Unoptimized OpenCL kernels:** `herald_gqa_attention` has a triple-nested loop recomputing `Q·K` dot products `head_dim` (256) times per position inside 1 work-item per Q head (`O(seq_len² * head_dim²)`), causing `ctx_256_t1` to exceed `300 s` (timeout) on the unmodified baseline. Single-work-item reductions (`rmsNorm`, `softmax`), 1-thread-per-row `matVec` (`Q4_K`/`Q5_K`/`Q6_K`), and per-layer host<->GPU downloads/uploads in `Qwen35Runner.cpp` compound the overhead.",
        "",
    ])
    return "\n".join(lines)


def build_salted_prompt(salt: str, target_prompt_tokens: int) -> str:
    """Construct a unique deterministic prompt of ~target_prompt_tokens to bypass prefix caching."""
    base = build_prompt_for_target_tokens(max(36, target_prompt_tokens - 16))
    return f"[Benchmark case: {salt}]\n{base}"


def render_qwen4_markdown(report: dict[str, Any]) -> str:
    hw = report["environment"]
    mem = report["memory"]
    lines: list[str] = [
        f"# Herald Formal Benchmark — {hw.get('model_id', 'Qwen4-35B-A3B')}",
        "",
        f"- **Date (UTC):** {report['timestamp_utc']}",
        f"- **Git Commit:** `{hw['git_commit']}`",
        f"- **Model:** `{hw['model_path']}`",
        f"- **CPU:** {hw['cpu_model']}",
        f"- **Backend / Kernel Profile:** `{hw.get('backend', 'auto')}` / `{hw.get('kernel_profile', 'auto')}`",
        f"- **Max Context / KV Cache:** `{hw.get('max_context', 'default')}` / `{hw.get('kv_cache_type', 'default')}`",
        f"- **Cold Model Load Time:** `{mem['cold_load_ms']:.2f} ms` ({mem['cold_load_ms'] / 1000.0:.2f} s)",
        f"- **Host Process RSS / Peak HWM:** `{mem['proc_after_load'].get('VmRSS', 0)} MiB` / `{mem['proc_peak'].get('VmHWM', 0)} MiB`",
    ]
    if mem.get("vram_after_load"):
        vram_parts = [f"{g['card']}: {g['used_mib']} / {g['total_mib']} MiB" for g in mem["vram_after_load"]]
        lines.append(f"- **VRAM After Load:** {', '.join(vram_parts)}")
    if mem.get("vram_after_bench"):
        vram_parts = [f"{g['card']}: {g['used_mib']} / {g['total_mib']} MiB" for g in mem["vram_after_bench"]]
        lines.append(f"- **VRAM After Benchmark:** {', '.join(vram_parts)}")
    if hw.get("startup_lines"):
        lines.append(f"- **Server Startup Log:** `{' | '.join(hw['startup_lines'][:3])}`")

    lines.extend([
        "",
        "## Suite A: Cold Context Window Scaling (`stream=true, temp=0.0, top_p=1.0, enable_thinking=false, max_tokens=64`)",
        "",
        "| Case | Prompt Tok | Cached Tok | Comp Tok | TTFT (ms) | Total (ms) | Prefill (tok/s) | Decode (tok/s) | Finish |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for name, r in report["suite_a_context"].items():
        if r.get("status") != 200:
            lines.append(f"| `{name}` | - | - | - | - | {r.get('total_ms', 0):.2f} | - | - | HTTP {r.get('status')} |")
        else:
            lines.append(
                f"| `{name}` | {r['prompt_tokens']} | {r.get('cached_tokens', 0)} | {r['completion_tokens']} | "
                f"{r.get('first_chunk_ms', 0):.2f} | {r['total_ms']:.2f} | {r.get('prefill_tok_per_s', 0):.2f} | "
                f"{r.get('decode_tok_per_s', 0):.2f} | `{r.get('finish_reason')}` |"
            )

    lines.extend([
        "",
        "## Suite B: Multi-Turn Prefix State Caching (`stream=true, temp=0.0, enable_thinking=false, max_tokens=64`)",
        "",
        "| Turn | Prompt Tok | Cached Tok | Cache Hit % | Comp Tok | TTFT (ms) | Total (ms) | Eff. Prefill (tok/s) | Decode (tok/s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, r in report["suite_b_prefix_cache"].items():
        if r.get("status") != 200:
            lines.append(f"| `{name}` | - | - | - | - | - | {r.get('total_ms', 0):.2f} | - | HTTP {r.get('status')} |")
        else:
            pt = max(1, r.get("prompt_tokens", 0))
            ct = r.get("cached_tokens", 0)
            pct = (100.0 * ct) / pt
            lines.append(
                f"| `{name}` | {r['prompt_tokens']} | {ct} | {pct:.1f}% | {r['completion_tokens']} | "
                f"{r.get('first_chunk_ms', 0):.2f} | {r['total_ms']:.2f} | {r.get('prefill_tok_per_s', 0):.2f} | "
                f"{r.get('decode_tok_per_s', 0):.2f} |"
            )

    lines.extend([
        "",
        "## Suite C: Sampling Profiles & Streaming vs. Non-Streaming (`~512 prompt tok, max_tokens=64`)",
        "",
        "| Profile | Stream | Prompt Tok | Cached Tok | Comp Tok | TTFT / First (ms) | Total (ms) | Decode (tok/s) | Finish |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for name, r in report["suite_c_sampling"].items():
        if r.get("status") != 200:
            lines.append(f"| `{name}` | {'yes' if r.get('stream') else 'no'} | - | - | - | - | {r.get('total_ms', 0):.2f} | - | HTTP {r.get('status')} |")
        else:
            decode_tps = r.get("decode_tok_per_s", 0.0)
            if not r.get("stream") and r.get("total_ms", 0) > 0:
                decode_tps = round(r.get("completion_tokens", 0) / (r["total_ms"] / 1000.0), 2)
            lines.append(
                f"| `{name}` | {'yes' if r.get('stream') else 'no'} | {r.get('prompt_tokens', '-')} | "
                f"{r.get('cached_tokens', 0)} | {r.get('completion_tokens', '-')} | "
                f"{r.get('first_chunk_ms', 0):.2f} | {r['total_ms']:.2f} | {decode_tps:.2f} | `{r.get('finish_reason')}` |"
            )

    lines.extend([
        "",
        "## Suite D: Concurrency & Admission Queue Sweep (`~512 prompt tok, max_tokens=32, temp=0.7, top_p=0.8`)",
        "",
        "| Concurrency | HTTP 200 | HTTP 429 | Other | Wall (ms) | Agg Prompt (tok/s) | Agg Comp (tok/s) | p50 (ms) | p95 (ms) | max (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for entry in report["suite_d_concurrency"]:
        lines.append(
            f"| {entry['batch_size']} | {entry['status_200']} | {entry['status_429']} | {entry['status_other']} | "
            f"{entry['wall_ms']:.2f} | {entry['agg_prompt_tok_per_s']:.2f} | {entry['agg_comp_tok_per_s']:.2f} | "
            f"{entry['latency_p50_ms']:.2f} | {entry['latency_p95_ms']:.2f} | {entry['latency_max_ms']:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Herald POST /v1/chat/completions.")
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY, help="Path to herald binary.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to GGUF v3 model.")
    parser.add_argument("--model-id", default=None, help="Model ID string passed in requests.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind/connect host.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind/connect port.")
    parser.add_argument("--opencl-icd", default=os.environ.get("OCL_ICD_FILENAMES", ""), help="OCL_ICD_FILENAMES value.")
    parser.add_argument("--ld-library-path", default=os.environ.get("LD_LIBRARY_PATH", ""), help="LD_LIBRARY_PATH value.")
    parser.add_argument("--backend", choices=("auto", "opencl", "cpu"), default="auto", help="Compute backend selection.")
    parser.add_argument(
        "--kernel-profile",
        choices=("auto", "generic", "x86_64/generic", "amd/zen3", "amd/gfx1200"),
        default="auto",
        help="Kernel hierarchy selection.",
    )
    parser.add_argument("--gpus", type=int, default=None, help="Number of OpenCL GPUs to use.")
    parser.add_argument("--tensor-parallel", action="store_true", help="Enable dual/multi-GPU tensor parallelism.")
    parser.add_argument("--gpu-moe-layers", type=int, default=None, help="MoE layers offloaded to GPU.")
    parser.add_argument("--no-mtp", action="store_true", help="Disable MTP speculative decoding.")
    parser.add_argument("--mtp-drafts", type=int, choices=(1, 2, 3), default=None, help="MTP draft count (1..3).")
    parser.add_argument("--max-context", type=int, default=None, help="Max context window length passed to herald.")
    parser.add_argument("--kv-cache-type", choices=("f16", "q8_0", "q4_0", "f32"), default=None, help="Active on-device KV cache storage format.")
    parser.add_argument("--prefix-cache-type", choices=("f16", "q8_0", "q4_0", "f32"), default=None, help="Prefix cache storage precision.")
    parser.add_argument("--prefix-cache-slots", type=int, default=None, help="Max cached prefix snapshots (0 disables).")
    parser.add_argument("--suite", choices=("baseline", "extended", "qwen4"), default="baseline", help="Benchmark suite size.")
    parser.add_argument("--json-out", type=Path, default=None, help="Output JSON report path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Output Markdown report path.")
    args = parser.parse_args()

    model_id = args.model_id or ("Qwen4-35B-A3B-UD-Q4_K_M" if args.suite == "qwen4" else "qwen3.5-4b")

    if not args.binary.is_file():
        print(f"ERROR: binary not found: {args.binary}", file=sys.stderr)
        return 1
    if not args.model.is_file():
        print(f"ERROR: model not found: {args.model}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    if args.backend != "cpu":
        if args.opencl_icd:
            env["OCL_ICD_FILENAMES"] = args.opencl_icd
        if args.ld_library_path:
            env["LD_LIBRARY_PATH"] = args.ld_library_path

    cmd = [
        str(args.binary),
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--model",
        str(args.model),
        "--backend",
        args.backend,
        "--kernel-profile",
        args.kernel_profile,
    ]
    if args.gpus is not None:
        cmd.extend(["--gpus", str(args.gpus)])
    if args.tensor_parallel:
        cmd.append("--tensor-parallel")
    if args.gpu_moe_layers is not None:
        cmd.extend(["--gpu-moe-layers", str(args.gpu_moe_layers)])
    if args.no_mtp:
        cmd.append("--no-mtp")
    if args.mtp_drafts is not None:
        cmd.extend(["--mtp-drafts", str(args.mtp_drafts)])
    if args.max_context is not None:
        cmd.extend(["--max-context", str(args.max_context)])
    if args.kv_cache_type is not None:
        cmd.extend(["--kv-cache-type", args.kv_cache_type])
    if args.prefix_cache_type is not None:
        cmd.extend(["--prefix-cache-type", args.prefix_cache_type])
    if args.prefix_cache_slots is not None:
        cmd.extend(["--prefix-cache-slots", str(args.prefix_cache_slots)])

    vram_before = get_vram_snapshot()
    print(f"Launching {' '.join(cmd)}...", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )

    try:
        cold_load_ms, startup_lines = wait_for_server_ready(proc, args.host, args.port, timeout_s=180.0)
        proc_after_load = get_proc_memory_mib(proc.pid)
        vram_after_load = get_vram_snapshot()
        print(f"Cold load complete: {cold_load_ms:.2f} ms | RSS={proc_after_load}", flush=True)

        if args.suite == "qwen4":
            suite_a_q4: dict[str, dict[str, Any]] = {}
            print("\n=== Suite A: Qwen4 Cold Context Window Scaling ===", flush=True)
            for name, target_tok, max_tok in (
                ("ctx_512_gen64", 512, 64),
                ("ctx_2048_gen64", 2048, 64),
                ("ctx_8192_gen64", 8192, 64),
                ("ctx_16384_gen64", 16384, 64),
                ("ctx_32768_gen64", 32768, 64),
            ):
                prompt = build_salted_prompt(f"qwen4-cold-{name}", target_tok)
                payload = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "enable_thinking": False,
                    "max_tokens": max_tok,
                    "stream": True,
                }
                res = send_chat_request(args.host, args.port, payload, timeout_s=600.0)
                suite_a_q4[name] = res
                print(
                    f"  {name:16s} HTTP {res.get('status')} | prompt={res.get('prompt_tokens')} "
                    f"cached={res.get('cached_tokens')} comp={res.get('completion_tokens')} | "
                    f"ttft={res.get('first_chunk_ms')} ms | total={res.get('total_ms'):.2f} ms | "
                    f"prefill={res.get('prefill_tok_per_s')} tok/s | decode={res.get('decode_tok_per_s')} tok/s",
                    flush=True,
                )

            suite_b_q4: dict[str, dict[str, Any]] = {}
            print("\n=== Suite B: Qwen4 Multi-Turn Prefix State Caching ===", flush=True)
            sys_prompt = build_salted_prompt("qwen4-prefix-sys", 2048)
            turn1_user = "Identify the three most important themes in the passage above."
            turn2_user = build_salted_prompt("qwen4-prefix-t2", 128)
            turn3_user = build_salted_prompt("qwen4-prefix-t3", 128)

            messages_mt: list[dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": turn1_user},
            ]
            for turn_name, next_user in (
                ("turn1_cold", turn2_user),
                ("turn2_warm", turn3_user),
                ("turn3_warm", None),
            ):
                payload = {
                    "model": model_id,
                    "messages": messages_mt,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "enable_thinking": False,
                    "max_tokens": 64,
                    "stream": True,
                }
                res = send_chat_request(args.host, args.port, payload, timeout_s=600.0)
                suite_b_q4[turn_name] = res
                print(
                    f"  {turn_name:12s} HTTP {res.get('status')} | prompt={res.get('prompt_tokens')} "
                    f"cached={res.get('cached_tokens')} comp={res.get('completion_tokens')} | "
                    f"ttft={res.get('first_chunk_ms')} ms | total={res.get('total_ms'):.2f} ms | "
                    f"eff_prefill={res.get('prefill_tok_per_s')} tok/s | decode={res.get('decode_tok_per_s')} tok/s",
                    flush=True,
                )
                if next_user is not None and res.get("status") == 200:
                    messages_mt = list(messages_mt) + [
                        {"role": "assistant", "content": res.get("content", "Understood.")},
                        {"role": "user", "content": next_user},
                    ]

            suite_c_q4: dict[str, dict[str, Any]] = {}
            print("\n=== Suite C: Qwen4 Sampling Profiles ===", flush=True)
            for name, profile_payload in (
                (
                    "qwen4_instruct_nonstream",
                    {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "enable_thinking": False, "stream": False},
                ),
                (
                    "qwen4_instruct_stream",
                    {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "enable_thinking": False, "stream": True},
                ),
                (
                    "qwen4_reasoning_stream",
                    {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "enable_thinking": True, "reasoning_effort": "medium", "stream": True},
                ),
                (
                    "qwen4_greedy_stream",
                    {"temperature": 0.0, "top_p": 1.0, "enable_thinking": False, "stream": True},
                ),
            ):
                payload = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": build_salted_prompt(f"qwen4-samp-{name}", 512)}],
                    "max_tokens": 64,
                    **profile_payload,
                }
                res = send_chat_request(args.host, args.port, payload, timeout_s=600.0)
                suite_c_q4[name] = res
                print(
                    f"  {name:24s} HTTP {res.get('status')} | stream={profile_payload['stream']} | "
                    f"prompt={res.get('prompt_tokens')} cached={res.get('cached_tokens')} comp={res.get('completion_tokens')} | "
                    f"first={res.get('first_chunk_ms')} ms | total={res.get('total_ms'):.2f} ms | "
                    f"decode={res.get('decode_tok_per_s', '-')} tok/s",
                    flush=True,
                )

            suite_d_q4: list[dict[str, Any]] = []
            print("\n=== Suite D: Qwen4 Concurrency & Admission Sweep ===", flush=True)
            for batch_size in (1, 2, 4):
                def _run_one(idx: int, bs: int = batch_size) -> dict[str, Any]:
                    return send_chat_request(
                        args.host,
                        args.port,
                        {
                            "model": model_id,
                            "messages": [{"role": "user", "content": build_salted_prompt(f"qwen4-conc-{bs}-{idx}", 512)}],
                            "temperature": 0.7,
                            "top_p": 0.8,
                            "enable_thinking": False,
                            "max_tokens": 32,
                            "stream": False,
                        },
                        timeout_s=600.0,
                    )

                t0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as pool:
                    results = list(pool.map(_run_one, range(batch_size)))
                wall_ms = (time.perf_counter() - t0) * 1000.0
                s200 = [r for r in results if r.get("status") == 200]
                s429 = [r for r in results if r.get("status") == 429]
                s_other = [r for r in results if r.get("status") not in (200, 429)]
                lats = [float(r["total_ms"]) for r in results]
                tot_prompt = sum(int(r.get("prompt_tokens", 0)) for r in s200)
                tot_comp = sum(int(r.get("completion_tokens", 0)) for r in s200)
                wall_s = max(wall_ms / 1000.0, 1e-6)
                entry = {
                    "batch_size": batch_size,
                    "status_200": len(s200),
                    "status_429": len(s429),
                    "status_other": len(s_other),
                    "wall_ms": round(wall_ms, 2),
                    "agg_prompt_tok_per_s": round(tot_prompt / wall_s, 2),
                    "agg_comp_tok_per_s": round(tot_comp / wall_s, 2),
                    "latency_min_ms": round(min(lats), 2) if lats else 0.0,
                    "latency_p50_ms": percentile(lats, 50),
                    "latency_p95_ms": percentile(lats, 95),
                    "latency_max_ms": round(max(lats), 2) if lats else 0.0,
                }
                suite_d_q4.append(entry)
                print(
                    f"  batch={batch_size} | 200={entry['status_200']} 429={entry['status_429']} other={entry['status_other']} | "
                    f"wall={entry['wall_ms']:.2f} ms | p50={entry['latency_p50_ms']:.2f} ms | "
                    f"comp={entry['agg_comp_tok_per_s']:.2f} tok/s",
                    flush=True,
                )

            proc_peak = get_proc_memory_mib(proc.pid)
            vram_after_bench = get_vram_snapshot()
            report = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "environment": {
                    "git_commit": get_git_commit(),
                    "model_path": str(args.model),
                    "model_id": model_id,
                    "binary_path": str(args.binary),
                    "cpu_model": get_cpu_model(),
                    "backend": args.backend,
                    "kernel_profile": args.kernel_profile,
                    "max_context": args.max_context,
                    "kv_cache_type": args.kv_cache_type,
                    "suite": args.suite,
                    "startup_lines": startup_lines,
                },
                "memory": {
                    "cold_load_ms": cold_load_ms,
                    "proc_after_load": proc_after_load,
                    "proc_peak": proc_peak,
                    "vram_before": vram_before,
                    "vram_after_load": vram_after_load,
                    "vram_after_bench": vram_after_bench,
                },
                "suite_a_context": suite_a_q4,
                "suite_b_prefix_cache": suite_b_q4,
                "suite_c_sampling": suite_c_q4,
                "suite_d_concurrency": suite_d_q4,
            }
            if args.json_out:
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(f"\nWrote JSON report: {args.json_out}", flush=True)
            if args.md_out:
                args.md_out.parent.mkdir(parents=True, exist_ok=True)
                args.md_out.write_text(render_qwen4_markdown(report), encoding="utf-8")
                print(f"Wrote Markdown report: {args.md_out}", flush=True)
            return 0

        # Suite A: Context window & prefill/decode decomposition.
        ctx_cases = [
            ("ctx_32_t1", 32, 1),
            ("ctx_32_t17", 32, 17),
            ("ctx_64_t1", 64, 1),
            ("ctx_64_t9", 64, 9),
            ("ctx_128_t1", 128, 1),
        ]
        if args.suite == "extended":
            ctx_cases.extend([
                ("ctx_256_t1", 256, 1),
                ("ctx_512_t1", 512, 1),
                ("ctx_1024_t1", 1024, 1),
                ("ctx_2048_t1", 2048, 1),
            ])

        suite_a: dict[str, dict[str, Any]] = {}
        print("\n=== Suite A: Context Window & Prefill/Decode Decomposition ===", flush=True)
        for name, target_tok, max_tok in ctx_cases:
            prompt = build_prompt_for_target_tokens(target_tok)
            payload = {
                "model": "qwen3.5-4b",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": max_tok,
                "stream": False,
            }
            res = send_chat_request(args.host, args.port, payload)
            suite_a[name] = res
            print(
                f"  {name:12s} HTTP {res.get('status')} | prompt={res.get('prompt_tokens')} "
                f"comp={res.get('completion_tokens')} | {res.get('total_ms'):.2f} ms | "
                f"finish={res.get('finish_reason')} | {res.get('content', '')[:40]!r}",
                flush=True,
            )

        derived = compute_decomposition(suite_a)
        print("\n  Derived rates:", json.dumps(derived, indent=2), flush=True)

        # Suite B: Official Qwen3.5-4B model-card sampling profiles.
        suite_b: dict[str, dict[str, Any]] = {}
        print("\n=== Suite B: Qwen3.5-4B Model-Card Sampling Profiles ===", flush=True)
        base_prompt = build_prompt_for_target_tokens(32)
        for name, meta in MODEL_CARD_PROFILES.items():
            is_stream = name.endswith("_sse")
            payload = {
                "model": "qwen3.5-4b",
                "messages": [{"role": "user", "content": base_prompt}],
                "temperature": meta["card_temperature"],
                "top_p": meta["card_top_p"],
                "top_k": meta["card_top_k"],
                "presence_penalty": meta["card_presence_penalty"],
                "enable_thinking": meta["card_enable_thinking"],
                "max_tokens": 16,
                "stream": is_stream,
            }
            res = send_chat_request(args.host, args.port, payload)
            suite_b[name] = res
            print(
                f"  {name:22s} HTTP {res.get('status')} | stream={is_stream} | "
                f"comp={res.get('completion_tokens')} | first={res.get('first_chunk_ms')} ms | "
                f"total={res.get('total_ms'):.2f} ms | finish={res.get('finish_reason')}",
                flush=True,
            )

        # Suite C: Batch / concurrency sweep (1, 2, 4).
        suite_c: list[dict[str, Any]] = []
        print("\n=== Suite C: Batch / Concurrency Sweep ===", flush=True)
        for batch_size in (1, 2, 4):
            payload = {
                "model": "qwen3.5-4b",
                "messages": [{"role": "user", "content": base_prompt}],
                "temperature": 0.7,
                "top_p": 0.8,
                "max_tokens": 8,
                "stream": False,
            }
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as pool:
                futs = [pool.submit(send_chat_request, args.host, args.port, payload) for _ in range(batch_size)]
                results = [f.result() for f in futs]
            wall_ms = (time.perf_counter() - t0) * 1000.0
            s200 = [r for r in results if r.get("status") == 200]
            s429 = [r for r in results if r.get("status") == 429]
            s_other = [r for r in results if r.get("status") not in (200, 429)]
            lats = [float(r["total_ms"]) for r in results]
            tot_prompt = sum(int(r.get("prompt_tokens", 0)) for r in s200)
            tot_comp = sum(int(r.get("completion_tokens", 0)) for r in s200)
            wall_s = max(wall_ms / 1000.0, 1e-6)
            entry = {
                "batch_size": batch_size,
                "status_200": len(s200),
                "status_429": len(s429),
                "status_other": len(s_other),
                "wall_ms": round(wall_ms, 2),
                "agg_prompt_tok_per_s": round(tot_prompt / wall_s, 4),
                "agg_comp_tok_per_s": round(tot_comp / wall_s, 4),
                "latency_min_ms": round(min(lats), 2) if lats else 0.0,
                "latency_p50_ms": percentile(lats, 50),
                "latency_p95_ms": percentile(lats, 95),
                "latency_max_ms": round(max(lats), 2) if lats else 0.0,
            }
            suite_c.append(entry)
            print(
                f"  batch={batch_size} | 200={entry['status_200']} 429={entry['status_429']} other={entry['status_other']} | "
                f"wall={entry['wall_ms']:.2f} ms | p50={entry['latency_p50_ms']:.2f} ms | "
                f"comp={entry['agg_comp_tok_per_s']:.3f} tok/s",
                flush=True,
            )

        proc_peak = get_proc_memory_mib(proc.pid)
        vram_after_bench = get_vram_snapshot()
    finally:
        proc.terminate()
        try:
            remaining_out, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            remaining_out, _ = proc.communicate(timeout=5)
        if remaining_out:
            extra = [line.strip() for line in remaining_out.splitlines() if line.strip()]
            if extra:
                startup_lines = extra

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "git_commit": get_git_commit(),
            "model_path": str(args.model),
            "binary_path": str(args.binary),
            "cpu_model": get_cpu_model(),
            "backend": args.backend,
            "kernel_profile": args.kernel_profile,
            "suite": args.suite,
            "startup_lines": startup_lines,
        },
        "memory": {
            "cold_load_ms": cold_load_ms,
            "proc_after_load": proc_after_load,
            "proc_peak": proc_peak,
            "vram_before": vram_before,
            "vram_after_load": vram_after_load,
            "vram_after_bench": vram_after_bench,
        },
        "suite_a_context": suite_a,
        "derived": derived,
        "suite_b_sampling": suite_b,
        "suite_c_concurrency": suite_c,
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report: {args.json_out}", flush=True)

    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(render_markdown(report), encoding="utf-8")
        print(f"Wrote Markdown report: {args.md_out}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
