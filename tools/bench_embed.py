#!/usr/bin/env python3
"""Reproducible, zero-dependency baseline benchmark harness for Herald embeddings.

Mirrors smolServe's embedding benchmarks across three axes:
  1. Model-level sequence-length and batch-packing sweeps (token-ID inputs, base64 output).
  2. End-to-end HTTP `/v1/embeddings` sweeps (batches, float/base64/MRL, concurrency).
  3. Server load time and resident host memory (RSS) tracking.

Uses only the Python standard library. Supports spawning Herald on CPU or OpenCL
(auto-configuring TheRock OpenCL ICD paths when available) or targeting a live server.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BINARY = ROOT / "build" / "herald"
DEFAULT_MODEL = Path("/models/Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf")
DEFAULT_MODEL_ID = "qwen3-embedding-0.6b"
THEROCK_ROCM = Path("/home/jon/therock-build/dev-test/TheRock/build/dist/rocm")

FILLER_WORDS = (
    "The capital of France is Paris. The city sits on the river Seine and has "
    "about two million inhabitants, with many more in the greater metropolitan "
    "area around it. "
).split()

Target = tuple[str, int, str, float]


def parse_int_csv(raw: str) -> list[int]:
    """Parse a comma-separated list of positive integers."""
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def build_server_env(backend: str) -> dict[str, str]:
    """Build the child server environment, configuring OpenCL paths when needed."""
    env = dict(os.environ)
    icd = THEROCK_ROCM / "lib" / "opencl" / "libamdocl64.so"
    if backend == "opencl" and icd.is_file():
        env["OCL_ICD_FILENAMES"] = str(icd)
        lib_prefix = f"{THEROCK_ROCM / 'lib'}:{THEROCK_ROCM / 'lib' / 'opencl'}"
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{lib_prefix}:{existing}" if existing else lib_prefix
        env.setdefault("DEBUG_CLR_DEV_SIGNALS", "1")
    return env


def read_rss_mib(pid: int | None) -> float | None:
    """Read resident set size (VmRSS) in MiB for the given process ID."""
    if pid is None:
        return None
    status_path = Path(f"/proc/{pid}/status")
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def probe_health(host: str, port: int) -> bool:
    """Return True if GET /health returns HTTP 200."""
    conn = http.client.HTTPConnection(host, port, timeout=2.0)
    try:
        conn.request("GET", "/health")
        resp = conn.getresponse()
        resp.read()
        return resp.status == 200
    except OSError:
        return False
    finally:
        conn.close()


def wait_for_health(
    host: str,
    port: int,
    proc: subprocess.Popen[str],
    timeout_s: float,
) -> float:
    """Poll GET /health until HTTP 200 and return elapsed startup seconds."""
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Herald exited early with status {proc.returncode}")
        if probe_health(host, port):
            return time.perf_counter() - t0
        time.sleep(0.05)
    raise RuntimeError(f"Herald failed to become healthy within {timeout_s:.1f} s")


def start_server(args: argparse.Namespace) -> tuple[subprocess.Popen[str], float, float | None]:
    """Launch Herald for the configured model and return process, load time, and RSS."""
    cmd = [
        str(args.binary),
        "--model",
        str(args.model),
        "--model-id",
        args.model_id,
        "--backend",
        args.backend,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--no-log-requests",
    ]
    proc = subprocess.Popen(
        cmd,
        env=build_server_env(args.backend),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        load_s = wait_for_health(args.host, args.port, proc, args.startup_timeout)
    except Exception:
        stop_server(proc)
        raise
    return proc, load_s, read_rss_mib(proc.pid)


def stop_server(proc: subprocess.Popen[str] | None) -> None:
    """Terminate a spawned Herald server cleanly."""
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def verify_model_listed(target: Target) -> None:
    """Ensure the requested model ID is exposed via GET /v1/models."""
    host, port, model_id, _ = target
    conn = http.client.HTTPConnection(host, port, timeout=10.0)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        if resp.status != 200:
            raise RuntimeError(f"GET /v1/models returned HTTP {resp.status}: {body[:200]}")
        ids = [item["id"] for item in json.loads(body).get("data", [])]
        if model_id not in ids:
            raise RuntimeError(f"Model {model_id!r} not in /v1/models: {ids}")
    finally:
        conn.close()


def make_doc(target_tokens: int, idx: int) -> str:
    """Generate deterministic prose matching smolServe's bench_embed_server.py."""
    words = max(1, int(round(max(1, target_tokens - 3) / 1.18)))
    body = " ".join(FILLER_WORDS[(i + idx) % len(FILLER_WORDS)] for i in range(words))
    return f"Doc {idx}: {body}"


def make_token_ids(length: int, seed_offset: int) -> list[int]:
    """Generate deterministic valid Qwen3 token IDs without BPE overhead."""
    return [100 + ((i + seed_offset) % 1000) for i in range(length)]


def post_embeddings(
    target: Target,
    inputs: Any,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send one POST /v1/embeddings request and return timing and payload metrics."""
    host, port, model_id, timeout_s = target
    payload: dict[str, Any] = {"model": model_id, "input": inputs}
    if options:
        payload.update(options)
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    try:
        t0 = time.perf_counter()
        conn.request("POST", "/v1/embeddings", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        dt = time.perf_counter() - t0
    finally:
        conn.close()
    if resp.status != 200:
        raise RuntimeError(f"HTTP {resp.status}: {raw.decode('utf-8', errors='replace')[:300]}")
    js = json.loads(raw.decode("utf-8"))
    return {
        "ms": dt * 1e3,
        "resp_bytes": len(raw),
        "prompt_tokens": js["usage"]["prompt_tokens"],
        "count": len(js["data"]),
    }


def summarise_runs(runs: list[dict[str, Any]]) -> tuple[float, float, float]:
    """Return (avg_ms, min_ms, max_ms) for a sequence of timing records."""
    values = [r["ms"] for r in runs]
    return statistics.mean(values), min(values), max(values)


def run_seq_len_sweep(target: Target, lengths: list[int], iters: int) -> list[dict[str, Any]]:
    """Run single-sequence forward-pass latency sweep over token-ID inputs."""
    rows: list[dict[str, Any]] = []
    opts = {"encoding_format": "base64"}
    for length in lengths:
        toks = [make_token_ids(length, length)]
        runs = [post_embeddings(target, toks, opts) for _ in range(iters)]
        avg_ms, min_ms, max_ms = summarise_runs(runs)
        ms_per_tok = avg_ms / length
        tok_s = length / (avg_ms * 1e-3)
        emb_s = 1.0 / (avg_ms * 1e-3)
        print(
            f"seq_len {length:>5} (b=1): avg {avg_ms:>8.2f} ms (min {min_ms:>8.2f}, max {max_ms:>8.2f}) "
            f"| {ms_per_tok:>6.3f} ms/tok | {tok_s:>7.1f} tok/s | {emb_s:>6.2f} emb/s",
            flush=True,
        )
        rows.append(
            {
                "tokens": length,
                "avg_ms": avg_ms,
                "min_ms": min_ms,
                "max_ms": max_ms,
                "ms_per_tok": ms_per_tok,
                "tok_s": tok_s,
                "emb_s": emb_s,
            }
        )
    return rows


def run_batch_sweep(
    target: Target,
    batches: list[int],
    doc_tokens: int,
    iters: int,
) -> list[dict[str, Any]]:
    """Run micro-batch packing sweep over fixed-length token-ID sequences."""
    rows: list[dict[str, Any]] = []
    opts = {"encoding_format": "base64"}
    for batch in batches:
        toks = [make_token_ids(doc_tokens, i * 17) for i in range(batch)]
        total_toks = batch * doc_tokens
        runs = [post_embeddings(target, toks, opts) for _ in range(iters)]
        avg_ms, min_ms, max_ms = summarise_runs(runs)
        ms_per_emb = avg_ms / batch
        emb_s = batch / (avg_ms * 1e-3)
        tok_s = total_toks / (avg_ms * 1e-3)
        print(
            f"batch {batch:>3} x {doc_tokens}t ({total_toks:>4} tok): avg {avg_ms:>8.2f} ms "
            f"(min {min_ms:>8.2f}, max {max_ms:>8.2f}) | {ms_per_emb:>7.2f} ms/emb "
            f"| {emb_s:>6.2f} emb/s | {tok_s:>7.1f} tok/s",
            flush=True,
        )
        rows.append(
            {
                "batch_size": batch,
                "doc_tokens": doc_tokens,
                "total_tokens": total_toks,
                "avg_ms": avg_ms,
                "min_ms": min_ms,
                "max_ms": max_ms,
                "ms_per_emb": ms_per_emb,
                "emb_s": emb_s,
                "tok_s": tok_s,
            }
        )
    return rows


def emit_json_line(record: dict[str, Any], handle: Any | None) -> None:
    """Print one BENCH_JSON record and optionally append it to a JSONL file."""
    line = json.dumps(record)
    print(f"BENCH_JSON {line}", flush=True)
    if handle is not None:
        handle.write(f"{line}\n")
        handle.flush()


def run_model_suite(
    args: argparse.Namespace,
    target: Target,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Execute model-level sequence-length and batch sweeps."""
    lengths = parse_int_csv(args.lens)
    batches = parse_int_csv(args.model_batches)
    rss_load = meta["rss_mib_after_load"]
    rss_txt = f"{rss_load:.1f} MiB" if rss_load is not None else "n/a"
    print(
        f"== embedding benchmark: backend {args.backend}, model {args.model_id}, "
        f"iters {args.iters} ==\nload: {meta['load_s']:.3f} s, rss_after_load: {rss_txt}",
        flush=True,
    )
    post_embeddings(target, [make_token_ids(args.doc_tokens, 0)], {"encoding_format": "base64"})
    seq_rows = run_seq_len_sweep(target, lengths, args.iters)
    batch_rows = run_batch_sweep(target, batches, args.doc_tokens, args.iters)
    rss_after = read_rss_mib(meta["pid"])
    summary: dict[str, Any] = {
        "date_unix": int(time.time()),
        "kind": "embedding",
        "backend": args.backend,
        "model": str(args.model),
        "model_id": args.model_id,
        "load_s": meta["load_s"],
        "rss_mib_after_load": rss_load,
        "rss_mib_after_bench": rss_after,
        "doc_tokens": args.doc_tokens,
        "iters": args.iters,
        "seq_len_sweep": seq_rows,
        "batch_sweep": batch_rows,
    }
    print(f"BENCH_JSON {json.dumps(summary)}", flush=True)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_http_batch_phase(
    target: Target,
    batches: list[int],
    doc_tokens: int,
    iters: int,
    handle: Any | None,
) -> None:
    """Measure end-to-end HTTP batch scaling with float JSON output."""
    print("-- Phase 1: batch-size sweep (encoding_format=float, c=1) --", flush=True)
    for batch in batches:
        docs = [make_doc(doc_tokens, i) for i in range(batch)]
        runs = [post_embeddings(target, docs, {"encoding_format": "float"}) for _ in range(iters)]
        avg_ms, min_ms, max_ms = summarise_runs(runs)
        prompt_tokens = runs[0]["prompt_tokens"]
        resp_bytes = runs[0]["resp_bytes"]
        emb_s = batch / (avg_ms * 1e-3)
        tok_s = prompt_tokens / (avg_ms * 1e-3)
        print(
            f"  batch={batch:>2} ({prompt_tokens:>4} tok): avg {avg_ms:>8.2f} ms "
            f"(min {min_ms:>8.2f}, max {max_ms:>8.2f}) | {emb_s:>6.2f} emb/s "
            f"| {tok_s:>7.1f} tok/s | {resp_bytes:>7} B",
            flush=True,
        )
        emit_json_line(
            {
                "phase": "http_batch",
                "model": target[2],
                "batch_size": batch,
                "prompt_tokens": prompt_tokens,
                "iters": iters,
                "avg_ms": avg_ms,
                "min_ms": min_ms,
                "max_ms": max_ms,
                "emb_s": emb_s,
                "tok_s": tok_s,
                "resp_bytes": resp_bytes,
            },
            handle,
        )


def run_http_format_phase(
    target: Target,
    doc_tokens: int,
    iters: int,
    handle: Any | None,
) -> None:
    """Measure wire serialisation and MRL truncation overhead at batch 16."""
    fmt_batch = 16
    docs = [make_doc(doc_tokens, 100 + i) for i in range(fmt_batch)]
    print(f"-- Phase 2: format & MRL sweep (batch={fmt_batch}) --", flush=True)
    for fmt, dim in [("float", None), ("base64", None), ("float", 256)]:
        opts: dict[str, Any] = {"encoding_format": fmt}
        if dim is not None:
            opts["dimensions"] = dim
        runs = [post_embeddings(target, docs, opts) for _ in range(iters)]
        avg_ms, min_ms, max_ms = summarise_runs(runs)
        emb_s = fmt_batch / (avg_ms * 1e-3)
        resp_bytes = runs[0]["resp_bytes"]
        dim_label = dim if dim is not None else 1024
        print(
            f"  fmt={fmt:<6} dim={dim_label:<4}: avg {avg_ms:>8.2f} ms "
            f"(min {min_ms:>8.2f}, max {max_ms:>8.2f}) | {emb_s:>6.2f} emb/s | {resp_bytes:>7} B",
            flush=True,
        )
        emit_json_line(
            {
                "phase": "http_format",
                "model": target[2],
                "batch_size": fmt_batch,
                "encoding_format": fmt,
                "dimensions": dim_label,
                "prompt_tokens": runs[0]["prompt_tokens"],
                "iters": iters,
                "avg_ms": avg_ms,
                "min_ms": min_ms,
                "max_ms": max_ms,
                "emb_s": emb_s,
                "resp_bytes": resp_bytes,
            },
            handle,
        )


def run_http_concurrency_phase(
    target: Target,
    sweep: list[int],
    sweep_batch: int,
    doc_tokens: int,
    handle: Any | None,
) -> None:
    """Measure parallel HTTP client concurrency scaling and tail latency."""
    print(f"-- Phase 3: concurrency sweep (batch_per_req={sweep_batch}) --", flush=True)
    for conc in sweep:
        req_docs = [
            [make_doc(doc_tokens, r * sweep_batch + i) for i in range(sweep_batch)]
            for r in range(conc)
        ]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [
                pool.submit(post_embeddings, target, docs, {"encoding_format": "float"})
                for docs in req_docs
            ]
            res = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0
        total_embs = sum(r["count"] for r in res)
        total_toks = sum(r["prompt_tokens"] for r in res)
        avg_ms, min_ms, max_ms = summarise_runs(res)
        agg_emb_s = total_embs / wall_s
        agg_tok_s = total_toks / wall_s
        print(
            f"  c={conc:>2} ({total_embs:>2} emb, {total_toks:>4} tok): wall {wall_s:.3f} s | "
            f"{agg_emb_s:>6.2f} agg emb/s | {agg_tok_s:>7.1f} agg tok/s | "
            f"mean {avg_ms:.1f} ms (max {max_ms:.1f})",
            flush=True,
        )
        emit_json_line(
            {
                "phase": "http_concurrency",
                "model": target[2],
                "concurrency": conc,
                "batch_per_req": sweep_batch,
                "total_embeddings": total_embs,
                "total_tokens": total_toks,
                "wall_s": wall_s,
                "aggregate_emb_s": agg_emb_s,
                "aggregate_tok_s": agg_tok_s,
                "mean_ms": avg_ms,
                "min_ms": min_ms,
                "max_ms": max_ms,
            },
            handle,
        )


def run_http_suite(args: argparse.Namespace, target: Target) -> None:
    """Execute end-to-end HTTP /v1/embeddings benchmark phases."""
    host, port, model_id, _ = target
    print(
        f"== HTTP /v1/embeddings benchmark against {host}:{port} "
        f"(model={model_id}, iters={args.iters}) ==",
        flush=True,
    )
    post_embeddings(target, [make_doc(args.doc_tokens, 0)])
    handle = None
    try:
        if args.out_jsonl:
            args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            handle = args.out_jsonl.open("w", encoding="utf-8")
        batches = parse_int_csv(args.http_batches)
        sweep = parse_int_csv(args.sweep)
        run_http_batch_phase(target, batches, args.doc_tokens, args.iters, handle)
        run_http_format_phase(target, args.doc_tokens, args.iters, handle)
        run_http_concurrency_phase(target, sweep, args.sweep_batch, args.doc_tokens, handle)
    finally:
        if handle is not None:
            handle.close()


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("model", "http", "all"), default="all")
    ap.add_argument("--addr", help="Connect to an already-running server (host:port)")
    ap.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--backend", choices=("cpu", "opencl"), default="cpu")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18195)
    ap.add_argument("--doc-tokens", type=int, default=64)
    ap.add_argument("--lens", default="16,32,64,128,256,512,1024,2048")
    ap.add_argument("--model-batches", default="1,2,4,8,16,32,64")
    ap.add_argument("--http-batches", default="1,4,16,32")
    ap.add_argument("--sweep", default="1,2,4,8")
    ap.add_argument("--sweep-batch", type=int, default=4)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--startup-timeout", type=float, default=120.0)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-jsonl", type=Path)
    return ap


def main() -> int:
    """Entry point for running Herald embedding baseline benchmarks."""
    args = build_parser().parse_args()
    args.iters = max(1, args.iters)
    proc: subprocess.Popen[str] | None = None
    meta: dict[str, Any] = {"pid": None, "load_s": 0.0, "rss_mib_after_load": None}
    if args.addr:
        host, _, port_s = args.addr.partition(":")
        args.host = host
        args.port = int(port_s or 8080)
    else:
        proc, load_s, rss_mib = start_server(args)
        meta = {"pid": proc.pid, "load_s": load_s, "rss_mib_after_load": rss_mib}
    target: Target = (args.host, args.port, args.model_id, args.timeout)
    try:
        verify_model_listed(target)
        if args.mode in ("model", "all"):
            run_model_suite(args, target, meta)
        if args.mode in ("http", "all"):
            run_http_suite(args, target)
    finally:
        stop_server(proc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
