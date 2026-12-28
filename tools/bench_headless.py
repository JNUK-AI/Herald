#!/usr/bin/env python3
"""Prepare or manually run Jon's Qwen4 benchmark on a headless Linux host."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path("/home/jon/Scripts/run_herald_qwen4.sh")
SCRIPT_HASH = "f8c15476921e12d4779f9155714d30c74617740526c52bba64de4a2f8a7a58d8"
BINARY = ROOT / "build/herald"
MODEL = "Qwen4-35B-A3B-UD-Q4_K_M"
CARDS = {"0000:06:00.0": "e6f91b6d9af4b7b9", "0000:2d:00.0": "113275de47a749b0"}
DRM = Path("/sys/class/drm")
HOST = "127.0.0.1"
PORT = 19873
URL = f"http://{HOST}:{PORT}"
LONG = (2, 3, 4)
PREFILL_INDEX = 7
PREFILL_TOKENS = 128 * 1024


def require(condition: bool, reason: str) -> None:
    """Fail closed even when Python assertions are disabled."""
    if not condition:
        raise RuntimeError(reason)


def desktop_guard() -> None:
    """Reject active compositors and graphical sessions even on a disconnected monitor."""
    names = subprocess.check_output(["/usr/bin/ps", "-e", "-o", "comm="], text=True, timeout=3)
    blocked = re.findall(r"^(?:kwin\S*|Xorg|Xwayland|gnome-shell|sway|weston)$", names, re.M)
    require(not blocked, f"Active desktop process {blocked}")
    require(Path("/proc/1/comm").read_text().strip() == "systemd", "Host process view required")
    sessions = list(Path("/run/systemd/sessions").iterdir())
    require(bool(sessions), "Cannot verify login sessions")
    for session in sessions:
        kind = re.search(r"^TYPE=(\S+)$", session.read_text(), re.M)
        require(bool(kind) and kind[1] in {"tty", "unspecified"}, "Graphical or unknown login session")


def graphics_cards() -> dict[str, Path]:
    """Resolve both physical cards afresh and reject any missing or unexpected device."""
    cards = {p.name: p for p in DRM.iterdir() if re.fullmatch(r"card\d+", p.name)}
    devices = {(p / "device").resolve(strict=True).name: p for p in cards.values()}
    require(len(cards) == 2 and devices.keys() == CARDS.keys(), "Unexpected PCI inventory")
    return devices


def card_sample(address: str, card: Path, initial: bool) -> dict:
    """Read passive driver telemetry without opening either device."""
    dev = card / "device"
    require((dev / "unique_id").read_text().strip() == CARDS[address], "Device identity changed")
    control = dev / "power_dpm_force_performance_level"
    require(control.is_file() and not os.access(control, os.W_OK), "Launcher could change GPU clocks")
    outputs = list(card.parent.glob(f"{card.name}-*"))
    require(any("-Writeback-" not in p.name for p in outputs), "No connector telemetry")
    for output in outputs:
        require((output / "enabled").read_text().strip() == "disabled", f"Active output {output.name}")
    total = int((dev / "mem_info_vram_total").read_text())
    used = int((dev / "mem_info_vram_used").read_text())
    free = total - used
    require(0 <= used <= total and free >= (14336 if initial else 1280) * 2**20, f"Low VRAM on {address}")
    if initial:
        require(0 <= int((dev / "gpu_busy_percent").read_text()) <= 10, f"Busy GPU {address}")
    temperatures = read_temperatures(dev)
    return {"free_bytes": free, **temperatures}


def read_temperatures(dev: Path) -> dict:
    """Require the expected edge, junction and memory sensors."""
    readings = {}
    for label in dev.glob("hwmon/hwmon*/temp*_label"):
        sensor = label.read_text().strip()
        value = int(label.with_name(label.name.replace("_label", "_input")).read_text())
        readings[sensor] = value / 1000
    for sensor, limit in (("edge", 85), ("junction", 95), ("mem", 90)):
        require(0 < readings.get(sensor, 0) < limit, f"Unsafe or missing {sensor} temperature")
    return readings


def check_host(initial: bool = False) -> dict:
    """Check host resources before launch and repeatedly during the run."""
    desktop_guard()
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024
    require(available >= (30 if initial else 8) * 2**30, "Insufficient available host memory")
    cards = {addr: card_sample(addr, card, initial) for addr, card in graphics_cards().items()}
    return {"time": time.time(), "ram_bytes": available, "cards": cards}


def preflight() -> None:
    """Check the reviewed launcher, port and hardware without starting the script."""
    check_host(True)
    require(os.geteuid() != 0, "Run as an unprivileged user")
    require(hashlib.sha256(SCRIPT.read_bytes()).hexdigest() == SCRIPT_HASH, "Launcher changed")
    require(os.access(BINARY, os.X_OK), "Missing Herald executable")
    require(Path("/home/jon/therock-build/dev-test/TheRock/build/dist/rocm/lib/opencl/libamdocl64.so").is_file(),
            "Missing original OpenCL runtime")
    with socket.socket() as probe:
        probe.bind((HOST, PORT))


def launch_environment() -> dict[str, str]:
    """Preserve script defaults without importing shell overrides or desktop credentials."""
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(Path.home()),
        "HOST": HOST,
        "PORT": str(PORT),
        "HERALD_BIN": str(BINARY),
        "ROCR_VISIBLE_DEVICES": ",".join(f"GPU-{uid}" for uid in CARDS.values()),
    }


def placement(log: str) -> str:
    """Require two active gfx1200 devices and no expert spill before sending prompts."""
    devices = re.findall(r"Using backend\[\d\]: .*?profile=amd/gfx1200, pci=([^, ]+)", log)
    require(len(devices) == 2 and set(devices) == set(CARDS), "Wrong backend or PCI pair")
    loaded = next(line for line in log.splitlines() if line.startswith("Loaded Qwen4Exp"))
    for field in ("40 trunk layers, gpus=2,", "kv_cache=q4_0,", "prefix_cache=4xf16,", "MTP=disabled"):
        require(field in loaded, f"Missing model setting {field}")
    plan = next(line for line in log.splitlines() if line.startswith("Qwen4Exp placement "))
    for field in ("device_moe_layers=40/40", "pinned_moe_layers=0", "max_context=131074", "ubatch_limit=1024"):
        require(field in plan.split(), f"Missing placement setting {field}")
    for index in (0, 1):
        require(bool(re.search(rf"device\[{index}\]=[1-9]\d* (layers|shards)", plan)), "Idle device")
    return loaded + "\n" + plan


def request(index: int, previous: list) -> dict:
    """Preserve the smoke test and seven reference prompts before the full prefill."""
    sentence = "The red fox crossed a river and walked along the forest path under the trees. "
    if index == PREFILL_INDEX:
        # The Qwen4 template and fixed text contribute 39 tokens. Add 8189 × 16 + 9.
        body = sentence * 8189 + "The red fox crossed a river and walked along "
    else:
        body = sentence * (0, 8, 130, 330, 330, 330, 0, 0)[index + 1]
    text = f"Test {index}. " + body + "Write a detailed 500 word essay about forests."
    messages = [{"role": "user", "content": text}]
    if index == 5:
        messages = previous + [{"role": "user", "content": "List three important points in detail."}]
    limit = {-1: 4, 0: 16, PREFILL_INDEX: 1}.get(index, 96)
    payload = dict(model=MODEL, messages=messages, temperature=0.0, max_tokens=limit, stream=False)
    if index == 6:
        payload.update(temperature=0.7, top_p=0.95, seed=42)
    return payload


def post(payload: dict, timeout: int = 180) -> list:
    """Send one bounded loopback request without proxies or redirects."""
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        require(response.status == 200, f"HTTP status {response.status}")
        choices = json.loads(response.read(1048576))["choices"]
        require(len(choices) == 1 and isinstance(choices[0]["message"]["content"], str), "Malformed response")
        return choices
    finally:
        conn.close()


def telemetry(log: str) -> list[dict]:
    """Read complete request log records only."""
    rows = []
    for line in log.splitlines(keepends=True):
        if line.startswith('{"ts"') and line.endswith("\n"):
            row = json.loads(line)
            if row["method"] == "POST":
                rows.append(row)
    return rows


def full_prefill(row: dict, digest: str) -> dict:
    """Reject truncation, prefix reuse and invalid timing on the extra request."""
    require(row["prompt_tokens"] == PREFILL_TOKENS and row["cached_tokens"] == 0, "Expected cold 128k prefill")
    require(row["completion_tokens"] == 1, "Expected one completion token after 128k prefill")
    for key in ("prefill_ms", "prefill_tokens_per_sec"):
        value = row[key]
        require(isinstance(value, (float, int)) and math.isfinite(value) and value > 0, "Invalid 128k timing")
    return {"prompt_tokens": PREFILL_TOKENS, "prefill_ms": row["prefill_ms"],
            "prefill_tokens_per_sec": row["prefill_tokens_per_sec"], "choice_sha256": digest}


def report(rows: list[dict], hashes: list[str]) -> dict:
    """Separate the smoke test and cached follow-up from the cold median."""
    require(len(rows) == PREFILL_INDEX + 2 and len(hashes) == PREFILL_INDEX + 1, "Incomplete request sequence")
    require(all(row["status"] == 200 for row in rows), "Failed request")
    cold = [rows[i + 1] for i in LONG]
    for row in cold:
        require(row["prompt_tokens"] == 5319 and row["cached_tokens"] == 0, "Unexpected prompt or cache hit")
        require(row["completion_tokens"] == 96, "Short completion")
    require(0 < rows[6]["cached_tokens"] < rows[6]["prompt_tokens"], "No prefix reuse")
    rates = {}
    for stage in ("prefill", "decode"):
        values = [row[f"{stage}_tokens_per_sec"] for row in cold]
        require(all(math.isfinite(v) and v > 0 for v in values), "Invalid timing")
        rates[stage] = statistics.median(values)
    gap = 1000 / rates["decode"] - 1000 / 60
    return {"median_tokens_per_s": rates, "gap_ms_per_token": gap, "requests": rows,
            "choice_sha256": hashes[:-1], "prefill_128k": full_prefill(rows[-1], hashes[-1])}


def driver_guard(start: int) -> None:
    """Check kernel messages since this run started, without resetting either device."""
    cmd = ["/usr/bin/journalctl", "-k", "--no-pager", "-q"]
    latest = subprocess.check_output(cmd + ["-n", "1"], timeout=4)
    require(bool(latest.strip()), "Cannot verify kernel log access")
    log = subprocess.check_output(cmd + ["--since", f"@{start}"], timeout=4)
    require(not re.search(rb"amdgpu.*(fault|reset|timeout|wedged|hang)", log, re.I), "AMD driver fault")


def ready(proc: subprocess.Popen, log: Path) -> str:
    """Wait for the owned server's listener and check its placement."""
    end = time.monotonic() + 1200
    while time.monotonic() < end:
        require(proc.poll() is None, "Launcher exited during startup")
        text = log.read_text(errors="replace")
        if f"Herald listening on {URL}/v1/chat/completions\n" in text:
            return placement(text)
        time.sleep(0.5)
    raise TimeoutError("Server startup timed out")


def measure(proc: subprocess.Popen, log: Path, start: int) -> dict:
    """Run one request at a time and reject partial or misattributed results."""
    plan = ready(proc, log)
    previous = []
    hashes = []
    for index in range(-1, PREFILL_INDEX + 1):
        driver_guard(start)
        cards = check_host()["cards"]
        require(all(c["free_bytes"] >= 2**31 for c in cards.values()), "Insufficient request headroom")
        require(proc.poll() is None, "Herald exited before request")
        payload = request(index, previous)
        choices = post(payload, 900) if index == PREFILL_INDEX else post(payload)
        previous = payload["messages"] + [{"role": "assistant", "content": choices[0]["message"]["content"]}]
        if index >= 0:
            hashes.append(hashlib.sha256(str(choices).encode()).hexdigest())
        print(f"Completed request {index + 2}/{PREFILL_INDEX + 2}", flush=True)
    driver_guard(start)
    return {"placement": plan, **report(telemetry(log.read_text(errors="replace")), hashes)}


def shutdown(proc: subprocess.Popen) -> None:
    """Stop only the session created for this invocation, including script warm-up."""
    for sig, delay in ((signal.SIGINT, 20), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=delay)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue
    raise TimeoutError("Benchmark process did not exit")


def watch(proc: subprocess.Popen, directory: Path, start: int) -> dict:
    """Keep monitoring on the main thread while HTTP calls block."""
    results = []
    errors = []

    def worker() -> None:
        try:
            results.append(measure(proc, directory / "server.log", start))
        except Exception as error:
            errors.append(error)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    deadline = time.monotonic() + 2700
    next_check = time.monotonic() + 5
    with (directory / "health.jsonl").open("x", buffering=1) as stream:
        while thread.is_alive():
            require(time.monotonic() < deadline, "Benchmark time limit reached")
            require(proc.poll() is None, "Herald exited during benchmark")
            print(json.dumps(check_host()), file=stream)
            if time.monotonic() >= next_check:
                driver_guard(start)
                next_check = time.monotonic() + 5
            thread.join(timeout=0.5)
    if errors:
        raise errors[0]
    require(len(results) == 1, "Missing benchmark result")
    return results[0]


def run() -> None:
    """Launch the original script once after a second preflight and retain private logs."""
    start = int(time.time())
    driver_guard(start)
    directory = Path(tempfile.mkdtemp(prefix="headless-", dir=ROOT / "build"))
    print(f"Output directory {directory}", flush=True)
    digest = hashlib.sha256(BINARY.read_bytes()).hexdigest()
    with (directory / "server.log").open("xb") as log:
        preflight()
        proc = subprocess.Popen(
            ["/usr/bin/bash", str(SCRIPT)], cwd=ROOT, env=launch_environment(),
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            result = watch(proc, directory, start)
        finally:
            shutdown(proc)
    require(proc.returncode == 0, f"Herald exit status {proc.returncode}")
    driver_guard(start)
    result.update(binary_sha256=digest, script_sha256=SCRIPT_HASH)
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["placement"])
    print("Median tokens/s", result["median_tokens_per_s"])
    print("128k prefill tokens/s", result["prefill_128k"]["prefill_tokens_per_sec"])
    print("Gap to 60 tokens/s in ms/token", round(result["gap_ms_per_token"], 3))


def interrupted(signum: int, _frame: object) -> None:
    """Use normal cleanup if the terminal closes or the caller requests shutdown."""
    raise InterruptedError(f"Received signal {signum}")


def main() -> int:
    """Default to a read-only preflight. Never wait for a desktop logout."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", action="store_true", help="Start the original script once if safe")
    args = parser.parse_args()
    try:
        preflight()
        if args.run:
            for sig in (signal.SIGHUP, signal.SIGTERM):
                signal.signal(sig, interrupted)
            run()
        else:
            driver_guard(int(time.time()))
            print("Headless preflight passed. No workload started.")
    except (Exception, KeyboardInterrupt) as error:
        print(f"Benchmark blocked or stopped. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
