"""CPU-only checks for the dual-card launcher. No real server or device is opened."""

import json
import signal
import sys
from unittest.mock import Mock

import pytest

from tools import bench_headless as bench

STARTUP = """Using backend[0]: opencl (gfx1200, profile=amd/gfx1200, pci=0000:06:00.0, pcie_bw=3)
Using backend[1]: opencl (gfx1200, profile=amd/gfx1200, pci=0000:2d:00.0, pcie_bw=31)
Loaded Qwen4Exp GGUF v3 model (40 trunk layers, gpus=2, split=pp, kv_cache=q4_0, prefix_cache=4xf16, MTP=disabled)
Qwen4Exp placement device_moe_layers=40/40 pinned_moe_layers=0 max_context=131074 ubatch_limit=1024 device[0]=18 layers device[1]=22 layers
Herald listening on http://127.0.0.1:19873/v1/chat/completions
"""


@pytest.fixture(autouse=True)
def no_process(monkeypatch):
    monkeypatch.setattr(bench.subprocess, "Popen", Mock(side_effect=AssertionError("unexpected process")))
    monkeypatch.setattr(bench.os, "killpg", Mock(side_effect=AssertionError("unexpected signal")))
    monkeypatch.setattr(bench.http.client, "HTTPConnection", Mock(side_effect=AssertionError("unexpected HTTP")))


@pytest.mark.parametrize("name", ["kwin_wayland", "kwin_x11", "Xwayland", "Xorg"])
def test_desktop_refuses_even_explicit_launch(monkeypatch, name, capsys):
    monkeypatch.setattr(sys, "argv", ["bench_headless.py", "--run"])
    monkeypatch.setattr(bench.subprocess, "check_output", lambda *a, **kw: name + "\n")
    assert bench.main() == 1
    assert name in capsys.readouterr().err
    bench.subprocess.Popen.assert_not_called()


def test_default_never_launches(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["bench_headless.py"])
    monkeypatch.setattr(bench, "preflight", lambda: None)
    monkeypatch.setattr(bench, "driver_guard", lambda _: None)
    assert bench.main() == 0
    bench.subprocess.Popen.assert_not_called()


@pytest.fixture
def card(tmp_path, monkeypatch):
    dev = tmp_path / "card1/device"
    sensor = dev / "hwmon/hwmon0"
    sensor.mkdir(parents=True)
    port = tmp_path / "card1-HDMI-A-1"
    port.mkdir()
    (port / "enabled").write_text("disabled")
    (dev / "unique_id").write_text(bench.CARDS["0000:06:00.0"])
    (dev / "power_dpm_force_performance_level").write_text("auto")
    (dev / "mem_info_vram_total").write_text(str(16 * 2**30))
    (dev / "mem_info_vram_used").write_text("0")
    (dev / "gpu_busy_percent").write_text("1")
    for index, name in enumerate(("edge", "junction", "mem"), 1):
        (sensor / f"temp{index}_label").write_text(name)
        (sensor / f"temp{index}_input").write_text("30000")
    monkeypatch.setattr(bench.os, "access", lambda *_: False)
    return dev.parent


@pytest.mark.parametrize(("path", "value"), [
    ("../card1-HDMI-A-1/enabled", "enabled"),
    ("device/unique_id", "other"),
    ("device/mem_info_vram_used", str(15 * 2**30)),
    ("device/gpu_busy_percent", "95"),
    ("device/hwmon/hwmon0/temp1_input", "86000"),
    ("device/hwmon/hwmon0/temp2_input", "96000"),
    ("device/hwmon/hwmon0/temp3_input", "0"),
])
def test_card_guard(card, path, value):
    assert bench.card_sample("0000:06:00.0", card, True)["free_bytes"] == 16 * 2**30
    (card / path).write_text(value)
    with pytest.raises(RuntimeError):
        bench.card_sample("0000:06:00.0", card, True)


def test_refuse_clock_changes(card, monkeypatch):
    monkeypatch.setattr(bench.os, "access", lambda *_: True)
    with pytest.raises(RuntimeError, match="clocks"):
        bench.card_sample("0000:06:00.0", card, True)


@pytest.mark.parametrize(("old", "new"), [
    ("2d:00.0", "06:00.0"), ("40/40", "39/40"), ("pinned_moe_layers=0", "pinned_moe_layers=1"),
    ("22 layers", "0 layers"), ("4xf16", "0xf16"), ("131074", "8192"), ("gpus=2", "gpus=1"),
])
def test_bad_placement_blocks_requests(old, new):
    with pytest.raises(RuntimeError):
        bench.placement(STARTUP.replace(old, new))


def test_driver_reset(monkeypatch):
    monkeypatch.setattr(bench.subprocess, "check_output", Mock(side_effect=[b"kernel", b"amdgpu GPU reset"]))
    with pytest.raises(RuntimeError, match="driver fault"):
        bench.driver_guard(1)


@pytest.fixture
def simulated(tmp_path, monkeypatch):
    workers = []
    thread_type = bench.threading.Thread

    def capture_worker(**options):
        worker = thread_type(**options)
        workers.append(worker)
        return worker

    monkeypatch.setattr(bench.threading, "Thread", capture_worker)
    proc = Mock(pid=98765, returncode=0)
    proc.poll.return_value = None
    monkeypatch.setattr(bench, "preflight", Mock())
    monkeypatch.setattr(bench, "driver_guard", Mock())
    monkeypatch.setattr(bench, "check_host", Mock(return_value={"cards": {"a": {"free_bytes": 3 * 2**30}}}))
    monkeypatch.setattr(bench, "BINARY", tmp_path / "herald")
    bench.BINARY.write_bytes(b"dummy")
    monkeypatch.setattr(bench.tempfile, "mkdtemp", lambda **kw: str(tmp_path))
    monkeypatch.setattr(bench.os, "killpg", Mock())

    def launch(command, **options):
        assert command == ["/usr/bin/bash", "/home/jon/Scripts/run_herald_qwen4.sh"]
        assert options["start_new_session"]
        assert options["env"]["HOST"] == "127.0.0.1"
        assert "SPLIT_MODE" not in options["env"]
        assert "DISPLAY" not in options["env"]
        options["stdout"].write(STARTUP.encode())
        options["stdout"].flush()
        return proc

    monkeypatch.setattr(bench.subprocess, "Popen", launch)
    yield proc
    # A guard can interrupt the monitor before the simulated HTTP worker exits.
    # Keep this test's process and network mocks in place until the worker stops.
    for worker in workers:
        worker.join(timeout=5)
        assert not worker.is_alive()


def test_interlock_during_load(simulated, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "check_host", Mock(side_effect=RuntimeError("display active")))
    with pytest.raises(RuntimeError, match="display active"):
        bench.run()
    bench.os.killpg.assert_called_once_with(simulated.pid, signal.SIGINT)
    assert not (tmp_path / "result.json").exists()


def test_simulated_benchmark(simulated, tmp_path, monkeypatch):
    calls = []

    def respond(method, path, data, headers):
        assert (method, path) == ("POST", "/v1/chat/completions")
        payload = json.loads(data)
        i = len(calls)
        calls.append(payload)
        row = dict(ts=i, status=200, method=method, completion_tokens=payload["max_tokens"],
                   prompt_tokens=[39, 167, 2119, 5319, 5319, 5319, 5434, 39, 131072][i],
                   cached_tokens=5414 if i == 6 else 0, prefill_ms=131072,
                   prefill_tokens_per_sec=1000 if i == 8 else 1560,
                   decode_tokens_per_sec=[1, 1, 1, 48, 46, 47, 1, 1, 0][i])
        with (tmp_path / "server.log").open("a") as stream:
            print(json.dumps(row), file=stream)

    conn = Mock()
    conn.request.side_effect = respond
    conn.getresponse.return_value.status = 200
    conn.getresponse.return_value.read.return_value = b'{"choices":[{"message":{"content":"answer"}}]}'
    monkeypatch.setattr(bench.http.client, "HTTPConnection", Mock(return_value=conn))
    bench.run()
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["median_tokens_per_s"] == {"decode": 47, "prefill": 1560}
    assert result["gap_ms_per_token"] == pytest.approx(1000 / 47 - 1000 / 60)
    assert len(result["choice_sha256"]) == 7
    assert calls[0]["max_tokens"] == 4
    assert calls[6]["messages"][1]["content"] == "answer"
    assert calls[7]["seed"] == 42
    assert calls[8]["max_tokens"] == 1
    assert len(calls[8]["messages"]) == 1
    assert len(calls[8]["messages"][0]["content"]) == 638841
    assert result["prefill_128k"]["prefill_tokens_per_sec"] == 1000
    assert result["prefill_128k"]["prefill_ms"] == 131072
    assert len(result["prefill_128k"]["choice_sha256"]) == 64
    assert [call.kwargs["timeout"] for call in bench.http.client.HTTPConnection.call_args_list] == [180] * 8 + [900]
    bench.os.killpg.assert_called_once_with(simulated.pid, signal.SIGINT)
    rows = result["requests"]
    rows[4]["cached_tokens"] = 1
    with pytest.raises(RuntimeError):
        bench.report(rows, result["choice_sha256"] + [result["prefill_128k"]["choice_sha256"]])


@pytest.mark.parametrize("field,value", [
    ("prompt_tokens", 131071), ("prompt_tokens", 131073), ("cached_tokens", 1),
    ("completion_tokens", 0), ("prefill_ms", None), ("prefill_tokens_per_sec", float("nan")),
])
def test_reject_invalid_full_prefill(field, value):
    row = dict(prompt_tokens=131072, cached_tokens=0, completion_tokens=1,
               prefill_ms=131072, prefill_tokens_per_sec=1000)
    row[field] = value
    with pytest.raises(RuntimeError, match="128k"):
        bench.full_prefill(row, "digest")


def test_host_memory_low(monkeypatch):
    monkeypatch.setattr(bench, "desktop_guard", Mock())
    monkeypatch.setattr(bench.Path, "read_text", lambda self: "MemAvailable: 1024 kB")
    with pytest.raises(RuntimeError, match="host memory"):
        bench.check_host(initial=True)


def test_refuse_missing_sensor(card):
    (card / "device/hwmon/hwmon0/temp2_label").unlink()
    with pytest.raises(RuntimeError, match="junction"):
        bench.card_sample("0000:06:00.0", card, False)


def test_fault_before_first_prompt(simulated, tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "driver_guard", Mock(side_effect=[None, RuntimeError("driver fault")]))
    with pytest.raises(RuntimeError, match="driver fault"):
        bench.run()
    bench.http.client.HTTPConnection.assert_not_called()
    bench.os.killpg.assert_called_once_with(simulated.pid, signal.SIGINT)
    assert not (tmp_path / "result.json").exists()


def test_runtime_stop_during_request(simulated, tmp_path, monkeypatch):
    started = bench.threading.Event()
    ended = bench.threading.Event()

    def stalled(_payload):
        started.set()
        ended.wait(3)
        raise RuntimeError("Connection closed")

    def check():
        if bench.threading.current_thread() is bench.threading.main_thread():
            assert started.wait(2)
            raise RuntimeError("KWin started")
        return {"cards": {"a": {"free_bytes": 3 * 2**30}}}

    monkeypatch.setattr(bench, "post", stalled)
    monkeypatch.setattr(bench, "check_host", check)
    bench.os.killpg.side_effect = lambda *_: ended.set()
    with pytest.raises(RuntimeError, match="KWin started"):
        bench.run()
    bench.os.killpg.assert_called_once_with(simulated.pid, signal.SIGINT)
    assert not (tmp_path / "result.json").exists()
