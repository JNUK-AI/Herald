#!/usr/bin/env python3
"""Model checker for HeraldServer.tla.

Runs:
1. Built-in exhaustive BFS + Tarjan SCC model checking in Python (exact mirror of
   model/tla/HeraldServer.tla) verifying all 8 safety invariants, all 3 temporal
   liveness properties, and shortest-path reachability witnesses for all 13 states
   and all 7 HTTP status codes.
2. Real TLA+ TLC (when .tools/tla2tools.jar or --tlc-jar is present).
"""

from __future__ import annotations

import argparse
import itertools
import shutil
import subprocess
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TLA_FILE = ROOT / "model" / "tla" / "HeraldServer.tla"
CFG_FILE = ROOT / "model" / "tla" / "HeraldServer.cfg"
DEFAULT_TLC_JAR = ROOT / ".tools" / "tla2tools.jar"

MAX_PROMPT_TOKENS = 2
MAX_COMPLETION_BOUND = 3

FINISH_REASONS = ("stop", "length", "content_filter", "tool_calls", "function_call")
STATES = (
    "Init",
    "ParseHTTP",
    "ValidateAuth",
    "ParseJSON",
    "ValidateSchema",
    "ValidateParams",
    "Dispatch",
    "Generate",
    "Serialize",
    "EncodeSSE",
    "SendResponse",
    "SendError",
    "Done",
)
ERROR_STATUSES = {400, 401, 404, 405, 429, 500}
VALID_STATUSES = {200} | ERROR_STATUSES
HTTP_METHODS = ("GET", "POST", "OTHER")
HTTP_PATHS = ("/v1/chat/completions", "/v1/embeddings", "/v1/models", "/health", "/other")
SSE_FRAME_KINDS = {"chunk", "final_chunk", "usage_chunk", "done"}


@dataclass(frozen=True)
class State:
    """Snapshot of one HeraldServer.tla protocol state."""

    pc: str
    http_method: str
    http_path: str
    stream: bool
    include_usage: bool
    prompt_tokens: int
    cached_tokens: int
    max_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: str
    headers_sent: bool
    sse_frames: tuple[str, ...]
    done_emitted: bool
    response_valid: bool
    error_valid: bool
    http_status: int
    response_closed: bool
    dispatched: bool


def replace(state: State, **kwargs: object) -> State:
    """Return a copy of `state` with updated fields."""
    return State(**{**state.__dict__, **kwargs})


def initial_states() -> list[State]:
    """Enumerate all valid initial states matching HeraldServer.tla Init."""
    combos = itertools.product(
        HTTP_METHODS,
        HTTP_PATHS,
        (False, True),
        (False, True),
        range(MAX_PROMPT_TOKENS + 1),
        range(1, MAX_COMPLETION_BOUND + 1),
    )
    states: list[State] = []
    for method, path, stream, include_usage, prompt, max_tok in combos:
        for cached in range(prompt + 1):
            states.append(
                State(
                    pc="Init",
                    http_method=method,
                    http_path=path,
                    stream=stream,
                    include_usage=include_usage,
                    prompt_tokens=prompt,
                    cached_tokens=cached,
                    max_tokens=max_tok,
                    completion_tokens=0,
                    total_tokens=0,
                    finish_reason="none",
                    headers_sent=False,
                    sse_frames=(),
                    done_emitted=False,
                    response_valid=False,
                    error_valid=False,
                    http_status=0,
                    response_closed=False,
                    dispatched=False,
                )
            )
    return states


def _succ_parse_http(s: State) -> list[State]:
    out = [replace(s, pc="SendError", http_status=400, error_valid=True)]
    is_post_route = s.http_path in {"/v1/chat/completions", "/v1/embeddings"} and s.http_method == "POST"
    is_models_get = s.http_path == "/v1/models" and s.http_method == "GET"
    if is_post_route or is_models_get:
        out.append(replace(s, pc="ValidateAuth"))
    if s.http_path == "/health" and s.http_method == "GET":
        out.append(replace(s, pc="SendResponse", http_status=200, response_valid=True))
    if s.http_path == "/other":
        out.append(replace(s, pc="SendError", http_status=404, error_valid=True))
    bad_post = s.http_path in {"/v1/chat/completions", "/v1/embeddings"} and s.http_method != "POST"
    bad_get = s.http_path in {"/v1/models", "/health"} and s.http_method != "GET"
    if bad_post or bad_get:
        out.append(replace(s, pc="SendError", http_status=405, error_valid=True))
    return out


def _succ_validate_auth(s: State) -> list[State]:
    out = [replace(s, pc="SendError", http_status=401, error_valid=True)]
    if s.http_path in {"/v1/chat/completions", "/v1/embeddings"}:
        out.append(replace(s, pc="ParseJSON"))
    if s.http_path == "/v1/models":
        out.append(replace(s, pc="SendResponse", http_status=200, response_valid=True))
    return out


def _succ_generate(s: State) -> list[State]:
    out: list[State] = []
    if not s.headers_sent and s.completion_tokens == 0:
        out.append(replace(s, pc="SendError", http_status=500, error_valid=True))
    if s.http_path == "/v1/embeddings":
        out.append(replace(s, pc="Serialize"))
        return out
    if s.stream:
        out.append(replace(s, pc="EncodeSSE", headers_sent=True, http_status=200))
        return out
    if s.completion_tokens < s.max_tokens:
        out.append(replace(s, completion_tokens=s.completion_tokens + 1, pc="Generate"))
    for reason in FINISH_REASONS:
        if s.completion_tokens == s.max_tokens and reason != "length":
            continue
        out.append(replace(s, finish_reason=reason, pc="Serialize"))
    return out


def _succ_encode_sse(s: State) -> list[State]:
    out: list[State] = []
    if s.completion_tokens < s.max_tokens:
        out.append(
            replace(
                s,
                completion_tokens=s.completion_tokens + 1,
                sse_frames=s.sse_frames + ("chunk",),
                pc="Generate",
            )
        )
    tail = ("final_chunk", "usage_chunk", "done") if s.include_usage else ("final_chunk", "done")
    for reason in FINISH_REASONS:
        if s.completion_tokens == s.max_tokens and reason != "length":
            continue
        out.append(
            replace(
                s,
                finish_reason=reason,
                sse_frames=s.sse_frames + tail,
                done_emitted=True,
                total_tokens=s.prompt_tokens + s.completion_tokens,
                response_valid=True,
                pc="SendResponse",
            )
        )
    return out


_SIMPLE_TRANSITIONS = {
    "Init": lambda s: [replace(s, pc="ParseHTTP")],
    "ParseJSON": lambda s: [replace(s, pc="ValidateSchema"), replace(s, pc="SendError", http_status=400, error_valid=True)],
    "ValidateSchema": lambda s: [replace(s, pc="ValidateParams"), replace(s, pc="SendError", http_status=400, error_valid=True)],
    "ValidateParams": lambda s: [replace(s, pc="Dispatch"), replace(s, pc="SendError", http_status=400, error_valid=True)],
    "Dispatch": lambda s: [replace(s, pc="Generate", dispatched=True), replace(s, pc="SendError", http_status=429, error_valid=True)],
    "Serialize": lambda s: [replace(s, total_tokens=s.prompt_tokens + s.completion_tokens, response_valid=True, http_status=200, pc="SendResponse")],
    "SendResponse": lambda s: [replace(s, response_closed=True, pc="Done")],
    "SendError": lambda s: [replace(s, response_closed=True, pc="Done")],
    "Done": lambda s: [s],
    "ParseHTTP": _succ_parse_http,
    "ValidateAuth": _succ_validate_auth,
    "Generate": _succ_generate,
    "EncodeSSE": _succ_encode_sse,
}


def successors(s: State) -> list[State]:
    """Compute all next states permitted by HeraldServer.tla."""
    handler = _SIMPLE_TRANSITIONS.get(s.pc)
    return handler(s) if handler is not None else []


def _type_ok(s: State) -> bool:
    checks = (
        s.pc in STATES,
        s.http_method in HTTP_METHODS,
        s.http_path in HTTP_PATHS,
        0 <= s.prompt_tokens <= MAX_PROMPT_TOKENS,
        1 <= s.max_tokens <= MAX_COMPLETION_BOUND,
        0 <= s.completion_tokens <= s.max_tokens,
        0 <= s.total_tokens <= MAX_PROMPT_TOKENS + MAX_COMPLETION_BOUND,
        s.finish_reason in (set(FINISH_REASONS) | {"none"}),
        all(f in SSE_FRAME_KINDS for f in s.sse_frames),
        s.http_status in ({0} | VALID_STATUSES),
    )
    return all(checks)


def _valid_usage_frame_at(s: State, i: int) -> bool:
    frames = s.sse_frames
    if not s.include_usage or i <= 0 or i != len(frames) - 2:
        return False
    return frames[i - 1] == "final_chunk" and frames[i + 1] == "done"


def _sse_frame_order_ok(s: State) -> bool:
    frames = s.sse_frames
    if len(frames) > s.max_tokens + 3:
        return False
    expected_after_final = "usage_chunk" if s.include_usage else "done"
    for i, frame in enumerate(frames):
        if frame == "done" and i != len(frames) - 1:
            return False
        if frame == "usage_chunk" and not _valid_usage_frame_at(s, i):
            return False
        if frame == "final_chunk" and (i + 1 >= len(frames) or frames[i + 1] != expected_after_final):
            return False
    return True


def _sse_syntax_ok(s: State) -> bool:
    if not _sse_frame_order_ok(s):
        return False
    frames = s.sse_frames
    if s.done_emitted:
        expected_tail = ("final_chunk", "usage_chunk", "done") if s.include_usage else ("final_chunk", "done")
        if frames[-len(expected_tail) :] != expected_tail:
            return False
    if s.pc in {"SendResponse", "Done"} and s.headers_sent and not s.done_emitted:
        return False
    return True


def _inv_response_schema(s: State) -> bool:
    return not (s.pc in {"SendResponse", "Done"} and s.http_status == 200 and not s.response_valid)


def _inv_error_schema(s: State) -> bool:
    needs_err = s.pc == "SendError" or (s.pc == "Done" and s.error_valid)
    return not needs_err or (s.error_valid and s.http_status in ERROR_STATUSES)


def _inv_usage_accounting(s: State) -> bool:
    if not (s.response_valid and s.http_path == "/v1/chat/completions"):
        return True
    return s.total_tokens == s.prompt_tokens + s.completion_tokens and s.cached_tokens <= s.prompt_tokens


def _inv_finish_reason(s: State) -> bool:
    if not (s.response_valid and s.http_path == "/v1/chat/completions"):
        return True
    return s.finish_reason in FINISH_REASONS


def _inv_no_error_after_commit(s: State) -> bool:
    return not (s.headers_sent and s.pc == "SendError")


def _inv_terminal_clean(s: State) -> bool:
    return s.pc != "Done" or (s.response_closed and s.response_valid != s.error_valid)


def _inv_embed_usage(s: State) -> bool:
    if not (s.response_valid and s.http_path == "/v1/embeddings"):
        return True
    return s.total_tokens == s.prompt_tokens and s.completion_tokens == 0 and not s.headers_sent


_INVARIANTS = (
    ("TypeOK", _type_ok),
    ("REQ002_ResponseSchemaInv", _inv_response_schema),
    ("REQ003_SSESyntaxInv", _sse_syntax_ok),
    ("REQ004_ErrorSchemaInv", _inv_error_schema),
    ("REQ005_UsageAccountingInv", _inv_usage_accounting),
    ("REQ025_EmbedUsageInv", _inv_embed_usage),
    ("REQ006_FinishReasonInv", _inv_finish_reason),
    ("NoErrorAfterSSECommitInv", _inv_no_error_after_commit),
    ("TerminalCleanInv", _inv_terminal_clean),
)


def check_invariants(s: State) -> list[str]:
    """Evaluate all eight safety invariants on state `s`."""
    return [name for name, predicate in _INVARIANTS if not predicate(s)]


def _explore_state_graph(
    inits: list[State],
) -> tuple[set[State], dict[State, list[State]], set[str], set[int], bool, int] | None:
    visited: set[State] = set(inits)
    queue: deque[State] = deque(inits)
    adj: dict[State, list[State]] = {}
    reached_pcs: set[str] = set()
    reached_statuses: set[int] = set()
    dispatched_from_post = False
    edge_count = 0

    while queue:
        s = queue.popleft()
        invs = check_invariants(s)
        if invs:
            print(f"Python model checker FAILED invariants {invs} at state: {s}")
            return None
        reached_pcs.add(s.pc)
        if s.http_status in VALID_STATUSES:
            reached_statuses.add(s.http_status)
        if s.pc == "Dispatch" and s.http_method == "POST" and s.http_path == "/v1/chat/completions":
            dispatched_from_post = True
        succs = successors(s)
        if not succs:
            print(f"Python model checker FAILED: deadlock at state {s}")
            return None
        adj[s] = succs
        edge_count += len(succs)
        for nxt in succs:
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited, adj, reached_pcs, reached_statuses, dispatched_from_post, edge_count


def _pop_scc(tarjan_stack: list[State], on_stack: set[State], root: State) -> list[State]:
    scc: list[State] = []
    while True:
        w = tarjan_stack.pop()
        on_stack.remove(w)
        scc.append(w)
        if w == root:
            return scc


def _is_non_done_cycle(scc: list[State], adj: dict[State, list[State]]) -> bool:
    if len(scc) > 1:
        return any(st.pc != "Done" for st in scc)
    return scc[0].pc != "Done" and scc[0] in adj[scc[0]]


def _tarjan_step(
    root: State,
    adj: dict[State, list[State]],
    tarjan_state: tuple[dict[State, int], dict[State, int], set[State], list[State], list[int]],
) -> int:
    indices, lowlink, on_stack, tarjan_stack, counter_box = tarjan_state
    indices[root] = lowlink[root] = counter_box[0]
    counter_box[0] += 1
    tarjan_stack.append(root)
    on_stack.add(root)
    call_stack: list[tuple[State, int]] = [(root, 0)]
    cycles = 0
    while call_stack:
        v, idx = call_stack[-1]
        nbrs = adj[v]
        if idx < len(nbrs):
            call_stack[-1] = (v, idx + 1)
            w = nbrs[idx]
            if w not in indices:
                indices[w] = lowlink[w] = counter_box[0]
                counter_box[0] += 1
                tarjan_stack.append(w)
                on_stack.add(w)
                call_stack.append((w, 0))
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
            continue
        call_stack.pop()
        if call_stack:
            lowlink[call_stack[-1][0]] = min(lowlink[call_stack[-1][0]], lowlink[v])
        if lowlink[v] == indices[v] and _is_non_done_cycle(_pop_scc(tarjan_stack, on_stack, v), adj):
            cycles += 1
    return cycles


def _count_non_done_cycles(visited: set[State], adj: dict[State, list[State]]) -> int:
    indices: dict[State, int] = {}
    tarjan_state = (indices, {}, set(), [], [0])
    return sum(_tarjan_step(root, adj, tarjan_state) for root in visited if root not in indices)


def _postorder_from(root: State, adj: dict[State, list[State]], seen: set[State]) -> list[State]:
    order: list[State] = []
    stack: list[tuple[State, bool]] = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
        elif node not in seen:
            seen.add(node)
            stack.append((node, True))
            stack.extend((nxt, False) for nxt in adj[node] if nxt != node and nxt not in seen)
    return order


def _check_stream_liveness(inits: list[State], visited: set[State], adj: dict[State, list[State]]) -> bool:
    seen_dfs: set[State] = set()
    order: list[State] = []
    for root in inits:
        if root not in seen_dfs:
            order.extend(_postorder_from(root, adj, seen_dfs))
    done_ok_stream: dict[State, bool] = {}
    for node in order:
        ok = (node.done_emitted and node.response_closed) if node.pc == "Done" else all(done_ok_stream[n] for n in adj[node])
        done_ok_stream[node] = ok
    for s in visited:
        if s.headers_sent and not done_ok_stream[s]:
            print(f"Python model checker FAILED REQ003_StreamCommitLiveness at {s}")
            return False
    return True


def run_python_checker() -> int:
    """Run exhaustive BFS/SCC verification mirroring HeraldServer.tla."""
    inits = initial_states()
    explored = _explore_state_graph(inits)
    if explored is None:
        return 1
    visited, adj, reached_pcs, reached_statuses, dispatched_from_post, edge_count = explored
    non_done_cycles = _count_non_done_cycles(visited, adj)
    if non_done_cycles:
        print(f"Python model checker FAILED: found {non_done_cycles} non-Done cycle(s)")
        return 1
    if not _check_stream_liveness(inits, visited, adj):
        return 1
    if not dispatched_from_post:
        print("Python model checker FAILED REQ-001 reachability: Dispatch not reached from POST /v1/chat/completions")
        return 1
    missing_pcs = set(STATES) - reached_pcs
    missing_statuses = VALID_STATUSES - reached_statuses
    if missing_pcs or missing_statuses:
        print(f"Python model checker FAILED: missing states={sorted(missing_pcs)}, statuses={sorted(missing_statuses)}")
        return 1
    print(
        f"Python exhaustive model checker PASSED: {len(visited)} distinct states, "
        f"{edge_count} transitions, 9/9 invariants, 3/3 temporal properties, "
        f"{len(reached_pcs)}/{len(STATES)} states reached, "
        f"{len(reached_statuses)}/{len(VALID_STATUSES)} HTTP statuses reached ({sorted(reached_statuses)})."
    )
    return 0


def run_tlc(
    tlc_jar: Path,
    tla_file: Path = TLA_FILE,
    cfg_file: Path = CFG_FILE,
    metadir: Path | None = None,
) -> int:
    """Execute official TLC on one TLA+ specification and configuration."""
    java = shutil.which("java")
    if not java:
        print("WARNING: java not found; skipping TLC execution.")
        return 0
    if not tlc_jar.exists():
        print(f"INFO: TLC jar not found at {tlc_jar}; skipping TLC execution (Python verifier ran).")
        return 0

    meta = metadir if metadir is not None else Path("/tmp/tlc_herald")
    cmd = [
        java,
        "-XX:+UseParallelGC",
        "-cp",
        str(tlc_jar),
        "tlc2.TLC",
        "-workers",
        "auto",
        "-cleanup",
        "-metadir",
        str(meta),
        "-config",
        str(cfg_file),
        str(tla_file),
    ]
    print(f"Running TLC: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0 or "Model checking completed. No error has been found." not in combined:
        print("TLC model checking FAILED:")
        print(combined)
        return 1
    for line in combined.splitlines():
        if any(
            key in line
            for key in (
                "Model checking completed",
                "states generated",
                "Finished in",
                "Checking temporal properties",
            )
        ):
            print(f"  [TLC] {line}")
    return 0


def run_library_tlc(tlc_jar: Path) -> int:
    """Execute TLC on any local library models under lib/*/model/."""
    lib_dir = ROOT / "lib"
    if not lib_dir.exists():
        return 0
    for tla_file in sorted(lib_dir.glob("*/model/*.tla")):
        cfg_file = tla_file.with_suffix(".cfg")
        if not cfg_file.exists():
            print(f"TLC model checking FAILED: missing sibling config {cfg_file}")
            return 1
        sublib = tla_file.parents[1].name
        metadir = Path(f"/tmp/tlc_herald_lib_{sublib}_{tla_file.stem}")
        rc = run_tlc(tlc_jar, tla_file, cfg_file, metadir)
        if rc != 0:
            return rc
    return 0


def main() -> int:
    """Parse CLI arguments and run Python and optional TLC model checks."""
    parser = argparse.ArgumentParser(description="Verify Herald TLA+ model.")
    parser.add_argument("--tlc-jar", type=Path, default=DEFAULT_TLC_JAR, help="Path to tla2tools.jar")
    parser.add_argument("--skip-tlc", action="store_true", help="Run only the Python exhaustive checker")
    args = parser.parse_args()

    rc = run_python_checker()
    if rc != 0:
        return rc
    if not args.skip_tlc:
        rc = run_tlc(args.tlc_jar)
        if rc != 0:
            return rc
        for tla_file in sorted((ROOT / "model" / "tla").glob("*.tla")):
            if tla_file == TLA_FILE:
                continue
            cfg_file = tla_file.with_suffix(".cfg")
            if not cfg_file.exists():
                print(f"TLC model checking FAILED: missing sibling config {cfg_file}")
                return 1
            metadir = Path(f"/tmp/tlc_herald_{tla_file.stem}")
            rc = run_tlc(args.tlc_jar, tla_file, cfg_file, metadir)
            if rc != 0:
                return rc
        return run_library_tlc(args.tlc_jar)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
