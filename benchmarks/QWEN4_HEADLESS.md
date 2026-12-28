# Guarded dual-GPU prefill and decode benchmark

The runner uses Jon's existing `/home/jon/Scripts/run_herald_qwen4.sh` and
the Release executable in this checkout. It never stops KWin, switches
displays, schedules a job or waits for a logout. No service is installed.

## Operation

Keep the desktop running for a read-only check. From the Herald root run

```sh
python3 tools/bench_headless.py
```

An active desktop is an expected refusal with exit status 1. A successful
check exits without loading OpenCL, warming the model or starting Herald.

Reserve a headless window for the actual run. Use a non-root SSH or text
session on the host. Keep graphical logins and display outputs inactive
until the benchmark exits. A locked desktop or switched terminal still
has a running compositor. The account needs read access to kernel messages.
For a deliberate one-shot run during that window use

```sh
python3 tools/bench_headless.py --run
```

The runner repeats the checks before starting the original script. It
checks the reviewed script digest, clears inherited launcher overrides,
restricts ROCr to the two known GPU identifiers, sets the Herald executable
and uses loopback port 19873. It preserves the script's model, warm-up,
automatic split, sampling defaults, 131,074-token limit and four F16 prefix
slots. The script attempts to change power settings when permitted.
The runner refuses writable clock controls. It has no force option.

The guards require the expected two PCI devices, disabled display outputs,
no graphical login or compositor, an idle pair and working sensors.
At startup they require 30 GiB of available host memory and 14 GiB free on
each card. Requests require at least 2 GiB free on each card. During the
run the minimums are 8 GiB of host memory and 1,280 MiB of device memory.
The edge, junction and memory cutoffs are 85, 95 and 90 °C respectively.
These are conservative benchmark choices. Polling cannot prevent a driver
fault or guarantee immediate shutdown. Do not start a desktop during a run.

A monitor checks the host during model loading and HTTP requests. It
checks the kernel log for AMD faults and resets. A guard failure or
interruption requests shutdown of the process group created by the runner.
If that group does not exit, the runner escalates from SIGINT to SIGTERM
and then SIGKILL. It never targets a pre-existing server.

## Evidence and interpretation

Each attempt that reaches launch preparation gets a private directory
under `build/headless-*`. Inspect `server.log` and `health.jsonl` if a run
stops. Only a complete run with normal server shutdown writes
`result.json`. It includes the binary and launcher digests, observed
placement, per-request telemetry, hashes of the seven response choices,
median prefill and decode rates, and the signed gap to 60 tokens/s.

The runner requires both cards to own layers or shards, all 40 expert
sets in device memory and no pinned expert layers. A four-token smoke
test precedes the seven historical requests. The median includes only
three uncached 5,319-token prompts with 96 generated tokens each. A cached
follow-up must reuse a prefix. The seeded request stays separate.
Completion hashes help detect differences but do not measure model quality.

The ninth request measures cold prefill at 128k. The Qwen4 chat template and
message together occupy 131,072 tokens. The request allows one completion
token within the existing 131,074-token context. Its HTTP timeout is 900 s.
The overall 2,700 s limit and all resource checks still apply.

The runner rejects a different prompt length, any prefix hit, a missing
completion token or invalid prefill timing. The `prefill_128k` result
records the prompt count, elapsed milliseconds, tokens per second and
response hash. This single measurement leaves the three-request medians
and seven reference hashes unchanged.

Check `split=pp` versus `split=tp` in the recorded placement. Headless
operation can change free memory and automatic placement. Compare against
the earlier 46.36 tokens/s only with that caveat. The 7.69 tokens/s
single-device result used pinned experts and is a different workload.

## Existing evidence about the 60 tokens/s target

The last dual-device run predates the tall Q8_0 optimisation. Its 46.36
tokens/s implies 21.57 ms per token, versus 16.67 ms at 60 tokens/s.
The isolated tall projections saved 1.03 ms on one card. If that entire
saving carried over, another 3.87 ms would still need to come from elsewhere.

A regrouping of the original 31-step event trace gives the following
medians in ms. Each cell sums the kernel events in that category for
each step on one stage, then takes the median. The trace predates the
attention, expert and tall-projection changes. It excludes the final
vocabulary projection, host sampling and inter-device transfers.

| Kernel group | First 18 layers | Last 22 layers |
|---|---:|---:|
| Tall Q8_0 projections | 1.62 | 2.54 |
| Routed experts and routing | 1.63 | 2.24 |
| Hyper-connection mixing including 260-row projections | 1.12 | 1.45 |
| Attention and selection | 1.24 | 1.35 |
| 2,048 × 4,096 output projections | 0.79 | 1.31 |
| Other | 1.39 | 1.65 |

These event timings rank candidates for a fresh profile. They do not
predict end-to-end throughput. In pipeline mode the second stage needs
the first stage's output for each token. Balancing the two stage times
alone cannot make that dependency disappear. Prioritise expert reads,
mixing and the unchanged output projections in a new trace before
selecting another optimisation. See the [earlier measurements](QWEN4_GFX1200_REGRESSION.md).
