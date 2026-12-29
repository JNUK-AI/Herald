# Qwen4 startup on OpenZFS

## Locating the delay

The [first long request study](QWEN4_FIRST_LONG_REQUEST.md) measured startup from the first guard sample to the first smoke response.
Passive memory telemetry allows an earlier comparison point. The second device first consumed 13,200 MiB above its initial usage near the end of layer loading.
This is a proxy for upload progress. The later interval includes the remaining initialisation, embedding preparation and the first prompt.
Sample times have about 0.1 s resolution. The response timestamp has one second resolution.

| Saved pair | Upload milestone (s) | Remaining time (s) | Smoke response (s) |
| --- | ---: | ---: | ---: |
| Sparse prefill | 107.9, 113.5 | 33.0, 33.9 | 140.9, 147.4 |
| Ordinary embedding pages | 137.2, 142.6 | 36.9, 32.7 | 174.1, 175.3 |

Almost all the difference precedes the embedding page advice. Earlier diagnostic launches with huge page advice also reached the milestone at 142.1 and 152.2 s.
Storage cache residency varied. The comparison cannot assign the full difference to a particular commit.

## Loading expert tensors

Copying a 160 MiB mapped range from the expert shard incurred about 41,000 major faults on the calling process.
Explicit positional reads avoided those faults. Serial reads still left the drive underused in the end-to-end loading trial.
Under REQ-019-27 and REQ-019-28 the gfx1200 pipeline stages one expert tensor at a time from ZFS.
The maximum staging allocation is 256 MiB with an 8 GiB host reserve, excluding reclaimable ZFS cache.
The existing embedding loader and the expert reader share a 4 MiB stripe size and at most eight readers including the calling thread.
A failed stripe uses the original mapped range. Readers finish before the synchronous device upload.
The next tensor can reuse host memory. No extra device allocation or change to inference kernels is required.

## Capped trials

Each launch used the original launcher with a private capped Release build. The display card retained its 10 GiB limit and the second card retained 14.5 GiB.
The table uses the interval from the first 500 MiB of display device growth to the second device milestone.
Disk reads and major faults are system-wide counters. These trials did not purge caches.

| Reader | Interval (s) | Drive reads (GiB) | Major faults |
| --- | ---: | ---: | ---: |
| Mapped | 114.4 | 13.73 | 5,139,226 |
| Serial | 118.2 | 13.25 | 459,670 |
| Parallel | 87.3 | 18.02 | 458,842 |
| Parallel repeat | 45.1 | 6.80 | 459,987 |

The first parallel trial saved about 27 s against the mapped trial while reading more from disk.
The repeat benefited from fewer physical reads. The host guard stopped these four attempts during embedding preparation.
Their times exclude the remainder of startup and cannot establish decode or prefill throughput.

## Host memory after upload

The original automatic policy added reclaimable OpenZFS cache to the host memory estimate before loading weights.
This decision could remain in effect after the uploads consumed most of the headroom.
The original private table required another 10.73 GiB while file data could also enter the cache.

Under REQ-019-29, Herald samples Linux `MemAvailable` after uploads. Automatic ZFS placement requires room for two table copies and the 8 GiB host reserve.
The decision divides the remaining budget before comparing sizes. Explicit modes retain their original meaning.
When the table does not fit, the runner uses positional reads. The smaller token table retains its independent budget check.
The launcher's early message describes its own warm-up decision. The loaded model line reports Herald's actual mode.

The first positional-read trial completed the nine requests with 9.61 GiB minimum sampled host headroom.
All recorded choices matched the reference and 128k prefill reached 2,325 tokens/s.
Cold random reads cut median long decode to 33.15 tokens/s.

Under REQ-019-30, automatic positional reads now warm the file cache with one reusable 32 MiB buffer.
The runner checks headroom before each block. The buffer is released before requests start.
The file cache remains reclaimable, so later eviction can increase latency.
One preliminary warm-up trial reached 53.95 tokens/s aggregate long decode before the display reserve refused a 128 MiB allocation during 128k prefill.
A second trial reached the host guard during the first long request.
The final policy leaves 2 GiB for runtime allocations in addition to the 8 GiB reserve and two block lengths before each optional read.

### Final guarded run

All nine requests completed on the final build. The original launcher selected automatic placement.
Herald reported `ple=zfs-pread`, 17 and 23 layers, 124,160 peer vocabulary rows and all 40 expert layers on the devices.
The context limit remained 131,074 with Q4_0 key and value storage, four half-precision prefix slots and a batch limit of 1,024.

| Measurement | Result |
| --- | ---: |
| First health sample to smoke response | approximately 165 s |
| Minimum sampled available host memory | 9.08 GiB |
| Minimum sampled free display and second device memory | 2.47 and 1.82 GiB |
| Peak sampled junction temperatures in device order | 61 and 85 °C |
| First cold 5,319-token decode | 51.36 tokens/s |
| Median cold 5,319-token decode | 53.71 tokens/s |
| Aggregate decode across 285 steps | 52.96 tokens/s |
| Median cold 5,319-token prefill | 2,008.73 tokens/s |
| Cold 131,072-token prefill | 2,318.62 tokens/s in 56.53 s |

All eight recorded response hashes matched the reference. The follow-up reused 5,414 of 5,434 tokens.
The 128k request generated one completion token and measures prefill only.
The final run was about 2.5 percent slower on median long decode and 1 percent slower on 128k prefill than the earlier resident-table trials.
One successful launch cannot establish a lower bound on throughput or available memory across different file cache and desktop workloads.

See [embedding reads during generation](QWEN4_EMBEDDING_READS.md) for the later decode recovery and the remaining prefill gap.
