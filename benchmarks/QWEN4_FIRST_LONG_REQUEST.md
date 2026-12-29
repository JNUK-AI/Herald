# First long request on two gfx1200 devices

## Diagnosis

The [sparse prefill trials](QWEN4_SPARSE_PREFILL.md) found stalls on the first uncached 5,319-token prompt after the smoke, short and medium requests.
They occurred with either sparse kernel. A separate instrumented launch showed no step above 20 ms on that prompt.
Another launch spent 3,247 ms on the first long prefill and 2,600 and 2,613 ms on the repeats.
During the delay, the Linux memory compaction worker used about one core.
The system migrated 274,430 pages in about 0.72 s while both devices dropped from full utilisation to around 40%.
The system counters cannot identify the owner of those pages or establish the cause of every earlier stall.

Under REQ-019-26, Herald requests ordinary Linux pages before populating the resident 10.73 GiB per-layer embedding table on two pipelined gfx1200 devices.
Page advice remains local to this mapping. Failure leaves the row copy unchanged.
Both final launches recorded zero new transparent huge page fault allocations or fallbacks.
Background page migration continued. No delay was added before serving requests.

## Full context

Two diagnostic launches stopped safely at the display memory reserve.
The score allocator first requested 192 MiB after 96 MiB. A bounded 128 MiB replacement then overlapped a 64 MiB allocation.
Under OCL-003-28 and OCL-003-29, the OpenCL backend checks the matrix size, bounds growth and releases the old application reference before replacement.
Enqueued commands can retain the object. A failed replacement leaves an empty slot for retry.
The scores are temporary. The key and value caches and recurrent snapshots remain intact.

## Capped Release measurements

Two fresh launches used the [extended sequence](QWEN4_HEADLESS.md) and the original launcher on an active desktop.
The comparison uses the two saved sparse prefill launches with the same 17/23 layer split and 124,160 peer vocabulary rows.
Each launch included three cold long prompts with 95 timed decode steps each.
The table reports aggregate rates using summed times, except where it lists individual trials or a median.

| Measure | Saved baseline | Revised |
| --- | ---: | ---: |
| First long decode (tokens/s) | 43.28, 44.92 | 54.28, 55.12 |
| First long prefill plus decode (s) | 4.793, 4.718 | 4.357, 4.328 |
| Long decode (tokens/s) | 50.86 | 55.04 |
| Long prefill (tokens/s) | 2,042.56 | 2,029.80 |
| Median long prefill (tokens/s) | 2,043.24 | 2,041.43 |
| Cold 131,072-token prefill (tokens/s) | 2,330.08, 2,332.37 | 2,343.64, 2,341.24 |

Each final run matched all eight recorded response hashes and reused 5,414 prefix tokens.
The 131,074-token context, four half-precision prefix slots, Q4_0 cache and 1,024-token batch limit stayed fixed.
The full prompt generated one token and measures prefill only.
The display and second device retained 10 GiB and 14.5 GiB allocation caps. Minimum sampled free memory was 2.51 GiB and 1.81 GiB respectively, rounded down.
The successful launches had more display memory available than the stopped diagnostics. They do not guarantee success under greater desktop load.

The first long request saved about 0.41 s on average. Smaller prefill differences need more trials to resolve.
Time from the first health sample to the smoke response was about 174–175 s against 141–147 s in the saved runs.
This interval includes variable storage and model loading time. The pre-change diagnostic launches took about 153–160 s.
The experiment did not isolate startup cost or demonstrate that all future requests will avoid compaction.
