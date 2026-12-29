-------------------------- MODULE PrefixCacheSync ---------------------------
(*
 * Formal specification for Qwen4ExpModelRunner prefix-cache live-state sync.
 * Startup placement observations (REQ-019-08) and device queue flushes
 * leave the prefix state unchanged and correspond to stuttering steps.
 * Scoped to Herald requirements: REQ-018, REQ-019.
 *
 * Verifies that tracking live_tokens and append-only kv_valid_len across
 * prefill, decode, live post-decode continuation, partial recurrent-only
 * rollback, full cache-hit restore, cache misses, and forward errors prevents
 * using stale or corrupted device KV/DeltaNet/conv1d/PLE state.
 *)
EXTENDS Naturals, TLC, FiniteSets

CONSTANTS MaxTokens, MaxTurns

(* REQ-019-31. A positional read can follow independent work only
   when layer one consumes the staged row on the initial queue. *)
EmbeddingOverlapInv ==
    \A layer \in 0..2, same, reads, independent, success \in BOOLEAN :
        LET defer == reads /\ same /\ independent /\ layer = 1
            queue == IF ~success THEN <<>> ELSE
                     IF defer THEN <<"first","write","use">> ELSE <<"write","use">>
        IN /\ (defer => same /\ independent /\ layer > 0)
           /\ (success => queue[Cardinality(DOMAIN queue)-1] = "write")
           /\ (~success => Cardinality(DOMAIN queue) = 0)

(* REQ-019-32. Three symbolic contexts share one lookup bucket.
   Only an earlier original row may supply a later duplicate. *)
EmbeddingReuseInv ==
    \A keys \in [1..4 -> 1..3] :
        LET owner == [i \in 1..4 |-> IF keys[i] = keys[1] THEN 1 ELSE i]
        IN \A i \in 1..4 :
            /\ owner[i] <= i
            /\ owner[owner[i]] = owner[i]
            /\ keys[owner[i]] = keys[i]

(* REQ-019-30. One unit represents 16 MiB. Allow two units each for
   the read buffer and its source, plus an eight GiB reserve and two GiB runtime margin. *)
ReadAheadInv ==
    \A n \in 0..9, free \in {0,512,640,643,644,654}, storage \in BOOLEAN :
        \A pos \in 0..n :
            LET allowed == storage /\ free >= 644
                count == IF ~allowed THEN 0 ELSE IF n-pos < 2 THEN n-pos ELSE 2
            IN /\ pos + count <= n
               /\ count <= 2
               /\ (count > 0 => free >= 640 + 2 + count)
               /\ (allowed /\ pos < n => count > 0)
               /\ (~allowed => count = 0)

(* REQ-019-29. Each budget unit represents four GiB. The final
   measurement excludes reclaimable file system cache. *)
HostBudgetInv ==
    \A after \in 0..9, size \in 1..4, cache \in 0..3 :
        LET eligible == after >= 2 /\ size <= (after - 2) \div 2
            resident == IF eligible THEN size ELSE 0
            source == IF eligible THEN size ELSE 0
        IN /\ (eligible => after >= source + resident + 2)
           /\ (after < 2 + 2 * size /\ after + cache >= 2 + 2 * size => resident = 0)
           /\ (after = 2 + 2 * size => eligible)

(* REQ-019-28. Model disjoint two-byte stripes and incomplete tails.
   The publishing thread waits for all readers, including itself. *)
WeightStripesInv ==
    \A n \in 1..17 :
        LET stripes == 0..((n-1) \div 2)
            covered == [k \in stripes |-> {i \in 0..(n-1) : i \div 2 = k}]
        IN /\ UNION {covered[k] : k \in stripes} = 0..(n-1)
           /\ (\A i, j \in stripes : i # j => covered[i] \cap covered[j] = {})
           /\ (\A done \in SUBSET stripes :
                (UNION {covered[k] : k \in done} = 0..(n-1)) <=> done = stripes)

(* REQ-019-27. Use symbolic bytes for a bounded weight upload.
   A partial read leaves a poisoned suffix and cannot supply the device. *)
WeightStagingInv ==
    \A n \in 0..5, available \in {0,32,33,35,36}, zfs, gpu, allocated \in BOOLEAN :
        \A readCount \in 0..n :
            LET eligible == gpu /\ zfs /\ n > 0 /\ n <= 4 /\ available >= 32 + n
                mapped == [i \in 1..n |-> i]
                scratch == [i \in 1..n |-> IF i <= readCount THEN mapped[i] ELSE 0]
                used == eligible /\ allocated /\ readCount = n
                upload == IF used THEN scratch ELSE mapped
            IN /\ upload = mapped
               /\ (used => available >= 32 + n)
               /\ (readCount < n => ~used)

(* REQ-019-26. Page advice precedes the copy. Partition symbolic rows
   into ordinary or large pages, including the final partial page. *)
PipelinePageInv ==
    \A devices \in 1..3, paired, pipeline, supported, accepted \in BOOLEAN :
        LET ordinary == devices = 2 /\ paired /\ pipeline /\ supported
            width == IF ordinary /\ accepted THEN 1 ELSE 2
            rows == [i \in 0..4 |-> i + 1]
            page == [k \in 0..(4 \div width) |-> [j \in 0..(width-1) |-> k * width + j + 1]]
        IN /\ (ordinary => devices = 2 /\ pipeline /\ paired)
           /\ (\A i \in 0..4 : page[i \div width][i % width] = rows[i])

(* REQ-019-25. Symbolic bytes distinguish rows. Budget units scale
   to 128 MiB. Keep 8 GiB available after both copies during startup. *)
TokenEmbeddingInv ==
    \A size \in 0..6, free \in {0, 64, 65, 66, 73, 74, 76}, zfs, ram, autoPread, allocated \in BOOLEAN :
        LET eligible == zfs /\ (ram \/ autoPread) /\ size > 0 /\ size <= 5 /\ free >= 64 + 2 * size
            copied == eligible /\ allocated
            mapped == [i \in 1..size |-> i]
            backing == IF copied THEN [i \in 1..size |-> mapped[i]] ELSE mapped
        IN /\ backing = mapped
           /\ (copied => free - 2 * size >= 64)
           /\ ((size = 0 \/ size > 5 \/ ~allocated \/ ~(ram \/ autoPread) \/ ~zfs) => ~copied)

(* REQ-019-15 and REQ-019-18. Enumerate bounded row partitions using the global token
   indices as distinct symbolic logits. The peer returns local rows. *)
VocabularyOrderInv ==
    \A n \in 1..MaxTokens :
        \A cut \in 1..n :
            LET localRows == [i \in 1..cut |-> i]
                peerRows == [j \in 1..(n-cut) |-> cut+j]
            IN [k \in 1..n |-> IF k <= cut THEN localRows[k] ELSE peerRows[k-cut]]
               = [k \in 1..n |-> k]

(* REQ-019-17. Check ties and local indices on both sides of every cut. *)
FirstPeak(v, rows) ==
    CHOOSE i \in rows : \A j \in rows :
        v[i] > v[j] \/ (v[i] = v[j] /\ i <= j)

PartitionWinnerInv ==
    \A n \in 2..MaxTokens :
        \A cut \in 1..(n-1) :
            \A v \in [1..n -> 0..2] :
                LET a == FirstPeak(v, 1..cut)
                    tail == [i \in 1..(n-cut) |-> v[cut+i]]
                    b == FirstPeak(tail, 1..(n-cut))
                IN (IF tail[b] > v[a] THEN cut+b ELSE a) = FirstPeak(v, 1..n)

(* REQ-019-16. Consecutive layers alternate between two slots.
   Grow only the selected slot. *)
Stage(cap, slot, need) ==
    [cap EXCEPT ![slot] = IF @ < need THEN need ELSE @]

ExpertStagingInv ==
    \A small \in {136, 144, 176}, large \in {144, 176, 210}, slot \in 0..1 :
        LET initial == [i \in 0..1 |-> small]
            first == Stage(initial, slot, large)
            second == Stage(first, 1-slot, large)
        IN /\ first[slot] >= large
           /\ first[1-slot] = small
           /\ \A i \in 0..1 : second[i] >= large

(* REQ-019-19. Overwriting host scratch between submissions cannot
   change the ordered inputs seen by the next layer. *)
DecodeUploadInv ==
    \A residual, hidden \in 0..2, reused \in 0..2 :
        LET first == [host |-> residual, staged |-> <<residual>>]
            second == [host |-> hidden, staged |-> <<first.staged[1], hidden>>]
            pending == [second EXCEPT !.host = reused]
        IN pending.staged = <<residual, hidden>>

(* REQ-019-20. Lower global indices win ties before scaling.
   Retain k from each side even when one partition is shorter than k. *)
BestRows(v, rows, k) ==
    {i \in rows : Cardinality({j \in rows : v[j] > v[i] \/ (v[j] = v[i] /\ j < i)}) < k}

PartitionCandidatesInv ==
    \A n \in 2..MaxTokens, v \in [1..MaxTokens -> 0..2] :
        \A cut \in 1..(n-1), k \in 1..n :
            LET leftRows == BestRows(v, 1..cut, k)
                rightRows == BestRows(v, (cut+1)..n, k)
            IN BestRows(v, leftRows \cup rightRows, k) = BestRows(v, 1..n, k)

(* REQ-019-21. Filtering the history leaves each penalty decision unchanged. *)
PenaltyHistoryInv ==
    \A active \in BOOLEAN, prior \in SUBSET (1..MaxTokens), token \in 1..MaxTokens :
        LET kept == IF active THEN prior ELSE {}
        IN (active /\ token \in kept) = (active /\ token \in prior)

(* REQ-019-23. Ten equal cost units model 248320 rows.
   The old peer share is four units. Keep the layer placement fixed. *)
VocabularyBalanceInv ==
    \A budget \in 0..10, eligible \in BOOLEAN :
        LET peer == IF eligible /\ budget >= 5 THEN 5 ELSE IF budget >= 4 THEN 4 ELSE 0
            cut == 10 - peer
        IN /\ peer <= budget
           /\ (1..cut) \cup ((cut+1)..10) = 1..10
           /\ (1..cut) \cap ((cut+1)..10) = {}
           /\ (eligible /\ budget >= 5 => cut = peer)

(* REQ-019-24. A blocking residual read submits all preceding work.
   A periodic flush still applies elsewhere, including the last stage. *)
BoundarySubmissionInv ==
    \A index \in 0..39, handoff \in BOOLEAN :
        LET scheduled == index % 4 = 0
            explicit == scheduled /\ ~handoff
        IN /\ (explicit \/ handoff) = (scheduled \/ handoff)
           /\ ~(explicit /\ handoff)

Phases == {"Idle", "Prefill", "Decode", "Done"}

VARIABLES
    phase,
    turn,
    prompt_len,
    live_state_len,
    live_tokens_len,
    kv_valid_len,
    cached_len,
    pending_snapshot,
    corrupted

vars == <<phase, turn, prompt_len, live_state_len, live_tokens_len, kv_valid_len, cached_len, pending_snapshot, corrupted>>

Init ==
    /\ phase = "Idle"
    /\ turn = 0
    /\ prompt_len = 1
    /\ live_state_len = 0
    /\ live_tokens_len = 0
    /\ kv_valid_len = 0
    /\ cached_len = 0
    /\ pending_snapshot = FALSE
    /\ corrupted = FALSE

StartTurn_LivePrefixContinue ==
    /\ phase = "Idle"
    /\ ~pending_snapshot
    /\ turn < MaxTurns
    /\ \E p \in 1..MaxTokens :
        /\ live_tokens_len > 0
        /\ live_tokens_len < p
        /\ live_tokens_len >= cached_len
        /\ phase' = "Prefill"
        /\ turn' = turn + 1
        /\ prompt_len' = p
        /\ corrupted' = (live_state_len /= live_tokens_len \/ kv_valid_len < live_tokens_len)
        /\ UNCHANGED <<live_state_len, live_tokens_len, kv_valid_len, cached_len, pending_snapshot>>

StartTurn_CacheHitPartialRestore ==
    /\ phase = "Idle"
    /\ ~pending_snapshot
    /\ turn < MaxTurns
    /\ \E p \in 1..MaxTokens :
        /\ cached_len > 0
        /\ cached_len < p
        /\ cached_len < live_tokens_len
        /\ cached_len <= kv_valid_len
        /\ phase' = "Prefill"
        /\ turn' = turn + 1
        /\ prompt_len' = p
        /\ live_state_len' = cached_len
        /\ live_tokens_len' = cached_len
        /\ UNCHANGED <<kv_valid_len, cached_len, pending_snapshot, corrupted>>

StartTurn_CacheHitFullRestore ==
    /\ phase = "Idle"
    /\ ~pending_snapshot
    /\ turn < MaxTurns
    /\ \E p \in 1..MaxTokens :
        /\ cached_len > 0
        /\ cached_len < p
        /\ (live_tokens_len = 0 \/ live_tokens_len < cached_len)
        /\ phase' = "Prefill"
        /\ turn' = turn + 1
        /\ prompt_len' = p
        /\ live_state_len' = cached_len
        /\ live_tokens_len' = cached_len
        /\ kv_valid_len' = cached_len
        /\ UNCHANGED <<cached_len, pending_snapshot, corrupted>>

StartTurn_CacheMissReset ==
    /\ phase = "Idle"
    /\ ~pending_snapshot
    /\ turn < MaxTurns
    /\ \E p \in 1..MaxTokens :
        /\ phase' = "Prefill"
        /\ turn' = turn + 1
        /\ prompt_len' = p
        /\ live_state_len' = 0
        /\ live_tokens_len' = 0
        /\ kv_valid_len' = 0
        /\ UNCHANGED <<cached_len, pending_snapshot, corrupted>>

PrefillStep ==
    /\ phase = "Prefill"
    /\ live_state_len < prompt_len
    /\ live_state_len' = live_state_len + 1
    /\ live_tokens_len' = live_tokens_len + 1
    /\ kv_valid_len' = live_state_len + 1
    /\ UNCHANGED <<phase, turn, prompt_len, cached_len, pending_snapshot, corrupted>>

PrefillFinishAndSnapshot ==
    /\ phase = "Prefill"
    /\ live_state_len = prompt_len
    /\ cached_len' = prompt_len
    /\ pending_snapshot' = TRUE
    /\ phase' = "Decode"
    /\ UNCHANGED <<turn, prompt_len, live_state_len, live_tokens_len, kv_valid_len, corrupted>>

FlushPendingSnapshot ==
    /\ pending_snapshot
    /\ pending_snapshot' = FALSE
    /\ UNCHANGED <<phase, turn, prompt_len, live_state_len, live_tokens_len, kv_valid_len, cached_len, corrupted>>

DecodeStep ==
    /\ phase = "Decode"
    /\ live_state_len < MaxTokens
    /\ live_state_len' = live_state_len + 1
    /\ live_tokens_len' = live_tokens_len + 1
    /\ kv_valid_len' = live_state_len + 1
    /\ UNCHANGED <<phase, turn, prompt_len, cached_len, pending_snapshot, corrupted>>

DecodeFinish ==
    /\ phase = "Decode"
    /\ ~pending_snapshot
    /\ phase' = IF turn = MaxTurns THEN "Done" ELSE "Idle"
    /\ UNCHANGED <<turn, prompt_len, live_state_len, live_tokens_len, kv_valid_len, cached_len, pending_snapshot, corrupted>>

ForwardErrorInvalidate ==
    /\ phase \in {"Prefill", "Decode"}
    /\ live_tokens_len' = 0
    /\ kv_valid_len' = 0
    /\ pending_snapshot' = FALSE
    /\ phase' = IF turn = MaxTurns THEN "Done" ELSE "Idle"
    /\ UNCHANGED <<turn, prompt_len, live_state_len, cached_len, corrupted>>

StutterDone ==
    /\ phase = "Done"
    /\ ~pending_snapshot
    /\ UNCHANGED vars

Next ==
    \/ StartTurn_LivePrefixContinue
    \/ StartTurn_CacheHitPartialRestore
    \/ StartTurn_CacheHitFullRestore
    \/ StartTurn_CacheMissReset
    \/ PrefillStep
    \/ PrefillFinishAndSnapshot
    \/ FlushPendingSnapshot
    \/ DecodeStep
    \/ DecodeFinish
    \/ ForwardErrorInvalidate
    \/ StutterDone

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

(* -------------------- Safety Invariants -------------------- *)

TypeOK ==
    /\ phase \in Phases
    /\ turn \in 0..MaxTurns
    /\ prompt_len \in 1..MaxTokens
    /\ live_state_len \in 0..MaxTokens
    /\ live_tokens_len \in 0..MaxTokens
    /\ kv_valid_len \in 0..MaxTokens
    /\ cached_len \in 0..MaxTokens
    /\ pending_snapshot \in BOOLEAN
    /\ corrupted \in BOOLEAN

(* REQ-019-08. A short uncached tail still runs serially on an eligible
   placement. A host fallback must never advertise an overlapping span. *)
PipelineEligible(topology, experts, ple, taps) ==
    topology /\ experts /\ ple /\ taps

PipelinePlacementInv ==
    \A topology, experts, ple, taps \in BOOLEAN :
        LET eligible == PipelineEligible(topology, experts, ple, taps)
        IN  /\ (~experts \/ ~ple => ~eligible)
            /\ (eligible => topology /\ taps)
            /\ (topology /\ experts /\ ple /\ taps => eligible)

LiveTokensSoundnessInv ==
    live_tokens_len > 0 => live_tokens_len = live_state_len

AppendOnlyKvPrefixSoundnessInv ==
    live_tokens_len > 0 => kv_valid_len >= live_tokens_len

NoStaleStateCorruptionInv ==
    ~corrupted

(* -------------------- Temporal Properties -------------------- *)

EventuallyDone ==
    <>(phase = "Done")

=============================================================================
