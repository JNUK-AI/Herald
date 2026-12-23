-------------------------- MODULE PrefixCacheSync ---------------------------
(*
 * Formal specification for Qwen4ExpModelRunner prefix-cache live-state sync.
 * Scoped to Herald requirements: REQ-018, REQ-019.
 *
 * Verifies that tracking live_tokens and append-only kv_valid_len across
 * prefill, decode, live post-decode continuation, partial recurrent-only
 * rollback, full cache-hit restore, cache misses, and forward errors prevents
 * using stale or corrupted device KV/DeltaNet/conv1d/PLE state.
 *)
EXTENDS Naturals, TLC

CONSTANTS MaxTokens, MaxTurns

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
