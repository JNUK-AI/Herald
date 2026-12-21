-------------------------- MODULE PrefixCacheSync ---------------------------
(*
 * Formal specification for Qwen4ExpModelRunner prefix-cache live-state sync.
 * Scoped to Herald requirements: REQ-018, REQ-019.
 *
 * Verifies that tracking live_tokens across prefill, decode, cache hits,
 * cache misses, and forward errors prevents skipping restorePrefixSnapshot
 * when device KV/DeltaNet/conv1d/PLE state has diverged from cached_len.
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
    cached_len,
    corrupted

vars == <<phase, turn, prompt_len, live_state_len, live_tokens_len, cached_len, corrupted>>

Init ==
    /\ phase = "Idle"
    /\ turn = 0
    /\ prompt_len = 1
    /\ live_state_len = 0
    /\ live_tokens_len = 0
    /\ cached_len = 0
    /\ corrupted = FALSE

StartTurn_CacheHitSkipRestore ==
    /\ phase = "Idle"
    /\ turn < MaxTurns
    /\ \E p \in 1..MaxTokens :
        /\ cached_len > 0
        /\ cached_len < p
        /\ live_tokens_len = cached_len
        /\ phase' = "Prefill"
        /\ turn' = turn + 1
        /\ prompt_len' = p
        /\ corrupted' = (live_state_len /= cached_len)
        /\ UNCHANGED <<live_state_len, live_tokens_len, cached_len>>

StartTurn_CacheHitRestore ==
    /\ phase = "Idle"
    /\ turn < MaxTurns
    /\ \E p \in 1..MaxTokens :
        /\ cached_len > 0
        /\ cached_len < p
        /\ live_tokens_len /= cached_len
        /\ phase' = "Prefill"
        /\ turn' = turn + 1
        /\ prompt_len' = p
        /\ live_state_len' = cached_len
        /\ live_tokens_len' = cached_len
        /\ UNCHANGED <<cached_len, corrupted>>

StartTurn_CacheMissReset ==
    /\ phase = "Idle"
    /\ turn < MaxTurns
    /\ \E p \in 1..MaxTokens :
        /\ phase' = "Prefill"
        /\ turn' = turn + 1
        /\ prompt_len' = p
        /\ live_state_len' = 0
        /\ live_tokens_len' = 0
        /\ UNCHANGED <<cached_len, corrupted>>

PrefillStep ==
    /\ phase = "Prefill"
    /\ live_state_len < prompt_len
    /\ live_state_len' = live_state_len + 1
    /\ live_tokens_len' = live_tokens_len + 1
    /\ UNCHANGED <<phase, turn, prompt_len, cached_len, corrupted>>

PrefillFinishAndSnapshot ==
    /\ phase = "Prefill"
    /\ live_state_len = prompt_len
    /\ cached_len' = prompt_len
    /\ phase' = "Decode"
    /\ UNCHANGED <<turn, prompt_len, live_state_len, live_tokens_len, corrupted>>

DecodeStep ==
    /\ phase = "Decode"
    /\ live_state_len < MaxTokens
    /\ live_state_len' = live_state_len + 1
    /\ live_tokens_len' = live_tokens_len + 1
    /\ UNCHANGED <<phase, turn, prompt_len, cached_len, corrupted>>

DecodeFinish ==
    /\ phase = "Decode"
    /\ phase' = IF turn = MaxTurns THEN "Done" ELSE "Idle"
    /\ UNCHANGED <<turn, prompt_len, live_state_len, live_tokens_len, cached_len, corrupted>>

ForwardErrorInvalidate ==
    /\ phase \in {"Prefill", "Decode"}
    /\ live_tokens_len' = 0
    /\ phase' = IF turn = MaxTurns THEN "Done" ELSE "Idle"
    /\ UNCHANGED <<turn, prompt_len, live_state_len, cached_len, corrupted>>

StutterDone ==
    /\ phase = "Done"
    /\ UNCHANGED vars

Next ==
    \/ StartTurn_CacheHitSkipRestore
    \/ StartTurn_CacheHitRestore
    \/ StartTurn_CacheMissReset
    \/ PrefillStep
    \/ PrefillFinishAndSnapshot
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
    /\ cached_len \in 0..MaxTokens
    /\ corrupted \in BOOLEAN

LiveTokensSoundnessInv ==
    live_tokens_len > 0 => live_tokens_len = live_state_len

NoStaleStateCorruptionInv ==
    ~corrupted

(* -------------------- Temporal Properties -------------------- *)

EventuallyDone ==
    <>(phase = "Done")

=============================================================================
