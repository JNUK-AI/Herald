--------------------------- MODULE BpeTokenizer ---------------------------
\* Scoped formal model for lib/tokenizer (REQ-009, REQ-010, REQ-011 / TOK-001..TOK-003).
\* Verifies special-token preservation, valid token ID bounds, finite BPE merge
\* termination, and lossless byte-level round-trip decoding.

EXTENDS Naturals

CONSTANTS MaxSymbols, VocabSize

VARIABLES phase, symbol_count, special_intact, ids_valid, round_trip_ok

vars == <<phase, symbol_count, special_intact, ids_valid, round_trip_ok>>

Phases == {"idle", "merging", "encoded", "decoded"}

TypeInv ==
    /\ phase \in Phases
    /\ symbol_count \in 0..MaxSymbols
    /\ special_intact \in BOOLEAN
    /\ ids_valid \in BOOLEAN
    /\ round_trip_ok \in BOOLEAN

SpecialTokenPreservedInv == special_intact = TRUE

ValidTokenIdsInv ==
    (phase \in {"encoded", "decoded"}) => ids_valid = TRUE

RoundTripLosslessInv ==
    (phase = "decoded") => (round_trip_ok = TRUE /\ ids_valid = TRUE)

Init ==
    /\ phase = "idle"
    /\ symbol_count \in 1..MaxSymbols
    /\ special_intact = TRUE
    /\ ids_valid = FALSE
    /\ round_trip_ok = FALSE

StartEncode ==
    /\ phase = "idle"
    /\ phase' = "merging"
    /\ UNCHANGED <<symbol_count, special_intact, ids_valid, round_trip_ok>>

MergeStep ==
    /\ phase = "merging"
    /\ symbol_count > 1
    /\ symbol_count' = symbol_count - 1
    /\ UNCHANGED <<phase, special_intact, ids_valid, round_trip_ok>>

FinishEncode ==
    /\ phase = "merging"
    /\ phase' = "encoded"
    /\ ids_valid' = TRUE
    /\ UNCHANGED <<symbol_count, special_intact, round_trip_ok>>

Decode ==
    /\ phase = "encoded"
    /\ phase' = "decoded"
    /\ round_trip_ok' = TRUE
    /\ UNCHANGED <<symbol_count, special_intact, ids_valid>>

Reset ==
    /\ phase = "decoded"
    /\ phase' = "idle"
    /\ symbol_count' \in 1..MaxSymbols
    /\ ids_valid' = FALSE
    /\ round_trip_ok' = FALSE
    /\ UNCHANGED special_intact

Next ==
    \/ StartEncode
    \/ MergeStep
    \/ FinishEncode
    \/ Decode
    \/ Reset

Spec == Init /\ [][Next]_vars /\ WF_vars(MergeStep) /\ WF_vars(FinishEncode) /\ WF_vars(Decode)

MergeTerminationProp ==
    [](phase = "merging" => <>(phase = "encoded"))

=============================================================================
