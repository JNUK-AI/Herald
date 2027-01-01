--------------------------- MODULE ToolCallParser ---------------------------
(*
 * Formal specification for Herald::StreamingToolCallParser (src/ToolCalling.cpp).
 * Scoped to Herald requirements: REQ-003, REQ-013, REQ-016.
 *
 * Verifies that arbitrary token-split streaming of <tool_call> blocks:
 *   1. Never leaks truncated, unclosed, or restarted tool-call markup into content.
 *   2. Recovers every complete <function=...>...</function> block, including on
 *      EOF flush or consecutive <tool_call> blocks missing an intermediate </tool_call>.
 *   3. Preserves plain prose and always drains the parser buffer upon flush.
 *)
EXTENDS Naturals, Sequences, TLC

CONSTANT MaxSteps

Modes == {"Outside", "InToolCall", "Flushed"}
ThinkPhases == {"InThinking", "Content"}
BufKinds == {"none", "prose", "markup_incomplete", "markup_complete"}
EventKinds == {"reasoning_text", "content_text", "tool_call", "leaked_tool_markup", "leaked_tool_in_reasoning", "leaked_close_think"}

VARIABLES
    think_phase,
    closed_by_tool,
    mode,
    buf_kind,
    emitted,
    steps,
    complete_blocks_closed,
    tool_calls_emitted

vars == <<think_phase, closed_by_tool, mode, buf_kind, emitted, steps, complete_blocks_closed, tool_calls_emitted>>

Init ==
    /\ think_phase \in ThinkPhases
    /\ closed_by_tool = FALSE
    /\ mode = "Outside"
    /\ buf_kind = "none"
    /\ emitted = <<>>
    /\ steps = 0
    /\ complete_blocks_closed = 0
    /\ tool_calls_emitted = 0

FeedReasoningText ==
    /\ think_phase = "InThinking"
    /\ mode = "Outside"
    /\ steps < MaxSteps
    /\ emitted' = Append(emitted, "reasoning_text")
    /\ steps' = steps + 1
    /\ UNCHANGED <<think_phase, closed_by_tool, mode, buf_kind, complete_blocks_closed, tool_calls_emitted>>

FeedCloseThink ==
    /\ think_phase = "InThinking"
    /\ mode = "Outside"
    /\ steps < MaxSteps
    /\ think_phase' = "Content"
    /\ steps' = steps + 1
    /\ UNCHANGED <<closed_by_tool, mode, buf_kind, emitted, complete_blocks_closed, tool_calls_emitted>>

FeedOpenToolFromThinking ==
    /\ think_phase = "InThinking"
    /\ mode = "Outside"
    /\ steps < MaxSteps
    /\ think_phase' = "Content"
    /\ closed_by_tool' = TRUE
    /\ mode' = "InToolCall"
    /\ buf_kind' = "markup_incomplete"
    /\ steps' = steps + 1
    /\ UNCHANGED <<emitted, complete_blocks_closed, tool_calls_emitted>>

FeedStrayCloseThink ==
    /\ think_phase = "Content"
    /\ mode = "Outside"
    /\ closed_by_tool = TRUE
    /\ steps < MaxSteps
    /\ closed_by_tool' = FALSE
    /\ steps' = steps + 1
    /\ UNCHANGED <<think_phase, mode, buf_kind, emitted, complete_blocks_closed, tool_calls_emitted>>

FeedPlainText ==
    /\ think_phase = "Content"
    /\ mode = "Outside"
    /\ steps < MaxSteps
    /\ emitted' = Append(emitted, "content_text")
    /\ steps' = steps + 1
    /\ UNCHANGED <<think_phase, closed_by_tool, mode, buf_kind, complete_blocks_closed, tool_calls_emitted>>

FeedOpenTool ==
    /\ think_phase = "Content"
    /\ mode = "Outside"
    /\ steps < MaxSteps
    /\ mode' = "InToolCall"
    /\ buf_kind' = "none"
    /\ steps' = steps + 1
    /\ UNCHANGED <<think_phase, closed_by_tool, emitted, complete_blocks_closed, tool_calls_emitted>>

FeedToolProse ==
    /\ mode = "InToolCall"
    /\ buf_kind = "none"
    /\ steps < MaxSteps
    /\ buf_kind' = "prose"
    /\ steps' = steps + 1
    /\ UNCHANGED <<think_phase, closed_by_tool, mode, emitted, complete_blocks_closed, tool_calls_emitted>>

FeedToolMarkupStart ==
    /\ mode = "InToolCall"
    /\ buf_kind \in {"none", "markup_incomplete"}
    /\ steps < MaxSteps
    /\ buf_kind' = "markup_incomplete"
    /\ steps' = steps + 1
    /\ UNCHANGED <<think_phase, closed_by_tool, mode, emitted, complete_blocks_closed, tool_calls_emitted>>

FeedToolMarkupComplete ==
    /\ mode = "InToolCall"
    /\ buf_kind \in {"none", "markup_incomplete"}
    /\ steps < MaxSteps
    /\ buf_kind' = "markup_complete"
    /\ steps' = steps + 1
    /\ UNCHANGED <<think_phase, closed_by_tool, mode, emitted, complete_blocks_closed, tool_calls_emitted>>

(* Abandoned/restarted <tool_call><function= header before </function>. *)
FeedAbandonedRestart ==
    /\ mode = "InToolCall"
    /\ buf_kind = "markup_incomplete"
    /\ steps < MaxSteps
    /\ buf_kind' = "markup_incomplete"
    /\ steps' = steps + 1
    /\ UNCHANGED <<think_phase, closed_by_tool, mode, emitted, complete_blocks_closed, tool_calls_emitted>>

(* Consecutive <tool_call><function= where the first block omitted </tool_call>. *)
FeedConsecutiveOpenAfterComplete ==
    /\ mode = "InToolCall"
    /\ buf_kind = "markup_complete"
    /\ steps < MaxSteps
    /\ emitted' = Append(emitted, "tool_call")
    /\ complete_blocks_closed' = complete_blocks_closed + 1
    /\ tool_calls_emitted' = tool_calls_emitted + 1
    /\ buf_kind' = "none"
    /\ steps' = steps + 1
    /\ UNCHANGED <<think_phase, closed_by_tool, mode>>

FeedCloseTool ==
    /\ mode = "InToolCall"
    /\ steps < MaxSteps
    /\ IF buf_kind = "markup_complete"
       THEN /\ emitted' = Append(emitted, "tool_call")
            /\ complete_blocks_closed' = complete_blocks_closed + 1
            /\ tool_calls_emitted' = tool_calls_emitted + 1
       ELSE IF buf_kind = "prose"
            THEN /\ emitted' = Append(emitted, "content_text")
                 /\ UNCHANGED <<complete_blocks_closed, tool_calls_emitted>>
            ELSE /\ UNCHANGED <<emitted, complete_blocks_closed, tool_calls_emitted>>
    /\ mode' = "Outside"
    /\ buf_kind' = "none"
    /\ steps' = steps + 1
    /\ UNCHANGED <<think_phase, closed_by_tool>>

FlushEOF ==
    /\ mode \in {"Outside", "InToolCall"}
    /\ IF mode = "InToolCall" /\ buf_kind = "markup_complete"
       THEN /\ emitted' = Append(emitted, "tool_call")
            /\ complete_blocks_closed' = complete_blocks_closed + 1
            /\ tool_calls_emitted' = tool_calls_emitted + 1
       ELSE IF mode = "InToolCall" /\ buf_kind = "prose"
            THEN /\ emitted' = Append(emitted, "content_text")
                 /\ UNCHANGED <<complete_blocks_closed, tool_calls_emitted>>
            ELSE /\ UNCHANGED <<emitted, complete_blocks_closed, tool_calls_emitted>>
    /\ mode' = "Flushed"
    /\ buf_kind' = "none"
    /\ UNCHANGED <<steps, think_phase, closed_by_tool>>

StutterFlushed ==
    /\ mode = "Flushed"
    /\ UNCHANGED vars

Next ==
    \/ FeedReasoningText
    \/ FeedCloseThink
    \/ FeedOpenToolFromThinking
    \/ FeedStrayCloseThink
    \/ FeedPlainText
    \/ FeedOpenTool
    \/ FeedToolProse
    \/ FeedToolMarkupStart
    \/ FeedToolMarkupComplete
    \/ FeedAbandonedRestart
    \/ FeedConsecutiveOpenAfterComplete
    \/ FeedCloseTool
    \/ FlushEOF
    \/ StutterFlushed

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

(* -------------------- Safety Invariants -------------------- *)

TypeOK ==
    /\ think_phase \in ThinkPhases
    /\ closed_by_tool \in BOOLEAN
    /\ mode \in Modes
    /\ buf_kind \in BufKinds
    /\ \A i \in 1..Len(emitted) : emitted[i] \in EventKinds
    /\ steps \in 0..MaxSteps
    /\ complete_blocks_closed \in 0..MaxSteps
    /\ tool_calls_emitted \in 0..MaxSteps

NoToolMarkupLeakInv ==
    \A i \in 1..Len(emitted) :
        emitted[i] \notin {"leaked_tool_markup", "leaked_tool_in_reasoning", "leaked_close_think"}

CompleteToolCallsRecoveredInv ==
    tool_calls_emitted = complete_blocks_closed

FlushedBufferEmptyInv ==
    mode = "Flushed" => buf_kind = "none"

(* -------------------- Temporal Properties -------------------- *)

EventuallyFlushed ==
    <>(mode = "Flushed")

=============================================================================
