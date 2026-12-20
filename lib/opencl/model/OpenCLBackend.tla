--------------------------- MODULE OpenCLBackend ----------------------------
(*
 * Standalone formal specification for the reusable lib/opencl dlopen runtime
 * and device resource lifecycle.
 * Scoped strictly to Herald requirements: REQ-008, REQ-009, REQ-010, REQ-011.
 * Covers library requirements: OCL-001, OCL-002, OCL-003.
 *
 * Normative references:
 *   - POSIX.1-2024 (dlopen / dlsym / dlclose)
 *   - Khronos OpenCL 1.2 / 3.0 specification
 *)
EXTENDS Naturals, TLC

CONSTANT MaxBuffers, MaxOps

Phases == {"Unloaded", "Loaded", "Ready", "Closed"}

VARIABLES
    phase,
    lib_loaded,
    context_live,
    program_built,
    live_buffers,
    ops_run,
    icd_present,
    build_ok

vars == <<phase, lib_loaded, context_live, program_built, live_buffers, ops_run, icd_present, build_ok>>

Init ==
    /\ phase = "Unloaded"
    /\ lib_loaded = FALSE
    /\ context_live = FALSE
    /\ program_built = FALSE
    /\ live_buffers = 0
    /\ ops_run = 0
    /\ icd_present \in BOOLEAN
    /\ build_ok \in BOOLEAN

DlopenFail ==
    /\ phase = "Unloaded"
    /\ ~icd_present
    /\ phase' = "Closed"
    /\ UNCHANGED <<lib_loaded, context_live, program_built, live_buffers, ops_run, icd_present, build_ok>>

DlopenOk ==
    /\ phase = "Unloaded"
    /\ icd_present
    /\ lib_loaded' = TRUE
    /\ phase' = "Loaded"
    /\ UNCHANGED <<context_live, program_built, live_buffers, ops_run, icd_present, build_ok>>

BuildFail ==
    /\ phase = "Loaded"
    /\ ~build_ok
    /\ lib_loaded' = FALSE
    /\ phase' = "Closed"
    /\ UNCHANGED <<context_live, program_built, live_buffers, ops_run, icd_present, build_ok>>

InitDeviceAndBuild ==
    /\ phase = "Loaded"
    /\ build_ok
    /\ context_live' = TRUE
    /\ program_built' = TRUE
    /\ phase' = "Ready"
    /\ UNCHANGED <<lib_loaded, live_buffers, ops_run, icd_present, build_ok>>

AllocBuffer ==
    /\ phase = "Ready"
    /\ live_buffers < MaxBuffers
    /\ ops_run < MaxOps
    /\ live_buffers' = live_buffers + 1
    /\ ops_run' = ops_run + 1
    /\ UNCHANGED <<phase, lib_loaded, context_live, program_built, icd_present, build_ok>>

DispatchKernel ==
    /\ phase = "Ready"
    /\ live_buffers > 0
    /\ ops_run < MaxOps
    /\ ops_run' = ops_run + 1
    /\ UNCHANGED <<phase, lib_loaded, context_live, program_built, live_buffers, icd_present, build_ok>>

FreeBuffer ==
    /\ phase = "Ready"
    /\ live_buffers > 0
    /\ live_buffers' = live_buffers - 1
    /\ UNCHANGED <<phase, lib_loaded, context_live, program_built, ops_run, icd_present, build_ok>>

Shutdown ==
    /\ phase = "Ready"
    /\ live_buffers = 0
    /\ program_built' = FALSE
    /\ context_live' = FALSE
    /\ lib_loaded' = FALSE
    /\ phase' = "Closed"
    /\ UNCHANGED <<live_buffers, ops_run, icd_present, build_ok>>

StutterClosed ==
    /\ phase = "Closed"
    /\ UNCHANGED vars

Next ==
    \/ DlopenFail
    \/ DlopenOk
    \/ BuildFail
    \/ InitDeviceAndBuild
    \/ AllocBuffer
    \/ DispatchKernel
    \/ FreeBuffer
    \/ Shutdown
    \/ StutterClosed

Spec == Init /\ [][Next]_vars /\ WF_vars(Next)

(* -------------------- Safety Invariants -------------------- *)

TypeOK ==
    /\ phase \in Phases
    /\ lib_loaded \in BOOLEAN
    /\ context_live \in BOOLEAN
    /\ program_built \in BOOLEAN
    /\ live_buffers \in 0..MaxBuffers
    /\ ops_run \in 0..MaxOps
    /\ icd_present \in BOOLEAN
    /\ build_ok \in BOOLEAN

ReadyRequiresProgramAndLibInv ==
    phase = "Ready" => (lib_loaded /\ context_live /\ program_built)

ClosedReleasesAllInv ==
    phase = "Closed" => (~lib_loaded /\ ~context_live /\ ~program_built /\ live_buffers = 0)

(* -------------------- Temporal Properties -------------------- *)

EventuallyClosedCleanly ==
    <>(phase = "Closed" /\ ~lib_loaded /\ live_buffers = 0)

=============================================================================
