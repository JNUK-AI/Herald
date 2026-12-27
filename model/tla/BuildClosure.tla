--------------------------- MODULE BuildClosure ---------------------------
EXTENDS FiniteSets, Naturals

(* REQ-007-01..03, REQ-010. Explore transitive dependencies independently
   for each build root, including each reusable library. CMake checks the
   concrete direct edges at configure time. OS facilities include dlopen. *)
Libraries == {"sse","json","http","gguf","tokenizer","speculative","compute","opencl"}
Applications == {"herald","herald_core","herald_tests","herald_bench","coverage"}
System == {"ISO C++23","POSIX"}
Roots == Libraries \cup Applications

Links(t) ==
    CASE t = "herald_core" -> Libraries
      [] t \in {"herald","herald_tests"} -> {"herald_core"}
      [] t = "herald_bench" -> {"compute","opencl","gguf"}
      [] t = "coverage" -> {"http","json"}
      [] t = "opencl" -> {"compute","POSIX"}
      [] t \in {"tokenizer","compute"} -> {"gguf"}
      [] t \in Libraries -> {"ISO C++23"}
      [] OTHER -> {}

VARIABLES root, reached
vars == <<root, reached>>
Init == /\ root \in Roots
        /\ reached = {root}
Expand == reached \cup UNION {Links(t) : t \in reached}
Next == /\ root' = root
        /\ reached' = Expand
Spec == Init /\ [][Next]_vars /\ WF_vars(Next)
ApprovedDependencies == reached \subseteq (Roots \cup System)
LibraryIsolation == root \in Libraries => reached \subseteq (Libraries \cup System)
ServerTests == root = "herald_tests" => reached \cap Applications \subseteq {root,"herald_core"}
CoverageTests == root = "coverage" => reached \cap Applications = {root}
Complete == <>(reached = Expand /\ "ISO C++23" \in reached)
===========================================================================
