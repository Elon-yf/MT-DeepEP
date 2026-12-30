// Private Qwen4 host-only binding of the unchanged PR #1 disjoint planner.
#include "pr1/native/csrc/admission_search_bindings.hpp"
PYBIND11_MODULE(q4_pr1_cpu, m) { probeep_cpu_score::bind_admission_search(m); }
