# PocketRotor Phase 05B — frozen residency policy study

Continue merged Phase 05A without changing the observer, tier replay or decoder.
Choose a window only on calibration data, then score the selected policy on
a separate capture under exactly the same retained-copy budgets.

PowerShell example (use distinct locally obtained packed selection captures):

~~~powershell
py -m phistream.pocketrotor_policy_study calibrate --capture calibration.json --hot-bytes 536870912 --warm-bytes 1073741824 > plan.json
py -m phistream.pocketrotor_policy_study evaluate --plan plan.json --calibration calibration.json --held-out held.json
~~~

Use a new output filename; shell redirection can overwrite an existing file.
Record the plan hash before obtaining or reviewing evaluation results. The
tool itself cannot prove that chronology. It recomputes the plan from the
original calibration capture and rejects mismatches. Fixed history windows
are 1, 4, 16, 32, 64 layer events. Objective: equal-weight sum of logical
bytes on the two links; ties choose the smallest window. This is an explicit
research assumption, not a latency or energy objective. Calibration is
limited to 10000 layer events. Budgets remain fixed, not jointly optimized.

Evaluation uses only the frozen window and the ordinary recency baseline.
It reports signed differences per link and in total, plus whether both
links are nonworse. Negative and tied outcomes are retained. There is no
automatic promotion, even for a positive result. The underlying replay
uses past/current unordered sets, never future selections.

Matching manifests and distinct capture IDs are required; exact copies and
exact contiguous copies of either whole capture are rejected, ignoring token
ordinals. These conservative checks may also reject independently captured
identical workloads. They do not establish independence, detect all overlap,
or authenticate backend provenance. Use separate workloads and retain a
local predeclared plan. No real Qwen measurements are included.

All results model logical traffic and retained bytes only. No physical memory
allocations, latency, throughput, routing changes, speculative transfers,
or inference. Next: bounded transfer adapter and parity on actual tensors,
with real held-out trace evidence as a separate operator gate.

Ledger Above Ego.
