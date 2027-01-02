# PocketRotor convergence R01 - E5 offline receipt review

Acceptance class: **offline receipt consistency only**. Field acceptance:
**HELD_FIELD**. No manual workflow dispatch, checkpoint bytes read, model
execution, native attestation, weight transfer, speedup, or engine change.

Use two existing local E5 report/capture JSON files (no overwrite, bounded
2 MiB per file):

    python -m scripts.pocketrotor_e5_review --report report.json --capture capture.json

The original E5 and E5-A runner and manual authorization are unchanged.
The review uses the existing route validator, pinned checkpoint hash gate,
E2 converter and E2 arithmetic. It checks the exact E5 report shape and
labels, pin/version, declared bytes and feasibility, 24 layers x 64 steps
x ordered top-8 records, chronological traversal, both holdouts and
recomputed digests/results for layers 0/6/12/18/23 under a 12-expert logical
cache with one speculative slot. Native-class tiny CPU smoke receipts
are a separate two-layer synthetic class; the historical smoke report
has no capture hash, so this is not a cryptographic link to a smoke run.

Duplicate full-layer holdout route sequences or complete training spans
are conservatively held. They do not establish token/text reuse: separate
inputs may route identically. Public text fingerprints identify the frozen
source constants, not actual tokenized input. Reported expert sizes/counts,
checkpoint hash, native input parity and execution are runner declarations.
A fabricated mutually consistent pair may pass. The review emits current
raw file and canonical hashes to compare against separately retained
receipts, not proof of independent provenance. Actual field clearance needs
separate owner authorization and independently attributable run/artifact
and runtime evidence. No field clearance is conferred here.

Intake at 221ac8391e10ec95b709f98490477f51dd824dfa:
ordinary CPU CI 52612432529 passed, 685 passed/3 CUDA operator skips;
historical native E4 and E5 class-smoke runs 40936114787 and 40942603661
were successful at different exact heads (E4 also had failure 40935899162).
The public E5 pretrained manual workflow history returned zero runs.
Existing native-class synthetic evidence must not be counted as pretrained
execution. No new pretrained or physical run was requested or started.
