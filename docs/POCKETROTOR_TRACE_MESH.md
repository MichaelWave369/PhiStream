# PocketRotor Trace Mesh — Operation Living Weights

This independent trace-replay lane preserves E0 and the existing E1 balanced
real-checkpoint protocol. No tensor reads, inference, downloads, CUDA,
production integration or timing claims.

Run `python -m phistream.pocketrotor_trace` for the deterministic synthetic
demonstration, or `python -m phistream.pocketrotor_trace --trace local.json`
for explicitly selected local metadata. JSON contains exactly four fields:
`sizes` (address to execution bytes), `train` and `evaluate` (ordered
lists of requested addresses), and `budget` (bytes). Use disjoint
training/evaluation captures from the same model and routing implementation.
The tool cannot authenticate trace provenance or enforce dataset separation.

Three fresh-cache arms receive identical evaluation requests: ordinary LRU,
exact-transition prefetch, and parent-bubble backoff prefetch. The predictor
is frozen from training, with minimum two observations and strict majority.
Speculation only fills free space, never evicts to prefetch. Demand LRU can
evict unused predictions. All speculative bytes are charged, including
unused bytes. Hits alone are not a speed or traffic improvement.

The synthetic fixture intentionally demonstrates an unseen sibling whose
parent history predicts its successor. This is a constructed positive control,
not evidence for MoE models. Include negative, random and distribution-shift
traces in evaluation. Record demand misses, total logical transfer bytes,
unused prefetches and peak resident bytes. These are modeled bytes, not
physical PCIe or disk traffic; no latency or overlap is simulated.

Next: capture actual ordered expert requests without changing native routing,
compare frozen held-out traces, then independently gate any runtime adapter
on output parity, measured throughput and memory. No Qwen/GGUF support is
claimed here.

Ledger Above Ego.
