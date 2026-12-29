# ΦGPUCompile R001 — GPU compilation research intake

Status: PROPOSED / NOT EXECUTED. Separate from inference and training. No dependency, daemon, GPU reservation, automatic execution or production integration is added.

## Upstream evidence
- [gpucc](https://github.com/kklemon/gpucc), MIT, experimental CUDA C99/GNU-C compiler targeting x86-64 ELF on Linux.
- [Architecture](https://github.com/kklemon/gpucc/blob/master/docs/architecture.md), [benchmarks](https://github.com/kklemon/gpucc/blob/master/docs/benchmarks.md), [daemon](https://github.com/kklemon/gpucc/blob/master/docs/daemon.md).
- Upstream README inspected 2026-12-29, blob 44080f81abeb401ecd3ed0a45ab14d0a332d02bd. Author-reported RTX 3090 warm-daemon C compilation: Linux SMP 1.46M LOC ~0.56s vs GCC -j32 EPYC ~27.6s; SQLite ~0.06s vs ~3.8s. Not independent replication, not full linked build timing, not a PhiStream result. Output code can be 2–7x slower than GCC -O2 on compute-heavy loops. Complex inline assembly has a host fallback. No C++ support claimed.

## Architectural relevance
Parallel prefix scans, structural indexing, work stealing and reusable GPU-resident header state are useful research patterns for PhiStream's existing memory-tiering and reusable-buffer work. They do not directly accelerate Python inference or establish cross-GPU scaling. Potential future consumers: PhiConstruct's native C fixtures and PhiHome's isolated build workers, subject to separate integration approval.

## Qualification ladder
1. R001 (this document): intake only.
2. R002: operator-approved read-only toolchain/driver/VRAM preflight; WaveLab RTX 5070, Linux or WSL2 candidate (WSL2 compatibility unverified); optional RTX 3060 replication separately. Use D: for local workspace where practicable. Record CUDA toolkit, driver, GPU architecture and upstream immutable commit; inspect source and build scripts before executing. No automatic install.
3. R003: explicitly approved isolated scratch build and upstream tests; no network or credentials during fixture execution; bounded resources and timeout. Begin with original small C99 fixtures including arithmetic, structs, function calls and separate translation units. Compare defined behavior with GCC; failures block progression.
4. R004: paired CPU/GPU benchmark on same host, same input, separately record GCC -O0 and -O2; at least 12 balanced randomized pairs per condition. Measure cold and warm processes separately, object compilation, linking and total wall time, binary runtime, size, peak host RAM and GPU memory. Record unsupported cases, fallback and failures; retain raw samples and medians. No speedup claim without receipts.
5. R005: independent replay and optional second-node replication. Only then propose an explicit compiler adapter; default remains existing toolchain.

## Proposed receipt
Schema PHI_GPU_COMPILE_TRIAL_V1 (not implemented): upstream commit, fixture SHA256, compiler versions and flags, GPU/CPU identity, environment, trial order/seed, cold/warm state, phase timings, exit codes, output hashes, semantic comparison, resource peaks, fallback, timeout, failure reason. No private paths or credentials in shared receipts. Object hashes are provenance, not a requirement for cross-compiler semantic equivalence.

## Safety / scheduling
GPU compiler competes with Ollama and other GPU workloads. Require fresh memory observation, explicit operator-selected device, bounded run and exclusive experimental allocation; abort on conflict. Never silently fall back or promote generated binaries. Daemon disabled by default; any warm test needs separate approval and teardown. No kernel boot on host; later kernel tests only in isolated disposable QEMU guest after review. No existing PhiStream runtime or scheduler change.

## Acceptance
Correctness before speed. All declared fixtures must pass semantic parity; retain failures and distinguish unsupported features. Report compilation and runtime tradeoff separately; do not extrapolate RTX 3090 numbers to RTX 5070/3060. This intake has no executable code and no measured local results.
