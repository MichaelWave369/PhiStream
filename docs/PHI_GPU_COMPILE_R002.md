# ΦGPUCompile R002 — offline preflight declaration review

This repository-only candidate validates a bounded, operator-supplied JSON declaration. It does not probe devices, execute commands, install dependencies, verify source review, authenticate hardware, or authorize R003. No runtime integration.

Run `python scripts/gpucc_preflight_plan.py declaration.json`. Example synthetic declaration (not a hardware receipt):

```json
{"schema":"PHI_GPU_COMPILE_PREFLIGHT_V1","upstream_commit":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","gpu":"RTX 5070","environment":"wsl2-x86_64","driver":"1.2","cuda_toolkit":"12.8","free_vram_mib":4096,"source_reviewed":true}
```

Exit 0 means structurally valid declaration only; exit 2 means invalid. The version fields are numeric dotted strings, not compatibility checks. The memory field is a bounded declaration, not a fit estimate. Unknown fields and duplicate JSON keys are rejected. No private paths are emitted. Both outcomes explicitly deny hardware verification and execution authorization.

Next gate: separate operator approval for read-only local observations, immutable upstream revision and source review, fresh memory and workload conflict assessment. WSL2 support remains unverified. R003 remains blocked until actual local evidence and separate approval. Tests use synthetic CPU-only data.
