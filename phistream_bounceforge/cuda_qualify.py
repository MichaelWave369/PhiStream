"""R005 operator-local CUDA qualification. No full GPU training or fallback."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

MIB = 1024**2
GIB = 1024**3
DEVICE_NAME = "NVIDIA GeForce RTX 5070"
RESERVE_BYTES = 2 * GIB
MIN_FREE_BYTES = 3 * GIB
ALLOCATOR_CAP_BYTES = 256 * MIB
CUDA_RTOL = 1e-8
CUDA_ATOL = 1e-10
SCHEMA = "bounceforge.cuda.qualify.v1"
AUTHORITY = "RESEARCH_ONLY_NOT_A_RELEASE"


def plan():
    return {"schema": SCHEMA, "status": "PLAN_ONLY", "authority": AUTHORITY,
            "target_device_name": DEVICE_NAME, "device_total_range_bytes": [11*GIB, 13*GIB],
            "minimum_free_bytes": MIN_FREE_BYTES, "minimum_post_free_bytes": RESERVE_BYTES,
            "torch_allocator_cap_bytes": ALLOCATOR_CAP_BYTES,
            "fixture": {"arms": 2, "updates_per_arm": 4, "hidden": 12, "batch": 16,
                        "dtype": "float64", "rtol": CUDA_RTOL, "atol": CUDA_ATOL},
            "cuda_probed": False, "cuda_fixture_started": False,
            "automatic_training_authorized": False, "exclusive_gpu_reservation_verified": False}


def valid_int(v, low, high):
    return type(v) is int and low <= v <= high


def check_snapshot(s, index):
    """Pure policy over observations. Does not establish identity or reservation."""
    reasons = []
    if type(s) is not dict or not valid_int(index, 0, 31):
        return ["INVALID_OBSERVATION"]
    if not valid_int(s.get("index"), index, index):
        reasons.append("DEVICE_INDEX_MISMATCH")
    if s.get("name") != DEVICE_NAME:
        reasons.append("DEVICE_NAME_MISMATCH")
    capability=s.get("compute_capability")
    if type(capability) is not list or len(capability)!=2 or not all(valid_int(v,0,99) for v in capability):
        reasons.append("INVALID_COMPUTE_CAPABILITY")
    total = s.get("total_bytes")
    physical_total = s.get("reported_device_total_bytes")
    if not valid_int(total, 11*GIB, 13*GIB) or not valid_int(physical_total, 11*GIB, 13*GIB):
        reasons.append("UNEXPECTED_DEVICE_MEMORY")
    free = s.get("free_bytes")
    if not valid_int(total, 1, 13*GIB) or not valid_int(free, 0, total):
        reasons.append("INVALID_FREE_MEMORY")
    elif free < MIN_FREE_BYTES:
        reasons.append("INSUFFICIENT_FREE_VRAM")
    if not valid_int(s.get("process_allocated_bytes"), 0, 0) or not valid_int(s.get("process_reserved_bytes"), 0, 0):
        reasons.append("PROCESS_ALREADY_HAS_CUDA_ALLOCATIONS")
    return reasons


def observe(torch, index):
    # Explicitly invoked only after operator approval. CUDA runtime queries
    # may create a context. Visible indices may be remapped by the environment.
    if not valid_int(index, 0, 31):
        raise ValueError("invalid selected CUDA index")
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise RuntimeError("selected CUDA device unavailable")
    p = torch.cuda.get_device_properties(index)
    free, total = torch.cuda.mem_get_info(index)
    return {"index": index, "name": p.name, "compute_capability": [int(p.major), int(p.minor)],
            "free_bytes": int(free), "total_bytes": int(total),
            "reported_device_total_bytes": int(p.total_memory),
            "process_allocated_bytes": int(torch.cuda.memory_allocated(index)),
            "process_reserved_bytes": int(torch.cuda.memory_reserved(index))}


def source_digests():
    root = Path(__file__).parent
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest()
            for name in ("cuda_qualify.py", "torch_cpu.py", "model.py", "data.py")}


def run_qualification(torch, index, *, probe_only, approved, confirmed_wavelab, confirmed_quiescent):
    """Dedicated approved diagnostic process only; no persistent allocations requested."""
    if approved is not True or confirmed_wavelab is not True or confirmed_quiescent is not True:
        raise ValueError("operator confirmations required")
    report = plan()
    report.update({"status": "BLOCKED", "operator_declared_wavelab": True,
                   "operator_declared_quiescent": True,
                   "torch_version": str(torch.__version__), "source_sha256": source_digests()})
    # Truthful even if observation errors after partially initializing CUDA.
    report["cuda_probed"] = True
    before = observe(torch, index)
    report["initial_observation"] = before
    reasons = check_snapshot(before, index)
    if reasons:
        report["reasons"] = reasons
        return report
    if probe_only:
        report["status"] = "OBSERVED_READY_FOR_REVIEW_ONLY"
        return report

    from .torch_cpu import _TorchFixtureModel, _compare_fixture, parity_gate
    report["cpu_parity"] = parity_gate()
    # Fresh observation after CPU reference gate. No stale receipt can
    # authorize execution. Check selected device identity again.
    fresh = observe(torch, index)
    report["pre_fixture_observation"] = fresh
    reasons = check_snapshot(fresh, index)
    for key in ("name", "compute_capability", "reported_device_total_bytes", "total_bytes"):
        if fresh.get(key) != before.get(key):
            reasons.append("DEVICE_OBSERVATION_CHANGED")
            break
    if reasons:
        report["reasons"] = reasons
        return report
    # A per-process caching-allocator cap only; driver context and other
    # processes are not bounded. Run in an isolated CLI process, not Vessie.
    with torch.cuda.device(index):
        fraction = ALLOCATOR_CAP_BYTES / fresh["reported_device_total_bytes"]
        torch.cuda.set_per_process_memory_fraction(fraction, index)
        torch.cuda.reset_peak_memory_stats(index)
        report["cuda_fixture_started"] = True
        start = time.monotonic()
        def factory(*args, **kwargs):
            model = _TorchFixtureModel(*args, **kwargs, device=f"cuda:{index}")
            if not all(v.device.type=="cuda" and v.device.index==index and v.dtype==torch.float64
                       for v in model.p.values()):
                raise ArithmeticError("fixture parameters not on selected CUDA device")
            return model
        maxima, stress = _compare_fixture(factory, CUDA_RTOL, CUDA_ATOL)
        torch.cuda.synchronize(index)
        report["fixture_wall_seconds"] = time.monotonic()-start
        report["cuda_fixture"] = {"max_abs_differences": maxima, "clipping_stress_exercised": stress,
                                  "comparison": "SAME_CPU_NUMPY_REFERENCE_AS_CPU_PARITY"}
        peak_allocated = int(torch.cuda.max_memory_allocated(index))
        peak_reserved = int(torch.cuda.max_memory_reserved(index))
        report["torch_peak_allocated_bytes"] = peak_allocated
        report["torch_peak_reserved_bytes"] = peak_reserved
        post = observe(torch, index)
        report["post_fixture_observation"] = post
    # Demand evidence of actual allocator use and preserve the free reserve.
    if not (0 < peak_allocated <= peak_reserved <= ALLOCATOR_CAP_BYTES):
        report["reasons"] = ["ALLOCATOR_PEAK_OUTSIDE_POLICY"]
        return report
    if any(post.get(k) != fresh.get(k) for k in ("index","name","compute_capability","total_bytes","reported_device_total_bytes")):
        report["reasons"] = ["POST_DEVICE_OBSERVATION_CHANGED"]
        return report
    if not valid_int(post.get("free_bytes"), RESERVE_BYTES, post["total_bytes"]):
        report["reasons"] = ["POST_FIXTURE_RESERVE_NOT_OBSERVED"]
        return report
    report["status"] = "PASS_BOUNDED_CUDA_FIXTURE"
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="offline policy only; no Torch import")
    for cmd in ("probe", "qualify"):
        parser = sub.add_parser(cmd)
        parser.add_argument("--device-index", type=int, required=True)
        parser.add_argument("--confirm-wavelab", action="store_true")
        parser.add_argument("--confirm-quiescent", action="store_true",
                            help="operator declares GPU free of competing jobs; not a verified reservation")
        parser.add_argument("--approve-probe" if cmd=="probe" else "--approve-diagnostic",
                            action="store_true")
    a = p.parse_args()
    if a.cmd == "plan":
        print(json.dumps(plan(), indent=2))
        return
    approved = a.approve_probe if a.cmd=="probe" else a.approve_diagnostic
    if not (approved and a.confirm_wavelab and a.confirm_quiescent and valid_int(a.device_index,0,31)):
        p.error("explicit approval, WaveLab/quiescent declarations and bounded device index required")
    try:
        import torch
    except (ImportError, OSError, RuntimeError) as exc:
        p.exit(2, f"Torch unavailable ({type(exc).__name__}); no fallback.\n")
    try:
        result = run_qualification(torch, a.device_index, probe_only=a.cmd=="probe", approved=approved,
                                   confirmed_wavelab=a.confirm_wavelab,
                                   confirmed_quiescent=a.confirm_quiescent)
    except (RuntimeError, ArithmeticError, ValueError, OSError) as exc:
        # Never emit a pass after a failed query, allocation or parity check.
        p.exit(2, f"CUDA diagnostic rejected ({type(exc).__name__}); no fallback.\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["status"] == "BLOCKED":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
