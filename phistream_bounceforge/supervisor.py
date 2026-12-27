"""R006 CPU-only supervised rehearsal and structural R005 receipt review.

No CUDA execution path, live broker, model registration or Home integration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from . import cuda_qualify as cuda
from .event_bridge import bounded_bytes, inspect_recording, json_object, RUN

SCHEMA = "bounceforge.supervisor.v1"
AUTHORITY = "RESEARCH_ONLY_NOT_A_RELEASE"
MAX_RECEIPT = 256 * 1024
TIMEOUT_SECONDS = 60
FIXED = {"steps":12,"seed":369,"dataset_seed":369,"hidden":12,"depth":2,
         "batch":16,"lr":.003,"every":5}
METRIC_KEYS = {"logits","loss","gradient","gradient_norm","weights"}


def plan():
    return {"schema":SCHEMA,"status":"GPU_BLOCKED_PHYSICAL_QUALIFICATION_REQUIRED",
            "authority":AUTHORITY,"gpu_launch_enabled":False,"gpu_authorized":False,
            "hardware_attested":False,"rehearsal_backend":"numpy-cpu",
            "rehearsal_config":dict(FIXED),"child_timeout_seconds":TIMEOUT_SECONDS,
            "automatic_training_authorized":False}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(v):
    return type(v) in (int,float) and 0 <= v <= 1e12 and math.isfinite(v)


def parity_metrics(value):
    return (type(value) is dict and set(value)==METRIC_KEYS
            and all(finite(v) for v in value.values()))


def stress(value):
    return type(value) is dict and set(value)=={"baseline","anc"} and all(v is True for v in value.values())


def exact_observation(value):
    return type(value) is dict and set(value)=={
        "index","name","compute_capability","free_bytes","total_bytes",
        "reported_device_total_bytes","process_allocated_bytes","process_reserved_bytes"}


def review_qualification(path):
    """Check current source and internal record consistency, NOT authenticity."""
    raw=bounded_bytes(Path(path),MAX_RECEIPT)
    r=json_object(raw)
    require(r.get("status")=="PASS_BOUNDED_CUDA_FIXTURE","QUALIFICATION_NOT_PASS")
    expected=cuda.plan()
    base_overrides={"status":"PASS_BOUNDED_CUDA_FIXTURE","cuda_probed":True,"cuda_fixture_started":True}
    expected.update(base_overrides)
    extra={"operator_declared_wavelab","operator_declared_quiescent","torch_version","source_sha256",
           "initial_observation","cpu_parity","pre_fixture_observation","fixture_wall_seconds",
           "cuda_fixture","torch_peak_allocated_bytes","torch_peak_reserved_bytes","post_fixture_observation"}
    require(set(r)==set(expected)|extra
            and all(json.dumps(r[k],sort_keys=True)==json.dumps(v,sort_keys=True)
                    for k,v in expected.items()),"R005_POLICY_MISMATCH")
    require(r.get("operator_declared_wavelab") is True and r.get("operator_declared_quiescent") is True,
            "MISSING_OPERATOR_DECLARATIONS")
    require(r.get("source_sha256")==cuda.source_digests(),"STALE_OR_MISMATCHED_SOURCE")
    require(type(r.get("torch_version")) is str and 0<len(r["torch_version"])<=100,"INVALID_VERSION")
    before, fresh, post=(r.get(k) for k in ("initial_observation","pre_fixture_observation","post_fixture_observation"))
    require(all(exact_observation(v) for v in (before,fresh,post)),"INVALID_OBSERVATIONS")
    index=before["index"]
    require(not cuda.check_snapshot(before,index) and not cuda.check_snapshot(fresh,index),"PRE_FIXTURE_POLICY")
    identity=("index","name","compute_capability","total_bytes","reported_device_total_bytes")
    require(all(fresh[k]==before[k]==post[k] for k in identity),"DEVICE_OBSERVATION_MISMATCH")
    require(cuda.valid_int(post["free_bytes"],cuda.RESERVE_BYTES,post["total_bytes"]),"POST_RESERVE")
    allocated,reserved=r.get("torch_peak_allocated_bytes"),r.get("torch_peak_reserved_bytes")
    require(cuda.valid_int(allocated,1,cuda.ALLOCATOR_CAP_BYTES)
            and cuda.valid_int(reserved,allocated,cuda.ALLOCATOR_CAP_BYTES),"PEAK_POLICY")
    require(cuda.valid_int(post["process_allocated_bytes"],0,allocated)
            and cuda.valid_int(post["process_reserved_bytes"],post["process_allocated_bytes"],reserved),
            "POST_ALLOCATOR_COUNTERS")
    cpu=r.get("cpu_parity")
    require(type(cpu) is dict and cpu.get("schema")=="bounceforge.torch.cpu.parity.v1"
            and cpu.get("status")=="PASS_SYNTHETIC_CPU_PARITY"
            and cpu.get("backend")=="torch-cpu" and cpu.get("device")=="CPU" and cpu.get("dtype")=="float64"
            and cpu.get("torch_version")==r["torch_version"]
            and type(cpu.get("arms")) is int and cpu["arms"]==2
            and type(cpu.get("updates_per_arm")) is int and cpu["updates_per_arm"]==4
            and cpu.get("rtol")==1e-9 and cpu.get("atol")==1e-11
            and cpu.get("cuda_probed") is False and cpu.get("authority")==AUTHORITY
            and parity_metrics(cpu.get("max_abs_differences"))
            and stress(cpu.get("clipping_stress_exercised")),"CPU_PARITY_RECORD")
    gpu=r.get("cuda_fixture")
    require(type(gpu) is dict and gpu.get("comparison")=="SAME_CPU_NUMPY_REFERENCE_AS_CPU_PARITY"
            and parity_metrics(gpu.get("max_abs_differences"))
            and stress(gpu.get("clipping_stress_exercised")),"CUDA_PARITY_RECORD")
    require(finite(r.get("fixture_wall_seconds")),"FIXTURE_TIME")
    # Do not project arbitrary receipt text or claim numeric parity was replayed.
    return {"schema":SCHEMA,"status":"R005_RECORD_CONSISTENT_REVIEW_REQUIRED",
            "authority":AUTHORITY,"receipt_sha256":hashlib.sha256(raw).hexdigest(),
            "current_source_matched":True,"selected_device_index":index,
            "reported_device_name":cuda.DEVICE_NAME,"reported_peak_reserved_bytes":reserved,
            "hardware_attested":False,"receipt_authenticity_verified":False,
            "numerical_parity_replayed":False,"gpu_launch_enabled":False,
            "gpu_authorized":False,"automatic_training_authorized":False,
            "exclusive_gpu_reservation_verified":False}


def write_receipt(root, value):
    tmp=root/"supervisor.json.tmp"
    with tmp.open("x",encoding="utf-8") as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write("\n")
    os.replace(tmp,root/"supervisor.json")


def _run_child(root):
    output=root/"worker"
    args=[sys.executable,"-m","phistream_bounceforge","train","--output",str(output),
          "--backend","numpy","--approve"]
    for k,v in FIXED.items():
        args.extend(("--"+k.replace("_","-"),str(v)))
    env=os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"})
    with (root/"stdout.log").open("xb") as stdout,(root/"stderr.log").open("xb") as stderr:
        return subprocess.run(args,env=env,stdout=stdout,stderr=stderr,
                              shell=False,timeout=TIMEOUT_SECONDS,check=False).returncode


def _verify_worker(root):
    # Only inspect the unique child-owned output; never trust stdout as a path.
    output=root/"worker"
    require(output.is_dir() and not output.is_symlink(),"MISSING_WORKER_OUTPUT")
    entries=list(output.iterdir())
    require(len(entries)==1 and entries[0].is_dir() and not entries[0].is_symlink()
            and RUN.fullmatch(entries[0].name),"UNEXPECTED_WORKER_OUTPUT")
    run=entries[0]
    snapshot=inspect_recording(run)
    require(snapshot["status"]=="RECORDED_COMPLETE_HASH_BOUND","INCOMPLETE_WORKER_RECORDING")
    from .__main__ import config_for, read_json, verified_model
    from .data import arrays
    import numpy as np
    cfg=read_json(run/"config.json")
    require(cfg==config_for(*(FIXED[k] for k in ("steps","seed","dataset_seed","hidden","depth","batch","lr","every"))),
            "WORKER_CONFIG_MISMATCH")
    receipt=read_json(run/"receipt.json")
    require(receipt.get("backend",{}).get("name")=="numpy","UNEXPECTED_WORKER_BACKEND")
    x,y=arrays(read_json(run/"dataset.json")["holdout"])
    for arm in ("baseline","anc"):
        model=verified_model(run,arm)
        loss,accuracy=model.loss(x,y)
        observed=receipt["arms"][arm]["final"]
        require(np.isclose(loss,observed["holdout_loss"],rtol=1e-10,atol=1e-12)
                and accuracy==observed["holdout_accuracy"],"WORKER_REPLAY_MISMATCH")
    return {"worker_run_id":run.name,"event_count":snapshot["event_count"],
            "worker_receipt_sha256":hashlib.sha256((run/"receipt.json").read_bytes()).hexdigest(),
            "checkpoint_replay_passed":True,"recording_hash_bound":True}


def rehearse(workspace, *, approved):
    require(approved is True,"REHEARSAL_APPROVAL_REQUIRED")
    workspace=Path(workspace)
    require(workspace.is_dir() and not workspace.is_symlink(),"SELECT_EXISTING_LOCAL_WORKSPACE")
    root=workspace.resolve()/("supervised-"+uuid.uuid4().hex[:12])
    root.mkdir(exist_ok=False)
    result=plan()
    result.update({"status":"CPU_REHEARSAL_STARTED","supervisor_id":root.name,
                   "checkpoint_replay_passed":False,"recording_hash_bound":False})
    write_receipt(root,result)
    started=time.monotonic()
    try:
        code=_run_child(root)
        result["child_exit_code"]=code
        if code==0:
            result.update(_verify_worker(root))
            result["status"]="CPU_REHEARSAL_VERIFIED"
        else:
            result["status"]="CPU_REHEARSAL_CHILD_FAILED"
    except subprocess.TimeoutExpired:
        result["status"]="CPU_REHEARSAL_TIMEOUT"
    except KeyboardInterrupt:
        result["status"]="CPU_REHEARSAL_INTERRUPTED"
    except (OSError,ValueError,ArithmeticError,RuntimeError,ImportError,KeyError,TypeError) as exc:
        result.update({"status":"CPU_REHEARSAL_REJECTED","error_type":type(exc).__name__})
    result["elapsed_seconds"]=time.monotonic()-started
    write_receipt(root,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("plan",help="offline GPU-blocked policy")
    review=sub.add_parser("review",help="structural R005 receipt review, no device access")
    review.add_argument("receipt",type=Path)
    test=sub.add_parser("rehearse",help="fixed CPU-only child and verification")
    test.add_argument("--workspace",type=Path,required=True)
    test.add_argument("--approve-rehearsal",action="store_true")
    a=p.parse_args()
    try:
        if a.cmd=="plan":
            result=plan()
        elif a.cmd=="review":
            result=review_qualification(a.receipt)
        else:
            if not a.approve_rehearsal:
                p.error("explicit CPU rehearsal approval required")
            result=rehearse(a.workspace,approved=True)
    except (OSError,ValueError,TypeError,OverflowError,RecursionError) as exc:
        p.exit(2,f"Supervisor request rejected ({type(exc).__name__}). No GPU authorization.\n")
    print(json.dumps(result,indent=2,allow_nan=False))
    if a.cmd=="rehearse" and result["status"]!="CPU_REHEARSAL_VERIFIED":
        raise SystemExit(2)


if __name__=="__main__":
    main()
