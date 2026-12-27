"""Offline operator CLI. No network, downloads, execution grants or model promotion."""
import argparse
import hashlib
import json
import os
import math
import importlib.util
import zipfile
from pathlib import Path
import platform
import time
import uuid
import numpy as np
from .data import dataset, arrays, digest, FEATURES
from .model import Model, Adam

MAX_JSON = 1_000_000
MAX_EVENTS = 20_000_000
MAX_CHECKPOINT = 1_000_000

def checked_file(path, limit):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"not a bounded regular file: {path.name}")
    return path

def sha(path):
    # Python 3.10 compatible.
    h=hashlib.sha256()
    with checked_file(path, MAX_EVENTS).open("rb") as f:
        for chunk in iter(lambda:f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(checked_file(path,MAX_JSON).read_text(encoding="utf-8"))

def config_for(steps, seed, dataset_seed, hidden, depth, batch, lr, every):
    ints=(steps,seed,dataset_seed,hidden,depth,batch,every)
    if any(type(v) is not int for v in ints) or isinstance(lr,bool) or not isinstance(lr,(int,float)):
        raise ValueError("configuration types outside R001 limits")
    if not(1<=steps<=10000 and 1<=hidden<=128 and 1<=depth<=4 and
           1<=batch<=256 and 1<=every<=steps and math.isfinite(lr) and 0<lr<=.02
           and 0<=seed<2**32-1 and 0<=dataset_seed<2**32-1):
        raise ValueError("configuration outside R001 limits")
    # Bound logical recurrent work; this is not a runtime or memory guarantee.
    if steps*batch*depth*hidden*hidden > 1_000_000_000:
        raise ValueError("logical recurrent work exceeds R001 policy")
    return {"schema":"bounceforge.config.v1","seed":seed,"dataset_seed":dataset_seed,
            "steps":steps,"hidden":hidden,"embedding":16,"depth":depth,"batch":batch,
            "lr":lr,"every":every,"optimizer":"Adam, gradient clip 1.0",
            "features":FEATURES,"device":"CPU","dtype":"float64"}

def preflight(config):
    ds=dataset(config["dataset_seed"])
    return {"schema":"bounceforge.preflight.v1","status":"REVIEW_REQUIRED",
            "training_started":False,"gpu_probed":False,"downloaded":False,
            "config":config,"train_rows":len(ds["train"]),"holdout_rows":len(ds["holdout"]),
            "dataset_logical_sha256":digest(ds),"parameters_per_arm":
            14*16+21*config["hidden"]+config["hidden"]**2+config["hidden"]
            +config["hidden"]*9+9,
            "authority":"RESEARCH_ONLY_NOT_A_RELEASE"}

def write_json(path, value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(tmp,path)

def train(root, steps, seed, dataset_seed, hidden, depth, batch, lr, every, *, backend="numpy"):
    config=config_for(steps,seed,dataset_seed,hidden,depth,batch,lr,every)
    if backend not in ("numpy","torch-cpu"):
        raise ValueError("unsupported training backend")
    model_cls, optimizer_cls = Model, Adam
    sources = ["data.py","model.py","__main__.py"]
    backend_evidence = {"name":"numpy","device":"CPU","dtype":"float64"}
    if backend == "torch-cpu":
        # Import only after the operator-approved CLI invocation. The gate
        # must pass before creating any run directory. Never fallback.
        from .torch_cpu import TorchModel, TorchAdam, parity_gate
        gate = parity_gate()
        model_cls, optimizer_cls = TorchModel, TorchAdam
        sources.append("torch_cpu.py")
        backend_evidence = {"name":"torch-cpu","device":"CPU","dtype":"float64",
                            "parity":gate}
    root.mkdir(parents=True,exist_ok=False)
    ds=dataset(dataset_seed)
    write_json(root/"dataset.json",ds)
    x,y=arrays(ds["train"])
    vx,vy=arrays(ds["holdout"])
    # Materialize a common batch schedule independently of model RNG.
    rng=np.random.default_rng(seed+1)
    schedule=rng.integers(0,len(x),size=(steps,batch))
    write_json(root/"config.json",config)
    receipt={"schema":"bounceforge.receipt.v1","run_id":root.name,
             "status":"INCOMPLETE","authority":"RESEARCH_ONLY_NOT_A_RELEASE",
             "dataset_sha256":sha(root/"dataset.json"),"dataset_logical_sha256":digest(ds),
             "dataset_provenance":ds["source"],"config_sha256":sha(root/"config.json"),
             "source_sha256":{n:sha(Path(__file__).with_name(n)) for n in sources},
             "backend":backend_evidence,
             "environment":{"python":platform.python_version(),"numpy":np.__version__,
                            "platform":platform.platform(),"device":"CPU"},
             "arms":{}}
    write_json(root/"receipt.json",receipt)
    with open(root/"events.jsonl","x",encoding="utf-8") as events:
        def emit(arm,stage,**kwargs):
            event={"schema":"bounceforge.event.v1","run_id":root.name,
                   "arm":arm,"stage":stage,"elapsed_s":round(time.monotonic()-start,6),**kwargs}
            events.write(json.dumps(event,allow_nan=False)+"\n")
            events.flush()
        start=time.monotonic()
        for arm in ("baseline","anc"):
            m=model_cls(seed,hidden,16,depth,anc=arm=="anc")
            opt=optimizer_cls(m.p,lr)
            def export():
                return m.export_weights() if backend=="torch-cpu" else m.p
            initial=root/f"{arm}_initial.npz"
            np.savez(initial,**export())
            emit(arm,"genesis",step=0,parameters=m.parameters,weight_sha256=sha(initial))
            emit(arm,"ingestion",train_rows=len(x),holdout_rows=len(vx),dataset_sha256=receipt["dataset_sha256"])
            t0=time.monotonic()
            def measure(step,norm=None):
                tl,ta=m.loss(x,y)
                vl,va=m.loss(vx,vy)
                result={"step":step,"train_loss":tl,"train_accuracy":ta,
                        "holdout_loss":vl,"holdout_accuracy":va}
                if norm is not None:
                    result["gradient_norm"]=norm
                emit(arm,"verification",**result)
                return result
            first=measure(0)
            for i,idx in enumerate(schedule,1):
                loss,acc,g=m.loss(x[idx],y[idx],grad=True)
                norm=opt.step(m.p,g)
                if i%every==0 or i==steps:
                    emit(arm,"adaptation",step=i,batch_loss=loss,gradient_norm=norm)
                    last=measure(i,norm)
            final=root/f"{arm}_weights.npz"
            np.savez(final,**export())
            elapsed=time.monotonic()-t0
            receipt["arms"][arm]={"parameters":m.parameters,"initial":first,"final":last,
                "initial_file":initial.name,"initial_sha256":sha(initial),"weights_file":final.name,
                "weights_sha256":sha(final),"elapsed_s":elapsed}
            emit(arm,"crystallization",step=steps,weight_sha256=sha(final))
            emit(arm,"emergence",step=steps,status="RESEARCH_CANDIDATE")
            write_json(root/"receipt.json",receipt)
        receipt["events_sha256"]=sha(root/"events.jsonl")
    receipt["status"]="COMPLETED_LOCAL_EXPERIMENT"
    receipt["holdout_accuracy_delta"]=receipt["arms"]["anc"]["final"]["holdout_accuracy"]-receipt["arms"]["baseline"]["final"]["holdout_accuracy"]
    write_json(root/"receipt.json",receipt)
    return receipt

def verified_model(root,arm):
    if arm not in ("baseline","anc"):
        raise ValueError("invalid arm")
    r=read_json(root/"receipt.json")
    if r.get("status")!="COMPLETED_LOCAL_EXPERIMENT" or r.get("schema")!="bounceforge.receipt.v1":
        raise ValueError("incomplete or invalid receipt")
    for name,key in [("dataset.json","dataset_sha256"),("config.json","config_sha256"),("events.jsonl","events_sha256")]:
        if sha(root/name)!=r[key]:
            raise ValueError("hash mismatch: "+name)
    c=read_json(root/"config.json")
    canonical=config_for(*(c[k] for k in ("steps","seed","dataset_seed","hidden","depth","batch","lr","every")))
    if c!=canonical:
        raise ValueError("invalid configuration")
    ds=read_json(root/"dataset.json")
    if ds!=dataset(c["dataset_seed"]) or digest(ds)!=r["dataset_logical_sha256"]:
        raise ValueError("dataset does not match original generator")
    m=Model(c["seed"],c["hidden"],c["embedding"],c["depth"],anc=arm=="anc")
    evidence=r["arms"][arm]
    if evidence["parameters"]!=m.parameters:
        raise ValueError("parameter count mismatch")
    for filename,key in [(f"{arm}_initial.npz","initial_sha256"),(f"{arm}_weights.npz","weights_sha256")]:
        path=checked_file(root/filename,MAX_CHECKPOINT)
        if sha(path)!=evidence[key]:
            raise ValueError("hash mismatch: "+filename)
        # Validate bounded archive members and NPY headers before loading tensor values.
        with zipfile.ZipFile(path) as archive:
            members=archive.infolist()
            if len(members)!=len(m.p) or {i.filename for i in members}!={k+".npy" for k in m.p}:
                raise ValueError("unexpected tensors")
            for k,v in m.p.items():
                info=archive.getinfo(k+".npy")
                if not v.nbytes<=info.file_size<=v.nbytes+4096:
                    raise ValueError("unexpected tensor size: "+k)
                with archive.open(info) as member:
                    version=np.lib.format.read_magic(member)
                    if version not in ((1,0),(2,0)):
                        raise ValueError("unsupported tensor header")
                    reader=(np.lib.format.read_array_header_1_0 if version==(1,0)
                            else np.lib.format.read_array_header_2_0)
                    shape,fortran,dtype=reader(member)
                    if shape!=v.shape or dtype!=v.dtype or fortran:
                        raise ValueError("invalid tensor header: "+k)
        with np.load(path,allow_pickle=False) as z:
            for k,v in m.p.items():
                a=z[k]
                if a.shape!=v.shape or a.dtype!=v.dtype or not np.isfinite(a).all():
                    raise ValueError("invalid tensor: "+k)
                if filename.endswith("_weights.npz"):
                    m.p[k]=a.copy()
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    t=sub.add_parser("train")
    pre=sub.add_parser("preflight",help="read-only configuration and synthetic data review")
    t.add_argument("--output",type=Path,required=True)
    for parser in (t,pre):
        for name,default in [("steps",1000),("seed",369),("dataset-seed",369),("hidden",48),("depth",2),("batch",64),("every",100)]:
            parser.add_argument("--"+name,type=int,default=default)
        parser.add_argument("--lr",type=float,default=.003)
        parser.add_argument("--backend",choices=("numpy","torch-cpu"),default="numpy")
    t.add_argument("--approve",action="store_true",help="explicit bounded local training approval")
    parity=sub.add_parser("torch-parity",help="bounded CPU FP64 synthetic parity gate")
    parity.add_argument("--approve",action="store_true",help="approve eight synthetic CPU optimizer updates")
    v=sub.add_parser("verify")
    v.add_argument("run",type=Path)
    q=sub.add_parser("predict")
    q.add_argument("run",type=Path)
    q.add_argument("op",choices=["ADD","SUB","MIN","MAX"])
    q.add_argument("a",type=int,choices=range(9))
    q.add_argument("b",type=int,choices=range(9))
    q.add_argument("--arm",choices=["baseline","anc"],default="anc")
    a=p.parse_args()
    if a.cmd in ("train","preflight"):
        args=(a.steps,a.seed,a.dataset_seed,a.hidden,a.depth,a.batch,a.lr,a.every)
        try:
            config=config_for(*args)
        except ValueError as exc:
            p.error(str(exc))
        if a.cmd=="preflight":
            report=preflight(config)
            report["backend"]=a.backend
            report["backend_import_discoverable"]=(a.backend=="numpy" or importlib.util.find_spec("torch") is not None)
            if not report["backend_import_discoverable"]:
                report["status"]="BACKEND_NOT_DISCOVERABLE"
            print(json.dumps(report,indent=2))
            return
        if not a.approve:
            p.error("training requires --approve")
        run=a.output/("run-"+uuid.uuid4().hex[:12])
        try:
            r=train(run,*args,backend=a.backend)
        except (ImportError, ArithmeticError, RuntimeError) as exc:
            p.exit(2, f"Training backend rejected ({type(exc).__name__}). No fallback.\n")
        print(json.dumps({"path":str(run),"receipt":r},indent=2))
    elif a.cmd=="torch-parity":
        if not a.approve:
            p.error("parity requires --approve")
        try:
            from .torch_cpu import parity_gate
            report=parity_gate()
        except (ImportError, ArithmeticError, RuntimeError) as exc:
            p.exit(2, f"Torch parity rejected ({type(exc).__name__}). No fallback.\n")
        print(json.dumps(report,indent=2,allow_nan=False))
    elif a.cmd=="verify":
        r=read_json(a.run/"receipt.json")
        for arm in ("baseline","anc"):
            m=verified_model(a.run,arm)
            x,y=arrays(read_json(a.run/"dataset.json")["holdout"])
            loss,acc=m.loss(x,y)
            f=r["arms"][arm]["final"]
            if not(np.isclose(loss,f["holdout_loss"],rtol=1e-10,atol=1e-12) and acc==f["holdout_accuracy"]):
                raise ValueError("evaluation mismatch")
            print(f"{arm}: integrity + holdout replay PASS; loss={loss:.6f}; accuracy={acc:.4f}")
    else:
        m=verified_model(a.run,a.arm)
        x=np.array([[0,["ADD","SUB","MIN","MAX"].index(a.op)+1,5+a.a,5+a.b]])
        z,_=m.forward(x)
        print(int(z.argmax(axis=1)[0]))

if __name__=="__main__":
    main()
