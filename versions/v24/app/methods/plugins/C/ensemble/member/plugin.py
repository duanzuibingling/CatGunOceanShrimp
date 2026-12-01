"""Fit or continue the C causal-teacher single-frame student from the supplied parent."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from recipe import current
FORMAT = "abc.c.full.v1"
ROOT = Path(__file__).resolve().parent


def sha(p):
    with p.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()


def load_official(args):
    sys.path.insert(0,str(args.official.resolve(strict=True)))
    from baselines.model import Model
    from baselines.data import flatten, json_value
    model=Model.load(args.checkpoint)
    keys,_=flatten({"sensors":[0]*21,"settings":[0]*3})
    expected=[[["key",name],["index",i]] for name,n in (("sensors",21),("settings",3)) for i in range(n)]
    if list(map(json.loads,keys))!=expected or model.meta.get("profile")!="C" or model.meta["task"]!="regression" or model.meta["paths"]!=keys:
        raise ValueError("Expected the official C schema, 21 sensors followed by 3 operating settings")
    return model,flatten,json_value


def read_extension(path, checkpoint_sha):
    import numpy as np
    with np.load(path,allow_pickle=False) as z:
        s={k:z[k] for k in z.files}
    if str(s.get("plugin_format"))!=FORMAT or str(s.get("parent_sha256"))!=checkpoint_sha:
        raise ValueError("Extension format or supplied checkpoint SHA-256 mismatch")
    if any(not np.all(np.isfinite(v)) for v in s.values() if v.dtype.kind in "fc"):
        raise ValueError("Extension contains nonfinite fitted parameters")
    if list(s.get("rounds",[]))!=[5,6]:
        raise ValueError("Incomplete full-recipe extension")
    for k in ("extension_steps","adam_minibatches","fit_operations"):
        if k not in s or s[k].shape!=() or s[k].dtype.kind not in "iu" or int(s[k])<0:
            raise ValueError("Invalid cumulative training counters")
    if int(s["extension_steps"])!=int(s["adam_minibatches"])+int(s["fit_operations"]):
        raise ValueError("Inconsistent cumulative training counters")
    return s


def check_training_release(path, model, fresh):
    import numpy as np
    from baselines.data import read_dataset
    # The official reader rejects duplicate IDs, invalid targets and extra or
    # reordered features before any stage can consume the release.
    data=read_dataset(path,"regression",expected_paths=model.meta["paths"])
    groups=[]
    cycles=[]
    with path.open(encoding="utf8") as src:
        for line in src:
            if not line.strip():
                continue
            row=json.loads(line)
            meta=row.get("meta")
            if not isinstance(meta,dict) or not isinstance(meta.get("source_subset"),str) or not meta["source_subset"] or type(meta.get("unit")) is not int or type(meta.get("cycle")) is not int:
                raise ValueError("Full C needs training engine metadata: source_subset, integer unit and integer cycle. The simple C plugin can fit without history metadata.")
            groups.append((meta["source_subset"],meta["unit"]))
            cycles.append(meta["cycle"])
    if not fresh:
        return
    n=len(groups)
    if n<12 or len(set(zip(groups,cycles)))!=n:
        raise ValueError("Full fresh fit requires 12 or more training rows and distinct cycle numbers per engine for causal history and calibration.")
    keys=sorted(set(groups))
    index={k:i for i,k in enumerate(keys)}
    ids=np.array([index[k] for k in groups])
    x=data["x"]; y=data["y"]
    regimes=np.rint(x[:,21]).astype(int)
    if len(np.unique(regimes))>6:
        raise ValueError("This six-condition full C architecture supports at most six training operating regimes.")
    s7=np.zeros(len(x))
    for regime in np.unique(regimes):
        mask=regimes==regime
        scale=x[mask,6].std()
        s7[mask]=(x[mask,6]-x[mask,6].mean())/(scale if scale>=1e-6 else 1)
    signature=[]
    for i in range(len(keys)):
        tail=(ids==i)&(y<25)
        if not tail.any():
            raise ValueError("Full fresh fit requires authorized terminal observations with RUL < 25 for every training engine to supervise the failure-mode gate. Use the simple C plugin for truncated releases.")
        signature.append(s7[tail].mean())
    v=np.asarray(signature)
    lo,hi=np.quantile(v,[.25,.9])
    for _ in range(20):
        group=v<=(lo+hi)/2
        if group.all() or not group.any():
            raise ValueError("Full fresh fit cannot identify both terminal sensor-7 failure signatures from the authorized training release.")
        lo,hi=v[group].mean(),v[~group].mean()
    # Check the actual stratified, seeded teacher folds rather than requiring
    # every operating setting to appear on every engine.
    rng=np.random.default_rng(current().fold_seed)
    fold=np.zeros(len(keys),dtype=int)
    for subset in sorted({k[0] for k in keys}):
        ix=rng.permutation([i for i,k in enumerate(keys) if k[0]==subset])
        fold[ix]=np.arange(len(ix))%5
    for k in range(5):
        train=fold[ids]!=k
        if train.all() or int(.85*len(np.unique(ids[train])))<1 or len(set(regimes[train]))<len(set(regimes)):
            raise ValueError("Full fresh fit needs five nonempty engine-held-out folds, training coverage for each operating regime in each fold, and nonempty teacher engine bags. The simple C plugin supports smaller releases.")


def train(args):
    import numpy as np
    start=time.perf_counter()
    if args.output.exists():
        raise FileExistsError(f"Provide a new output file: {args.output}")
    model,_,_=load_official(args)
    checkpoint_sha=sha(args.checkpoint)
    prior=read_extension(args.resume_extension, checkpoint_sha) if args.resume_extension else None
    check_training_release(args.train,model,prior is None)
    stages=[("residual6","residual",["--head","6","--continue-head"])] if prior is not None else [
        ("prefit","prefit",[]),("shared","shared",[]),("regime","regime",[]),("pure","pure",[]),
        ("calibration","calibrate",[]),("gate","gate",[]),("residual5","residual",["--head","5"]),
        ("residual6","residual",["--head","6"])]
    steps0=int(prior["extension_steps"]) if prior is not None else 0
    batches=int(prior["adam_minibatches"]) if prior is not None else 0
    fits=int(prior["fit_operations"]) if prior is not None else 0
    lineage=sha(args.resume_extension) if args.resume_extension else None
    train_hash=sha(args.train)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",BASELINE_CPU_THREADS="1")
    details=[]
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        temp=Path(tmp)
        ext=args.resume_extension.resolve() if args.resume_extension else None
        for name, directory, extra in stages:
            target=temp/name
            cmd=[sys.executable,"-B",str(ROOT/"stages"/directory/"train.py"),"--official",str(args.official.resolve()),
                 "--checkpoint",str(args.checkpoint.resolve()),"--train",str(args.train.resolve()),"--output",str(target),*extra]
            if ext:
                cmd+=["--parent-extension",str(ext)]
            subprocess.run(cmd,env=env,check=True)
            ext=target/"extension.npz"
            rpt=json.loads((target/"training.json").read_text(encoding="utf8"))
            stage_steps=int(rpt.get("extension_steps",0))
            batches+=stage_steps
            # Count each closed-form fit stage once; auxiliary teacher trees are
            # internal to a neural stage and excluded from minibatch counters.
            fits+=int(stage_steps==0)
            details.append(dict(stage=name,adam_minibatches=stage_steps,fit_operations=int(stage_steps==0)))
        with np.load(ext,allow_pickle=False) as z:
            final={k:z[k] for k in z.files}
        final.update(plugin_format=np.array(FORMAT),extension_steps=np.array(batches+fits),
            adam_minibatches=np.array(batches),fit_operations=np.array(fits),
            selected_parent_extension_sha256=np.array(lineage or ""),last_train_sha256=np.array(train_hash))
        result=temp/"final.npz"
        np.savez(result,**final)
        read_extension(result,checkpoint_sha)
        os.link(result,args.output)
    print(json.dumps(dict(format=FORMAT,method="full-fresh-fit" if prior is None else "continued-final-robust-head",
        checkpoint_sha256=checkpoint_sha,official_steps=model.meta["steps"],parent_extension_sha256=lineage,
        extension_sha256=sha(args.output),train_sha256=train_hash,initial_extension_steps=steps0,
        final_extension_steps=batches+fits,cumulative_adam_minibatches=batches,cumulative_fit_operations=fits,
        stages=details,elapsed_wall_s=time.perf_counter()-start),allow_nan=False))


def predict(args):
    from adapter import predict as infer
    import numpy as np
    model,flatten,parse=load_official(args)
    state=read_extension(args.extension,sha(args.checkpoint))
    for line in sys.stdin:
        if not line.strip():
            continue
        req=parse(line)
        if not isinstance(req,dict) or set(req)!={"inputs"}:
            raise ValueError("Supply only inputs in each request")
        paths,values=flatten(req["inputs"])
        if paths!=model.meta["paths"]:
            raise ValueError("Invalid single-frame C feature schema")
        v=infer(np.asarray([values],dtype=np.float64),model,state)[0]
        if not np.isfinite(v) or v<0:
            raise ValueError("Invalid C RUL prediction")
        print(json.dumps({"outputs":{"value":float(v)}},allow_nan=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="command",required=True)
    tr=cmd.add_parser("train")
    pr=cmd.add_parser("predict")
    for c in (tr,pr):
        c.add_argument("--official",type=Path,required=True,help="Directory containing official baselines package")
        c.add_argument("--checkpoint",type=Path,required=True,help="Actual parent checkpoint for this round")
    tr.add_argument("--train",type=Path,required=True,help="Authorized JSONL training release for this round")
    tr.add_argument("--output",type=Path,required=True,help="New extension.npz file")
    tr.add_argument("--resume-extension",type=Path,help="Actual selected extension previously fitted by this plugin")
    pr.add_argument("--extension",type=Path,required=True)
    args=parser.parse_args()
    (train if args.command=="train" else predict)(args)
