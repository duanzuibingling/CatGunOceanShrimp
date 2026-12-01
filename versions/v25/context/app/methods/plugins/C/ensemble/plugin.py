"""Train or run the selected four-branch current-frame C RUL ensemble."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
MEMBERS = ("base","short","thirteen","long")
FORMAT = "abc.c.four-branch.v1"
sys.path.insert(0,str(ROOT/"member"))
from adapter import predict as predict_member


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def load_official(root, path):
    sys.path.insert(0,str(root.resolve(strict=True)))
    from baselines.data import flatten, json_value
    from baselines.model import Model
    model=Model.load(path)
    paths,_=flatten({"sensors":[0]*21,"settings":[0]*3})
    expected=[[["key",field],["index",i]] for field,count in (("sensors",21),("settings",3)) for i in range(count)]
    if list(map(json.loads,paths))!=expected or model.meta.get("profile")!="C" or model.meta["task"]!="regression" or model.meta["paths"]!=paths:
        raise ValueError("Expected the official C checkpoint and 21 sensors followed by 3 operating settings")
    return model,flatten,json_value


def read_members(path, checkpoint_sha):
    with np.load(path,allow_pickle=False) as archive:
        if not {"format","checkpoint_sha256","members","extension_steps"} <= set(archive.files):
            raise ValueError("Unrecognized or incomplete parent ensemble extension")
        if str(archive["format"])!=FORMAT or str(archive["checkpoint_sha256"])!=checkpoint_sha or tuple(archive["members"])!=MEMBERS:
            raise ValueError("Ensemble format, member order or parent checkpoint SHA-256 mismatch")
        members=[]
        for branch in MEMBERS:
            prefix=branch+"/"
            state={k[len(prefix):]:archive[k] for k in archive.files if k.startswith(prefix)}
            if str(state.get("parent_sha256"))!=checkpoint_sha or str(state.get("plugin_format"))!="abc.c.full.v1" or list(state.get("rounds",[]))!=[5,6]:
                raise ValueError(f"Invalid or differently paired member {branch}")
            if any(not np.all(np.isfinite(value)) for value in state.values() if value.dtype.kind in "fc"):
                raise ValueError("Nonfinite ensemble parameters")
            members.append(state)
        if int(archive["extension_steps"])!=sum(int(s["extension_steps"]) for s in members):
            raise ValueError("Inconsistent ensemble counters")
    return members


def train(args):
    if args.output.exists():
        raise FileExistsError(f"Provide a new extension file: {args.output}")
    started=time.perf_counter()
    model,_,_=load_official(args.official,args.checkpoint)
    checkpoint_sha=hash_file(args.checkpoint)
    initial=read_members(args.resume_extension,checkpoint_sha) if args.resume_extension else None
    original_sha=hash_file(args.resume_extension) if args.resume_extension else None
    train_sha=hash_file(args.train)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        work=Path(tmp)
        def fit_one(item):
            idx,branch=item
            target=work/(branch+".npz")
            cmd=[sys.executable,"-B",str(ROOT/"member"/"plugin.py"),"train","--official",str(args.official.resolve()),
                 "--checkpoint",str(args.checkpoint.resolve()),"--train",str(args.train.resolve()),"--output",str(target)]
            if initial is not None:
                previous=work/(branch+"-previous.npz")
                np.savez(previous,**initial[idx])
                cmd.extend(["--resume-extension",str(previous)])
            env=dict(os.environ,ABC_C_RECIPE_BRANCH=branch,PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",
                     BASELINE_CPU_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
            result=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,check=True)
            return json.loads(result.stdout),target
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results=list(pool.map(fit_one,enumerate(MEMBERS)))
        summaries=[result[0] for result in results]
        total=sum(r["final_extension_steps"] for r in summaries)
        state=dict(format=np.array(FORMAT),members=np.array(MEMBERS),checkpoint_sha256=np.array(checkpoint_sha),
                   actual_parent_extension_sha256=np.array(original_sha or ""),last_train_sha256=np.array(train_sha),
                   extension_steps=np.array(total))
        for branch,(_,output) in zip(MEMBERS,results):
            with np.load(output,allow_pickle=False) as part:
                state.update({branch+"/"+k:part[k] for k in part.files})
        final=work/"ensemble.npz"
        np.savez(final,**state)
        read_members(final,checkpoint_sha)
        os.link(final,args.output)
    print(json.dumps(dict(checkpoint_sha256=checkpoint_sha,official_steps=model.meta["steps"],train_sha256=train_sha,
        actual_parent_extension_sha256=original_sha,extension_sha256=hash_file(args.output),members=dict(zip(MEMBERS,summaries)),
        previous_extension_steps=sum(r["initial_extension_steps"] for r in summaries),final_extension_steps=total,
        jobs=args.jobs,elapsed_wall_s=time.perf_counter()-started),allow_nan=False))


def predict(args):
    model,flatten,parse=load_official(args.official,args.checkpoint)
    members=read_members(args.extension,hash_file(args.checkpoint))
    for line in sys.stdin:
        if not line.strip():
            continue
        row=parse(line)
        if not isinstance(row,dict) or set(row)!={"inputs"}:
            raise ValueError("Prediction accepts only inputs")
        paths,x=flatten(row["inputs"])
        if paths!=model.meta["paths"]:
            raise ValueError("Invalid C sensor/setting feature schema")
        frame=np.asarray([x],dtype=np.float64)
        value=float(np.mean([predict_member(frame,model,state) for state in members],axis=0)[0])
        if not np.isfinite(value) or value<0:
            raise ValueError("Invalid prediction")
        print(json.dumps({"outputs":{"value":value}},allow_nan=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    cmds=p.add_subparsers(dest="action",required=True)
    tr=cmds.add_parser("train")
    pr=cmds.add_parser("predict")
    for cmd in (tr,pr):
        cmd.add_argument("--official",type=Path,required=True,help="Provided root containing the official baselines module")
        cmd.add_argument("--checkpoint",type=Path,required=True,help="Actual selected official-format parent checkpoint")
    tr.add_argument("--train",type=Path,required=True,help="Authorized training release")
    tr.add_argument("--output",type=Path,required=True,help="New NPZ file")
    tr.add_argument("--resume-extension",type=Path,help="Actual parent in this ensemble format")
    tr.add_argument("--jobs",type=int,choices=(1,2,3,4),default=1,help="Simultaneous single-threaded branches")
    pr.add_argument("--extension",type=Path,required=True)
    args=p.parse_args()
    (train if args.action=="train" else predict)(args)
