"""Fit or replay a bearing interval correction on the caller's current model and authorized data."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import interval

FORMAT="abc.b.rul-interval.v1"
ROOTS={"abc.b.terminal-inverse.v1","abc.b.transfer.v1","bearing-full-failure-modes-v1"}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def initial(checkpoint_hash):
    return dict(version=np.array(FORMAT),checkpoint_sha256=np.array(checkpoint_hash),layers=np.array(0),
                root_bytes=np.empty(0,dtype=np.uint8))


def assign_root(state,blob):
    with np.load(io.BytesIO(blob),allow_pickle=False) as root:
        if str(root.get("version","")) not in ROOTS or str(root.get("checkpoint_sha256",""))!=str(state["checkpoint_sha256"]):
            raise ValueError("Incompatible B root or checkpoint fingerprint")
    state["root_bytes"]=np.frombuffer(blob,dtype=np.uint8)


def load(path,checkpoint_hash):
    st=initial(checkpoint_hash)
    if path is None:
        return st,""
    blob=path.read_bytes()
    h=hashlib.sha256(blob).hexdigest()
    with np.load(io.BytesIO(blob),allow_pickle=False) as prev:
        if str(prev.get("checkpoint_sha256",""))!=checkpoint_hash:
            raise ValueError("Supplied extension and actual checkpoint do not match")
        if str(prev.get("version",""))==FORMAT:
            st=dict(prev)
            b=st["root_bytes"]
            if b.dtype!=np.uint8 or b.ndim!=1 or int(st["layers"])<0:
                raise ValueError("Malformed B interval extension")
            if len(b):
                assign_root(st,b.tobytes())
            for i in range(int(st["layers"])):
                rules=st[f"layer{i}_rules"]
                if rules.ndim!=2 or rules.shape[1]!=7 or not np.isfinite(rules).all():
                    raise ValueError("Invalid learned interval rules")
        else:
            assign_root(st,blob)
    return st,h


def v3(args,action):
    return [sys.executable,"-B",str(args.runtime_b/"selected/plugin.py"),action,"--official",str(args.official),
            "--runtime-b",str(args.runtime_b),"--checkpoint",str(args.checkpoint)]


def train(args,model,state,previous):
    from baselines.data import read_dataset
    if args.output.exists():
        raise FileExistsError("Choose a new candidate directory")
    raw_hash=sha(args.train)
    data=read_dataset(args.train,"regression",expected_paths=model.meta["paths"])
    grouped={}
    for i,line in enumerate(line for line in args.train.read_bytes().splitlines() if line.strip()):
        m=json.loads(line).get("meta",{})
        root=m.get("bearing");pos=m.get("snapshot")
        if isinstance(root,str) and root:
            grouped.setdefault(root,[]).append((i,pos if type(pos) is int and pos>0 else 0))
    valid=[]
    for root,pairs in grouped.items():
        ids,positions=map(np.asarray,zip(*pairs));n=len(ids)
        if np.array_equal(np.sort(positions),np.arange(1,n+1)) and np.array_equal(data["y"][ids],n-positions):
            valid.append((root,ids))
    keep=np.zeros(len(data["y"]),bool);groups=np.empty(len(keep),object)
    for root,ids in valid:keep[ids]=True;groups[ids]=root
    if raw_hash!=sha(args.train) or raw_hash!=data["sha256"].removeprefix("sha256:"):
        raise ValueError("Training release changed while reading")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        directory=Path(tmp)
        active=len(valid)>=6;n=int(state["layers"])
        if active:
            if not len(state["root_bytes"]) and n==0:
                root_dir=directory/"baseline"
                cmd=v3(args,"train")+["--train",str(args.train),"--output",str(root_dir)]
                subprocess.run(cmd,check=True,stdout=subprocess.PIPE)
                assign_root(state,(root_dir/"extension.npz").read_bytes())
            fit=interval.fit(data["x"][keep],data["y"][keep],groups[keep].astype(str),data["paths"])
            state[f"layer{n}_rules"]=fit["rules"];state["layers"]=np.array(n+1)
        dest=directory/"candidate";dest.mkdir()
        shutil.copyfile(args.checkpoint,dest/"checkpoint.npz")
        if sha(dest/"checkpoint.npz")!=str(state["checkpoint_sha256"]) or sha(args.train)!=raw_hash:
            raise ValueError("Checkpoint or current release changed during fitting")
        state["previous_extension_sha256"]=np.array(previous)
        np.savez_compressed(dest/"extension.npz",**state)
        rec=dict(version=FORMAT,retained=not active,reason="trained interval" if active else "fewer than six complete current bearings",
                 available_rows=len(keep),complete_rows=int(keep.sum()),used_rows=int(keep.sum()) if active else 0,complete_bearings=len(valid),
                 layers=int(state["layers"]),checkpoint_sha256=str(state["checkpoint_sha256"]),base_adam_steps=model.meta["steps"],
                 train_sha256=raw_hash,previous_extension_sha256=previous,extension_sha256=sha(dest/"extension.npz"))
        (dest/"training.json").write_text(json.dumps(rec,indent=2),encoding="utf8")
        dest.rename(args.output)
    print(json.dumps(rec))


def predict(args,model,state):
    from baselines.data import flatten,json_value
    stages=[dict(rules=state[f"layer{i}_rules"]) for i in range(int(state["layers"]))]
    with tempfile.TemporaryDirectory() as tmp:
        child=None
        if len(state["root_bytes"]):
            root=Path(tmp)/"explicit-root.npz";root.write_bytes(state["root_bytes"].tobytes())
            child=subprocess.Popen(v3(args,"predict")+["--extension",str(root)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        try:
            for line in sys.stdin:
                if not line.strip():continue
                req=json_value(line)
                if not isinstance(req,dict) or set(req)!={"inputs"}:raise ValueError("Supply only inputs")
                paths,values=flatten(req["inputs"])
                if paths!=model.meta["paths"]:raise ValueError("Unexpected B feature schema")
                x=np.array([values],dtype=float)
                if child:
                    child.stdin.write(line.rstrip("\r\n").encode("utf8")+b"\n");child.stdin.flush()
                    p=np.asarray([json.loads(child.stdout.readline())["outputs"]["value"]])
                else:
                    p=model.predict(x)
                for stage in stages:
                    p=interval.apply(x,paths,stage,p)
                if p[0]<0 or not np.isfinite(p[0]):raise ValueError("Invalid B prediction")
                print(json.dumps({"outputs":{"value":float(p[0])}},allow_nan=False),flush=True)
        finally:
            if child:
                child.stdin.close();child.stdout.close()
                if child.wait()!=0:raise RuntimeError("Actual B root prediction failed")


def main():
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest="action",required=True)
    tr=subs.add_parser("train");tr.add_argument("--train",type=Path,required=True);tr.add_argument("--output",type=Path,required=True)
    for cmd in (tr,subs.add_parser("predict")):
        for name in ("official","runtime-b","checkpoint"):
            cmd.add_argument("--"+name,type=Path,required=True)
        cmd.add_argument("--extension",type=Path)
    a=p.parse_args()
    a.official=a.official.resolve(strict=True);a.runtime_b=a.runtime_b.resolve(strict=True);a.checkpoint=a.checkpoint.resolve(strict=True)
    sys.path.insert(0,str(a.official))
    from baselines.model import Model
    model=Model.load(a.checkpoint)
    if model.meta.get("profile")!="B" or model.meta.get("target_unit")!="minutes":raise ValueError("Expected official B checkpoint in minutes")
    st,previous=load(a.extension,sha(a.checkpoint))
    if a.action=="train":train(a,model,st,previous)
    else:predict(a,model,st)


if __name__=="__main__":main()
