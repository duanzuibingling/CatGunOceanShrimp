"""Fit a single-frame B transfer candidate from explicit checkpoint, extension, and release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "full")]
import numpy as np
import model as full
import transfer_model as transfer

FORMAT = "abc.b.transfer.v1"
FULL_FORMAT = "bearing-full-failure-modes-v1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prefix(data, name):
    return {name+k: v for k,v in data.items()}


def extract(data, name):
    return {k[len(name):]: v for k,v in data.items() if k.startswith(name)}


def load(path, checkpoint):
    ck_hash = digest(checkpoint)
    state = dict(version=np.array(FORMAT), checkpoint_sha256=np.array(ck_hash), layers=np.array(0))
    if path is None:
        return state
    with np.load(path, allow_pickle=False) as archive:
        old = dict(archive)
    if str(old.get("checkpoint_sha256","")) != ck_hash:
        raise ValueError("The supplied extension and checkpoint have different parent fingerprints")
    version = str(old.get("version",""))
    if version == FORMAT:
        return old
    if version == FULL_FORMAT:
        state.update(prefix(old,"root_"))
        return state
    raise ValueError("Use the original predictor for this parent extension; automatic conversion is unsupported")


def complete_bearings(train, y):
    rows = [json.loads(line) for line in train.read_bytes().splitlines() if line.strip()]
    groups = []
    positions = []
    for row in rows:
        meta = row.get("meta",{})
        name = meta.get("bearing")
        pos = meta.get("snapshot")
        groups.append(name if isinstance(name,str) else "")
        positions.append(pos if type(pos) is int and pos>0 else 0)
    groups = np.asarray(groups)
    positions = np.asarray(positions)
    keep = np.zeros(len(rows),dtype=bool)
    for name in np.unique(groups):
        if not name:
            continue
        idx = np.flatnonzero(groups==name)
        pos = positions[idx]
        n = len(idx)
        if np.array_equal(np.sort(pos),np.arange(1,n+1)) and np.all(y[idx]==n-pos):
            keep[idx] = True
    if not keep.any():
        raise ValueError("This method needs a complete authorized bearing with snapshots 1..N and consistent RUL")
    return groups, keep


def train(args, parent, state):
    from baselines.data import read_dataset
    if args.output.exists():
        raise FileExistsError("Choose a new candidate directory")
    data = read_dataset(args.train,"regression",expected_paths=parent.meta["paths"])
    groups, keep = complete_bearings(args.train,data["y"])
    if digest(args.train) != data["sha256"].removeprefix("sha256:"):
        raise ValueError("The training release changed while reading")
    st = transfer.fit(data["x"][keep], data["y"][keep], groups[keep], data["paths"])
    method = transfer.choose_method(args.method,st)
    parent_share = 1. if method == "terminal" else args.parent_share
    st.update(method=np.array(method), parent_share=np.array(parent_share))
    n = int(state["layers"])
    state.update(prefix(st,f"stage{n}_"),layers=np.array(n+1))
    state["previous_extension_sha256"] = np.array(digest(args.extension) if args.extension else "")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        result = Path(tmp)/"candidate"
        result.mkdir()
        shutil.copyfile(args.checkpoint,result/"checkpoint.npz")
        if digest(result/"checkpoint.npz") != str(state["checkpoint_sha256"]):
            raise ValueError("The supplied checkpoint changed during fitting")
        np.savez_compressed(result/"extension.npz",**state)
        record = dict(requested_method=args.method, method=method, parent_share=parent_share, layers=n+1,
                      available_rows=len(keep), used_rows=int(keep.sum()), complete_bearings=len(np.unique(groups[keep])),
                      train_sha256=data["sha256"], checkpoint_sha256=str(state["checkpoint_sha256"]),
                      previous_extension_sha256=str(state["previous_extension_sha256"]),
                      extension_sha256=digest(result/"extension.npz"), base_adam_steps=parent.meta["steps"])
        (result/"training.json").write_text(json.dumps(record,indent=2),encoding="utf8")
        result.rename(args.output)
    print(json.dumps(record))


def predict(x, parent, state):
    root = extract(state,"root_")
    base = full.predict(x,parent,root) if root else parent.predict(x)
    paths = parent.meta["paths"]
    for i in range(int(state["layers"])):
        stage = extract(state,f"stage{i}_")
        prior,weight,tail = transfer.predict(x,paths,stage)
        method = str(stage["method"])
        if method == "transfer":
            share = float(stage["parent_share"])
            base = share * base + (1-share) * prior
        elif method != "terminal":
            raise ValueError("Unknown B transfer stage")
        base = transfer.correct(base,weight,tail)
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command",required=True)
    fit = cmds.add_parser("train")
    fit.add_argument("--train",type=Path,required=True)
    fit.add_argument("--output",type=Path,required=True)
    fit.add_argument("--method",choices=("terminal","transfer","auto"),default="terminal",
                     help="Use terminal calibration by default; transfer and coverage-based auto are paired alternatives")
    fit.add_argument("--parent-share",type=float,default=.25,help="Fraction of the actual parent in transfer mode")
    serve = cmds.add_parser("predict")
    for sub in (fit,serve):
        sub.add_argument("--official",type=Path,required=True)
        sub.add_argument("--checkpoint",type=Path,required=True)
        sub.add_argument("--extension",type=Path)
    args = parser.parse_args()
    sys.path.insert(0,str(args.official.resolve(strict=True)))
    from baselines.model import Model
    from baselines.data import flatten, json_value
    model = Model.load(args.checkpoint)
    if model.meta.get("profile")!="B" or model.meta.get("target_unit")!="minutes":
        raise ValueError("Expected an official B checkpoint in minutes")
    state = load(args.extension,args.checkpoint)
    if args.command=="train":
        if not 0 < args.parent_share <= 1:
            raise ValueError("Parent share must be in (0,1]")
        train(args,model,state)
        return
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json_value(line)
        if not isinstance(req,dict) or set(req)!={"inputs"}:
            raise ValueError("Supply only inputs")
        paths,values = flatten(req["inputs"])
        if paths!=model.meta["paths"]:
            raise ValueError("Input schema differs from the supplied checkpoint")
        value = float(predict(np.asarray([values]),model,state)[0])
        print(json.dumps({"outputs":{"value":value}},allow_nan=False),flush=True)


if __name__=="__main__":
    main()
