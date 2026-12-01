"""Train or replay the selected inverse mixture on an explicitly provided v2 B parent."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode=True
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    train=commands.add_parser("train")
    train.add_argument("--train",type=Path,required=True)
    train.add_argument("--output",type=Path,required=True)
    predict=commands.add_parser("predict")
    for cmd in (train,predict):
        cmd.add_argument("--official",type=Path,required=True)
        cmd.add_argument("--checkpoint",type=Path,required=True)
        cmd.add_argument("--extension",type=Path)
        cmd.add_argument("--runtime-b",type=Path,required=True,help="The B runtime directory containing full and transfer")
    args=parser.parse_args()
    runtime=args.runtime_b.resolve(strict=True)
    sys.path[:0]=[str(Path(__file__).resolve().parent),str(runtime/"full"),str(runtime/"transfer"),
                  str(args.official.resolve(strict=True))]
    import numpy as np
    import model as full
    import transfer_model as transfer
    import gates
    from baselines.model import Model
    from baselines.data import flatten,json_value,read_dataset
    parent=Model.load(args.checkpoint)
    if parent.meta.get("profile")!="B" or parent.meta.get("target_unit")!="minutes":
        raise ValueError("Expected the official B checkpoint in minutes")
    parent_sha=checksum(args.checkpoint)
    state=None
    fmt="abc.b.terminal-inverse.v1"
    if args.extension:
        with np.load(args.extension,allow_pickle=False) as data:
            previous=dict(data)
        if str(previous.get("checkpoint_sha256",""))!=parent_sha:
            raise ValueError("Extension is bound to another checkpoint")
        version=str(previous.get("version",""))
        if version==fmt:
            state=previous
        elif version in ("bearing-full-failure-modes-v1","abc.b.transfer.v1"):
            state={"root_"+k:v for k,v in previous.items()}
            state.update(version=np.array(fmt),root_format=np.array(version),checkpoint_sha256=np.array(parent_sha),inverse_layers=np.array(0))
        else:
            raise ValueError("Expected an explicit compatible full, transfer or selected extension")

    def prefix(name,source):
        return {k[len(name):]:v for k,v in source.items() if k.startswith(name)}

    def forward(x):
        if state is None:return parent.predict(x)
        root=prefix("root_",state)
        if str(state["root_format"])=="bearing-full-failure-modes-v1":
            base=full.predict(x,parent,root)
        else:
            full_state=prefix("root_",root)
            base=full.predict(x,parent,full_state) if full_state else parent.predict(x)
            for i in range(int(root["layers"])):
                layer=prefix(f"stage{i}_",root)
                prior,w,tail=transfer.predict(x,parent.meta["paths"],layer)
                method=str(layer["method"])
                if method=="transfer":
                    share=float(layer["parent_share"])
                    base=share*base+(1.-share)*prior
                elif method!="terminal":raise ValueError("Unsupported transfer stage")
                base=transfer.correct(base,w,tail)
        for i in range(int(state["inverse_layers"])):
            branch=gates.predict(x,parent.meta["paths"],prefix(f"inverse{i}_",state))
            base=base+.5*(branch-base)
        return base

    if args.action=="predict":
        for line in sys.stdin:
            if not line.strip():continue
            req=json_value(line)
            if not isinstance(req,dict) or set(req)!={"inputs"}:raise ValueError("Predict expects only inputs")
            paths,x=flatten(req["inputs"])
            if paths!=parent.meta["paths"]:raise ValueError("Input schema mismatch")
            print(json.dumps({"outputs":{"value":float(forward(np.asarray([x]))[0])}},allow_nan=False),flush=True)
        return
    if args.output.exists():raise FileExistsError("Use a new output directory")
    data=read_dataset(args.train,"regression",expected_paths=parent.meta["paths"])
    # Both the mode teacher and terminal correction compare the two ends of a life.
    spec=importlib.util.spec_from_file_location("b_transfer_cli",runtime/"transfer"/"plugin.py")
    transfer_cli=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transfer_cli)
    groups,keep=transfer_cli.complete_bearings(args.train,data["y"])
    x,y,g,paths=data["x"][keep],data["y"][keep],groups[keep],data["paths"]
    if checksum(args.train)!=data["sha256"].removeprefix("sha256:"):raise ValueError("Training file changed")
    if state is None:
        root,_=full.fit(x,y,g,paths,parent)
        root.update(version=np.array("bearing-full-failure-modes-v1"),checkpoint_sha256=np.array(parent_sha),continuations=np.array(0))
        tail=transfer.fit(x,y,g,paths)
        tail.update(method=np.array("terminal"),parent_share=np.array(1.))
        base={"root_"+k:v for k,v in root.items()}
        base.update({"stage0_"+k:v for k,v in tail.items()})
        base.update(version=np.array("abc.b.transfer.v1"),checkpoint_sha256=np.array(parent_sha),layers=np.array(1))
        state={"root_"+k:v for k,v in base.items()}
        state.update(version=np.array(fmt),root_format=np.array("abc.b.transfer.v1"),checkpoint_sha256=np.array(parent_sha),inverse_layers=np.array(0))
    elif str(state["root_format"])=="bearing-full-failure-modes-v1" and int(state["inverse_layers"])==0:
        # Expand an explicit full parent into the same terminal stage used during full-chain fitting.
        actual=prefix("root_",state)
        tail=transfer.fit(x,y,g,paths)
        tail.update(method=np.array("terminal"),parent_share=np.array(1.))
        base={"root_"+k:v for k,v in actual.items()}
        base.update({"stage0_"+k:v for k,v in tail.items()})
        base.update(version=np.array("abc.b.transfer.v1"),checkpoint_sha256=np.array(parent_sha),layers=np.array(1))
        state={"root_"+k:v for k,v in base.items()}
        state.update(version=np.array(fmt),root_format=np.array("abc.b.transfer.v1"),checkpoint_sha256=np.array(parent_sha),inverse_layers=np.array(0))
    idx=int(state["inverse_layers"])
    branch=gates.fit(x,y,g,paths,"inverse")
    state.update({f"inverse{idx}_"+k:v for k,v in branch.items()})
    state["inverse_layers"]=np.array(idx+1)
    state["parent_extension_sha256"]=np.array(checksum(args.extension) if args.extension else "")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest=Path(tmp)/"candidate";dest.mkdir()
        shutil.copyfile(args.checkpoint,dest/"checkpoint.npz")
        if checksum(dest/"checkpoint.npz")!=parent_sha:raise ValueError("Checkpoint changed")
        np.savez_compressed(dest/"extension.npz",**state)
        record=dict(rows=len(y),available_rows=len(keep),complete_bearings=len(np.unique(g)),
                    train_sha256=data["sha256"],checkpoint_sha256=parent_sha,
                    previous_extension_sha256=str(state["parent_extension_sha256"]),extension_sha256=checksum(dest/"extension.npz"),
                    inverse_layers=idx+1,base_adam_steps=parent.meta["steps"])
        (dest/"training.json").write_text(json.dumps(record,indent=2),encoding="utf8")
        dest.rename(args.output)
    print(json.dumps(record))


if __name__=="__main__":
    main()
