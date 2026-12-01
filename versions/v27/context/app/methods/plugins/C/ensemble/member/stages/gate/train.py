"""Robust operating-condition calibration with deterministic training-engine bootstrap."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from adapter import correction_features,nearest_condition

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for k in ("checkpoint","official","parent-extension","train","output"):
        p.add_argument("--"+k,type=Path,required=True)
    args=p.parse_args()
    start=time.perf_counter()
    sys.path.insert(0,str(args.official.resolve()))
    from baselines.model import Model
    parent=Model.load(args.checkpoint)
    with np.load(args.parent_extension,allow_pickle=False) as z:
        s={k:z[k] for k in z.files}
    assert str(s["parent_sha256"])==digest(args.checkpoint)
    rows=[json.loads(line) for line in args.train.read_text(encoding="utf8").splitlines() if line.strip()]
    x=np.array([r["inputs"]["sensors"]+r["inputs"]["settings"] for r in rows])
    y=np.array([r["answer"] for r in rows])
    keys=[(r["meta"]["source_subset"],r["meta"]["unit"]) for r in rows]
    index={k:i for i,k in enumerate(sorted(set(keys)))}
    unit=np.array([index[k] for k in keys])
    condition=nearest_condition(x,s["centers"])
    base,design=correction_features(x,parent,s)
    residual=y-base
    fold=np.zeros(len(index),dtype=int)
    rng=np.random.default_rng(815)
    for subset in sorted({k[0] for k in keys}):
        ix=rng.permutation([v for k,v in index.items() if k[0]==subset])
        fold[ix]=np.arange(len(ix))%5
    results=[]
    for ridge in [10,50,200,1000,5000]:
        cv=np.zeros(len(base))
        for k in range(5):
            tr=fold[unit]!=k
            t=design[tr]
            coef=np.linalg.solve(t.T@t+ridge*np.eye(t.shape[1]),t.T@residual[tr])
            cv[~tr]=design[~tr]@coef
        results.append((float(np.sqrt(np.mean((residual-cv)**2))),ridge))
    _,strength=min(results)
    s["correction_coef"]=np.linalg.solve(design.T@design+strength*np.eye(design.shape[1]),design.T@residual)
    args.output.mkdir()
    s["prior_extension_sha256"]=np.array(digest(args.parent_extension))
    ext=args.output/"extension.npz"
    np.savez(ext,**s)
    (args.output/"training.json").write_text(json.dumps(dict(argv=sys.argv,train_sha256=digest(args.train),
        train_rows=len(y),ridge_oof=results,reference_train_rmse=float(np.sqrt(np.mean(residual**2))),ridge=strength,parent_checkpoint_sha256=digest(args.checkpoint),parent_extension_sha256=digest(args.parent_extension),
        extension_sha256=digest(ext),elapsed_wall_s=time.perf_counter()-start),ensure_ascii=False,indent=2),encoding="utf8")
