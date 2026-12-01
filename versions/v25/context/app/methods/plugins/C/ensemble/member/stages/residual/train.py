"""Train one frozen incremental head. Only the explicitly authorized train file is opened."""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
for key in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","BASELINE_CPU_THREADS"): os.environ[key]="1"
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from adapter import predict_to,basis
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def estimate(D,t,reg,weights):
    weighted=D*weights[:,None]
    return np.linalg.solve(weighted.T@D+reg*np.eye(D.shape[1]),weighted.T@t)
def main():
    parser=argparse.ArgumentParser()
    for k in ("official","checkpoint","parent-extension","train","output"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--head",type=int,choices=(5,6),required=True)
    parser.add_argument("--continue-head",action="store_true")
    a=parser.parse_args()
    start=time.perf_counter()
    sys.path.insert(0,str(a.official))
    from baselines.model import Model
    p=Model.load(a.checkpoint)
    with np.load(a.parent_extension,allow_pickle=False) as data: s={k:data[k] for k in data.files}
    assert str(s["parent_sha256"])==digest(a.checkpoint)
    rows=[json.loads(v) for v in a.train.read_text(encoding="utf8").splitlines() if v.strip()]
    keys=[(r["meta"]["source_subset"],r["meta"]["unit"]) for r in rows]
    mapping={k:i for i,k in enumerate(sorted(set(keys)))}
    unit=np.array([mapping[k] for k in keys])
    cyc=np.array([r["meta"]["cycle"] for r in rows])
    x=np.array([r["inputs"]["sensors"]+r["inputs"]["settings"] for r in rows])
    y=np.array([r["answer"] for r in rows],dtype=float)
    base,g,pg,spread=predict_to(x,p,s)
    residual=y-base
    name=a.head
    # A later incremental update changes the final robust head coefficients.
    # Calibration uses residuals of the full supplied parent, with its pre-head
    # predictions as the design coordinates to keep its forward pass equivalent.
    feature_base=base
    if a.continue_head:
        if list(s["rounds"])!=[5,6] or name!=6:
            raise ValueError("Continuation requires a complete two-head parent")
        previous=dict(s)
        previous["rounds"]=s["rounds"][:-1]
        feature_base=predict_to(x,p,previous)[0]
    D=basis(name,x,feature_base,g,pg,spread,s,exclude=unit)
    folds=np.empty(len(mapping),dtype=int)
    rng=np.random.default_rng(196)
    for subset in sorted(set(k[0] for k in keys)):
        units=rng.permutation([n for k,n in mapping.items() if k[0]==subset])
        folds[units]=np.arange(len(units))%5
    best_by_op=[]
    for op in range(len(s["centers"])):
        ids=np.flatnonzero(g==op)
        if not len(ids):
            if not a.continue_head: s[f"r{name}coef{op}"]=np.zeros(D.shape[1])
            continue
        f=folds[unit[ids]];T=D[ids];label=residual[ids]
        w=np.ones(len(ids))
        if name==6:
            # Bounded influence; downweight isolated sensor/label outliers. Normalize weight to rows.
            w=1/(1+(label/100)**2/4)
            w*=((np.bincount(unit)[unit[ids]])**-.15)
            w/=np.mean(w)
        profiles=[]
        for reg in (20,200,2000,12000):
            pred=np.zeros(len(ids))
            for k in range(5):
                tr=f!=k
                beta=estimate(T[tr],label[tr],reg,w[tr])
                pred[~tr]=T[~tr]@beta
            profiles.append((float(np.mean((pred-label)**2)),reg))
        mse,reg=min(profiles)
        beta=estimate(T,label,reg,w)
        # Fixed modest correction size reduces train-distribution imprint relative to the parent.
        s[f"r{name}coef{op}"]=(s[f"r{name}coef{op}"] if a.continue_head else 0)+.5*beta
        best_by_op.append(dict(op=op,ridge=reg,oof_rmse=mse**.5,parent_rmse=float(np.mean(label**2)**.5)))
    if not a.continue_head:
        s["rounds"]=np.r_[s.get("rounds",np.array([],dtype=int)),name]
    s["prior_extension_sha256"]=np.array(digest(a.parent_extension))
    a.output.mkdir()
    ext=a.output/"extension.npz";np.savez(ext,**s)
    (a.output/"training.json").write_text(json.dumps(dict(train_rows=len(y),train_sha256=digest(a.train),
        parent_sha256=digest(a.checkpoint),parent_extension_sha256=digest(a.parent_extension),extension_sha256=digest(ext),
        folds=best_by_op,elapsed_wall_s=time.perf_counter()-start,argv=sys.argv),indent=2,ensure_ascii=False),encoding="utf8")
if __name__=="__main__": main()
