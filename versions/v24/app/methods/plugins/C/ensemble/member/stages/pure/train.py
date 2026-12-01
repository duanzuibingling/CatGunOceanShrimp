"""Calibrate a residual model from the supplied training file and active parent."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BASELINE_CPU_THREADS"):
    os.environ[key] = "1"
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from recipe import current
import numpy as np
from adapter import features, fit_scalers, forward


def fit(x, y, parent, prior, smoothed, noises, regimes, mode):
    rng = np.random.default_rng(current().student_seed)
    base = parent.predict(x)
    state = prior.copy()
    state["target_scale"] = np.array(parent.meta["target_scale"])
    inputs = features(x, base, state)
    target = ((y - base) / state["target_scale"]).astype("float32")
    weights = {k: state[k].copy() for k in ("w1","b1","w2","b2","w3","b3","w_alt","b_alt","gate_w","gate_b")}

    first = {k: np.zeros_like(w) for k, w in weights.items()}
    second = {k: np.zeros_like(w) for k, w in weights.items()}
    summed = {k: np.zeros_like(w) for k, w in weights.items()}
    step = 0
    history = []
    condition_rows = {k: np.flatnonzero(regimes==k) for k in np.unique(regimes)}
    for epoch in range(36):
        # For half the frames, add a measured noise vector from another training draw in
        # the same operating condition to the causal estimate of the sensor state.
        measured = x.copy()
        for cond, pool in condition_rows.items():
            dest = pool[rng.random(len(pool)) < 0.5]
            src = rng.choice(pool, len(dest), replace=True)
            measured[dest,:21] = smoothed[dest] + noises[src]
        base = parent.predict(measured)
        inputs = features(measured, base, state)
        order = rng.permutation(len(inputs))
        loss = 0.0
        lr = 0.0008 if epoch < 20 else 0.0004 if epoch < 30 else 0.0002
        for start in range(0, len(order), 512):
            idx = order[start:start + 512]
            batch = inputs[idx]
            a, b, out = forward(batch, weights)
            gate = 1/(1+np.exp(-np.clip(b @ weights["gate_w"]+weights["gate_b"],-25,25)))
            c = mode[idx,None]
            expert = b @ weights["w_alt"]+weights["b_alt"]
            out_mix = (1-gate)*out+gate*expert
            ref = base[idx,None]
            scl = state["target_scale"]
            cap = state["upper_bound"]
            truth = y[idx,None]
            raw = out_mix*scl+ref
            err = (np.clip(raw,0,cap)-truth)/scl
            loss += float(np.sum(err**2))
            dm = ((2/len(idx))*err*((raw>0)&(raw<cap))).astype("float32")
            raw0=out*scl+ref
            raw1=expert*scl+ref
            d0=dm*(1-gate)+(.6/len(idx))*(1-c)*((np.clip(raw0,0,cap)-truth)/scl)*((raw0>0)&(raw0<cap))
            d1=dm*gate+(.6/len(idx))*c*((np.clip(raw1,0,cap)-truth)/scl)*((raw1>0)&(raw1<cap))
            dg=dm*(expert-out)*gate*(1-gate)+(.5/len(idx))*(gate-c)
            d0=d0.astype("float32"); d1=d1.astype("float32"); dg=dg.astype("float32")
            db=(d0@weights["w3"].T + d1@weights["w_alt"].T + dg@weights["gate_w"].T)*(1-b*b)
            da=(db@weights["w2"].T)*(1-a*a)
            grads=dict(w3=b.T@d0,b3=d0.sum(0),w_alt=b.T@d1,b_alt=d1.sum(0),
                       gate_w=b.T@dg,gate_b=dg.sum(0),w2=a.T@db,b2=db.sum(0),
                       w1=batch.T@da,b1=da.sum(0))
            step += 1
            for k, g in grads.items():
                first[k] *= 0.9
                first[k] += 0.1 * g
                second[k] *= 0.999
                second[k] += 0.001 * g*g
                weights[k] -= lr * (first[k] / (1 - 0.9**step)) / (np.sqrt(second[k] / (1 - 0.999**step)) + 1e-8)
        history.append(float(np.sqrt(loss / len(inputs)) * state["target_scale"]))
        if epoch >= 30:
            for key in summed:
                summed[key] += weights[key]
    state.update({k: w/6 for k, w in summed.items()})
    return state, history, step


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for opt in ("official", "checkpoint", "parent-extension", "train", "output"):
        p.add_argument("--" + opt, required=True, type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.official.resolve()))
    from baselines.model import Model
    started = time.perf_counter()
    parent = Model.load(args.checkpoint)
    rows = [json.loads(line) for line in args.train.read_text(encoding="utf8").splitlines() if line.strip()]
    x = np.array([r["inputs"]["sensors"] + r["inputs"]["settings"] for r in rows], dtype=np.float64)
    y = np.array([r["answer"] for r in rows], dtype=np.float64)
    from teacher import predict_oof
    teacher, folds = predict_oof(x, y, rows)
    # A local trailing mean gives a clean-state estimate. Within each engine, filter
    # separate operating states to avoid mixing their raw scales or reading future frames.
    regimes = np.rint(x[:,21]).astype(int)
    smoothed = np.empty_like(x[:,:21])
    groups={}
    for i,r in enumerate(rows):
        k=(r["meta"]["source_subset"],r["meta"]["unit"],regimes[i])
        groups.setdefault(k,[]).append(i)
    for ix in groups.values():
        ix=sorted(ix,key=lambda i:rows[i]["meta"]["cycle"])
        block=x[ix,:21]
        acc=np.vstack([np.zeros(21),np.cumsum(block,axis=0)])
        end=np.arange(1,len(ix)+1)
        first=np.maximum(end-5,0)
        smoothed[ix]=(acc[end]-acc[first])/(end-first)[:,None]
    noises=x[:,:21]-smoothed
    with np.load(args.parent_extension,allow_pickle=False) as scalers:
        g=np.abs(x[:,21,None]-scalers["centers"][None,:]).argmin(1)
        sensor=(x[:,6]-scalers["means"][g,6])/scalers["scales"][g,6]
    key=[(r["meta"]["source_subset"],r["meta"]["unit"]) for r in rows]
    signatures={}
    for k,life,v in zip(key,y,sensor):
        if life<25:
            signatures.setdefault(k,[]).append(v)
    signatures={k:np.mean(v) for k,v in signatures.items()}
    endpoints=np.array(list(signatures.values()))
    lower,upper=np.quantile(endpoints,[.25,.9])
    for _ in range(20):
        threshold=(lower+upper)/2
        lower=np.mean(endpoints[endpoints<=threshold])
        upper=np.mean(endpoints[endpoints>threshold])
    boundary=(lower+upper)/2
    mode=np.array([signatures[k]>boundary for k in key],dtype="float32")
    del rows
    with np.load(args.parent_extension, allow_pickle=False) as src:
        prior = {k: src[k] for k in src.files}
    assert str(prior["parent_sha256"]) == digest(args.checkpoint)
    state=prior.copy()
    steps=0
    hist={}
    groups=np.abs(x[:,21,None]-prior["centers"][None,:]).argmin(1)
    names=("w1","b1","w2","b2","w3","b3","w_alt","b_alt","gate_w","gate_b")
    for g in np.unique(groups):
        selected=groups==g
        active=prior.copy()
        active.update({k:prior.get(f"e{g}_{k}",prior[k]) for k in names})
        expert,curve,n=fit(x[selected], teacher[selected],parent,active,
                           smoothed[selected],noises[selected],regimes[selected],mode[selected])
        hist[str(g)]=curve
        steps+=n
        for k in names:
            state[f"e{g}_{k}"]=expert[k]
    state["prior_extension_sha256"] = np.array(digest(args.parent_extension))
    args.output.mkdir()
    state["parent_sha256"] = np.array(digest(args.checkpoint))
    extension = args.output / "extension.npz"
    np.savez(extension, **state)
    report = dict(train_file=str(args.train.resolve()), train_sha256=digest(args.train), train_rows=len(y),
        parent_checkpoint=str(args.checkpoint.resolve()), parent_sha256=digest(args.checkpoint),
        parent_steps=parent.meta["steps"], extension_steps=steps, prior_extension_sha256=digest(args.parent_extension),
        teacher_oof_rmse=float(np.sqrt(np.mean((teacher-y)**2))), teacher_fraction=1.0, folds=folds, signature_centers=[float(lower),float(upper)], high_mode_train_frames=int(mode.sum()), extension_sha256=digest(extension),
        training_rmse_history_cycles=hist, seed=current().student_seed, elapsed_wall_s=time.perf_counter()-started,
        python=sys.version, numpy=np.__version__, argv=sys.argv)
    (args.output / "training.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
