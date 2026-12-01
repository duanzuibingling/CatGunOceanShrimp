"""Train-only terminal failure-mode teacher with a per-frame, axis-symmetric student."""
import json
import numpy as np
import lifetime


def features(x, paths):
    cols = [tuple(v for _, v in json.loads(p))[-2:] for p in paths]
    both = []
    for axis in ("horizontal", "vertical"):
        ix = lambda k: cols.index((axis, k))
        parts = []
        for key in ("rms", "kurtosis", "crest_factor", "spectral_centroid", "spectral_kurtosis", "dominant_freq"):
            parts.append(np.log(np.maximum(x[:, ix(key)], 1e-12)))
        power = x[:, [ix(k) for k in ("band1_energy_0_2k", "band2_energy_2k_6k", "band3_energy_6k_12k")]]
        parts += [np.log(np.maximum(power[:,i]/np.maximum(power.sum(axis=1),1.e-12),1e-12)) for i in (0, 2)]
        both.append(np.column_stack(parts))
    return np.column_stack(((both[0]+both[1])*.5, abs(both[0]-both[1])))


def teacher(z, y, groups, k):
    names = np.unique(groups)
    descriptors = []
    for g in names:
        ix = np.flatnonzero(groups == g)
        ordered = ix[np.argsort(y[ix])]
        n = max(1, int(np.ceil(.1 * len(ix))))
        end = np.median(z[ordered[:n]], axis=0)
        initial = np.median(z[ordered[-n:]], axis=0)
        descriptors.append(np.concatenate((end, end-initial)))
    desc = np.asarray(descriptors)
    desc = (desc-desc.mean(axis=0))/np.maximum(desc.std(axis=0),.1)
    centers = [desc[0]]
    for _ in range(1,k):
        dist = np.sum((desc[:,None]-np.asarray(centers)[None])**2,axis=2).min(axis=1)
        centers.append(desc[dist.argmax()])
    centers = np.asarray(centers)
    for _ in range(16):
        assignments = np.argmin(np.sum((desc[:,None]-centers[None])**2,axis=2),axis=1)
        for j in range(k):
            if np.any(assignments == j):
                centers[j] = desc[assignments == j].mean(axis=0)
    _, compact=np.unique(assignments,return_inverse=True)
    return compact[np.searchsorted(names,groups)]


def build(z, y, groups, k):
    mode = teacher(z,y,groups,k)
    k=int(mode.max())+1
    st = dict(mode_k=np.array(k))
    lifetime.ridge(z, np.eye(k)[mode], "mode_gate_", st)
    for j in range(k):
        idx = mode == j
        lifetime.ridge(z[idx], y[idx], f"mode_expert{j}_", st)
    return st


def predict(z, st):
    k = int(st["mode_k"])
    scores = np.maximum(.01,lifetime.infer_ridge(z,"mode_gate_",st))
    weights = scores/scores.sum(axis=1,keepdims=True)
    branches = np.column_stack([np.maximum(0.,lifetime.infer_ridge(z,f"mode_expert{j}_",st)) for j in range(k)])
    return np.sum(branches*weights,axis=1)


def fit(z, y, groups):
    count=len(np.unique(groups))
    if count==1:
        return build(z,y,groups,1),dict(selected=1,cv_rmse=None)
    grid=sorted({min(k,count-1) for k in (2,3)})
    fold_sse = {}
    for g in np.unique(groups):
        tr = groups != g
        vals = []
        for k in grid:
            st = build(z[tr],y[tr],groups[tr],k)
            err = predict(z[~tr],st) - y[~tr]
            vals.append(float(err @ err))
        fold_sse[str(g)] = vals
    scores = np.sqrt(np.sum(list(fold_sse.values()),axis=0)/len(y))
    k = grid[scores.argmin()]
    return build(z,y,groups,k), dict(grid=grid,cv_rmse=scores.tolist(),fold_sse=fold_sse,selected=k)
