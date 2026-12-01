"""Out-of-engine predictions from causal history on the supplied training release only."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from recipe import current
import numpy as np
import lightgbm as lgb


def history_features(x, train, ids, cycles):
    recipe=current()
    conditions = np.round(x[:,21]).astype(int)
    cols = np.array([2,3,4,7,8,9,11,12,13,14,15,17,20,21])-1
    z = np.zeros((len(x),len(cols)))
    for op in np.unique(conditions):
        live = conditions == op
        cloud = x[live & train][:,cols]
        z[live]=(x[live][:,cols]-cloud.mean(0))/np.maximum(cloud.std(0),1e-6)
    hist=np.zeros((len(x),7*len(cols)),dtype="float32")
    for unit in np.unique(ids):
        ix=np.flatnonzero(ids==unit)
        ix=ix[np.argsort(cycles[ix],kind="stable")]
        assert np.all(np.diff(cycles[ix])>0)
        # Prefix means and history trends include only measurements up to the current frame.
        cur=z[ix]
        fast,slow,initial=cur[0].copy(),cur[0].copy(),cur[0].copy()
        by_op, start_by_op = {}, {}
        for j,(i,vec) in enumerate(zip(ix,cur)):
            fast += recipe.fast*(vec-fast)
            slow += recipe.slow*(vec-slow)
            if j < 20:
                initial += (vec-initial)/(j+1)
            op=conditions[i]
            if op not in by_op:
                by_op[op]=vec.copy()
                start_by_op[op]=vec.copy()
            by_op[op] += .12*(vec-by_op[op])
            hist[i] = np.concatenate([fast,slow,fast-initial,fast-slow,
                                      by_op[op],by_op[op]-start_by_op[op],vec-by_op[op]])
    return hist


def predict_oof(x, y, rows):
    keys=[(r["meta"]["source_subset"],r["meta"]["unit"]) for r in rows]
    lookup={k:i for i,k in enumerate(sorted(set(keys)))}
    ids=np.array([lookup[k] for k in keys])
    cycles=np.array([r["meta"]["cycle"] for r in rows])
    rng=np.random.default_rng(current().fold_seed)
    fold=np.zeros(len(lookup),dtype=int)
    for subset in sorted({k[0] for k in keys}):
        ix=rng.permutation([v for k,v in lookup.items() if k[0]==subset])
        fold[ix]=np.arange(len(ix))%5
    pred=np.zeros(len(y))
    seen=np.zeros(len(y),dtype=bool)
    ledger=[]
    for k in range(5):
        tr=fold[ids]!=k
        val=~tr
        f=history_features(x,tr,ids,cycles)
        values=[]
        for seed in current().bag_seeds:
            bag_rng=np.random.default_rng(seed+k)
            keep=bag_rng.choice(np.unique(ids[tr]),int(.85*len(np.unique(ids[tr]))),replace=False)
            train_bag=np.isin(ids,keep)
            model=lgb.train(dict(objective="regression",metric="rmse",num_threads=1,force_col_wise=True,
                              num_leaves=current().pure_leaves,learning_rate=.04,min_data_in_leaf=240,lambda_l2=12,
                              verbosity=-1,seed=811),lgb.Dataset(f[train_bag],label=y[train_bag]),num_boost_round=200)
            values.append(model.predict(f[val]))
        pred[val]=np.mean(values,axis=0)
        assert not seen[val].any()
        seen[val]=True
        ledger.append(dict(fold=k,heldout=[key for key,v in lookup.items() if fold[v]==k],
                           dev_rows=int(val.sum()),rmse=float(np.mean((pred[val]-y[val])**2)**.5)))
    assert seen.all()
    return pred,ledger
