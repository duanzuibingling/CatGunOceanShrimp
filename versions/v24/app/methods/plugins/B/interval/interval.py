"""Train-only whole-bearing calibration and framewise RUL interval shrinkage."""
import json
import warnings

import numpy as np


def signals(x,paths):
    fields=[tuple(v for _,v in json.loads(p))[-2:] for p in paths]
    pair=lambda k:x[:,[fields.index((axis,k)) for axis in ("horizontal","vertical")]]
    rms=pair("rms")
    peak=pair("peak_to_peak")
    crest=pair("crest_factor")
    kurt=pair("kurtosis")
    bands=np.stack([pair(k) for k in ("band1_energy_0_2k","band2_energy_2k_6k","band3_energy_6k_12k")])
    high_fraction=bands[2]/np.maximum(bands.sum(axis=0),1e-15)
    return np.column_stack((rms.max(1), np.sqrt(np.prod(rms,axis=1)), peak.max(1), crest.max(1),
                            kurt.max(1),np.max(rms*np.sqrt(np.maximum(kurt,0)),axis=1),
                            np.max(rms*np.sqrt(high_fraction),axis=1),np.max(high_fraction,axis=1)))


def estimate(z,y,groups,col,q,upper):
    roots,inv=np.unique(groups,return_inverse=True)
    threshold=float(np.median([np.quantile(z[inv==i,col],q) for i in range(len(roots))]))
    event=z[:,col]>=threshold if upper else z[:,col]<=threshold
    qs=[]
    for i in range(len(roots)):
        yy=y[event&(inv==i)]
        if len(yy)>=5:
            qs.append(np.quantile(yy,.90 if upper else .10))
    if len(qs)<4:
        return None
    return threshold,float(np.quantile(qs,.85 if upper else .15))


def fit(x,y,groups,paths):
    z=signals(x,paths);roots=np.unique(groups)
    if len(roots)<6:
        raise ValueError("At least six complete training bearings required for device-wise calibration")
    for name in roots:
        yy=y[groups==name]
        if not np.array_equal(np.sort(yy),np.arange(len(yy))):
            raise ValueError("Need authorized complete bearing trajectories")
    rules=[]
    for upper in (False,True):
        levels=(.80,.90,.96,.985) if upper else (.05,.12,.25,.45)
        for j in range(z.shape[1]):
            for q in levels:
                base=estimate(z,y,groups,j,q,upper)
                if base is None:continue
                per_root=[]
                for name in roots:
                    test=groups==name;train=~test
                    inner=estimate(z[train],y[train],groups[train],j,q,upper)
                    if inner is None:continue
                    th,lim=inner
                    hit=test&((z[:,j]>=th) if upper else (z[:,j]<=th))
                    if hit.sum()<5:continue
                    per_root.append(np.mean(y[hit]<=lim if upper else y[hit]>=lim))
                if len(per_root)<5 or np.mean(per_root)<.90 or np.mean(np.array(per_root)>=.80)<.75:
                    continue
                rules.append([j,int(upper),q,base[0],base[1],len(per_root),np.mean(per_root)])
    return dict(rules=np.array(rules,dtype=float).reshape(-1,7))


def bounds(x,paths,state):
    z=signals(x,paths); sides=[]
    for upper in (False,True):
        options=[]
        for j,side,q,th,lim,roots,coverage in state["rules"]:
            if bool(side)!=upper:continue
            event=z[:,int(j)]>=th if upper else z[:,int(j)]<=th
            options.append(np.where(event,lim,np.nan))
        if not options:
            sides.append(np.full(len(x),np.inf if upper else 0.));continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            combined=np.nanmedian(np.stack(options),axis=0)
        sides.append(np.where(np.isnan(combined),np.inf if upper else 0.,combined))
    invalid=sides[0]>sides[1]
    return np.where(invalid,0.,sides[0]),np.where(invalid,np.inf,sides[1])


def apply(x,paths,state,parent):
    lower,upper=bounds(x,paths,state)
    return parent+.5*(np.clip(parent,lower,upper)-parent)
