"""Train-only failure-mode experts on single-frame vibration measurements."""
import json
import numpy as np
import modes
import lifetime


def channel_measurements(x, paths):
    labels=[tuple(v for _,v in json.loads(p))[-2:] for p in paths]
    channel=[]
    for axis in ("horizontal","vertical"):
        def get(key):
            return x[:,labels.index((axis,key))]
        powers=np.column_stack([get(k) for k in ("band1_energy_0_2k","band2_energy_2k_6k","band3_energy_6k_12k")])
        e=np.log(np.maximum(1e-12,powers))
        f=e-e.mean(axis=1,keepdims=True)
        moments=np.column_stack([np.log(np.maximum(get(k),1e-12)) for k in
                                 ("mean_abs","shape_factor","impulse_factor","peak_to_peak","margin_factor")])
        channel.append((e,f,moments))
    return channel


def features(x, paths, stage):
    raw=modes.features(x,paths)
    if stage not in (3,4,7,10):
        return raw
    (p,f,m),(q,h,n)=channel_measurements(x,paths)
    if stage==3:
        return np.column_stack((raw, (p+q)*.5, abs(p-q)))
    if stage==4:
        return np.column_stack((raw,(f+h)*.5,abs(f-h),(m+n)*.5,abs(m-n)))
    if stage==7:
        return np.column_stack((raw,(p+q)*.5,abs(f-h)))
    return np.column_stack((raw,(p+q)*.5,abs(p-q),(m+n)*.5,abs(m-n)))


def train_ridge(z,y,weights,seed,width=1.,pairs=None):
    rng=np.random.default_rng(seed)
    state=dict(center=np.average(z,axis=0,weights=weights),scale=np.maximum(z.std(axis=0),1.e-6),
               directions=rng.normal(size=(z.shape[1],256))*width/np.sqrt(z.shape[1]),
               phase=rng.uniform(0.,2*np.pi,256))
    phi=design(z,state)
    w=weights/weights.mean()
    mean=np.average(y,weights=w)
    gram=phi.T@(w[:,None]*phi)
    rhs=phi.T@(w*(y-mean))
    if pairs is not None:
        a,b=pairs
        diff=phi[a]-phi[b]
        gram+=.5*diff.T@diff
        rhs+=.5*diff.T@(y[a]-y[b])
    state["coef"]=np.linalg.solve(gram+20.*np.eye(len(gram)),rhs)
    state["offset"]=np.array(mean)
    return state


def design(z, s):
    scaled=np.clip((z-s["center"])/s["scale"],-5,5)
    return np.column_stack((np.ones(len(z)),scaled,np.cos(scaled@s["directions"]+s["phase"])))


def transformed(y,pw):
    return np.log1p(y) if pw==0. else (np.power(y+1.,pw)-1.)/pw


def recover(y,pw):
    return np.expm1(np.clip(y,0.,12.)) if pw==0. else np.maximum(1.,1.+pw*y)**(1./pw)-1.


def fit(x,y,groups,paths,stage,parent):
    z=features(x,paths,stage)
    k=int(parent["mode_k"])
    pw=float(parent["transform_power"])
    gate_x=modes.features(x,paths)
    targets=modes.teacher(gate_x,y,groups,k)
    data={}
    branch_count=3 if stage in (7,10) else 1
    data["branch_count"]=np.array(branch_count)
    weights=np.ones(len(x))
    if stage==5:
        for g in np.unique(groups):
            idx=groups==g
            weights[idx]=1./np.sqrt(idx.sum())
    soft=np.eye(k)[targets]
    if stage==8:
        # Smooth the teacher labels with similarity of the authorized run-to-failure endpoints.
        descriptors=[];unit_names=np.unique(groups)
        for g in unit_names:
            idx=np.flatnonzero(groups==g)
            tail=idx[np.argsort(y[idx])[:max(1,len(idx)//10)]]
            descriptors.append(np.median(gate_x[tail],axis=0))
        descriptors=np.stack(descriptors);descriptors/=np.maximum(descriptors.std(axis=0),.05)
        medians=np.stack([np.mean(descriptors[[targets[np.flatnonzero(groups==g)[0]]==j for g in unit_names]],axis=0) for j in range(k)])
        for g,desc in zip(unit_names,descriptors):
            d=np.mean((medians-desc)**2,axis=1); probs=np.exp(-(d-d.min()));probs/=probs.sum()
            soft[groups==g]=.5*soft[groups==g]+.5*probs
    if stage in (5,8,9):
        gx=gate_x.copy()
        if stage==9:
            # Smooth only along authorized training trajectories. At inference the student gets a single frame.
            for g in np.unique(groups):
                idx=np.flatnonzero(groups==g); order=idx[np.argsort(-y[idx])]
                h=gx[order[0]].copy()
                for n in order:
                    h=.90*h+.10*gate_x[n]
                    gx[n]=h
            ts={}
            lifetime.ridge(gx,soft,"t_",ts)
            teacher=lifetime.infer_ridge(gx,"t_",ts)
            soft=.5*soft+.5*np.clip(teacher,0.,1.)
        for j in range(k):
            s=train_ridge(gate_x,soft[:,j],weights,33472)
            data.update({f"gate{j}_{a}":b for a,b in s.items()})
    targets_y=transformed(y,pw)
    for b in range(branch_count):
        rng=np.random.default_rng(23190+b)
        width=(.45,1.,2.)[b] if stage==7 else 1.
        cols=(np.sort(rng.choice(z.shape[1],int(.75*z.shape[1]),replace=False)) if stage==10 else np.arange(z.shape[1]))
        data[f"cols{b}"]=cols
        for j in range(k):
            ix=np.flatnonzero(targets==j)
            pairs=None
            if stage==6:
                a=[];d=[]
                for g in np.unique(groups[ix]):
                    local=np.flatnonzero(groups[ix]==g)
                    a.extend(rng.choice(local,len(local)))
                    d.extend(rng.choice(local,len(local)))
                pairs=np.array(a),np.array(d)
            s=train_ridge(z[ix][:,cols],targets_y[ix],weights[ix],33472+b,width,pairs)
            data.update({f"b{b}m{j}_{a}":v for a,v in s.items()})
    return data


def ridge_predict(z,prefix,state):
    s={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
    return design(z,s)@s["coef"]+s["offset"]


def infer(x,paths,stage,parent,state):
    z=features(x,paths,stage);gx=modes.features(x,paths)
    count=int(parent["mode_k"]);pw=float(parent["transform_power"])
    if stage in (5,8,9):
        weights=np.column_stack([ridge_predict(gx,f"gate{j}_",state) for j in range(count)])
    else:
        weights=lifetime.infer_ridge(gx,"mode_gate_",parent)
    weights=np.maximum(weights,.01);weights/=weights.sum(axis=1,keepdims=True)
    branches=[]
    for b in range(int(state["branch_count"])):
        sliced=z[:,state[f"cols{b}"]]
        scores=np.column_stack([np.maximum(0.,ridge_predict(sliced,f"b{b}m{j}_",state)) for j in range(count)])
        branches.append(recover(np.sum(scores*weights,axis=1),pw))
    return np.mean(branches,axis=0)
