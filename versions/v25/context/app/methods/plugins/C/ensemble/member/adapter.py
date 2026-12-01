"""Single-frame residual MLP with operating-condition-specific sensor scaling."""
import numpy as np


def nearest_condition(x, centers):
    return np.abs(x[:, 21, None] - centers[None, :]).argmin(axis=1)


def fit_scalers(x):
    centers = np.unique(np.rint(x[:, 21]))
    groups = nearest_condition(x, centers)
    means = np.stack([x[groups == i].mean(axis=0) for i in range(len(centers))])
    scales = np.stack([x[groups == i].std(axis=0) for i in range(len(centers))])
    scales[scales < 1e-6] = 1.0
    return dict(centers=centers, means=means, scales=scales)


def features(x, base, state):
    centers = state["centers"]
    groups = nearest_condition(x, centers)
    z = np.clip((x - state["means"][groups]) / state["scales"][groups], -12, 12)
    one_hot = np.eye(len(centers))[groups]
    return np.column_stack((z, one_hot, base / state["target_scale"])).astype("float32")


def forward(x, w):
    a = np.tanh(x @ w["w1"] + w["b1"])
    b = np.tanh(a @ w["w2"] + w["b2"])
    return a, b, b @ w["w3"] + w["b3"]


def unguarded(x, parent, state):
    base = parent.predict(x)
    z = features(x, base, state)
    groups = nearest_condition(x,state["centers"])
    correction=np.zeros(len(x))
    for g in np.unique(groups):
        ids=groups==g
        for prefix in [""]+[f"m{i}_" for i in range(int(state.get("members",0)))]:
            w={k:state[f"{prefix}e{g}_{k}"] for k in ("w1","b1","w2","b2","w3","b3","gate_w","gate_b","w_alt","b_alt")}
            _,b,out=forward(z[ids],w)
            gate=1/(1+np.exp(-np.clip(b@w["gate_w"]+w["gate_b"],-25,25)))
            alt=b@w["w_alt"]+w["b_alt"]
            value=np.clip(base[ids]+(out+gate*(alt-out))[:,0]*state["target_scale"],0,state["upper_bound"])
            correction[ids] += (value-base[ids])/(int(state.get("members",0))+1)
    return np.maximum(base + correction,0)



def selected_parent(x, parent, state):
    return np.minimum(unguarded(x, parent, state), state["upper_bound"])

def parent_rul(x, parent, state):
    base=selected_parent(x,parent,state)
    return np.interp(base,state["calibration_inputs"],state["calibration_outputs"]) if "calibration_inputs" in state else base

def correction_features(x,parent,state):
    base = parent_rul(x,parent,state)
    z = features(x,parent.predict(x),state)
    groups=nearest_condition(x,state["centers"])
    out=np.zeros((len(x),72),dtype=np.float64)
    for g in np.unique(groups):
        ii=groups==g
        w={k:state[f"e{g}_{k}"] for k in ("w1","b1","w2","b2","w3","b3","gate_w","gate_b","w_alt","b_alt")}
        _,hidden,first=forward(z[ii],w)
        gate=1/(1+np.exp(-np.clip(hidden@w["gate_w"]+w["gate_b"],-25,25)))
        alt=hidden@w["w_alt"]+w["b_alt"]
        separation=np.clip(alt-first,-3,3)
        h=np.clip(base[ii,None]/100,0,4)
        knots=np.arange(6,dtype=float)[None,:]*.60
        radial=np.exp(-((h-knots)/.60)**2)
        for total in range(6):
            loc=total*12
            share=1.0 if g==total else 0.0
            out[ii,loc:loc+6]=radial*(gate-.5)*share
            out[ii,loc+6:loc+12]=radial*(separation/2)*share
    return base,out


def base_prediction(x, parent, state):
    base,d = correction_features(x,parent,state)
    return np.maximum(base + d @ state["correction_coef"],0) if "correction_coef" in state else base

def gating(x,parent,s):
    z=features(x,parent.predict(x),s)
    group=nearest_condition(x,s["centers"])
    pg=np.empty(len(x));spread=np.empty(len(x))
    for g in np.unique(group):
        mask=group==g
        w={k:s[f"e{g}_{k}"] for k in ("w1","b1","w2","b2","w3","b3","w_alt","b_alt","gate_w","gate_b")}
        _,h,normal=forward(z[mask],w)
        pg[mask]=(1/(1+np.exp(-np.clip(h@w["gate_w"]+w["gate_b"],-25,25))))[:,0]
        spread[mask]=(h@w["w_alt"]+w["b_alt"]-normal)[:,0]
    return group,pg,spread

def rbf(v, knots, width):
    return np.exp(-((v[:,None]-knots[None,:])/width)**2)

def basis(kind,x,base,group,pg,spread,s,exclude=None):
    h=base/100
    shift=rbf(h,np.array([.4,1.25,2.15,3.]),.72)
    cols=np.array([1,2,3,6,7,8,10,11,12,13,14,16,19,20])
    z=np.clip((x[:,cols]-s["means"][group][:,cols])/s["scales"][group][:,cols],-6,6)
    if kind==5:
        # Known failure signatures and dynamic range describe current condition.
        wear=z[:,1]+z[:,2]+z[:,6]
        modes=np.column_stack([pg,1-pg,pg*(1-pg),np.tanh(spread),np.tanh(wear/3)])
        parts=(modes[:,:,None]*shift[:,None,:]).reshape(len(x),-1)
    elif kind==6:
        channels=np.column_stack([z[:,4]-z[:,8],z[:,5]-z[:,9],z[:,3]-z[:,7],z[:,12]-z[:,13],z[:,6]-z[:,10]])
        parts=np.column_stack((np.tanh(channels),np.tanh(channels)*h[:,None],np.tanh(channels)*(pg[:,None]-.5)))
    else:
        raise ValueError("Unknown residual head")
    return parts

def predict_to(x,parent,s):
    base=base_prediction(x,parent,s)
    group,pg,spread=gating(x,parent,s)
    for kind in s.get("rounds",[]):
        d=basis(int(kind),x,base,group,pg,spread,s)
        for g in np.unique(group):
            ids=group==g
            base[ids]+=d[ids]@s[f"r{kind}coef{g}"]
        base=np.maximum(base,0)
    return base,group,pg,spread

def predict(x,parent,state):
    return predict_to(x,parent,state)[0]
