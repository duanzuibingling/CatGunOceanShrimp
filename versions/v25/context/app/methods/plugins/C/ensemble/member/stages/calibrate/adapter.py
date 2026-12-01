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

def predict(x, parent, state):
    base=selected_parent(x,parent,state)
    return np.interp(base,state["calibration_inputs"],state["calibration_outputs"]) if "calibration_inputs" in state else base
