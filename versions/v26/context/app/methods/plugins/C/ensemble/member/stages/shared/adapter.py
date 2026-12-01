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
    a,b,_ = forward(z,state)
    gate = 1/(1+np.exp(-np.clip(b @ state["gate_w"] + state["gate_b"],-25,25)))
    heads = np.column_stack([b @ state["w3"] + state["b3"], b @ state["w_alt"] + state["b_alt"]])
    correction = (heads[:,0] + gate[:,0]*(heads[:,1]-heads[:,0]))*state["target_scale"]
    return np.maximum(base + correction,0)



def predict(x, parent, state):
    return np.minimum(unguarded(x, parent, state), state["upper_bound"])
