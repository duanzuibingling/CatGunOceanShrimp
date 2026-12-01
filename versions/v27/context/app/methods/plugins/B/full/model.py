"""Full train-only fault-mode model and forward pass."""
import json
import numpy as np
import lifetime
import tree
import modes
import logmode
import experts
import order
from order import design,order_features,parent_pred


def fit(x, y, groups, paths, parent):
    """Fit every component from the current authorized rows, including model selection inside training."""
    unique = np.unique(groups)
    rates = np.asarray([0., .125, .25, .5, 1., 2., 4., 8.])
    strengths = np.asarray([1., 10., 100., 1000.])
    error_support, error_order = np.zeros(len(rates)), np.zeros(len(strengths))
    raw = order_features(x, paths)
    if len(unique) > 1:
        for g in unique:
            tr, held = groups != g, groups == g
            state = order.fit_support(x[tr], y[tr], groups[tr])
            dist, nearest = order.support(x[held], state)
            w = order.trust(dist[:, None], rates[None, :])
            q = w * nearest[:, None] + (1. - w) * state["prior"]
            error_support += np.sum((q - y[held, None]) ** 2, axis=0)
            st, coefs = order.build(raw[tr], y[tr], strengths)
            q = np.maximum(0., order.design(raw[held], st) @ coefs)
            error_order += np.sum((q - y[held, None]) ** 2, axis=0)
    st = order.fit_support(x, y, groups)
    st["rate"] = rates[error_support.argmin()]
    harmonic, coefs = order.build(raw, y, [strengths[error_order.argmin()]])
    st.update(harmonic, coef=coefs[:, 0])
    freq, amp = signals(x, paths)
    st.update(lifetime.fit(freq, amp, y, groups, grouping="observed_shaft"))
    tree_x = np.column_stack((x, lifetime.order_features(freq)))
    st["forest"] = tree.fit(tree_x, y)
    z = modes.features(x, paths)
    gate, mode_cv = modes.fit(z, y, groups)
    st.update(gate)
    base = np.concatenate([parent_pred(chunk, parent, st) for chunk in np.array_split(x, min(40, len(x)))])
    raw_order = order.design(raw, st) @ st["coef"]
    level_order = np.maximum(0., base + .5 * (raw_order - base))
    life = lifetime.predict(freq, amp, st)["scale_only"]
    level_prior = level_order + .5 * (life - level_order)
    reg = tree.predict(tree_x, st["forest"])
    level_forest = level_prior + .5 * (reg - level_prior)
    specialized = modes.predict(z, st)
    level_mode = level_forest + .5 * (specialized - level_forest)
    delta = specialized - level_mode
    st["refit_alpha"] = np.array(np.clip((delta @ (y - level_mode)) / max(1e-12, delta @ delta), 0., 1.))
    k = int(st["mode_k"])
    power_st, power_cv = logmode.fit(z, y, groups, k)
    st.update(power_st)
    classes = modes.teacher(z, y, groups, k)
    power = float(st["transform_power"])
    target = np.log1p(y) if power == 0. else ((y + 1.)**power - 1.) / power
    for seed in (77, 491, 908):
        rng = np.random.default_rng(seed)
        for j in range(k):
            index = np.flatnonzero(classes == j)
            subset = rng.choice(index, size=max(1, int(.9 * len(index))), replace=False)
            lifetime.ridge(z[subset], target[subset], f"bag{seed}_{j}_", st)
    st["active_stages"] = np.array([5, 6, 7, 8])
    for stage in st["active_stages"]:
        addition = experts.fit(x, y, groups, paths, int(stage), st)
        st.update({f"extra{stage}_{key}": value for key, value in addition.items()})
    return st, dict(rate=float(st["rate"]), ridge=float(strengths[error_order.argmin()]),
                    mode_count=k, target_power=power, mode_cv=mode_cv, power_cv=power_cv)


def predict(x, parent, state):
    paths = parent.meta["paths"]
    result = baseline(x, paths, parent, state)
    for i in state["active_stages"]:
        prefix = f"extra{i}_"
        component = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        expert = experts.infer(x, paths, int(i), state, component)
        result += .5 * (expert - result)
    for i in range(int(state.get("continuations", 0))):
        branch = lifetime.infer_ridge(modes.features(x, paths), f"continuation{i}_", state)
        result = np.maximum(0., result + .5 * branch)
    return result

def signals(x, paths):
    labels = [tuple(v for _, v in json.loads(p))[-2:] for p in paths]
    freq = x[:, [labels.index((ax, "dominant_freq")) for ax in ("horizontal", "vertical")]]
    amp = x[:, [labels.index((ax, k)) for ax in ("horizontal", "vertical") for k in ("rms", "kurtosis", "crest_factor")]]
    return freq, amp



def baseline(x,paths,model,st):
    base = parent_pred(x, model, st)
    order_pred = design(order_features(x, paths), st) @ st["coef"]
    previous = np.maximum(0., base + .5 * (order_pred - base))
    freq, amp = signals(x, paths)
    life = lifetime.predict(freq, amp, st)["scale_only"]
    joint = previous + .5 * (life - previous)
    projected = tree.predict(np.column_stack((x, lifetime.order_features(freq))), st["forest"])
    parent = joint + .5 * (projected - joint)
    expert = modes.predict(modes.features(x, paths), st)
    joint19 = parent + .5 * (expert - parent)
    parent20 = joint19 + st["refit_alpha"] * (expert - joint19)
    transformed = logmode.transformed(modes.features(x,paths),st)
    stage8 = parent20 + .5*(transformed-parent20)
    result=stage8
    z=modes.features(x,paths)
    k=int(st["mode_k"])
    weights=np.maximum(.01,lifetime.infer_ridge(z,"mode_gate_",st))
    weights=weights/weights.sum(axis=1,keepdims=True)
    predictions=[]
    for seed in (77,491,908):
        out=np.column_stack([np.maximum(0.,lifetime.infer_ridge(z,f"bag{seed}_{j}_",st)) for j in range(k)])
        value=np.sum(out*weights,axis=1)
        pw=float(st["transform_power"])
        predictions.append(np.expm1(value) if pw==0 else np.power(np.maximum(1.,pw*value+1.),1./pw)-1.)
    candidate=np.mean(predictions,axis=0)
    result=result+.5*(candidate-result)
    return result
