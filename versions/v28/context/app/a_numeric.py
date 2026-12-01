"""Numerics from platform submission v21 (not the sdk-v21 tag)."""
import json, math
import numpy as np

def _a_rare3x(X, Y, classes):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    focus = {classes.index(name) for name in ("Acetaldehyde", "Toluene") if name in classes}
    mask = np.isin(Y.astype(np.int64), np.asarray(sorted(focus), dtype=np.int64)) if focus else np.zeros(len(Y), dtype=bool)
    return (np.concatenate((X, X[mask], X[mask]), axis=0),
            np.concatenate((Y, Y[mask], Y[mask]), axis=0), int(mask.sum()))

def load_ckpt(path):
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.keys()}
    if "metadata" in out:
        out["meta"] = json.loads(str(out["metadata"]))
    elif "meta" in out:
        out["meta"] = json.loads(str(out["meta"]))
    else:
        raise ValueError("checkpoint has neither 'metadata' nor 'meta'")
    return out

def save_ckpt(model, path):
    arrays = {k: v for k, v in model.items() if k != "meta"}
    arrays["metadata"] = json.dumps(model["meta"], ensure_ascii=False, allow_nan=False)
    np.savez(path, **arrays)

def _finite(model):
    for k, v in model.items():
        if k == "meta":
            continue
        if isinstance(v, np.ndarray) and v.dtype.kind == "f" and not np.all(np.isfinite(v)):
            raise ValueError("nonfinite model state: %s" % k)

def features_with_paths(inputs):
    """与官方 baselines/data.py::flatten 同序；非数值/非有限叶子直接拒绝。"""
    paths, values = [], []

    def visit(value, path, depth):
        if depth > 16:
            raise ValueError("input nesting exceeds limit")
        if isinstance(value, dict):
            for key in sorted(value):
                visit(value[key], path + [["key", key]], depth + 1)
        elif isinstance(value, list):
            for i, child in enumerate(value):
                visit(child, path + [["index", i]], depth + 1)
        elif isinstance(value, bool):
            raise ValueError("boolean input leaf is not allowed")
        elif isinstance(value, (int, float)):
            f = float(value)
            if not math.isfinite(f):
                raise ValueError("non-finite input leaf")
            paths.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))
            values.append(f)
        elif value is None:
            raise ValueError("null input leaf is not allowed")
        elif isinstance(value, str):
            raise ValueError("string input leaf is not allowed")
        else:
            raise ValueError("unsupported input leaf type")

    visit(inputs, [], 0)
    return np.asarray(values, dtype=np.float64), paths

def train_epochs(model, X, Y, epochs, lr, batch=128, task="classification"):
    n = len(X)
    if n < 2:
        raise RuntimeError("too few training rows: %d" % n)
    xn = np.clip((X - model["mean"]) / model["scale"], -10, 10)
    is_cls = task == "classification"
    yt = Y.astype(int) if is_cls else (Y - model["meta"]["target_mean"]) / model["meta"]["target_scale"]
    rng = np.random.default_rng(1000 + int(model["meta"].get("epochs", 0)))
    for ep in range(int(epochs)):
        prog = ep / max(1, epochs)
        cur_lr = lr * (1.0 - 0.95 * prog)
        model["meta"]["learning_rate"] = float(cur_lr)
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            if len(idx) < 2:
                continue
            h = np.tanh(xn[idx] @ model["w1"] + model["b1"])
            logits = h @ model["w2"] + model["b2"]
            if is_cls:
                z = logits - logits.max(axis=1, keepdims=True)
                p = np.exp(z)
                p /= p.sum(axis=1, keepdims=True)
                p[np.arange(len(idx)), yt[idx]] -= 1.0
                delta = p / len(idx)
            else:
                err = logits[:, 0] - yt[idx]
                delta = (2.0 * err / len(idx))[:, None]
            grads = {"w2": h.T @ delta, "b2": delta.sum(axis=0)}
            hd = (delta @ model["w2"].T) * (1.0 - h ** 2)
            grads.update(w1=xn[idx].T @ hd, b1=hd.sum(axis=0))
            norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
            model["meta"]["steps"] = int(model["meta"].get("steps", 0)) + 1
            t = model["meta"]["steps"]
            for name, g in grads.items():
                g = g * min(1.0, 5.0 / max(norm, 1e-12))
                model["adam_first_" + name] = 0.9 * model["adam_first_" + name] + 0.1 * g
                model["adam_second_" + name] = 0.999 * model["adam_second_" + name] + 0.001 * g ** 2
                f1 = model["adam_first_" + name] / (1 - 0.9 ** t)
                f2 = model["adam_second_" + name] / (1 - 0.999 ** t)
                model[name] = model[name] - cur_lr * f1 / (np.sqrt(f2) + 1e-8)
        model["meta"]["epochs"] = int(model["meta"].get("epochs", 0)) + 1

def _forward_logits(model, inputs):
    vec, _paths = features_with_paths(inputs)
    xn = np.clip((np.asarray(vec, dtype=np.float64) - model["mean"]) / model["scale"], -10, 10)
    h = np.tanh(xn @ model["w1"] + model["b1"])
    return (h @ model["w2"] + model["b2"]).reshape(-1)

def scores(model, logits):
    z = np.exp(logits - logits.max())
    probs = z / z.sum()
    if not np.all(np.isfinite(probs)):
        raise RuntimeError("nonfinite classification output")
    best = int(np.argmax(probs))
    probs[best] = float(probs[best]) + 1e-9
    probs = probs / probs.sum()
    classes = model["meta"].get("classes") or ["c%d" % i for i in range(len(probs))]
    return [{"label": str(classes[i]), "score": float(probs[i])} for i in range(len(probs))]
