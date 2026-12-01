import json, math
import numpy as np

def load_ckpt(path):
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.keys()}
    out["meta"] = json.loads(str(out["metadata"]))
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

class _CkptModel:
    """把 SDK 的 dict checkpoint 适配成 dp.cosine / dp.b_engine 需要的 Model 接口。"""

    def __init__(self, ck):
        self.ck = ck
        self.params = {k: ck[k] for k in ("w1", "b1", "w2", "b2")}
        self.first = {k: ck["adam_first_" + k] for k in ("w1", "b1", "w2", "b2")}
        self.second = {k: ck["adam_second_" + k] for k in ("w1", "b1", "w2", "b2")}
        self.meta = ck["meta"]
        self.meta.setdefault("seed", 1)
        self.meta.setdefault("steps", 0)
        self.meta.setdefault("epochs", 0)

    def normalized(self, x):
        return np.clip((np.asarray(x, dtype=np.float64) - self.ck["mean"]) / self.ck["scale"],
                       -10, 10)

    def forward(self, xn):
        h = np.tanh(xn @ self.params["w1"] + self.params["b1"])
        return h, h @ self.params["w2"] + self.params["b2"]

    def predict(self, x):
        _h, logits = self.forward(self.normalized(x))
        return logits.reshape(-1) * self.meta["target_scale"] + self.meta["target_mean"]

    def validate(self):
        for name, arr in self.params.items():
            if not np.all(np.isfinite(arr)):
                raise ValueError("nonfinite param %s" % name)
        for name in ("mean", "scale"):
            if not np.all(np.isfinite(self.ck[name])):
                raise ValueError("nonfinite %s" % name)
        lr = self.meta.get("learning_rate")
        if lr is not None and not (0.0 < float(lr) <= 1.0):
            raise ValueError("learning_rate out of range: %r" % (lr,))

    def export(self):
        for k in ("w1", "b1", "w2", "b2"):
            self.ck[k] = self.params[k]
            self.ck["adam_first_" + k] = self.first[k]
            self.ck["adam_second_" + k] = self.second[k]
        self.ck["meta"] = self.meta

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

def _reg_rows(rows, profile):
    X, Y, G = [], [], []
    for r in rows:
        y = r.get("answer")
        if y is None:
            continue
        vec, _paths = features_with_paths(r.get("inputs"))
        X.append(vec)
        Y.append(float(y))
        meta = r.get("meta") or {}
        G.append(str(meta.get("bearing") if profile == "B" else
                     meta.get("source_subset", "0")))
    return np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64), np.asarray(G)

def _reg_metrics(model, rows, profile):
    X, Y, G = _reg_rows(rows, profile)
    p = np.maximum(model.predict(X).reshape(-1), 0.0)
    cmax = model.meta.get("clip_max")
    if cmax:
        p = np.minimum(p, float(cmax))
    d = p - Y
    rmse = float(np.sqrt(np.mean(d ** 2)))
    mae = float(np.mean(np.abs(d)))
    dn = np.clip(np.where(d < 0, -d / 13.0, d / 10.0), 0.0, 50.0)
    nasa = float(np.sum(np.exp(dn) - 1.0))
    groups = {}
    for g in np.unique(G):
        m = G == g
        groups[str(g)] = float(np.sqrt(np.mean(d[m] ** 2)))
    return {"rmse": rmse, "mae": mae, "nasa": nasa,
            "worst": max(groups.values()) if groups else rmse,
            "groups": groups, "n": int(len(Y))}
