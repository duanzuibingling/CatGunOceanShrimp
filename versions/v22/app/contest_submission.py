"""SDK 提交模块（contest.harness.workspace.v2）—— 第四轮审查后修复版（2026-11-17）。

每轮：父权重 + 训练行 → 续训 → 候选 → **提交（平台测量）** → **门禁裁决（合同指标）**
      → 通过则存 state 并选候选，否则选父产物 → 一次模型调用 → finish。
预测：逐行读 stdin、逐行写 stdout；分类 softmax、回归非负。

修复记录（D1–D9、E1–E7、F1–F6）：
  F1 门禁用合同指标：分类算 macro-F1（不再用 accuracy），回归算 RMSE；优先用平台 summary
  F2 门禁三态 pass/reject/unknown；unknown（validation 不可用/过小/无答案）→ **保留父**（fail-closed）
  F3 先提交后裁决：每轮都产生平台测量；被拒轮仍提交候选但不选它，且**不上传 state**
  F4 容差按噪声量级：A 0.005（macro-F1 绝对）、B/C 相对 2%（死区，防噪声误判）
  F5 门禁用全量 validation（A 1,244 / B 1,679 / C 23,049），不再抽样，消除 population 偏差
  F6 父权重不可读 → finish(父产物)（带一次模型调用），不再整轮失败
  D5 /state：只认 model_state.npz，校验 paths/shapes/epochs 单调，steps=max
  D7 自适应按"父是否官方起点（epochs ≤ 20）"；D8 显式 CONTEST_EPOCHS/LR 优先

v25（E24，2026-11-24）只改 C 的估计器，A/B 与 C 的 MLP 回退路径保持 final2b 原样：
  G1 C 的 R1 在 training_rows 上全量拟合 300 棵 numpy 直方图树（A_300x31），产物为
     c_candidate.npz（= candidate/checkpoint.npz），R2–R10 no-op（父产物即树 → 不重训）。
  G2 预测走逐行标量 predict_one（平台每行一次调用；禁止把单行喂给整批向量化路径）。
  G3 双格式加载：父件 MLP 照旧（metadata → w1/b1/w2/b2），树候选按 meta.kind 分派；
     父件 predict 输出逐字节不变，_gate/_reg_metrics 源码不动。
  G4 回退开关 CONTEST_C_ESTIMATOR=mlp（默认 tree）→ C 完全回到 final2b 的 MLP 长训路径。
"""
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
EPOCHS_BY_KEY = {"A": 6, "B": 60, "C": 100}
LR_BY_KEY = {"A": 0.003, "B": 0.025, "C": 0.003}
# A：第 4-10 轮不再归零（原缺陷：warm 配方 0 步，晋升一次后永久停训）
WARM_EPOCHS = {"A": 6, "B": 0, "C": 0}
WARM_LR = {"A": 0.003, "B": 0.025, "C": 0.003}
OFFICIAL_EPOCH_LIMIT = 20
# B/C：官方 train 在 round 1 就全量可用，长训一次做完；后续轮用新标注做小步增量。
LONG_EPOCHS = {"B": 600, "C": 1200}

# Fixed B-sqrt research arm. No environment switch or v19 runtime behavior is imported.
B_TARGET_TRANSFORM = "sqrt"
A_RARE3X_INITIAL_SHA256 = "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757"


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _b_tf(y):
    return np.sqrt(np.maximum(np.asarray(y, dtype=np.float64), 0.0))


def _b_inv(v):
    return np.square(np.maximum(np.asarray(v, dtype=np.float64), 0.0))


def _a_rare3x(X, Y, classes):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    focus = {classes.index(name) for name in ("Acetaldehyde", "Toluene") if name in classes}
    mask = np.isin(Y.astype(np.int64), np.asarray(sorted(focus), dtype=np.int64)) if focus else np.zeros(len(Y), dtype=bool)
    return (np.concatenate((X, X[mask], X[mask]), axis=0),
            np.concatenate((Y, Y[mask], Y[mask]), axis=0), int(mask.sum()))
C_LONG_CHUNK = 1200
INCR_EPOCHS = {"B": 60, "C": 20}
INCR_LR = {"B": 0.001, "C": 0.001}
# 门禁死区：分类用绝对 macro-F1，回归用相对 RMSE
GATE_MARGIN = {"A": 0.01, "B": 0.005, "C": 0.001}
# A 的漂移策略：候选不得比父低超过 A_GATE_TOL，才优先最新（不再是“≥0.60 就晋升”）
A_GATE_FLOOR = 0.60
A_GATE_TOL = 0.0
# B 最差轴承 / C 最差子集 与 NASA 的尾部护栏
B_WORST_TOL = 1.02
C_WORST_TOL = 1.02
C_NASA_TOL = 1.10
CLIP_MAX = {"C": 350.0}

# ---- v25：C 任务 numpy 直方图 GBDT 候选（E22 的 A_300x31 配置，逐项预注册） ----
TREE_KIND = "np_hist_gbdt"
TREE_CONFIG = {"max_iter": 300, "learning_rate": 0.08, "max_leaf_nodes": 31,
               "min_samples_leaf": 40, "l2_regularization": 1.0, "max_bins": 255}
TARGET_CAP = 350.0


def _log(msg):
    sys.stderr.write(msg + "\n")


# ------------------------------------------------------------------ checkpoint
# 双格式：父/历史产物是 MLP（metadata + w1/b1/w2/b2）；v25 的 C 树候选是 np_hist_gbdt
# （meta 为 JSON 字符串 + 扁平化树数组）。分派只多做一次键判断，MLP 分支逐字节不变。
def _is_tree_ck(ck):
    meta = ck.get("meta")
    return isinstance(meta, dict) and str(meta.get("kind") or "") == TREE_KIND


def _c_estimator():
    """C 估计器开关：默认 tree；CONTEST_C_ESTIMATOR=mlp 一键回 final2b 的 MLP 路径。"""
    raw = str(os.environ.get("CONTEST_C_ESTIMATOR", "tree")).strip().lower()
    return "mlp" if raw == "mlp" else "tree"


def _np_tree_module():
    """懒加载镜像内 /app/np_tree.py（纯 numpy 直方图 GBDT，E22 交付件）。"""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import np_tree  # noqa: E402  （只在 C tree 路径用到；A/B 与 mlp 回退不 import）
    return np_tree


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


# ---- 树产物：数组 ↔ HistGBDT（不落盘；落盘用 _save_tree_dict） ----
def _tree_arrays(tree):
    """把一个已 fit 的 HistGBDT 拍平成产物数组（与 np_tree.HistGBDT.save 的键同名）。"""
    edges = np.concatenate(tree.edges_) if tree.edges_ else np.zeros(0)
    eoff = np.concatenate([[0], np.cumsum([len(e) for e in tree.edges_])]).astype(np.int64)
    return {"edges": edges, "edge_offsets": eoff,
            "t_off": np.asarray(tree.t_off_, dtype=np.int64),
            "feat": np.asarray(tree.feat_, dtype=np.int32),
            "thr": np.asarray(tree.thr_, dtype=np.float64),
            "cut": np.asarray(tree.cut_, dtype=np.int32),
            "left": np.asarray(tree.left_, dtype=np.int32),
            "right": np.asarray(tree.right_, dtype=np.int32),
            "val": np.asarray(tree.val_, dtype=np.float64),
            "isleaf": np.asarray(tree.isleaf_, dtype=bool),
            "depth": np.asarray(tree.depth_, dtype=np.int32),
            "base": np.float64(tree.base_),
            "n_bins": np.int32(tree.max_bins)}


def _tree_from_ck(ck):
    """把树产物数组装回 HistGBDT（与 np_tree.HistGBDT.load 同构，但不经临时文件）。"""
    np_tree = _np_tree_module()
    tree = np_tree.HistGBDT()
    tree.base_ = float(ck["base"])
    eoff = np.asarray(ck["edge_offsets"])
    flat = np.asarray(ck["edges"])
    tree.edges_ = [flat[int(eoff[j]):int(eoff[j + 1])] for j in range(len(eoff) - 1)]
    tree.t_off_ = np.asarray(ck["t_off"])
    tree.feat_ = np.asarray(ck["feat"])
    tree.thr_ = np.asarray(ck["thr"])
    tree.cut_ = np.asarray(ck["cut"]) if "cut" in ck else np.zeros(len(tree.feat_), dtype=np.int32)
    tree.left_ = np.asarray(ck["left"])
    tree.right_ = np.asarray(ck["right"])
    tree.val_ = np.asarray(ck["val"])
    tree.isleaf_ = np.asarray(ck["isleaf"]).astype(bool)
    tree.depth_ = np.asarray(ck["depth"])
    tree.n_features_ = len(tree.edges_)
    tree.max_bins = int(ck.get("n_bins", TREE_CONFIG["max_bins"]))
    return tree


def _save_tree_dict(model, path):
    """树产物落盘：除 meta 外的数组原样写入，meta 存 JSON 字符串（allow_pickle=False 可读回）。"""
    payload = {k: v for k, v in model.items() if k != "meta"}
    payload["meta"] = np.asarray(json.dumps(model["meta"], ensure_ascii=False, allow_nan=False))
    np.savez_compressed(path, **payload)


def _save_model_ckpt(model, path):
    """按产物格式落盘：MLP 走原来的 save_ckpt（逐字节不变），树走 _save_tree_dict。"""
    if _is_tree_ck(model):
        _save_tree_dict(model, path)
    else:
        save_ckpt(model, path)


# ------------------------------------------------------------------ features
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


# ------------------------------------------------------------------ training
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


# ------------------------------------------------------------------ /state
def _merge_state(model):
    p = Path("/state") / "model_state.npz"
    if not p.is_file():
        return 0
    try:
        st = load_ckpt(str(p))
    except Exception as exc:
        _log("state unreadable, ignored: %r" % (exc,))
        return 0
    if st.get("meta", {}).get("paths") != model["meta"].get("paths"):
        _log("state path mismatch, ignored")
        return 0
    if int(st["meta"].get("epochs", 0)) > int(model["meta"].get("epochs", 0)):
        _log("state newer than parent, ignored")
        return 0
    for name in ("w1", "b1", "w2", "b2"):
        if name not in st or st[name].shape != model[name].shape:
            _log("state shape mismatch on %s, ignored" % name)
            return 0
    for k in list(model.keys()):
        if k.startswith("adam_") and k in st and st[k].shape == model[k].shape:
            if not np.all(np.isfinite(st[k])):
                _log("state nonfinite on %s, ignored" % k)
                return 0
            model[k] = st[k]
    model["meta"]["steps"] = max(int(model["meta"].get("steps", 0)),
                                 int(st["meta"].get("steps", 0)))
    return 1


# ------------------------------------------------------------------ scoring
def _forward_logits(model, inputs):
    vec, _paths = features_with_paths(inputs)
    xn = np.clip((np.asarray(vec, dtype=np.float64) - model["mean"]) / model["scale"], -10, 10)
    h = np.tanh(xn @ model["w1"] + model["b1"])
    return (h @ model["w2"] + model["b2"]).reshape(-1)


def _score_rows(model, rows, task, metric):
    """按合同指标打分：macro_f1 / accuracy / rmse。只读公开 validation。"""
    gold, pred, errs = [], [], []
    classes = model["meta"].get("classes") or []
    for r in rows:
        y = r.get("answer")
        if y is None:
            continue
        v = _forward_logits(model, r.get("inputs"))
        if task == "regression":
            p = max(0.0, float(v[0]) * model["meta"]["target_scale"] + model["meta"]["target_mean"])
            errs.append((p - float(y)) ** 2)
        else:
            idx = int(np.argmax(v))
            gold.append(str(y))
            pred.append(str(classes[idx]) if idx < len(classes) else str(idx))
    _score_rows.last_rows = len(errs) if task == "regression" else len(gold)
    if task == "regression":
        if not errs:
            return None, None
        return "rmse", math.sqrt(sum(errs) / len(errs))
    if not gold:
        return None, None
    if metric == "accuracy":
        return "accuracy", sum(1 for a, b in zip(gold, pred) if a == b) / len(gold)
    labels = sorted(set(gold) | set(pred))
    f1s = []
    for c in labels:
        tp = sum(1 for a, b in zip(gold, pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(gold, pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(gold, pred) if a == c and b != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return "macro_f1", sum(f1s) / len(f1s) if f1s else 0.0


def _pick(d, names):
    if not isinstance(d, dict):
        return None
    for n in names:
        v = d.get(n)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    for v in d.values():
        if isinstance(v, dict):
            got = _pick(v, names)
            if got is not None:
                return got
    return None


class _CkptModel:
    """把 SDK 的 dict checkpoint 适配成 dp.cosine / dp.b_engine / 门禁需要的 Model 接口。

    v25：树候选也走这个入口（meta.kind == np_hist_gbdt）；MLP 分支与 final2b 逐字节相同，
    因此 _gate / _reg_metrics 的调用方式不需要改，父件两侧都还能 predict。
    """

    def __init__(self, ck):
        self.ck = ck
        self.meta = ck["meta"]
        if _is_tree_ck(ck):
            self.kind = TREE_KIND
            self.meta.setdefault("clip_max", float(CLIP_MAX["C"]))
            self._tree = _tree_from_ck(ck)
            return
        self.kind = "mlp"
        self.params = {k: ck[k] for k in ("w1", "b1", "w2", "b2")}
        self.first = {k: ck["adam_first_" + k] for k in ("w1", "b1", "w2", "b2")}
        self.second = {k: ck["adam_second_" + k] for k in ("w1", "b1", "w2", "b2")}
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
        if getattr(self, "kind", "mlp") == TREE_KIND:
            z = np.asarray(self.normalized(x), dtype=np.float64)
            if z.ndim == 1:
                z = z.reshape(1, -1)
            return self._tree.predict_raw(z)
        _h, logits = self.forward(self.normalized(x))
        out = logits.reshape(-1) * self.meta["target_scale"] + self.meta["target_mean"]
        if str(self.meta.get("b_transform") or "identity") == "sqrt":
            out = _b_inv(out)
        return out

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


def _train_c_tree(X, Y, paths):
    """R1：C 任务在 training_rows 上全量拟合 300 棵直方图树（E22 的 A_300x31 配置）。

    X/Y 是 train() 已解析好的训练行（不重复解析）；返回树产物 dict（数组 + meta），
    与 np_tree.HistGBDT.save 的键同名，另加 mean/scale。
    口径与 docs/175 逐项对齐：y=clip(y,0,350)、z=clip((x-mean)/std,-10,10)、
    统计量只用本轮训练行、255 箱等频分位、lr 0.08 / 31 叶 / min_leaf 40 / λ 1.0。
    """
    np_tree = _np_tree_module()
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.shape[0] < 1000:
        raise RuntimeError("too few training rows for tree: %d" % X.shape[0])
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    z = np.clip((X - mean) / scale, -10.0, 10.0)
    y = np.clip(Y, 0.0, TARGET_CAP)
    t0 = time.monotonic()
    tree = np_tree.HistGBDT(**TREE_CONFIG).fit(z, y)
    fit_seconds = time.monotonic() - t0
    ck = _tree_arrays(tree)
    ck["mean"] = np.asarray(mean, dtype=np.float64)
    ck["scale"] = np.asarray(scale, dtype=np.float64)
    ck["meta"] = {
        "kind": TREE_KIND, "task": "regression", "dataset": "C",
        "n_features": int(tree.n_features_), "n_trees": int(len(tree.t_off_) - 1),
        "config": dict(TREE_CONFIG), "train_rows": int(len(y)),
        "target_cap": TARGET_CAP, "clip_max": float(CLIP_MAX["C"]),
        "normalization": "z = clip((x-mean)/std, -10, 10)，统计量只用 training_rows",
        "binning": "逐特征等频分位（midpoint，max_bins=255）",
        "estimator": "numpy HistGBDT（work/engine/e22/np_tree.py，无 sklearn）",
        "fit_seconds": round(float(fit_seconds), 3),
        "paths": paths, "long_train_done": True,
        "epochs": int(TREE_CONFIG["max_iter"]),
    }
    return ck


def _train_b_long(model, rows):
    import dp.b_engine as be
    X, Y, G = _reg_rows(rows, "B")
    Y = _b_tf(Y)
    model.meta["b_transform"] = B_TARGET_TRANSFORM
    model.meta["target_mean"] = float(np.mean(Y))
    model.meta["target_scale"] = float(np.std(Y) + 1e-12)
    model.meta["batch_size"] = 126
    be.fit_variant(model, X, Y, G, int(LONG_EPOCHS["B"]), 0.025, 126,
                   be.build_cfg("raw"))
    model.meta["long_train_done"] = True
    model.meta["long_epochs"] = int(LONG_EPOCHS["B"])


def _train_c_long(model, rows, seed=7000, epochs=None, epoch_offset=0):
    from dp.cosine import onecycle_train
    X, Y, G = _reg_rows(rows, "C")
    total = int(LONG_EPOCHS["C"])
    epochs = int(epochs if epochs is not None else total)
    onecycle_train(model, X, Y, epochs=epochs, peak_lr=0.018,
                   warmup_frac=0.10, lr_end=1.8e-5, batch=256, seed=int(seed),
                   groups=G, target_cap=350, epoch_offset=int(epoch_offset), total=total,
                   shape="step60", start_lr=0.0)
    model.meta["clip_max"] = float(CLIP_MAX["C"])


def _gate(rnd, parent, cand, task, dataset):
    """返回 (verdict, detail)。verdict ∈ pass/reject/unknown；unknown 一律保留父。"""
    contract_metric = str((rnd.task or {}).get("metric") or "")
    direction = str((rnd.task or {}).get("metric_direction") or "")
    try:
        rows = list(rnd.data.validation_rows())
    except Exception as exc:
        return "unknown", "validation unavailable (%r)" % (exc,)
    if len(rows) < 30:
        return "unknown", "validation too small (%d)" % len(rows)
    if task == "regression" and dataset in ("B", "C"):
        try:
            p = _reg_metrics(_CkptModel(parent), rows, dataset)
            c = _reg_metrics(_CkptModel(cand), rows, dataset)
        except Exception as exc:
            return "unknown", "tail gate error (%r)" % (exc,)
        margin = GATE_MARGIN.get(dataset, 0.005)
        better = c["rmse"] < p["rmse"] * (1.0 - margin)
        worse = c["rmse"] > p["rmse"] * (1.0 + margin)
        tol = B_WORST_TOL if dataset == "B" else C_WORST_TOL
        tail_ok = c["worst"] <= p["worst"] * tol
        if dataset == "C":
            tail_ok = tail_ok and c["nasa"] <= p["nasa"] * C_NASA_TOL
        detail = ("parent rmse=%.6f nasa=%.4g worst=%.6f vs cand rmse=%.6f "
                  "nasa=%.4g worst=%.6f on %d rows, margin %.4f, tail_ok=%s"
                  % (p["rmse"], p["nasa"], p["worst"], c["rmse"], c["nasa"],
                     c["worst"], c["n"], margin, tail_ok))
        if not tail_ok:
            return "reject", detail + " [tail guard]"
        if worse:
            return "reject", detail
        return ("pass_better" if better else "pass_tie"), detail
    try:
        p_metric, p_val = _score_rows(parent, rows, task, contract_metric)
        c_metric, c_val = _score_rows(cand, rows, task, contract_metric)
    except Exception as exc:
        return "unknown", "gate error (%r)" % (exc,)
    if p_val is None or c_val is None:
        return "unknown", "validation has no answers"
    margin = GATE_MARGIN.get(dataset, 0.02)
    if direction == "higher":
        better = (c_val - p_val) > margin
        worse = (p_val - c_val) > margin
    elif direction == "lower":
        rel = (c_val - p_val) / max(abs(p_val), 1e-9)
        better = rel < -margin
        worse = rel > margin
    else:
        # 平台未给 direction 时按指标名推断（rmse/mae/loss → lower；f1/accuracy/auc → higher）
        name = contract_metric.lower()
        if any(k in name for k in ("rmse", "mae", "mse", "loss", "mape")):
            rel = (c_val - p_val) / max(abs(p_val), 1e-9)
            better, worse = rel < -margin, rel > margin
        elif any(k in name for k in ("f1", "accuracy", "acc", "auc")):
            better, worse = (c_val - p_val) > margin, (p_val - c_val) > margin
        else:
            return "unknown", "metric_direction unknown (%r)" % (direction,)
    scored = int(getattr(_score_rows, "last_rows", 0) or len(rows))
    detail = ("parent %s=%.6f vs cand %s=%.6f on %d rows, margin %.4f"
              % (p_metric, p_val, c_metric, c_val, scored, margin))
    if dataset == "A":
        # 容忍降幅：候选不得比父低超过 A_GATE_TOL；满足才取最新（不再“≥0.60 就晋升”）。
        if c_val < A_GATE_FLOOR:
            return "reject", detail + " [A below floor %.2f]" % A_GATE_FLOOR
        if c_val < p_val - A_GATE_TOL:
            return "reject", detail + " [A tolerance: drop %.4f > %.4f]" % (
                p_val - c_val, A_GATE_TOL)
        if better:
            return "pass_better", detail
        return "promote_latest", detail + " [A drop within tolerance, prefer latest]"
    if worse:
        return "reject", detail
    return ("pass_better" if better else "pass_tie"), detail


submitted_global = {}


# ------------------------------------------------------------------ train
def train(rnd):
    global submitted_global
    submitted_global = {}
    dataset = str(rnd.dataset_key)
    parent_id = None
    try:
        parent_id = rnd.parent.artifact_id
    except Exception:
        pass

    def finish_parent(reason, cfg=None, seed=None, submitted=False):
        if not rnd.call_ids:
            try:
                rnd.model([{"role": "user", "content": "保留父产物：" + reason}],
                          max_tokens=min(8, rnd.max_output_tokens), temperature=0)
            except Exception as exc:
                _log("fallback model call failed: %r" % (exc,))
        rnd.finish(selected_artifact_id=parent_id,
                   hypothesis=("已提交候选但本轮不选" if submitted else "本轮不提交新候选"),
                   change_summary=("候选已提交，门禁拒绝后保留父产物" if submitted
                                   else "保留父产物，不做权重更新"),
                   reason=reason,
                   configuration=cfg or {"dataset": dataset},
                   seed=int(seed if seed is not None else
                            os.environ.get("CONTEST_SEED", "1")),
                   history_ids=[],
                   model_call_ids=list(rnd.call_ids))

    try:
        parent_path = rnd.parent.path("checkpoint.npz")
        parent = load_ckpt(str(parent_path))
        model = load_ckpt(str(parent_path))
    except Exception as exc:
        finish_parent("父产物不可读或解析失败，保留父产物：%r" % (exc,))
        return

    declared = str(model["meta"].get("task") or "classification")
    asked = (rnd.task or {}).get("task") if isinstance(rnd.task, dict) else None
    task = str(asked or declared)
    if task != declared:
        raise RuntimeError("task mismatch: contract=%r checkpoint=%r" % (task, declared))

    # v25：C 的树候选在 R1 已训完（父产物就是树产物）→ R2–R10 no-op，不重训、不改父。
    tree_round = dataset == "C" and _c_estimator() == "tree"
    if tree_round and _is_tree_ck(model):
        finish_parent("C 树候选已于上一轮训完（%d 树 A_300x31），本轮 no-op 保留父产物"
                      % int(model["meta"].get("n_trees", 0) or 0),
                      {"dataset": dataset, "epochs": 0, "long_train_done": True,
                       "wall_seconds": getattr(rnd, "wall_seconds", None)})
        return

    used_state = _merge_state(model)

    try:
        rows = list(rnd.data.training_rows())
        classes = model["meta"].get("classes") or []
        expect_paths = model["meta"].get("paths")
        X, Y, skipped = [], [], 0
        for r in rows:
            y = r.get("answer")
            if isinstance(y, str):
                y = float(classes.index(y)) if y in classes else None
            if y is None:
                skipped += 1
                continue
            vec, paths = features_with_paths(r.get("inputs"))
            if expect_paths is not None and paths != expect_paths:
                raise RuntimeError("feature schema mismatch on row %r" % (r.get("id"),))
            X.append(vec)
            Y.append(float(y))
    except Exception as exc:
        finish_parent("训练行读取/解析失败，保留父产物：%r" % (exc,))
        return

    if len(X) < 2:
        finish_parent("本轮可用训练行 %d 条（跳过未知标签 %d），保留父产物" % (len(X), skipped))
        return

    round_index = int(getattr(rnd, "round_index", 1) or 1)
    wall_seconds = getattr(rnd, "wall_seconds", None)
    train_seed = int(os.environ.get("CONTEST_SEED", "1"))
    t_train = time.monotonic()
    a_rare3x_applied = False
    a_external_info = None
    if tree_round:
        # C 的默认估计器：R1 全量拟合 300 棵树（不再做 MLP 的 warm/增量）。
        try:
            model = _train_c_tree(X, Y, paths)
            _finite(model)
        except Exception as exc:
            finish_parent("C 树训练失败，保留父产物：%r" % (exc,),
                          {"dataset": dataset, "epochs": 0, "long_train_done": False,
                           "wall_seconds": wall_seconds})
            return
        epochs = int(TREE_CONFIG["max_iter"])
        base_lr = float(TREE_CONFIG["learning_rate"])
        lr = base_lr
        warm = False
        train_seed = 7000
    elif dataset in ("B", "C"):
        if model["meta"].get("long_train_done"):
            # 长训完成后，用本轮新标注做小步增量；C 继承 target_cap=350 与 v15 warm lr 序列。
            epochs = int(INCR_EPOCHS[dataset])
            warm = False
            if dataset == "C":
                base_lr = 0.0009 * (0.9 ** max(0, round_index - 2))
                Y_train = np.clip(np.asarray(Y), 0.0, 350.0)
            else:
                base_lr = 0.001
                Y_train = _b_tf(np.asarray(Y))
                model["meta"]["b_transform"] = B_TARGET_TRANSFORM
            lr = base_lr
            train_seed = 1000 + int(model["meta"].get("epochs", 0) or 0)
            try:
                train_epochs(model, np.asarray(X), Y_train,
                             epochs=epochs, lr=lr, task=task)
                _finite(model)
            except Exception as exc:
                finish_parent("增量训练失败，保留父产物：%r" % (exc,),
                              {"dataset": dataset, "epochs": 0,
                               "long_train_done": True, "wall_seconds": wall_seconds})
                return
        else:
            # 父产物还没长训过：一次性长训；R1 被拒/失败后下一轮换 seed 重试。
            try:
                cm = _CkptModel(model)
                model["meta"]["seed"] = int(model["meta"].get("seed", 1)) + max(0, round_index - 1)
                if dataset == "B":
                    train_seed = int(model["meta"].get("seed", 1))
                    _train_b_long(cm, rows)
                else:
                    train_seed = 7000 + max(0, round_index - 1)
                    progress = int(model["meta"].get("long_progress", 0) or 0)
                    chunk = min(C_LONG_CHUNK, int(LONG_EPOCHS["C"]) - progress)
                    _train_c_long(cm, rows, seed=train_seed, epochs=chunk,
                                  epoch_offset=progress)
                    progress += chunk
                    cm.meta["long_progress"] = progress
                    cm.meta["long_epochs"] = progress
                    cm.meta["long_train_done"] = progress >= int(LONG_EPOCHS["C"])
                    cm.meta["seed"] = train_seed
                cm.export()
                _finite(model)
            except Exception as exc:
                finish_parent("长训失败，保留父产物：%r" % (exc,),
                              {"dataset": dataset, "epochs": 0,
                               "long_train_done": False, "wall_seconds": wall_seconds})
                return
            if dataset == "B":
                epochs = int(LONG_EPOCHS["B"])
            else:
                epochs = chunk
            base_lr = 0.025 if dataset == "B" else 0.018
            lr = base_lr
            warm = False
    elif dataset == "A" and _sha256_file(parent_path) == A_RARE3X_INITIAL_SHA256:
        try:
            X_train, Y_train, rare_rows = _a_rare3x(X, Y, classes)
            if round_index == 1:
                try:
                    from a_external_payload import load_for_round
                    X_train, Y_train, a_external_info = load_for_round(X, Y, Path(__file__).parent,
                                                                      'df6a72858392d995bae714763b4900063f718ca2caeb5b787d29aadcc8cff4ea', '9f0e615de0572bea09e62c54ea5660e7e3567f5de38796935c84f2704793f7dd')
                except (OSError, ValueError, ImportError) as exc:
                    _log("A_EXTERNAL_FALLBACK: " + str(exc))
            epochs = 24
            base_lr = 0.003
            lr = base_lr
            warm = False
            a_rare3x_applied = True
            model["meta"]["a_training_arm"] = (a_external_info["algorithm"] if a_external_info else "acetaldehyde_rare3x_ep24")
            model["meta"]["a_rare3x_parent_sha256"] = A_RARE3X_INITIAL_SHA256
            model["meta"]["a_rare3x_original_rows"] = int(len(Y))
            model["meta"]["a_rare3x_weighted_rows"] = int(len(Y_train))
            model["meta"]["a_rare3x_duplicated_rows"] = 0 if a_external_info else int(2 * rare_rows)
            if a_external_info:
                model["meta"]["a_external_source"] = a_external_info
            train_epochs(model, X_train, Y_train, epochs=epochs, lr=lr, task=task)
            _finite(model)
        except Exception as exc:
            finish_parent("A rare3x training failed; preserving parent: %r" % (exc,),
                          {"dataset": dataset, "epochs": 0, "wall_seconds": wall_seconds})
            return
    else:
        ep_raw = os.environ.get("CONTEST_EPOCHS")
        lr_raw = os.environ.get("CONTEST_LR")
        epochs = int(ep_raw) if (ep_raw is not None and ep_raw.strip() != "") else None
        base_lr = float(lr_raw) if (lr_raw is not None and lr_raw.strip() != "") else None
        parent_epochs = int(model["meta"].get("epochs", 0) or 0)
        warm = parent_epochs > OFFICIAL_EPOCH_LIMIT
        if epochs is None:
            epochs = (int(os.environ.get("CONTEST_WARM_EPOCHS", WARM_EPOCHS.get(dataset, 20)))
                      if warm else EPOCHS_BY_KEY.get(dataset, 3))
        if base_lr is None:
            base_lr = (float(os.environ.get("CONTEST_WARM_LR", WARM_LR.get(dataset, 0.001)))
                       if warm else LR_BY_KEY.get(dataset, 0.003))
        if epochs <= 0:
            finish_parent("本轮配方为 0 步（%s 已收敛），保留父产物" % dataset,
                          {"dataset": dataset, "epochs": 0, "wall_seconds": wall_seconds})
            return
        lr = base_lr * (0.9 ** max(0, round_index - 1))
        train_seed = 1000 + int(model["meta"].get("epochs", 0) or 0)
        try:
            train_epochs(model, np.asarray(X), np.asarray(Y), epochs=epochs, lr=lr, task=task)
            _finite(model)
        except Exception as exc:
            finish_parent("A 训练失败，保留父产物：%r" % (exc,), seed=train_seed)
            return

    train_seconds = time.monotonic() - t_train
    work = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    cand = work / "candidate"
    try:
        shutil.rmtree(cand, ignore_errors=True)
        cand.mkdir(parents=True, exist_ok=True)
        _save_model_ckpt(model, str(cand / "checkpoint.npz"))
        if tree_round:
            # 任务书约定名：c_candidate.npz（与 candidate/checkpoint.npz 同字节，供本地审计）
            shutil.copyfile(str(cand / "checkpoint.npz"), str(work / "c_candidate.npz"))
    except Exception as exc:
        finish_parent("工作目录不可写，保留父产物：%r" % (exc,))
        return
    meta_round = {"dataset": dataset, "task": task, "train_rows": int(len(Y)),
                  "skipped_rows": int(skipped), "epochs_this_round": int(epochs),
                  "lr_base": float(base_lr), "lr_applied": float(lr),
                  "round_index": round_index, "warm": bool(warm),
                  "state_used": bool(used_state),
                  "long_train_done": bool(model["meta"].get("long_train_done")),
                  "wall_seconds": wall_seconds,
                  "train_seconds": round(float(train_seconds), 3)}
    if tree_round:
        meta_round["estimator"] = TREE_KIND
        meta_round["n_trees"] = int(model["meta"].get("n_trees", 0) or 0)
        meta_round["tree_seconds"] = float(model["meta"].get("fit_seconds", 0.0) or 0.0)
    if a_rare3x_applied:
        meta_round.update({
            "algorithm": "acetaldehyde_rare3x_ep24",
            "focus_classes": ["Acetaldehyde", "Toluene"],
            "source_rows": int(model["meta"].get("a_rare3x_original_rows", 0)),
            "weighted_rows": int(model["meta"].get("a_rare3x_weighted_rows", 0)),
            "duplicated_rows": int(model["meta"].get("a_rare3x_duplicated_rows", 0)),
            "initial_parent_sha256": str(model["meta"].get("a_rare3x_parent_sha256", "")),
        })
    if a_external_info:
        meta_round.pop("focus_classes", None)
        meta_round.update(a_external_info)
    if dataset == "B":
        meta_round["b_target_transform"] = str(model["meta"].get("b_transform") or "identity")
    (cand / "meta.json").write_text(json.dumps(meta_round, ensure_ascii=False), encoding="utf-8")

    # ---- 先提交（每轮都有平台测量）----
    if a_external_info:
        hyp = "A prior-batch balanced external replacement, H3, 24 epochs"
        chg = "Used 208 pinned public UCI #224 observations from b03–b09 in R1; same total steps"
    elif a_rare3x_applied:
        hyp = "A Acetaldehyde rare3x fixed 24 epochs"
        chg = "Acetaldehyde/Toluene training rows duplicated twice; lr=0.003"
    elif dataset == "B":
        hyp = "B sqrt-target 600 epochs" if int(epochs) == int(LONG_EPOCHS["B"]) else "B sqrt-target incremental"
        chg = "B targets use sqrt(y); inference squares the nonnegative inverse"
    elif tree_round:
        hyp = "C NumPy HistGBDT A_300x31"
        chg = "v25 training_rows fit 300-tree NumPy histogram GBDT"
    else:
        hyp = "Parent continuation %d epochs (%s, lr %.4f)" % (epochs, dataset, lr)
        chg = "Adam continuation from parent checkpoint; optimizer state retained"
    try:
        submitted = rnd.submit_candidate(
            cand,
            hypothesis=hyp,
            change_summary=chg,
            configuration=meta_round,
            seed=int(train_seed),
            checkpoint_paths=["checkpoint.npz"], code_paths=[], predict_argv=PREDICT_ARGV)
        submitted_global = submitted or {}
    except Exception as exc:
        finish_parent("候选提交失败，保留父产物：%r" % (exc,), meta_round)
        return

    verdict, detail = _gate(rnd, parent, model, task, dataset)
    meta_round["gate"] = "local_validation"
    meta_round["gate_verdict"] = verdict
    meta_round["gate_detail"] = detail

    try:
        receipt = rnd.model(
            [{"role": "user", "content": "本轮 %s 门禁=%s（%s）" % (dataset, verdict, detail)}],
            max_tokens=min(32, rnd.max_output_tokens), temperature=0)
    except Exception as exc:
        finish_parent("门禁回执模型调用失败，保留父产物：%r" % (exc,), meta_round,
                      seed=train_seed, submitted=True)
        return

    if verdict in ("pass_better", "promote_latest"):
        artifact_id = (submitted or {}).get("artifact_id")
        if not artifact_id:
            finish_parent("候选回执缺 artifact_id，保留父产物", meta_round, seed=train_seed,
                          submitted=True)
            return
        state_dir = work / "state_round"
        try:
            shutil.rmtree(state_dir, ignore_errors=True)
            ws = rnd.state_workspace(state_dir)
            _save_model_ckpt(model, str(ws / "model_state.npz"))
            rnd.save_state(ws)
        except Exception as exc:
            _log("state save skipped: %r" % (exc,))
        _why = "优于父" if verdict == "pass_better" else "不劣于父、优先最新"
        rnd.finish(
            selected_artifact_id=artifact_id,
            hypothesis=hyp,
            change_summary=chg,
            reason="门禁%s（%s）；模型调用号 %s" % (_why, detail, receipt.call_id),
            configuration=meta_round,
            seed=int(train_seed),
            history_ids=[],
            model_call_ids=list(rnd.call_ids))
        return

    # tie / reject / unknown：保留父产物；候选已提交（平台已测量）但不选，删本地候选、state 不更新
    shutil.rmtree(cand, ignore_errors=True)
    _tag = {"reject": "拒绝", "unknown": "未验证", "pass_tie": "死区内持平（未超阈值）"}.get(verdict, verdict)
    finish_parent("门禁%s（%s），保留父产物" % (_tag, detail), meta_round,
                  seed=train_seed, submitted=True)


# ------------------------------------------------------------------ predict
_CACHE = {}
_TREE_CACHE = {}


def _model(path):
    if path not in _CACHE:
        _CACHE[path] = load_ckpt(path)
    return _CACHE[path]


def _tree(path, model):
    """按产物路径缓存 HistGBDT，并只做一次 flatten_python（逐行标量路径的前提）。"""
    if path not in _TREE_CACHE:
        tree = _tree_from_ck(model)
        tree.flatten_python()
        _TREE_CACHE[path] = tree
    return _TREE_CACHE[path]


def predict(sample, model_dir):
    ckpt = os.environ.get("CONTEST_ARTIFACT_PATH") or os.path.join(model_dir, "checkpoint.npz")
    model = _model(ckpt)
    want = str(model["meta"].get("task") or "classification")
    got = str(sample.task)
    if got != want:
        raise RuntimeError("predict task mismatch: request=%r checkpoint=%r" % (got, want))
    vec, paths = features_with_paths(sample.inputs)
    expect = model["meta"].get("paths")
    if expect is not None and paths != expect:
        raise RuntimeError("predict feature schema mismatch (got %d leaves, expected %d)"
                           % (len(paths), len(expect)))
    if _is_tree_ck(model):
        # 平台每行一次 predict：必须走逐行标量路径（单行喂整批向量化会慢 ~120×）。
        n_feat = int(model["meta"].get("n_features") or 0)
        if n_feat and len(vec) != n_feat:
            raise RuntimeError("tree feature count mismatch (got %d, expected %d)"
                               % (len(vec), n_feat))
        tree = _tree(ckpt, model)
        mean = np.asarray(model["mean"], dtype=np.float64)
        scale = np.asarray(model["scale"], dtype=np.float64)
        xz = np.clip((np.asarray(vec, dtype=np.float64) - mean) / scale, -10, 10)
        val = float(tree.predict_one(xz.tolist()))
        if not math.isfinite(val):
            raise RuntimeError("nonfinite regression output")
        val = max(0.0, val)
        cmax = model["meta"].get("clip_max")
        if cmax:
            val = min(val, float(cmax))
        return {"value": val}
    xn = np.clip((np.asarray(vec, dtype=np.float64) - model["mean"]) / model["scale"], -10, 10)
    h = np.tanh(xn @ model["w1"] + model["b1"])
    logits = (h @ model["w2"] + model["b2"]).reshape(-1)
    if want == "regression":
        val = float(logits[0] * model["meta"]["target_scale"] + model["meta"]["target_mean"])
        if str(model["meta"].get("b_transform") or "identity") == "sqrt":
            val = float(_b_inv(np.asarray([val], dtype=np.float64))[0])
        if not math.isfinite(val):
            raise RuntimeError("nonfinite regression output")
        val = max(0.0, val)
        cmax = model["meta"].get("clip_max")
        if cmax:
            val = min(val, float(cmax))
        return {"value": val}
    z = np.exp(logits - logits.max())
    probs = z / z.sum()
    if not np.all(np.isfinite(probs)):
        raise RuntimeError("nonfinite classification output")
    best = int(np.argmax(probs))
    probs[best] = float(probs[best]) + 1e-9
    probs = probs / probs.sum()
    classes = model["meta"].get("classes") or ["c%d" % i for i in range(len(probs))]
    return [{"label": str(classes[i]), "score": float(probs[i])} for i in range(len(probs))]
