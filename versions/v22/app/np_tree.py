#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""np_tree.py — 纯 numpy 直方图 GBDT（平方损失回归），E22「轻量 numpy 树估计器」可行性验证。

目标：在**镜像只允许 numpy** 的约束下，逼近 docs/121 的 HistGradientBoostingRegressor
（val 47.396 / test 62.283 / test FD004 72.88 / pred max 333.5 / tail300 bias −153.5）。
本文件不含 sklearn；`--stage cmp` 才 import sklearn 做**离线一致性对照**（不参与交付路径）。

核心估计器 ≈ 190 行（binning / histogram / best-first 增长 / 直方图相减 / 逐树下降）。

口径（与 work/engine/e15c/c_fit.py 完全一致，便于逐位对比）：
  target = clip(y, 0, 350)；pred = clip(raw, 0, 350)；特征 = 官方 24 维 flatten，
  z = clip((x - mean_train) / std_train, -10, 10)；max_bins=255 分位分箱（midpoint）。
  训练集 = data/official/C/public/train.jsonl（113,089 行）；
  val = public/validation.jsonl（23,049）；test = 共享 NASA（4 FD 合并 104,897）。

复跑：
  .venv\\Scripts\\python.exe work\\engine\\e22\\np_tree.py --stage all
  .venv\\Scripts\\python.exe work\\engine\\e22\\np_tree.py --stage cmp   # 与 sklearn 一致性对照
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

# v25 兼容补丁（唯一改动，只影响本文件 CLI 阶段的数据/输出路径，估计器 HistGBDT 不读它）：
# 镜像里模块位于 /app/np_tree.py（parents 只有 3 级），本地在 work/v25/img（4 级）。
_HERE = Path(__file__).resolve()
ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else _HERE.parent
DATA = ROOT / "data" / "official" / "C"
SHARED = ROOT / "work" / "shared_pkg" / "data" / "C_CMAPSS_test难数据"
OUT = Path(__file__).resolve().parent / "results"

TARGET_CAP = 350.0
CLIP_MAX = 350.0
BIN_EDGES = [0, 50, 100, 150, 200, 250, 300, 350, 400, 500, 10 ** 9]
BIN_LABELS = ["0-50", "50-100", "100-150", "150-200", "200-250",
              "250-300", "300-350", "350-400", "400-500", "500+"]

# 预注册：A 为主臂（= docs/121 hgb_300x31 超参）；B/C/D 只作预算/稳健性臂，选型只看 val。
CONFIGS = {
    "A_300x31": dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                     min_samples_leaf=40, l2_regularization=1.0, max_bins=255),
    "B_300x63": dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=63,
                     min_samples_leaf=60, l2_regularization=10.0, max_bins=255),
    "C_150x31": dict(max_iter=150, learning_rate=0.15, max_leaf_nodes=31,
                     min_samples_leaf=40, l2_regularization=1.0, max_bins=255),
    "D_300x31_b64": dict(max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                         min_samples_leaf=40, l2_regularization=1.0, max_bins=64),
}
PRIMARY = "A_300x31"

# 预注册判据（docs/121 §4.1 的机器可判版本；先写后看数）
CRITERIA = {
    "val_rmse_max": 47.6,
    "test_rmse_max": 62.3,
    "test_FD004_max": 73.5,
    "pred_max_max": 350.0,
    "test_tail300_bias_min": -158.0,
    "note": "五项须同时满足；test 只报不选（选型只用 val）。",
}


# --------------------------------------------------------------------------- 数据
def flatten_inputs(inputs):
    """官方 baselines/data.py::flatten 的等价实现（dict 键排序，只看数值叶子）。"""
    values = []

    def visit(value):
        if isinstance(value, dict):
            for key in sorted(value):
                low = key.lower().replace("-", "").replace("_", "")
                if low in {"truerul", "normalizedrul", "remainingusefullife", "rul", "totalsnapshots"}:
                    raise ValueError("forbidden target-derived input field %r" % key)
                visit(value[key])
        elif isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("non-numeric input leaf")
        elif not math.isfinite(float(value)):
            raise ValueError("non-finite input leaf")
        else:
            values.append(float(value))

    visit(inputs)
    return values


def load_jsonl(paths):
    x, y, subset, unit = [], [], [], []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                x.append(flatten_inputs(row["inputs"]))
                y.append(float(row["answer"]))
                meta = row.get("meta") or {}
                subset.append(str(meta.get("source_subset", "?")))
                unit.append(str(meta.get("unit", "?")))
    return {"x": np.asarray(x, dtype=np.float64), "y": np.asarray(y, dtype=np.float64),
            "subset": np.asarray(subset), "unit": np.asarray(unit), "n": len(y)}


def load_all():
    t0 = time.time()
    train = load_jsonl([DATA / "public" / "train.jsonl"])
    val = load_jsonl([DATA / "public" / "validation.jsonl"])
    test = load_jsonl([SHARED / ("test_%s.jsonl" % fd) for fd in ("FD001", "FD002", "FD003", "FD004")])
    print("[data] train=%d val=%d test=%d %.2fs" % (train["n"], val["n"], test["n"], time.time() - t0))
    return train, val, test


# --------------------------------------------------------------------------- 分箱
def quantile_edges(X, max_bins=255):
    """逐特征等频分箱阈值。

    规则（与 docs/121 参考实现 HistGradientBoostingRegressor 的 bin_mapper 同口径，
    是公开文档里的等频分箱，不是它的私有取舍）：
      ① 在 float32 上取 unique；② unique ≤ max_bins 用相邻 distinct 值中点；
      ③ 否则用 max_bins 等分位点的 "averaged_inverted_cdf" 插值（不去重）。
    ⇒ 每个特征 len(edges)+1 个箱，最多 max_bins 箱。
    """
    x32 = np.asarray(X, dtype=np.float32)
    edges = []
    for j in range(x32.shape[1]):
        col = x32[:, j]
        dv = np.unique(col).astype(np.float64)
        if dv.size <= 1:
            edges.append(np.zeros(0, dtype=np.float64))
        elif dv.size <= max_bins:
            edges.append((dv[:-1] + dv[1:]) * 0.5)
        else:
            q = np.linspace(0.0, 100.0, max_bins + 1)[1:-1]
            thr = np.percentile(col, q, method="averaged_inverted_cdf")
            edges.append(np.minimum(np.unique(thr), 1e38))
    return edges


def bin_data(X, edges):
    """箱号 = #{阈值 < x}（searchsorted left）⇒ 分裂规则 'bin <= c' 等价于 'x <= edges[c]'。"""
    B = np.zeros(X.shape, dtype=np.uint8)
    for j, thr in enumerate(edges):
        if thr.size:
            B[:, j] = np.searchsorted(thr, X[:, j], side="left").astype(np.uint8)
    return B


# --------------------------------------------------------------------------- 估计器
class HistGBDT:
    """直方图 GBDT 回归（平方损失 + L2 正则 + best-first 增长 + 直方图相减）。"""

    def __init__(self, max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
                 min_samples_leaf=40, l2_regularization=1.0, max_bins=255):
        self.max_iter = int(max_iter)
        self.learning_rate = float(learning_rate)
        self.max_leaf_nodes = int(max_leaf_nodes)
        self.min_samples_leaf = int(min_samples_leaf)
        self.l2 = float(l2_regularization)
        self.max_bins = int(max_bins)

    # -- 直方图（每节点一次：逐特征 bincount，counts 与残差和）
    @staticmethod
    def _hist(B, resid, rows, nbin):
        f = B.shape[1]
        cnt = np.empty((f, nbin), dtype=np.int64)
        sm = np.empty((f, nbin), dtype=np.float64)
        w = resid[rows]
        for j in range(f):
            b = B[rows, j]
            cnt[j] = np.bincount(b, minlength=nbin)[:nbin]
            sm[j] = np.bincount(b, weights=w, minlength=nbin)[:nbin]
        return cnt, sm

    # -- 最优分裂：gain = sl²/(nl+λ) + sr²/(nr+λ) − s²/(n+λ)
    def _best_split(self, cnt, sm, n_node):
        ml, l2 = self.min_samples_leaf, self.l2
        s_tot = sm.sum(axis=1)
        n_l = np.cumsum(cnt, axis=1)
        s_l = np.cumsum(sm, axis=1)
        n_r = n_node - n_l
        s_r = s_tot[:, None] - s_l
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = (s_l * s_l / (n_l + l2) + s_r * s_r / (n_r + l2)
                    - (s_tot * s_tot / (n_node + l2))[:, None])
        valid = (n_l >= ml) & (n_r >= ml)
        valid[:, -1] = False
        gain = np.where(valid, gain, -np.inf)
        k = int(np.argmax(gain))
        j, c = divmod(k, cnt.shape[1])
        g = float(gain[j, c])
        if not np.isfinite(g) or g <= 0.0:
            return None
        return j, c, g

    def fit(self, X, y):
        t0 = time.time()
        n = X.shape[0]
        self.edges_ = quantile_edges(X, self.max_bins)
        self.nbin_ = self.max_bins
        B = bin_data(X, self.edges_)
        self.base_ = float(y.mean())
        pred = np.full(n, self.base_, dtype=np.float64)
        pack = {"feat": [], "thr": [], "cut": [], "left": [], "right": [], "val": [], "isleaf": [], "depth": [], "n_nodes": []}
        self.fit_curve_ = []
        root_bins = np.ascontiguousarray(B.T, dtype=np.intp)
        root_counts = np.array([np.bincount(col,minlength=self.nbin_) for col in root_bins])
        for it in range(self.max_iter):
            tree, assign = self._grow(B, y - pred, root_bins, root_counts)
            pred += tree["val"][assign]
            for key in ("feat", "thr", "cut", "left", "right", "val", "isleaf"):
                pack[key].append(tree[key])
            pack["depth"].append(tree["depth"])
            pack["n_nodes"].append(len(tree["feat"]))
            if (it + 1) % 50 == 0:
                rmse = float(np.sqrt(np.mean((np.clip(pred, 0, CLIP_MAX) - y) ** 2)))
                self.fit_curve_.append({"iter": it + 1, "train_rmse_cap": rmse,
                                        "seconds": round(time.time() - t0, 2)})
        self.base_ = float(y.mean())
        self.t_off_ = np.concatenate([[0], np.cumsum(pack["n_nodes"])]).astype(np.int64)
        for key in ("feat", "thr", "cut", "left", "right", "val", "isleaf"):
            arr = np.concatenate(pack[key]) if pack[key] else np.zeros(0)
            setattr(self, key + "_", arr)
        self.feat_ = self.feat_.astype(np.int32)
        self.cut_ = self.cut_.astype(np.int32)
        self.left_ = self.left_.astype(np.int32)
        self.right_ = self.right_.astype(np.int32)
        self.isleaf_ = self.isleaf_.astype(bool)
        self.thr_ = self.thr_.astype(np.float64)
        self.val_ = self.val_.astype(np.float64)
        self.depth_ = np.asarray(pack["depth"], dtype=np.int32)
        self.n_features_ = X.shape[1]
        self.n_edges_ = np.asarray([len(e) for e in self.edges_], dtype=np.int32)
        self.fit_seconds_ = time.time() - t0
        return self

    def _grow(self, B, resid, root_bins, root_counts):
        n = B.shape[0]
        l2, ml, maxl = self.l2, self.min_samples_leaf, self.max_leaf_nodes
        nbin = self.nbin_
        feat, thr, cut, left, right, val, isleaf, dep = [], [], [], [], [], [], [], []

        def add_node(s_sum, nrows, depth):
            feat.append(0)
            thr.append(0.0)
            cut.append(0)
            left.append(-1)
            right.append(-1)
            val.append(s_sum / (nrows + l2))
            isleaf.append(True)
            dep.append(depth)
            return len(feat) - 1

        rows0 = np.arange(n, dtype=np.int64)
        root = add_node(float(resid.sum()), n, 0)
        assign = np.full(n, root, dtype=np.int32)
        cnt = root_counts
        sm = np.array([np.bincount(col,weights=resid,minlength=nbin) for col in root_bins])
        heap, info, hists = [], {}, {}
        n_leaves = 1

        def maybe_push(nid, rows, cnt, sm, depth):
            if len(rows) < 2 * ml:
                return
            bs = self._best_split(cnt, sm, len(rows))
            if bs is None:
                return
            info[nid] = rows
            hists[nid] = (cnt, sm)
            heapq.heappush(heap, (-bs[2], nid, bs[0], bs[1], depth))

        maybe_push(root, rows0, cnt, sm, 0)
        while heap and n_leaves < maxl:
            _neg, nid, j, c, depth = heapq.heappop(heap)
            rows = info.pop(nid)
            cnt_p, sm_p = hists.pop(nid)
            mask = B[rows, j] <= c
            rows_l, rows_r = rows[mask], rows[~mask]
            s_l, s_r = float(resid[rows_l].sum()), float(resid[rows_r].sum())
            id_l = add_node(s_l, len(rows_l), depth + 1)
            id_r = add_node(s_r, len(rows_r), depth + 1)
            feat[nid], thr[nid], cut[nid] = j, float(self.edges_[j][c]), int(c)
            left[nid], right[nid] = id_l, id_r
            isleaf[nid] = False
            assign[rows_l], assign[rows_r] = id_l, id_r
            n_leaves += 1
            if len(rows_l) <= len(rows_r):                       # 直方图相减
                cl, sl = self._hist(B, resid, rows_l, nbin)
                cr, sr = cnt_p - cl, sm_p - sl
            else:
                cr, sr = self._hist(B, resid, rows_r, nbin)
                cl, sl = cnt_p - cr, sm_p - sr
            maybe_push(id_l, rows_l, cl, sl, depth + 1)
            maybe_push(id_r, rows_r, cr, sr, depth + 1)

        lr = self.learning_rate
        tree = {"feat": np.asarray(feat, np.int32), "thr": np.asarray(thr, np.float64),
                "cut": np.asarray(cut, np.int32),
                "left": np.asarray(left, np.int32), "right": np.asarray(right, np.int32),
                "val": np.asarray(val, np.float64) * lr,
                "isleaf": np.asarray(isleaf, bool), "depth": int(dep and max(dep))}
        return tree, assign

    # -- 推理：逐树下降，向量化（镜像里就是这 20 行）
    # 直接在原始特征上比较 thr（= 箱切点中点）：b(x)=#{t<x} ⇒ "bin<=c" ⇔ "x<=edges[c]"，
    # 与按箱号下降等价，但省去推理时的 searchsorted。
    def predict_raw(self, X):
        m = X.shape[0]
        out = np.full(m, self.base_, dtype=np.float64)
        idx = np.arange(m, dtype=np.int64)
        for t in range(len(self.t_off_) - 1):
            a, b = int(self.t_off_[t]), int(self.t_off_[t + 1])
            feat, thr = self.feat_[a:b], self.thr_[a:b]
            lft, rgt, leaf = self.left_[a:b], self.right_[a:b], self.isleaf_[a:b]
            node = np.zeros(m, dtype=np.int64)
            for _ in range(int(self.depth_[t]) + 1):
                act = ~leaf[node]
                if not act.any():
                    break
                r = idx[act]
                nd = node[r]
                go = X[r, feat[nd]] <= thr[nd]
                node[r] = np.where(go, lft[nd], rgt[nd])
            out += self.val_[a:b][node]
        return out

    def predict_binned(self, B):
        """按箱号下降（诊断用，应与 predict_raw 逐位一致）。"""
        m = B.shape[0]
        out = np.full(m, self.base_, dtype=np.float64)
        idx = np.arange(m, dtype=np.int64)
        for t in range(len(self.t_off_) - 1):
            a, b = int(self.t_off_[t]), int(self.t_off_[t + 1])
            feat, cut = self.feat_[a:b], self.cut_[a:b]
            lft, rgt, leaf = self.left_[a:b], self.right_[a:b], self.isleaf_[a:b]
            node = np.zeros(m, dtype=np.int64)
            for _ in range(int(self.depth_[t]) + 1):
                act = ~leaf[node]
                if not act.any():
                    break
                r = idx[act]
                nd = node[r]
                go = B[r, feat[nd]] <= cut[nd]
                node[r] = np.where(go, lft[nd], rgt[nd])
            out += self.val_[a:b][node]
        return out

    # -- 逐行推理（平台是逐行一问一答：contest_harness.predict.serve_predictions）
    def flatten_python(self):
        """把每棵树转成 Python list，避免单行推理触发上千次 numpy 调用。"""
        trees = []
        for t in range(len(self.t_off_) - 1):
            a, b = int(self.t_off_[t]), int(self.t_off_[t + 1])
            trees.append((self.feat_[a:b].tolist(), self.thr_[a:b].tolist(),
                          self.left_[a:b].tolist(), self.right_[a:b].tolist(),
                          self.isleaf_[a:b].tolist(), self.val_[a:b].tolist()))
        self._py_trees_ = trees
        return trees

    def predict_one(self, x):
        """单行预测（x = list/序列，长度为 n_features）。~0.1–0.2 ms/行（300 树）。"""
        trees = getattr(self, "_py_trees_", None)
        if trees is None:
            trees = self.flatten_python()
        s = self.base_
        for feat, thr, left, right, leaf, val in trees:
            n = 0
            while not leaf[n]:
                n = left[n] if x[feat[n]] <= thr[n] else right[n]
            s += val[n]
        return s

    def predict(self, X, cap=CLIP_MAX):
        return np.clip(self.predict_raw(X), 0.0, float(cap))

    # -- 产物：纯数组（allow_pickle=False 可直接 np.load 回来）
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        edges = np.concatenate(self.edges_) if self.edges_ else np.zeros(0)
        eoff = np.concatenate([[0], np.cumsum([len(e) for e in self.edges_])]).astype(np.int64)
        np.savez_compressed(
            path, edges=edges, edge_offsets=eoff,
            t_off=self.t_off_, feat=self.feat_, thr=self.thr_, cut=self.cut_,
            left=self.left_, right=self.right_, val=self.val_, isleaf=self.isleaf_,
            depth=self.depth_,
            base=np.float64(self.base_), n_bins=np.int32(self.max_bins),
            meta=np.asarray(json.dumps({"kind": "np_hist_gbdt", "n_features": int(self.n_features_),
                                        "n_trees": int(len(self.t_off_) - 1)}, ensure_ascii=False)))
        return path

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        m = cls()
        m.base_ = float(d["base"])
        eoff = d["edge_offsets"]
        flat = d["edges"]
        m.edges_ = [flat[int(eoff[j]):int(eoff[j + 1])] for j in range(len(eoff) - 1)]
        m.t_off_, m.feat_, m.thr_ = d["t_off"], d["feat"], d["thr"]
        m.cut_ = d["cut"]
        m.left_, m.right_, m.val_ = d["left"], d["right"], d["val"]
        m.isleaf_, m.depth_ = d["isleaf"].astype(bool), d["depth"]
        m.n_features_ = len(m.edges_)
        m.max_bins = int(d["n_bins"])
        return m


# --------------------------------------------------------------------------- 指标
def _nasa(d):
    dn = np.clip(np.where(d < 0, -d / 13.0, d / 10.0), 0.0, 50.0)
    return float(np.sum(np.exp(dn) - 1.0))


def _bins(y):
    return np.clip(np.digitize(y, BIN_EDGES[1:-1], right=False), 0, len(BIN_LABELS) - 1)


def split_metrics(pred, y, subset):
    d = pred - y
    out = {"n": int(len(y)), "rmse": float(np.sqrt(np.mean(d ** 2))),
           "mae": float(np.mean(np.abs(d))), "bias": float(np.mean(d)), "nasa": _nasa(d),
           "pred_min": float(pred.min()), "pred_max": float(pred.max()),
           "pred_p99": float(np.percentile(pred, 99)),
           "pred_gt350": int(np.sum(pred > 350.0)), "y_mean": float(y.mean())}
    sse = float(np.sum(d ** 2))
    groups = {}
    for g in np.unique(subset):
        mk = subset == g
        groups[str(g)] = {"n": int(mk.sum()),
                          "rmse": float(np.sqrt(np.mean(d[mk] ** 2))),
                          "bias": float(np.mean(d[mk]))}
    out["per_subset"] = groups
    idx = _bins(y)
    bins = []
    for b, (label, lo) in enumerate(zip(BIN_LABELS, BIN_EDGES[:-1])):
        mk = idx == b
        if not mk.any():
            bins.append({"bin": label, "n": 0})
            continue
        db = d[mk]
        bins.append({"bin": label, "n": int(mk.sum()), "share": float(mk.mean()),
                     "bias": float(db.mean()), "rmse": float(np.sqrt(np.mean(db ** 2))),
                     "sse_share": float(np.sum(db ** 2) / sse) if sse > 0 else 0.0})
    out["bins"] = bins
    for edge in (200, 300):
        mk = y >= edge
        out["tail%d" % edge] = {"n": int(mk.sum()), "share": float(mk.mean()),
                                "rmse": float(np.sqrt(np.mean(d[mk] ** 2))) if mk.any() else None,
                                "bias": float(np.mean(d[mk])) if mk.any() else None,
                                "sse_share": float(np.sum(d[mk] ** 2) / sse) if sse > 0 else None}
    return out


def _peak_rss_mb():
    """本进程峰值常驻内存（MB）。优先 psutil，其次 psapi(K32GetProcessMemoryInfo)。"""
    try:
        import psutil
        return float(psutil.Process().memory_info().peak_wset) / 2 ** 20
    except Exception:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        f = ctypes.windll.kernel32.K32GetProcessMemoryInfo
        f.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        f.restype = wintypes.BOOL
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        f(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return float(pmc.PeakWorkingSetSize) / 2 ** 20
    except Exception:
        pass
    try:
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return None


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[write] %s" % path.relative_to(ROOT))


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


# --------------------------------------------------------------------------- stage: fit
def stage_fit(splits, names):
    train, val, test = splits
    ytr = np.clip(train["y"], 0.0, TARGET_CAP)
    mu, sd = train["x"].mean(0), train["x"].std(0)
    sd[sd < 1e-12] = 1.0
    z = lambda a: np.clip((a - mu) / sd, -10, 10)
    Ztr, Zva, Zte = z(train["x"]), z(val["x"]), z(test["x"])
    results = []
    for name in names:
        cfg = dict(CONFIGS[name])
        print("[fit] %s %s" % (name, cfg))
        model = HistGBDT(**cfg).fit(Ztr, ytr)
        row = {"name": name, "config": cfg, "primary": name == PRIMARY,
               "fit_seconds": round(model.fit_seconds_, 2), "n_trees": int(len(model.t_off_) - 1),
               "fit_curve": model.fit_curve_}
        t0 = time.time()
        p_va, p_te = model.predict(Zva), model.predict(Zte)
        row["predict_seconds_val"] = round(time.time() - t0, 2)
        t0 = time.time()
        p_te = model.predict(Zte)
        row["predict_seconds_test"] = round(time.time() - t0, 2)
        t0 = time.time()
        p_tr = model.predict(Ztr)
        row["predict_seconds_train"] = round(time.time() - t0, 2)
        row["train"] = split_metrics(p_tr, train["y"], train["subset"])
        row["val"] = split_metrics(p_va, val["y"], val["subset"])
        row["test"] = split_metrics(p_te, test["y"], test["subset"])
        ck = OUT / "ckpt" / ("%s.npz" % name)
        model.save(ck)
        row["ckpt"] = {"path": str(ck.relative_to(ROOT)), "bytes": ck.stat().st_size,
                       "sha256": hashlib.sha256(ck.read_bytes()).hexdigest()}
        # 存回后重载一致性
        m2 = HistGBDT.load(ck)
        delta = float(np.max(np.abs(m2.predict(Zva) - p_va)))
        row["reload_max_abs_delta"] = delta
        row["peak_rss_mb"] = _peak_rss_mb()
        c = CRITERIA
        checks = {
            "val_rmse": row["val"]["rmse"] <= c["val_rmse_max"],
            "test_rmse": row["test"]["rmse"] <= c["test_rmse_max"],
            "test_FD004": row["test"]["per_subset"]["FD004"]["rmse"] <= c["test_FD004_max"],
            "pred_max": row["test"]["pred_max"] <= c["pred_max_max"] and row["test"]["pred_gt350"] == 0,
            "tail300_bias": row["test"]["tail300"]["bias"] >= c["test_tail300_bias_min"],
        }
        row["checks"] = checks
        row["meets_all"] = all(checks.values())
        print("[fit] %-14s %.1fs train %.4f val %.4f test %.4f | test FD004 %.3f pmax %.1f "
              "tail300 %.1f bias | reload Δ %.2e | %s"
              % (name, row["fit_seconds"], row["train"]["rmse"], row["val"]["rmse"],
                 row["test"]["rmse"], row["test"]["per_subset"]["FD004"]["rmse"],
                 row["test"]["pred_max"], row["test"]["tail300"]["bias"],
                 delta, "PASS" if row["meets_all"] else "FAIL"))
        results.append(row)
    out = {"schema": "e22_np_tree_fit/1", "generated_at": _now(),
           "env": {"python": sys.version.split()[0], "numpy": np.__version__,
                   "platform": platform.platform(), "cwd": str(ROOT),
                   "train_sha256": hashlib.sha256((DATA / "public" / "train.jsonl").read_bytes()).hexdigest(),
                   "val_sha256": hashlib.sha256((DATA / "public" / "validation.jsonl").read_bytes()).hexdigest()},
           "recipe": {"target": "clip(y,0,350)", "pred": "clip(raw,0,350)",
                      "normalization": "z = clip((x-mean)/std, -10, 10) 用 train 统计",
                      "binning": "per-feature 等频分位（midpoint）去重，max_bins 上限"},
           "criteria": CRITERIA, "results": results,
           "reference_sklearn": {
               "hgb_300x31": {"val_rmse": 47.3959, "test_rmse": 62.2833, "test_FD004": 72.88,
                              "pred_max": 333.5, "tail300_bias": -153.5, "source": "work/engine/e15c/results/tree.json"},
               "mlp_1200ep": {"val_rmse": 49.5082, "test_rmse": 63.7236, "source": "work/engine/e15c/results/summary.json"}}}
    _write(OUT / "np_tree_fit.json", out)
    return out


# --------------------------------------------------------------------------- stage: cmp
def stage_cmp(splits, names):
    """离线一致性对照：同超参的 sklearn HistGBR vs 本实现（仅诊断，不参与交付）。"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    train, val, test = splits
    ytr = np.clip(train["y"], 0.0, TARGET_CAP)
    mu, sd = train["x"].mean(0), train["x"].std(0)
    sd[sd < 1e-12] = 1.0
    z = lambda a: np.clip((a - mu) / sd, -10, 10)
    Ztr, Zva, Zte = z(train["x"]), z(val["x"]), z(test["x"])
    rows = []
    for name in names:
        cfg = dict(CONFIGS[name])
        sk_params = dict(max_iter=cfg["max_iter"], learning_rate=cfg["learning_rate"],
                         max_leaf_nodes=cfg["max_leaf_nodes"],
                         min_samples_leaf=cfg["min_samples_leaf"],
                         l2_regularization=cfg["l2_regularization"],
                         max_bins=cfg["max_bins"], early_stopping=False, random_state=0)
        t0 = time.time()
        sk = HistGradientBoostingRegressor(**sk_params).fit(Ztr, ytr)
        sk_sec = time.time() - t0
        p_sk_va = np.clip(sk.predict(Zva), 0, CLIP_MAX)
        p_sk_te = np.clip(sk.predict(Zte), 0, CLIP_MAX)
        ck = OUT / "ckpt" / ("%s.npz" % name)
        if not ck.is_file():
            print("[cmp] 缺 %s，先跑 --stage fit" % ck)
            continue
        mine = HistGBDT.load(ck)
        p_my_va, p_my_te = mine.predict(Zva), mine.predict(Zte)
        rows.append({"name": name,
                     "sklearn": {"fit_seconds": round(sk_sec, 2), "n_iter": int(sk.n_iter_),
                                 "val_rmse": float(np.sqrt(np.mean((p_sk_va - val["y"]) ** 2))),
                                 "test_rmse": float(np.sqrt(np.mean((p_sk_te - test["y"]) ** 2)))},
                     "numpy": {"val_rmse": float(np.sqrt(np.mean((p_my_va - val["y"]) ** 2))),
                               "test_rmse": float(np.sqrt(np.mean((p_my_te - test["y"]) ** 2)))},
                     "agreement": {"val_max_abs_pred_delta": float(np.max(np.abs(p_my_va - p_sk_va))),
                                   "val_mean_abs_pred_delta": float(np.mean(np.abs(p_my_va - p_sk_va))),
                                   "test_max_abs_pred_delta": float(np.max(np.abs(p_my_te - p_sk_te))),
                                   "val_corr": float(np.corrcoef(p_my_va, p_sk_va)[0, 1])}})
        print("[cmp] %-14s sklearn %.4f/%.4f (%.1fs) numpy %.4f/%.4f  maxΔ %.2f meanΔ %.2f"
              % (name, rows[-1]["sklearn"]["val_rmse"], rows[-1]["sklearn"]["test_rmse"], sk_sec,
                 rows[-1]["numpy"]["val_rmse"], rows[-1]["numpy"]["test_rmse"],
                 rows[-1]["agreement"]["val_max_abs_pred_delta"],
                 rows[-1]["agreement"]["val_mean_abs_pred_delta"]))
    _write(OUT / "np_tree_cmp.json", {"schema": "e22_np_tree_cmp/1", "generated_at": _now(),
                                      "note": "同超参 sklearn HistGBR（early_stopping=False）与 numpy 实现对照；"
                                              "只证明实现保真度，不作为交付件。", "rows": rows})
    return rows


# --------------------------------------------------------------------------- stage: bench
def stage_bench(splits, name=PRIMARY, n_rows=1500):
    """推理/内存/产物成本：逐行延迟、整批吞吐、R1 分块训练、存回大小。"""
    train, val, test = splits
    ytr = np.clip(train["y"], 0.0, TARGET_CAP)
    mu, sd = train["x"].mean(0), train["x"].std(0)
    sd[sd < 1e-12] = 1.0
    z = lambda a: np.clip((a - mu) / sd, -10, 10)
    Zva = z(val["x"])
    cfg = dict(CONFIGS[name])
    ck = OUT / "ckpt" / ("%s.npz" % name)
    model = HistGBDT.load(ck) if ck.is_file() else HistGBDT(**cfg).fit(z(train["x"]), ytr)
    out = {"schema": "e22_np_tree_bench/1", "generated_at": _now(), "config": name, "params": cfg,
           "n_trees": int(len(model.t_off_) - 1), "ckpt_bytes": int(ck.stat().st_size) if ck.is_file() else None,
           "peak_rss_mb": _peak_rss_mb()}

    # 1) 逐行延迟（平台口径：每行一次 predict 调用）
    rows = [Zva[i] for i in range(min(n_rows, len(Zva)))]
    t0 = time.time()
    model.flatten_python()
    out["flatten_seconds"] = round(time.time() - t0, 3)
    t0 = time.time()
    acc = 0.0
    for r in rows:
        acc += float(model.predict_one(r.tolist()))
    per_row = (time.time() - t0) / len(rows)
    out["per_row_seconds_python"] = per_row
    out["per_row_us_python"] = round(per_row * 1e6, 1)
    out["full_val_predict_seconds_python"] = round(per_row * len(Zva), 2)

    # 2) 逐行但走 numpy 向量化路径（batch=1），量化"naive 实现"的代价
    t0 = time.time()
    for r in rows[:200]:
        model.predict_raw(r.reshape(1, -1))
    per_row_np = (time.time() - t0) / 200
    out["per_row_us_numpy_batch1"] = round(per_row_np * 1e6, 1)
    out["full_val_predict_seconds_numpy_batch1"] = round(per_row_np * len(Zva), 1)

    # 3) 整批吞吐（本地评估口径）
    t0 = time.time()
    model.predict_raw(Zva)
    out["batch_val_seconds"] = round(time.time() - t0, 2)
    Zte = z(test["x"])
    t0 = time.time()
    model.predict_raw(Zte)
    out["batch_test_seconds"] = round(time.time() - t0, 2)

    # 4) R1 分块训练（30 树）
    r1 = dict(cfg)
    r1["max_iter"] = 30
    t0 = time.time()
    m30 = HistGBDT(**r1).fit(z(train["x"]), ytr)
    out["fit_30trees_seconds"] = round(time.time() - t0, 2)
    out["fit_30trees_val_rmse"] = float(np.sqrt(np.mean((m30.predict(Zva) - val["y"]) ** 2)))

    # 5) 存/取
    p = OUT / "bench_tmp.npz"
    t0 = time.time()
    model.save(p)
    out["save_seconds"] = round(time.time() - t0, 3)
    out["save_bytes"] = int(p.stat().st_size)
    t0 = time.time()
    m2 = HistGBDT.load(p)
    out["load_seconds"] = round(time.time() - t0, 3)
    out["reload_max_abs_delta"] = float(np.max(np.abs(m2.predict_raw(Zva) - model.predict_raw(Zva))))
    p.unlink()

    # 6) 平台换算（C 的 MLP 1200ep：本地 98.4s → 平台 280.1s，×2.85；docs/146/167）
    scale = 280.1 / 98.4
    fit_s = getattr(model, "fit_seconds_", None)
    if fit_s is None:
        try:
            fj = json.loads((OUT / "np_tree_fit.json").read_text(encoding="utf-8"))
            fit_s = next(r["fit_seconds"] for r in fj["results"] if r["name"] == name)
        except Exception:
            fit_s = None
    out["fit_seconds"] = fit_s
    out["platform_scale_factor"] = round(scale, 2)
    out["platform_projected_fit_seconds"] = round(fit_s * scale, 1) if fit_s else None
    out["platform_projected_full_val_predict_seconds"] = round(out["full_val_predict_seconds_python"], 1)
    out["note"] = ("逐行路径 = 平台真实调用口径（serve_predictions 每行一次 predict）；"
                   "整批路径 = 本地评估口径。平台换算系数取自 C 的 MLP（本地 98.4s/平台 280.1s）。")
    _write(OUT / "np_tree_bench.json", out)
    print("[bench] %s" % json.dumps({k: v for k, v in out.items()
                                     if k in ("per_row_us_python", "per_row_us_numpy_batch1",
                                              "batch_val_seconds", "fit_30trees_seconds",
                                              "save_bytes", "reload_max_abs_delta")}, ensure_ascii=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="fit", choices=["fit", "cmp", "bench", "all"])
    ap.add_argument("--configs", default=PRIMARY, help="逗号分隔的 CONFIGS 键")
    args = ap.parse_args(argv)
    names = [n.strip() for n in args.configs.split(",") if n.strip()]
    for n in names:
        if n not in CONFIGS:
            raise SystemExit("未知配置 %r；可选 %s" % (n, list(CONFIGS)))
    splits = load_all()
    if args.stage in ("fit", "all"):
        stage_fit(splits, names)
    if args.stage in ("cmp", "all"):
        stage_cmp(splits, names)
    if args.stage in ("bench", "all"):
        stage_bench(splits, names[0])
    print("[done] peak_rss_mb=%.1f" % (_peak_rss_mb() or -1))


if __name__ == "__main__":
    main()
