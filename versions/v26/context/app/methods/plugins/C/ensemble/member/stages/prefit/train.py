"""Calibrate a residual model from the supplied training file and active parent."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BASELINE_CPU_THREADS"):
    os.environ[key] = "1"
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
from recipe import current
import numpy as np
from adapter import features, fit_scalers, forward


def fit(x, y, parent):
    rng = np.random.default_rng(current().student_seed)
    base = parent.predict(x)
    state = fit_scalers(x)
    state["target_scale"] = np.array(parent.meta["target_scale"])
    inputs = features(x, base, state)
    target = ((y - base) / state["target_scale"]).astype("float32")
    weights = {}
    widths = [inputs.shape[1], 96, 64, 1]
    for index, (n, m) in enumerate(zip(widths, widths[1:]), 1):
        weights["w" + str(index)] = (rng.normal(size=(n, m)) * (1 / n)**0.5).astype("float32")
        weights["b" + str(index)] = np.zeros(m, dtype="float32")
    first = {k: np.zeros_like(w) for k, w in weights.items()}
    second = {k: np.zeros_like(w) for k, w in weights.items()}
    summed = {k: np.zeros_like(w) for k, w in weights.items()}
    step = 0
    history = []
    for epoch in range(36):
        order = rng.permutation(len(inputs))
        loss = 0.0
        lr = 0.0015 if epoch < 20 else 0.0005 if epoch < 30 else 0.0002
        for start in range(0, len(order), 512):
            idx = order[start:start + 512]
            batch = inputs[idx]
            a, b, out = forward(batch, weights)
            err = out[:, 0] - target[idx]
            loss += float(err @ err)
            dy = (2.0 / len(idx)) * err[:, None]
            db = (dy @ weights["w3"].T) * (1 - b*b)
            da = (db @ weights["w2"].T) * (1 - a*a)
            grads = dict(w3=b.T @ dy, b3=dy.sum(0), w2=a.T @ db, b2=db.sum(0),
                         w1=batch.T @ da, b1=da.sum(0))
            step += 1
            for k, g in grads.items():
                first[k] *= 0.9
                first[k] += 0.1 * g
                second[k] *= 0.999
                second[k] += 0.001 * g*g
                weights[k] -= lr * (first[k] / (1 - 0.9**step)) / (np.sqrt(second[k] / (1 - 0.999**step)) + 1e-8)
        history.append(float(np.sqrt(loss / len(inputs)) * state["target_scale"]))
        if epoch >= 30:
            for key in summed:
                summed[key] += weights[key]
    state.update({k: w/6 for k, w in summed.items()})
    return state, history, step


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for opt in ("official", "checkpoint", "train", "output"):
        p.add_argument("--" + opt, required=True, type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.official.resolve()))
    from baselines.model import Model
    started = time.perf_counter()
    parent = Model.load(args.checkpoint)
    rows = [json.loads(line) for line in args.train.read_text(encoding="utf8").splitlines() if line.strip()]
    x = np.array([r["inputs"]["sensors"] + r["inputs"]["settings"] for r in rows], dtype=np.float64)
    y = np.array([r["answer"] for r in rows], dtype=np.float64)
    del rows
    state, hist, steps = fit(x, y, parent)
    args.output.mkdir()
    state["parent_sha256"] = np.array(digest(args.checkpoint))
    extension = args.output / "extension.npz"
    np.savez(extension, **state)
    report = dict(train_file=str(args.train.resolve()), train_sha256=digest(args.train), train_rows=len(y),
        parent_checkpoint=str(args.checkpoint.resolve()), parent_sha256=digest(args.checkpoint),
        parent_steps=parent.meta["steps"], extension_steps=steps, extension_sha256=digest(extension),
        training_rmse_history_cycles=hist, seed=current().student_seed, elapsed_wall_s=time.perf_counter()-started,
        python=sys.version, numpy=np.__version__, argv=sys.argv)
    (args.output / "training.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
