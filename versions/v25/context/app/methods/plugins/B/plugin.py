"""Train and serve a B failure-mode residual extension using the supplied official package."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = os.environ.get("BASELINE_CPU_THREADS", "1")
import numpy as np


VERSION = "bearing-mode-residual-v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(x, paths):
    names = [tuple(item for _, item in json.loads(path))[-2:] for path in paths]
    axes = []
    for axis in ("horizontal", "vertical"):
        def value(key):
            return x[:, names.index((axis, key))]
        measured = [np.log(np.maximum(value(key), 1e-12)) for key in
                    ("rms", "kurtosis", "crest_factor", "spectral_centroid", "spectral_kurtosis", "dominant_freq")]
        power = np.column_stack([value(key) for key in
                                 ("band1_energy_0_2k", "band2_energy_2k_6k", "band3_energy_6k_12k")])
        total = np.maximum(power.sum(axis=1), 1e-12)
        measured.extend(np.log(np.maximum(power[:, i] / total, 1e-12)) for i in (0, 2))
        axes.append(np.column_stack(measured))
    return np.column_stack(((axes[0] + axes[1]) * .5, abs(axes[0] - axes[1])))


def mode_labels(z, y, groups):
    names, inverse = np.unique(groups, return_inverse=True)
    descriptors = []
    for i in range(len(names)):
        rows = np.flatnonzero(inverse == i)
        ordered = rows[np.argsort(y[rows])]
        size = max(1, int(np.ceil(.1 * len(rows))))
        low = np.median(z[ordered[:size]], axis=0)
        high = np.median(z[ordered[-size:]], axis=0)
        descriptors.append(np.concatenate((low, low - high)))
    desc = np.stack(descriptors)
    desc = (desc - desc.mean(axis=0)) / np.maximum(desc.std(axis=0), .1)
    k = min(3, len(np.unique(desc, axis=0)))
    centers = [desc[0]]
    for _ in range(1, k):
        distance = np.sum((desc[:, None] - centers)**2, axis=2).min(axis=1)
        centers.append(desc[int(distance.argmax())])
    centers = np.asarray(centers)
    for _ in range(16):
        label = np.argmin(np.sum((desc[:, None] - centers)**2, axis=2), axis=1)
        for j in np.unique(label):
            centers[j] = desc[label == j].mean(axis=0)
    _, compact = np.unique(label, return_inverse=True)
    return compact[inverse]


def design(z, state):
    scaled = np.clip((z - state["center"]) / state["scale"], -5., 5.)
    return np.column_stack((np.ones(len(z)), scaled, np.cos(scaled @ state["directions"] + state["phase"])))


def fit_ridge(z, target):
    rng = np.random.default_rng(33472)
    state = dict(center=z.mean(axis=0), scale=np.maximum(z.std(axis=0), 1e-5),
                 directions=rng.normal(size=(z.shape[1], 128)) / np.sqrt(z.shape[1]),
                 phase=rng.uniform(0., 2. * np.pi, 128))
    phi = design(z, state)
    state["offset"] = target.mean(axis=0)
    gram = phi.T @ phi
    gram.flat[::len(gram) + 1] += 20.
    state["coef"] = np.linalg.solve(gram, phi.T @ (target - state["offset"]))
    return state


def prefixed(prefix, state):
    return {prefix + key: value for key, value in state.items()}


def subset(prefix, state):
    return {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}


def evaluate_ridge(z, state):
    return design(z, state) @ state["coef"] + state["offset"]


def correction(z, stage):
    gate = np.maximum(.01, evaluate_ridge(z, subset("gate_", stage)))
    gate /= gate.sum(axis=1, keepdims=True)
    experts = np.column_stack([evaluate_ridge(z, subset(f"expert{j}_", stage))
                               for j in range(gate.shape[1])])
    return np.sum(gate * experts, axis=1)


def infer(model, x, z, state):
    estimate = model.predict(x)
    for i in range(int(state["stage_count"])):
        estimate = np.maximum(0., estimate + .5 * correction(z, subset(f"s{i}_", state)))
    return estimate


def fit(args, model, state, existing):
    from baselines.data import read_dataset
    if args.output.exists():
        raise ValueError("Training output must be a new directory")
    data = read_dataset(args.train, "regression", expected_paths=model.meta["paths"])
    with args.train.open(encoding="utf-8-sig") as stream:
        groups = [row.get("meta", {}).get("bearing", "") for line in stream if line.strip()
                  for row in [json.loads(line)]]
    if not all(isinstance(g, str) for g in groups) or len(groups) != len(data["y"]):
        raise ValueError("Invalid training grouping")
    z = snapshot(data["x"], model.meta["paths"])
    # Without reliable unit metadata, fit one pooled component over the authorized rows.
    groups = np.asarray(groups if all(groups) else [""] * len(groups))
    modes = mode_labels(z, data["y"], groups)
    k = int(modes.max()) + 1
    residual = data["y"] - infer(model, data["x"], z, state)
    stage = prefixed("gate_", fit_ridge(z, np.eye(k)[modes]))
    for j in range(k):
        ix = modes == j
        stage.update(prefixed(f"expert{j}_", fit_ridge(z[ix], residual[ix])))
    index = int(state["stage_count"])
    state.update(prefixed(f"s{index}_", stage))
    state["stage_count"] = np.array(index + 1)
    state["previous_extension_sha256"] = np.array(sha(existing) if existing else "")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp) / "artifacts"
        out.mkdir()
        shutil.copyfile(args.checkpoint, out / "checkpoint.npz")
        if sha(out / "checkpoint.npz") != str(state["checkpoint_sha256"]):
            raise ValueError("Parent changed during fit")
        with (out / "extension.npz").open("xb") as f:
            np.savez_compressed(f, **state)
        digest = sha(out / "extension.npz")
        out.rename(args.output)
    print(json.dumps(dict(rows=len(residual), modes=k, stage_count=index + 1,
                          training_sha256=data["sha256"], previous_extension_sha256=str(state["previous_extension_sha256"]),
                          checkpoint_sha256=str(state["checkpoint_sha256"]), extension_sha256=digest)))


def serve(model, state):
    from baselines.data import flatten, json_value
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json_value(line)
        if not isinstance(req, dict) or "inputs" not in req or set(req) - {"inputs", "task"}:
            raise ValueError("Expected a single input-only JSONL request")
        if req.get("task", "regression") != "regression":
            raise ValueError("Expected regression")
        paths, values = flatten(req["inputs"])
        if paths != model.meta["paths"]:
            raise ValueError("Input schema mismatch")
        x = np.asarray([values])
        result = infer(model, x, snapshot(x, paths), state)
        print(json.dumps({"outputs": {"value": float(result[0])}}, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--train", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    predict = sub.add_parser("predict")
    for cmd in (train, predict):
        cmd.add_argument("--official", type=Path, required=True)
        cmd.add_argument("--checkpoint", type=Path, required=True)
        cmd.add_argument("--extension", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official.resolve(strict=True)))
    from baselines.model import Model
    model = Model.load(args.checkpoint)
    if model.meta.get("profile") != "B" or model.meta.get("target_unit") != "minutes":
        raise ValueError("Expected official B checkpoint in minutes")
    digest = sha(args.checkpoint)
    existing = args.extension
    if existing is None:
        state = dict(version=np.array(VERSION), checkpoint_sha256=np.array(digest), stage_count=np.array(0))
    else:
        with np.load(existing, allow_pickle=False) as f:
            state = {k: f[k] for k in f.files}
        if str(state.get("version", "")) != VERSION or str(state.get("checkpoint_sha256", "")) != digest:
            raise ValueError("Incompatible extension or incorrect parent checkpoint")
    if args.command == "train":
        fit(args, model, state, existing)
    else:
        serve(model, state)


if __name__ == "__main__":
    main()
