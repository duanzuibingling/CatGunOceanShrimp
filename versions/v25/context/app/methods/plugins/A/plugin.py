"""Fit or serve gas-response pair corrections on a supplied official A checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np


FORMAT = "abc.gas-pair.v1"
GASES = {"Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"}
PAIRS = (("Ethanol", "Acetaldehyde"), ("Acetone", "Toluene"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kinetic_features(x):
    sensors = x.reshape(-1, 2, 4, 2, 8)
    ratio = sensors[..., 2:] / np.maximum(np.abs(sensors[..., :1]), 1e-8)
    pooled = np.median(np.arcsinh(ratio * 10000), axis=(1, 3))
    return pooled.reshape(len(x), -1)


def likelihood(features, state):
    normalized = (features - state["mean"]) / state["std"]
    delta = normalized[:, None, :] - state["centers"]
    whitened = np.einsum("nkd,kde->nke", delta, state["whiteners"])
    return -.5 * (np.sum(whitened**2, axis=2) + state["logdet"])


def fit_likelihood(x, y, baseline, state):
    features = kinetic_features(x)
    mean = features.mean(axis=0)
    std = np.maximum(features.std(axis=0), 1e-8)
    groups = [(features[y == i] - mean) / std for i in range(len(baseline.meta["classes"]))]
    covariance = [np.cov(group.T) for group in groups]
    pooled = np.mean(covariance, axis=0)
    whites, logdet = [], []
    for matrix in covariance:
        values, vectors = np.linalg.eigh(.5 * (matrix + pooled) + .05 * np.eye(len(mean)))
        whites.append(vectors / np.sqrt(values))
        logdet.append(np.log(values).sum())
    state.update(mean=mean, std=std, centers=np.asarray([g.mean(axis=0) for g in groups]),
                 whiteners=np.asarray(whites), logdet=np.asarray(logdet))

    def margin(scores):
        ordered = np.sort(scores, axis=1)
        return max(1., np.median(ordered[:, -1] - ordered[:, -2]))

    state["weight"] = np.array(2. * margin(np.log(np.maximum(baseline.predict(x), 1e-20))) /
                               margin(likelihood(features, state)))


def shift_pair(scores, rows, pair, shift):
    first, second = pair
    left, right = scores[rows, first], scores[rows, second]
    odds = np.log(np.maximum(left, 1e-20)) - np.log(np.maximum(right, 1e-20))
    prob = 1. / (1. + np.exp(-np.clip(odds + shift, -40, 40)))
    total = left + right
    scores[rows, first], scores[rows, second] = total * prob, total * (1. - prob)


def predict(x, baseline, state):
    scores = baseline.predict(x)
    features = kinetic_features(x)
    if "weight" in state:
        pair = [baseline.meta["classes"].index(name) for name in PAIRS[0]]
        rows = np.flatnonzero(np.isin(scores.argmax(axis=1), pair))
        ll = likelihood(features[rows], state)
        shift_pair(scores, rows, pair, state["weight"] * (ll[:, pair[0]] - ll[:, pair[1]]))
    for i in range(int(state["heads"])):
        prefix = f"head{i}_"
        pair = state[prefix + "classes"]
        rows = np.flatnonzero(np.isin(scores.argmax(axis=1), pair))
        z = np.clip((features[rows] - state[prefix + "mean"]) / state[prefix + "std"], -5, 5)
        coef = state[prefix + "coef"]
        shift_pair(scores, rows, pair, .5 * (coef[0] + z @ coef[1:]))
    return scores


def fit_pair(x, y, baseline, state, pair):
    classes = np.array([baseline.meta["classes"].index(name) for name in pair])
    rows = np.flatnonzero(np.isin(y, classes))
    scores = predict(x[rows], baseline, state)
    odds = np.log(np.maximum(scores[:, classes[0]], 1e-20)) - np.log(np.maximum(scores[:, classes[1]], 1e-20))
    target = np.where(y[rows] == classes[0], np.log(49), -np.log(49)) - odds
    raw = kinetic_features(x[rows])
    mean, std = raw.mean(axis=0), np.maximum(raw.std(axis=0), 1e-6)
    design = np.column_stack((np.ones(len(rows)), np.clip((raw - mean) / std, -5, 5)))
    coef = np.linalg.solve(design.T @ design + 10 * np.eye(design.shape[1]), design.T @ target)
    i = int(state["heads"])
    for key, array in dict(classes=classes, mean=mean, std=std, coef=coef).items():
        state[f"head{i}_{key}"] = array
    state["heads"] = np.array(i + 1)


def load_state(extension, parent_sha):
    if extension is None:
        return dict(format=np.array(FORMAT), parent_sha=np.array(parent_sha), heads=np.array(0))
    with np.load(extension, allow_pickle=False) as archive:
        state = dict(archive)
    if str(state["format"]) != FORMAT or str(state["parent_sha"]) != parent_sha:
        raise ValueError("Supplied extension must match this plugin and checkpoint.")
    return state


def train(args, baseline, state, read_dataset):
    target = args.output.resolve()
    if target.exists():
        raise ValueError("Use a new output directory for each training round.")
    data = read_dataset(args.train, "classification", baseline.meta["classes"], baseline.meta["paths"])
    x, y = data["x"], data["y"]
    labels = baseline.meta["classes"]
    updates = []
    if "weight" not in state and all(np.sum(y == i) >= 2 for i in range(len(labels))):
        fit_likelihood(x, y, baseline, state)
        updates.append("fit full-class likelihood for ethanol/acetaldehyde gate")
    elif all(np.any(y == labels.index(g)) for g in PAIRS[0]):
        fit_pair(x, y, baseline, state, PAIRS[0])
        updates.append("fit ethanol/acetaldehyde residual on parent predictions")
    if all(np.any(y == labels.index(g)) for g in PAIRS[1]):
        fit_pair(x, y, baseline, state, PAIRS[1])
        updates.append("fit acetone/toluene residual on current predictions")
    if not updates:
        raise ValueError("The supplied release contains neither supported class pair for fitting.")
    previous_sha = digest(args.extension) if args.extension else None
    state["previous_extension_sha"] = np.array(previous_sha or "")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tempdir:
        result = Path(tempdir) / "result"
        result.mkdir()
        shutil.copyfile(args.checkpoint, result / "checkpoint.npz")
        if digest(result / "checkpoint.npz") != str(state["parent_sha"]):
            raise ValueError("Checkpoint changed during training.")
        np.savez_compressed(result / "extension.npz", **state)
        report = dict(task="A", format=FORMAT, parent_checkpoint_sha256=str(state["parent_sha"]),
                      parent_extension_sha256=previous_sha, train_sha256=data["sha256"],
                      train_rows=len(y), checkpoint_steps=baseline.meta["steps"], updates=updates,
                      extension_sha256=digest(result / "extension.npz"))
        (result / "training.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        result.rename(target)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--train", required=True, type=Path)
    fit.add_argument("--output", required=True, type=Path)
    infer = commands.add_parser("predict")
    for cmd in (fit, infer):
        cmd.add_argument("--official", required=True, type=Path)
        cmd.add_argument("--checkpoint", required=True, type=Path)
        cmd.add_argument("--extension", required=(cmd is infer), type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official.resolve(strict=True)))
    from baselines.data import flatten, json_value, read_dataset
    from baselines.model import Model

    baseline = Model.load(args.checkpoint)
    if (baseline.meta.get("profile") != "A" or set(baseline.meta["classes"]) != GASES or
            len(baseline.meta["paths"]) != 128):
        raise ValueError("Expected the official 128-feature A profile.")
    state = load_state(args.extension, digest(args.checkpoint))
    if args.command == "train":
        train(args, baseline, state, read_dataset)
        return
    for line in sys.stdin:
        if not line.strip():
            continue
        row = json_value(line)
        if not isinstance(row, dict) or set(row) != {"inputs"}:
            raise ValueError("Prediction requires a single inputs field.")
        paths, values = flatten(row["inputs"])
        if paths != baseline.meta["paths"]:
            raise ValueError("Feature schema differs from the supplied checkpoint.")
        probs = predict(np.asarray([values]), baseline, state)[0]
        print(json.dumps({"outputs": [{"label": k, "score": float(s)}
              for k, s in zip(baseline.meta["classes"], probs, strict=True)]}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
