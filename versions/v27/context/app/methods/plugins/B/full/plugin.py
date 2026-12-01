"""Train and serve the full B conditional failure-mode model with an explicit parent."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = os.environ.get("BASELINE_CPU_THREADS", "1")
# Isolated Python omits the script's directory from its path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import model as recipe
import modes
import lifetime


VERSION = "bearing-full-failure-modes-v1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(args, parent, state, parent_digest):
    from baselines.data import read_dataset
    if args.output.exists():
        raise ValueError("Use a new output directory")
    data = read_dataset(args.train, "regression", expected_paths=parent.meta["paths"])
    x, y = data["x"], data["y"]
    if state is None:
        with args.train.open(encoding="utf-8-sig") as stream:
            groups = [json.loads(line).get("meta", {}).get("bearing", "") for line in stream if line.strip()]
        if not all(isinstance(g, str) for g in groups) or len(groups) != len(y):
            raise ValueError("Invalid training-group metadata")
        if not all(groups):
            groups = [""] * len(y)
        state, details = recipe.fit(x, y, np.asarray(groups), parent.meta["paths"], parent)
        state.update(version=np.array(VERSION), checkpoint_sha256=np.array(parent_digest),
                     continuations=np.array(0))
    else:
        prior = np.concatenate([recipe.predict(chunk, parent, state)
                                for chunk in np.array_split(x, max(1, int(np.ceil(len(x) / 64))))])
        count = int(state["continuations"])
        lifetime.ridge(modes.features(x, parent.meta["paths"]), y - prior, f"continuation{count}_", state)
        state["continuations"] = np.array(count + 1)
        details = dict(method="Fit one symmetric-feature residual layer on the explicit joint parent",
                       previous_extension_sha256=digest(args.extension))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "candidate"
        staged.mkdir()
        shutil.copyfile(args.checkpoint, staged / "checkpoint.npz")
        if digest(staged / "checkpoint.npz") != parent_digest:
            raise ValueError("Parent changed during training")
        with (staged / "extension.npz").open("xb") as output:
            np.savez_compressed(output, **state)
        checksum = digest(staged / "extension.npz")
        staged.rename(args.output)
    print(json.dumps(dict(rows=len(y), train_sha256=data["sha256"], checkpoint_sha256=parent_digest,
                          extension_sha256=checksum, continuations=int(state["continuations"]), fit=details)))


def serve(parent, state):
    from baselines.data import flatten, json_value
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json_value(line)
        if (not isinstance(request, dict) or "inputs" not in request or set(request) - {"inputs", "task"}
                or request.get("task", "regression") != "regression"):
            raise ValueError("Expected one input-only B regression request")
        paths, values = flatten(request["inputs"])
        if paths != parent.meta["paths"]:
            raise ValueError("Input schema mismatch")
        x = np.asarray([values])
        prediction = parent.predict(x) if state is None else recipe.predict(x, parent, state)
        print(json.dumps({"outputs": {"value": float(prediction[0])}}, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--train", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    predict = commands.add_parser("predict")
    for command in (train, predict):
        command.add_argument("--official", type=Path, required=True)
        command.add_argument("--checkpoint", type=Path, required=True)
        command.add_argument("--extension", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official.resolve(strict=True)))
    from baselines.model import Model
    parent = Model.load(args.checkpoint)
    if parent.meta.get("profile") != "B" or parent.meta.get("target_unit") != "minutes":
        raise ValueError("Expected a B regression checkpoint with targets in minutes")
    parent_digest = digest(args.checkpoint)
    state = None
    if args.extension is not None:
        with np.load(args.extension, allow_pickle=False) as saved:
            state = {key: saved[key] for key in saved.files}
        if str(state.get("version", "")) != VERSION or str(state.get("checkpoint_sha256", "")) != parent_digest:
            raise ValueError("Incompatible full extension or incorrect parent checkpoint")
    if args.command == "train":
        fit(args, parent, state, parent_digest)
    else:
        serve(parent, state)


if __name__ == "__main__":
    main()
