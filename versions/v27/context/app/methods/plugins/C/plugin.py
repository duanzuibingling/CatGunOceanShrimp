"""C-MAPSS current-frame, operating-condition-specific residual MLP for official C checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np


FORMAT = "abc.c.regime_residual.v1"
HIDDEN = 32
WIDTH = 25
PARAMETERS = ("w1", "b1", "w2", "b2")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def official_modules(directory):
    directory = directory.resolve(strict=True)
    sys.path.insert(0, str(directory))
    from baselines.data import flatten, json_value, read_dataset
    from baselines.model import Model
    return Model, flatten, json_value, read_dataset


def load_base(args):
    model_class, flatten, parse, read_dataset = official_modules(args.official)
    model = model_class.load(args.checkpoint)
    expected, _ = flatten({"sensors": [0.0] * 21, "settings": [0.0] * 3})
    decoded = [json.loads(k) for k in expected]
    requested = [[["key", name], ["index", j]] for name, length in (("sensors",21),("settings",3)) for j in range(length)]
    if decoded != requested or model.meta.get("profile") != "C" or model.meta["task"] != "regression" or model.meta["paths"] != expected:
        raise ValueError("Expected official C features in sensors[0:21], settings[0:3] order")
    return model, flatten, parse, read_dataset


def new_state(checkpoint_sha, model):
    sizes = {"w1": (WIDTH, HIDDEN), "b1": (HIDDEN,), "w2": (HIDDEN,), "b2": ()}
    s = dict(format=np.array(FORMAT), checkpoint_sha=np.array(checkpoint_sha), groups=np.empty(0, dtype="int64"),
             mean=np.empty((0, 24)), scale=np.empty((0, 24)), steps=np.empty(0, dtype="int64"),
             epoch=np.array(0, dtype="int64"), target_scale=np.array(float(model.meta["target_scale"])))
    for name, shape in sizes.items():
        for prefix in ("", "first_", "second_"):
            s[prefix+name] = np.empty((0, *shape))
    return s


def load_extension(path, digest, model):
    with np.load(path, allow_pickle=False) as archive:
        state = {k: archive[k] for k in archive.files}
    if str(state.get("format")) != FORMAT or str(state.get("checkpoint_sha")) != digest:
        raise ValueError("Extension format or parent checkpoint SHA-256 mismatch")
    expected = new_state(digest, model)
    if set(state.keys()) != set(expected.keys()):
        raise ValueError("Incomplete extension")
    groups = state["groups"]
    if groups.ndim != 1 or groups.dtype != np.int64 or len(groups) == 0 or len(np.unique(groups)) != len(groups):
        raise ValueError("Invalid operating conditions")
    for key, base in expected.items():
        if base.dtype.kind not in "if":
            continue
        shape = (len(groups), *base.shape[1:]) if base.ndim else ()
        if state[key].shape != shape or state[key].dtype != base.dtype or not np.isfinite(state[key]).all():
            raise ValueError(f"Invalid array {key}")
    if (state["scale"] <= 0).any() or (state["steps"] < 0).any() or state["epoch"] < 0 or state["target_scale"] != expected["target_scale"]:
        raise ValueError("Invalid scaler or Adam state")
    if any((state["second_"+k] < 0).any() for k in PARAMETERS):
        raise ValueError("Invalid Adam second moment")
    return state


def add_group(state, label, rows):
    rng = np.random.default_rng(np.random.SeedSequence([1129, int(label) % 2**32]))
    scale = rows.std(axis=0)
    scale[scale < 1e-6] = 1
    arrays = dict(groups=label, mean=rows.mean(axis=0), scale=scale, steps=0,
                  w1=rng.normal(0, 1/np.sqrt(WIDTH), (WIDTH,HIDDEN)), b1=np.zeros(HIDDEN),
                  w2=np.zeros(HIDDEN), b2=0.0)
    for key in PARAMETERS:
        for prefix in ("first_", "second_"):
            arrays[prefix+key] = np.zeros_like(arrays[key])
    for key, value in arrays.items():
        state[key] = np.concatenate([state[key], np.asarray(value, dtype=state[key].dtype)[None]])


def feature_matrix(state, g, x, baseline):
    normalized = np.clip((x-state["mean"][g])/state["scale"][g], -12, 12)
    return np.column_stack((normalized, baseline/state["target_scale"]))


def optimize(state, g, f, target, args, check=lambda: None):
    seed = np.random.SeedSequence([1129, int(state["groups"][g]) % 2**32, int(state["epoch"])])
    order = np.random.default_rng(seed).permutation(len(f))
    for start in range(0, len(order), args.batch_size):
        check()
        idx = order[start:start+args.batch_size]
        x = f[idx]
        hidden = np.tanh(x @ state["w1"][g] + state["b1"][g])
        err = hidden @ state["w2"][g] + state["b2"][g] - target[idx]
        dy = 2*err/len(idx)
        dh = dy[:,None]*state["w2"][g][None,:]*(1-hidden*hidden)
        gradients = dict(w1=x.T@dh, b1=dh.sum(axis=0), w2=hidden.T@dy, b2=dy.sum())
        state["steps"][g] += 1
        t = int(state["steps"][g])
        for key, grad in gradients.items():
            m, v = state["first_"+key], state["second_"+key]
            m[g] = .9*m[g] + .1*grad
            v[g] = .999*v[g] + .001*grad*grad
            state[key][g] -= args.learning_rate * (m[g]/(1-.9**t)) / (np.sqrt(v[g]/(1-.999**t))+1e-8)


def save_new(state, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
    try:
        with temporary.open("wb") as out:
            np.savez(out, **state)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def training_epochs(model, state, x, y, args, check=lambda: None):
    """Yield only complete epochs. The caller owns the (private) working state."""
    baseline = model.predict(x)
    labels = np.rint(x[:,21]).astype("int64")
    for label in np.unique(labels):
        if label not in state["groups"]:
            add_group(state, label, x[labels==label])
    active = []
    for g, label in enumerate(state["groups"]):
        sel = labels == label
        if sel.any():
            active.append((g, feature_matrix(state,g,x[sel],baseline[sel]), (y[sel]-baseline[sel])/state["target_scale"]))
    for _ in range(args.epochs):
        for g, f, target in active:
            optimize(state,g,f,target,args,check)
        state["epoch"] += 1
        if not all(np.isfinite(state[k]).all() for k in PARAMETERS):
            raise ValueError("Nonfinite fit")
        yield int(state["epoch"])


def train(args):
    if args.output.exists() or args.epochs < 1 or args.batch_size < 1 or not 0 < args.learning_rate <= 1:
        raise ValueError("Training needs a fresh output file and positive finite training parameters")
    start = time.perf_counter()
    model, _, _, read_dataset = load_base(args)
    checkpoint_sha = sha(args.checkpoint)
    state = load_extension(args.resume_extension, checkpoint_sha, model) if args.resume_extension else new_state(checkpoint_sha, model)
    data = read_dataset(args.train, "regression", expected_paths=model.meta["paths"])
    x, y = data["x"], data["y"]
    initial = int(state["steps"].sum())
    for _ in training_epochs(model, state, x, y, args):
        pass
    save_new(state,args.output)
    print(json.dumps(dict(train_sha256=data["sha256"], rows=len(y), checkpoint_sha256=checkpoint_sha,
        prior_extension_sha256=sha(args.resume_extension) if args.resume_extension else None,
        extension_sha256=sha(args.output), official_checkpoint_steps=model.meta["steps"], initial_extension_steps=initial,
        final_extension_steps=int(state["steps"].sum()), extension_epochs=int(state["epoch"]),
        operating_groups=state["groups"].tolist(), elapsed_wall_s=time.perf_counter()-start),allow_nan=False))


def predict_values(model, state, x):
    base = model.predict(x)

    def corrected(g, rows, b):
        f = feature_matrix(state, g, rows, b)
        h = np.tanh(f @ state["w1"][g] + state["b1"][g])
        delta = (h @ state["w2"][g] + state["b2"][g])*state["target_scale"]
        return np.maximum(b + delta, 0.0)

    if len(x) == 1:
        return corrected(int(np.abs(state["groups"] - x[0,21]).argmin()), x, base)
    # Argmin over stored order, not rint(): unseen settings and ties match serving.
    groups = np.abs(state["groups"] - x[:,21,None]).argmin(axis=1)
    result = np.empty_like(base)
    for g in np.unique(groups):
        mask = groups == g
        result[mask] = corrected(g, x[mask], base[mask])
    return result


def predict(args):
    model, flatten, parse, _ = load_base(args)
    state = load_extension(args.extension,sha(args.checkpoint),model)
    for line in sys.stdin:
        if not line.strip():
            continue
        request = parse(line)
        if not isinstance(request, dict) or set(request)!={"inputs"}:
            raise ValueError("Prediction accepts only inputs")
        paths, values = flatten(request["inputs"])
        if paths != model.meta["paths"]:
            raise ValueError("Invalid C feature schema")
        x = np.asarray([values],dtype=np.float64)
        print(json.dumps({"outputs":{"value":float(predict_values(model,state,x)[0])}},allow_nan=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="command",required=True)
    tr=subs.add_parser("train")
    pred=subs.add_parser("predict")
    for cmd in (tr,pred):
        cmd.add_argument("--official",type=Path,required=True,help="Root containing the supplied official baselines package")
        cmd.add_argument("--checkpoint",type=Path,required=True,help="Actual checkpoint authorized for this round")
    tr.add_argument("--train",type=Path,required=True,help="This round's authorized training JSONL")
    tr.add_argument("--output",type=Path,required=True,help="New extension.npz file")
    tr.add_argument("--resume-extension",type=Path,help="Selected same-format extension paired to this checkpoint")
    tr.add_argument("--epochs",type=int,default=5)
    tr.add_argument("--batch-size",type=int,default=256)
    tr.add_argument("--learning-rate",type=float,default=.002)
    pred.add_argument("--extension",type=Path,required=True)
    args=parser.parse_args()
    (train if args.command=="train" else predict)(args)
