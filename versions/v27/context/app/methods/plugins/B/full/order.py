"""Single-frame vibration support and shaft-order estimators."""
import json
import numpy as np

def transform(x):
    return np.sign(x) * np.log1p(np.abs(x))


def fit_support(x, y, groups):
    raw = transform(x)
    center = np.mean(raw, axis=0)
    scale = np.maximum(np.std(raw, axis=0), 1e-12)
    z = (raw - center) / scale
    centers, radii, means = [], [], []
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        # Means over life bins summarize different health states of each authorized training bearing.
        for block in np.array_split(idx[np.argsort(y[idx])], min(24, len(idx))):
            c = np.median(z[block], axis=0)
            d2 = np.mean((z[block] - c)**2, axis=1)
            centers.append(c)
            radii.append(np.quantile(d2, .85))
            means.append(np.mean(y[block]))
    radii = np.asarray(radii)
    return dict(center=center, scale=scale, centers=np.asarray(centers),
                radii=np.maximum(radii, np.median(radii)), means=np.asarray(means), prior=np.array(y.mean()))


def support(x, state):
    z = (transform(x) - state["center"]) / state["scale"]
    d2 = np.mean((z[:, None, :] - state["centers"][None, :, :])**2, axis=2)
    closest = d2.argmin(axis=1)
    distance = d2[np.arange(len(x)), closest] / np.maximum(state["radii"][closest], 1e-12)
    return distance, state["means"][closest]


def trust(d, rate):
    return np.exp(-rate * np.maximum(0., d - 1.))


def parent_pred(x, model, state):
    distance, _ = support(x, state)
    w = trust(distance, state["rate"])
    return w * model.predict(x) + (1. - w) * state["prior"]


def order_features(x, paths):
    path_labels = [tuple(k for _, k in json.loads(p))[-2:] for p in paths]
    cols = []
    for axis in ("horizontal", "vertical"):
        frequency = x[:, path_labels.index((axis, "dominant_freq"))]
        for shaft in (35., 37.5, 40.):
            order = frequency / shaft
            # Sensors report the strongest FFT bin. Express its displacement from a
            # candidate shaft harmonic as a fraction of shaft speed.
            harmonic = np.maximum(1., np.rint(order))
            drift = (order - harmonic) / harmonic
            cols.extend((np.clip(drift, -.04, .04), np.clip(np.abs(drift), 0., .04)))
        for field in ("rms", "kurtosis", "spectral_centroid"):
            cols.append(np.log(np.maximum(1e-12, x[:, path_labels.index((axis, field))])))
    return np.column_stack(cols)


def design(raw, state):
    z = np.clip((raw - state["order_center"]) / state["order_scale"], -6., 6.)
    return np.column_stack((np.ones(len(z)), z, np.cos(z @ state["freqs"] + state["phases"])))


def build(raw, y, strengths):
    rng = np.random.default_rng(110)
    state = dict(order_center=raw.mean(axis=0), order_scale=np.maximum(raw.std(axis=0), 1e-12),
                 freqs=rng.normal(size=(raw.shape[1], 160)) / np.sqrt(raw.shape[1]),
                 phases=rng.uniform(0., 2 * np.pi, 160))
    phi = design(raw, state)
    mean = y.mean()
    gram = phi.T @ phi
    right = phi.T @ (y - mean)
    coefs = []
    for s in strengths:
        coef = np.linalg.solve(gram + s * np.eye(len(gram)), right)
        coef[0] += mean
        coefs.append(coef)
    return state, np.column_stack(coefs)


