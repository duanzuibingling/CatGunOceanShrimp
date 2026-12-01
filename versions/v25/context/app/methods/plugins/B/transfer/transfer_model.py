"""Cross-bearing shaft-speed and severe-vibration estimates fitted on complete training bearings."""
import json

import numpy as np
import lifetime


def columns(paths):
    names = [tuple(v for _, v in json.loads(p))[-2:] for p in paths]
    return {key: [names.index((axis, key)) for axis in ("horizontal", "vertical")]
            for key in ("dominant_freq", "rms")}


def fit(x, y, groups, paths):
    axis = columns(paths)
    freq = x[:, axis["dominant_freq"]]
    level = np.max(x[:, axis["rms"]], axis=1)
    names, unit_idx = np.unique(groups, return_inverse=True)
    unit_durations, speed_classes, onset = [], [], []
    for i in range(len(names)):
        mask = unit_idx == i
        life = y[mask]
        duration = max(1., float(np.max(life)))
        peaks = freq[mask].ravel()
        rotational = peaks[(peaks >= 30.) & (peaks <= 42.)]
        speed = int(np.argmin(abs(np.array([35., 37.5, 40.])-np.median(rotational)))) if len(rotational) else 3
        unit_durations.append(duration)
        speed_classes.append(speed)
        early = level[mask][life >= .5 * np.max(life)]
        onset.append(float(np.quantile(early,.95)))
    log_time = np.log(unit_durations)
    speed_classes = np.asarray(speed_classes)
    labels, inverse = np.unique(speed_classes,return_inverse=True)
    log_centers = np.array([log_time[inverse == i].mean() for i in range(len(labels))])
    pooled_var = np.mean((log_time-log_centers[inverse])**2)
    estimates = []
    for i in range(len(labels)):
        durations = log_time[inverse == i]
        shrunk_var = (np.var(durations)*len(durations)+pooled_var)/(len(durations)+1)
        estimates.append(np.clip(np.exp(log_centers[i]+1.5*shrunk_var),1.,max(unit_durations)))
    state = {"durations":np.array(estimates), "observed_speed_classes":labels}
    lifetime.ridge(lifetime.order_features(freq),np.eye(len(labels))[inverse[unit_idx]],"speed_",state)
    # Penalize only high-amplitude states beyond the healthy range of every observed training unit.
    threshold = max(onset)
    severe = level > threshold
    typical = [np.mean(y[(unit_idx==i) & severe]) for i in range(len(names)) if np.any((unit_idx==i) & severe)]
    state.update(threshold=np.array(threshold), tail=np.array(np.median(typical) if typical else np.mean(y)))
    return state


def predict(x, paths, state):
    axis = columns(paths)
    frequency = x[:,axis["dominant_freq"]]
    score = lifetime.infer_ridge(lifetime.order_features(frequency),"speed_",state)
    weights = np.maximum(score,0.)
    denom = weights.sum(axis=1,keepdims=True)
    weights = np.divide(weights,denom,out=np.full_like(weights,1/weights.shape[1]),where=denom>0)
    prior = .5*(weights @ state["durations"])
    amp = np.max(x[:,axis["rms"]],axis=1)
    weight = np.clip(amp/max(float(state["threshold"]),1e-12)-1.,0.,1.)
    return prior, weight, float(state["tail"])


def correct(prediction, weight, tail):
    return prediction + weight * (np.minimum(prediction,tail)-prediction)


def choose_method(requested, state):
    if requested == "auto":
        covered = np.isin([0,1,2],state["observed_speed_classes"]).all()
        return "transfer" if covered else "terminal"
    return requested
