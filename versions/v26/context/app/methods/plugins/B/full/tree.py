"""Randomized regression-tree ensemble, NumPy only, returning numeric arrays."""
import numpy as np


def fit(x, y, seed=43, ntrees=64, minleaf=16):
    rng = np.random.default_rng(seed)
    trees = []
    for _ in range(ntrees):
        nodes = []
        def grow(idx, depth):
            node = len(nodes)
            target = y[idx]
            nodes.append([-1., 0., -1., -1., float(target.mean())])
            if len(idx) < 2 * minleaf or depth >= 13:
                return node
            best_gain = 0.
            for j in rng.choice(x.shape[1], size=min(x.shape[1], 8), replace=False):
                v = x[idx, j]
                thresholds = rng.choice(v, 4)
                parts = v[:, None] <= thresholds
                nl = parts.sum(axis=0)
                nr = len(v) - nl
                valid = (nl >= minleaf) & (nr >= minleaf)
                sums = parts.T @ target
                gains = (sums - nl * target.mean())**2 * len(v) / np.maximum(1, nl * nr)
                gains[~valid] = 0.
                k = int(np.argmax(gains))
                if gains[k] > best_gain:
                    best_gain, best_j, best_threshold = gains[k], j, thresholds[k]
            if best_gain > 0.:
                mask = x[idx, best_j] <= best_threshold
                left = grow(idx[mask], depth + 1)
                right = grow(idx[~mask], depth + 1)
                nodes[node][:4] = [best_j, best_threshold, left, right]
            return node
        grow(rng.choice(len(x), size=min(len(x), max(2, int(.75 * len(x)))), replace=False), 0)
        trees.append(np.asarray(nodes))
    arrays = np.zeros((ntrees, max(map(len, trees)), 5))
    for index, tree in enumerate(trees):
        arrays[index, :len(tree)] = tree
    return arrays


def predict(x, trees):
    out = np.zeros(len(x))
    for i, row in enumerate(x):
        idx = np.zeros(len(trees), dtype=int)
        numbers = np.arange(len(trees))
        for _ in range(14):
            node = trees[numbers, idx]
            feature = node[:, 0].astype(int)
            active = feature >= 0
            if not np.any(active):
                break
            chosen = np.where(row[feature[active]] <= node[active, 1], node[active, 2], node[active, 3])
            idx[active] = chosen.astype(int)
        out[i] = trees[numbers, idx, 4].mean()
    return out
