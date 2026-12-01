"""Budgeted training projections only. Validation is never passed to this module."""
import math
import numpy as np


def plan(stage, rows, seconds):
    # Conservative local 0.5-core work estimates, not permission to overrun.
    # Leave setup, fixed tree work, serialization and scheduler slack in worker.
    startup, rate, minimum = {'C08': (4., 340., 1024), 'C09': (1.5, 420., 96)}[stage]
    if not math.isfinite(seconds) or seconds <= startup:
        raise TimeoutError('insufficient_budget_for_tail_stage')
    n = min(rows, int((seconds-startup)*rate))
    if n < minimum: raise TimeoutError('insufficient_budget_for_tail_stage')
    if n<rows:
        quantum=256 if stage=='C08' else 32
        n=n//quantum*quantum
    return n


def indices(groups, limit, seed):
    """Proportionate seeded training sample, without replacement, covering every regime."""
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if not len(counts) or not len(counts) <= limit <= len(groups):
        raise ValueError('unrepresentable_training_regimes')
    if limit == len(groups): return np.arange(limit)
    capacity=counts-1; numer=capacity*(limit-len(counts)); denom=int(capacity.sum())
    quotas=1+numer//denom; remain=limit-int(quotas.sum())
    order=np.argsort(-(numer%denom),kind='stable'); quotas[order[:remain]]+=1
    rng=np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(inverse==k),int(n),replace=False)
                                   for k,n in enumerate(quotas)]))
