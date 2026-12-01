"""C validation only. A scored file cannot certify its own completeness."""
from contextlib import contextmanager
import math
import time
import numpy as np
from cfix import c09_runtime as c
import c_validation as cv

@contextmanager
def timed(timings, key):
    start = time.monotonic()
    try:
        yield
    finally:
        timings[key] = timings.get(key, 0.) + time.monotonic() - start


def coverage(rnd, cfg, summary):
    pj = rnd.task.get('public_projection') or {}
    sources = {}
    allowed = None
    if 'validation_rows' in pj:
        sources['task_contract'] = pj['validation_rows']
    if 'validation_ids' in pj:  # Optional independent manifest in the start frame, not the scored iterator.
        keys = pj['validation_ids']
        if not isinstance(keys, list) or not all(type(k) is str and k for k in keys):
            raise ValueError('invalid_validation_id_manifest')
        allowed = set(keys)
        if len(keys) != len(allowed):
            raise ValueError('duplicate_manifest_id')
        sources['sdk_release_id_manifest'] = len(allowed)
    # Post-freeze metric summaries can describe the same truncated file. They
    # are checked against the measured pair by the caller, never a release manifest.
    if not sources:
        raise ValueError('no_independent_validation_coverage')
    if not all(type(n) is int and n >= 24 for n in sources.values()) or len(set(sources.values())) != 1:
        raise ValueError('invalid_or_conflicting_validation_coverage')
    return next(iter(sources.values())), allowed, '+'.join(sources)


def full_pair(rnd, old, new, train_ids, deadline, cfg, summary=None):
    cfg.update(validation_complete=False, validation_rows_scored=0, validation_rows_seen=0, validation_rows_expected=None)
    times = cfg.setdefault('timings_s', {})
    expected, inventory, source = coverage(rnd, cfg, summary)
    cfg.update(validation_rows_expected=expected, validation_count_source=source)
    seen = set(); sums = [[], []]; frames = []; labels = []
    shared=c.same_c09_core(old,new)
    if shared: cfg['validation_prediction_mode']='C09_identical_core_two_offsets'
    def flush():
        x, y = np.asarray(frames, dtype=np.float64), np.asarray(labels, dtype=np.float64)
        if shared:
            with timed(times,'validation_shared_C09_predict'):
                preds=c.c09_offset_pair(old,new,x,deadline)
        else:
            preds=[]
            for name,model in (('validation_parent_predict',old),('validation_candidate_predict',new)):
                cv.check_time(deadline)
                with timed(times,name): preds.append(c.batch_predict(*model,x,deadline=deadline))
        for i,pred in enumerate(preds):
            if pred.shape != y.shape or not np.isfinite(pred).all() or (pred < 0).any():
                raise ValueError('invalid_prediction')
            with np.errstate(over='raise', invalid='raise'):
                sums[i].append(math.fsum(np.square(pred-y)))
        cfg['validation_rows_scored'] += len(y)
        frames.clear(); labels.clear()
    rows = iter(rnd.data.validation_rows()); done = False
    while not done:
        cv.check_time(deadline)
        with timed(times, 'validation_read'):
            for _ in range(512):
                row = next(rows, _EOF)
                if row is _EOF:
                    done = True; break
                key = row.get('id') if isinstance(row, dict) else None
                if (type(key) is not str or not key or key in seen or key in train_ids
                        or (inventory is not None and key not in inventory)):
                    raise ValueError('invalid_duplicate_overlapping_or_foreign_validation_id')
                seen.add(key); cfg['validation_rows_seen'] += 1
                if len(seen) > expected: raise ValueError('validation_count_exceeded')
                frames.append(cv.values(row['inputs'])); labels.append(cv.target(row))
        if frames: flush()
    cv.check_time(deadline)
    if len(seen) != expected or (inventory is not None and seen != inventory):
        raise ValueError('incomplete_validation_release')
    pair = tuple(math.sqrt(math.fsum(s)/expected) for s in sums)
    cfg.update(validation_complete=True, gate_source='local_public_validation_for_selection_only')
    return pair

_EOF = object()
