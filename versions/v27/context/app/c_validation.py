"""The fixed C input contract and a full, post-freeze paired validation pass."""
import math
import time

import numpy as np
from baselines.data import flatten


PATHS, _ = flatten({'sensors': [0]*21, 'settings': [0]*3})


def check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('deadline')


def values(inputs):
    if not isinstance(inputs, dict) or inputs.keys() != {'sensors', 'settings'}:
        raise ValueError('invalid_frame_schema')
    sensors, settings = inputs['sensors'], inputs['settings']
    if type(sensors) is not list or len(sensors) != 21 or type(settings) is not list or len(settings) != 3:
        raise ValueError('invalid_frame_shape')
    row = sensors + settings
    if not all(type(v) in (int, float) and math.isfinite(v) for v in row):
        raise ValueError('invalid_frame_value')
    return row


def target(row):
    y = row.get('answer')
    if type(y) not in (int, float) or not math.isfinite(y) or y < 0:
        raise ValueError('invalid_or_missing_target')
    return y


def paired_rmse(rows, predictors, train_ids, deadline, trace, batch_size=512):
    seen, frames, answers = set(), [], []
    sums = ([], [])
    trace.update(validation_rows_seen=0, validation_rows_scored=0, validation_complete=False)

    def flush():
        x, y = np.asarray(frames, dtype=np.float64), np.asarray(answers, dtype=np.float64)
        for pred, acc in zip(predictors, sums, strict=True):
            check_time(deadline)
            p = np.asarray(pred(x))
            if p.shape != y.shape or not np.isfinite(p).all() or (p < 0).any():
                raise ValueError('invalid_prediction')
            with np.errstate(over='raise', invalid='raise'):
                acc.append(math.fsum(np.square(p - y)))
        trace['validation_rows_scored'] += len(y)
        frames.clear()
        answers.clear()

    check_time(deadline)
    for row in rows:
        check_time(deadline)
        trace['validation_rows_seen'] += 1
        ident = row.get('id') if isinstance(row, dict) else None
        if not isinstance(ident, str) or not ident:
            raise ValueError('invalid_validation_id')
        if ident in train_ids:
            raise ValueError('training_validation_overlap')
        if ident in seen:
            raise ValueError('duplicate_validation_id')
        seen.add(ident)
        frames.append(values(row['inputs']))
        answers.append(target(row))
        if len(frames) == batch_size:
            flush()
    if frames:
        flush()
    if len(seen) < 24:
        raise ValueError('insufficient_validation_rows')
    result = tuple(math.sqrt(math.fsum(acc)/len(seen)) for acc in sums)
    check_time(deadline)  # Including the last prediction and iterator EOF.
    trace['validation_complete'] = True
    return result
