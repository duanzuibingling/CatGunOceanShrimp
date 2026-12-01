"""Recognize paired host metrics; reject explicit evidence of incomparable samples."""
import math


def metric_pair(summary, metric, *, parent_id=None, candidate_id=None):
    if not isinstance(summary, dict) or metric not in {'macro_f1', 'rmse'}:
        return None
    parts = [summary.get('parent_metrics'), summary.get('metrics')]
    if not all(isinstance(part, dict) for part in parts):
        return None
    if any(part.get('partial', False) or part.get('complete', True) is not True for part in (summary, *parts)):
        return None
    for field, actual in (('parent_artifact_id', parent_id), ('artifact_id', candidate_id)):
        if actual is not None and summary.get(field, actual) != actual:
            return None
    values = [part.get(metric) for part in parts]
    if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 and
               (metric != 'macro_f1' or v <= 1) for v in values):
        return None
    if any('n' in part for part in parts):
        counts = [part.get('n') for part in parts]
        if not all(type(n) is int and n > 0 for n in counts) or counts[0] != counts[1]:
            return None
    return tuple(values)
