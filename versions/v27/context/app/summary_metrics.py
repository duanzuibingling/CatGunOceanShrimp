"""Recognize paired host metrics; reject explicit evidence of incomparable samples."""
import math


def public_summary(part):
    return (isinstance(part, dict) and part.get('partial', False) is False and part.get('complete', True) is True
            and part.get('split', 'validation') in ('validation','public_validation','public/validation'))


def crosscheck_candidate(summary, candidate_id, metric, count, measured):
    # A candidate-only summary cannot promote. A full, attributable candidate
    # score can still reveal that the published predictor and the local gate disagree.
    if not public_summary(summary) or summary.get('artifact_id', candidate_id) != candidate_id:
        return
    metrics = summary.get('metrics')
    if not public_summary(metrics) or type(metrics.get('n')) is not int or metrics['n'] != count:
        return
    value = metrics.get(metric)
    if type(value) in (int, float) and math.isfinite(value) and not math.isclose(value, measured, rel_tol=1e-7, abs_tol=1e-6):
        raise ValueError('candidate_score_disagrees_with_host')


def metric_pair(summary, metric, *, parent_id=None, candidate_id=None):
    if not isinstance(summary, dict) or metric not in {'macro_f1', 'rmse'}:
        return None
    parts = [summary.get('parent_metrics'), summary.get('metrics')]
    if not all(isinstance(part, dict) for part in parts):
        return None
    if not all(public_summary(part) for part in (summary, *parts)):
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
