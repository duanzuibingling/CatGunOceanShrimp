"""Recognize paired host metrics; reject explicit evidence of incomparable samples."""
import math


def public_summary(part):
    return (isinstance(part, dict) and part.get('partial', False) is False and part.get('complete', True) is True
            and part.get('split', 'validation') in ('validation','public_validation','public/validation'))


def crosscheck_candidate(summary, candidate_id, metric, count, measured):
    # A candidate-only summary cannot promote. A full, attributable candidate
    # score can still reveal that the published predictor and the local gate disagree.
    if not isinstance(summary,dict) or not summary:
        return
    if not public_summary(summary) or summary.get('artifact_id', candidate_id) != candidate_id:
        raise ValueError('host_summary_scope_disagrees')
    metrics = summary.get('metrics')
    if metrics is None:
        return
    if not public_summary(metrics) or ('n' in metrics and (type(metrics['n']) is not int or metrics['n'] != count)):
        raise ValueError('host_validation_coverage_disagrees')
    value = metrics.get(metric)
    if metric in metrics and not (type(value) in (int,float) and math.isfinite(value) and math.isclose(value, measured,rel_tol=1e-7,abs_tol=1e-6)):
        raise ValueError('candidate_score_disagrees_with_host')

def primary_pass(task,pair):
    p,q=pair
    if task=='A': return q-p>1e-8 and q>=.60
    return p-q>1e-8 and (task!='B' or q<p*.995)

def crosscheck_pair(summary,parent,candidate,metric,count,pair,task=None,local_worst=None):
    crosscheck_candidate(summary,candidate,metric,count,pair[1])
    if not isinstance(summary,dict) or not summary: return
    if summary.get('parent_artifact_id',parent)!=parent: raise ValueError('host_parent_disagrees')
    if 'n' in summary and (type(summary['n']) is not int or summary['n']!=count): raise ValueError('host_summary_count_disagrees')
    if 'parent_metrics' in summary:
        crosscheck_candidate(dict(artifact_id=parent,metrics=summary['parent_metrics']),parent,metric,count,pair[0])
    # Numerical tolerance is not permission to cross a selection boundary.
    task=task or ('A' if metric=='macro_f1' else 'C')
    hosts=[summary.get(k) or {} for k in ('parent_metrics','metrics')]
    scores=tuple(h.get(metric,v) for h,v in zip(hosts,pair,strict=True))
    if any(v<0 or (task=='A' and v>1) for v in scores): raise ValueError('invalid_public_metric')
    if primary_pass(task,pair)!=primary_pass(task,scores): raise ValueError('host_primary_decision_disagrees')
    if task=='B' and local_worst is not None:
        worst=tuple(h.get('worst',v) for h,v in zip(hosts,local_worst,strict=True))
        if not all(type(v) in (int,float) and math.isfinite(v) and v>=0 and math.isclose(v,w,rel_tol=1e-7,abs_tol=1e-6) for v,w in zip(worst,local_worst)):
            raise ValueError('host_worst_group_disagrees')
        if (worst[1]<=worst[0]*1.02)!=(local_worst[1]<=local_worst[0]*1.02): raise ValueError('host_worst_group_decision_disagrees')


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
