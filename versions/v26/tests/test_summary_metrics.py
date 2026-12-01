import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'context'/'app'))
from summary_metrics import metric_pair, crosscheck_candidate


class SummaryTests(unittest.TestCase):
    def test_host_pair_with_or_without_documented_counts(self):
        for extra in ({}, {'n': 24}):
            self.assertEqual(metric_pair({'parent_metrics': {'rmse': 52, **extra},
                                          'metrics': {'rmse': 48, **extra}}, 'rmse'), (52, 48))

    def test_inconsistent_and_malformed(self):
        for left, right in (({'n': 24}, {'n': 20}), ({}, {'n': 20}), ({'n': 0}, {'n': 0}),
                            ({'n': True}, {'n': True}), ({'rmse': float('nan')}, {})):
            with self.subTest(left=left,right=right):
                self.assertIsNone(metric_pair({'parent_metrics': {'rmse': 52, **left},
                                               'metrics': {'rmse': 48, **right}}, 'rmse'))
        self.assertIsNone(metric_pair({'metrics': {'macro_f1': .9}}, 'macro_f1'))
        self.assertIsNone(metric_pair({'parent_metrics': {'macro_f1': True},
                                       'metrics': {'macro_f1': 1.1}}, 'macro_f1'))

    def test_wrong_artifact_and_partial_summary(self):
        base = dict(parent_metrics={'rmse': 52}, metrics={'rmse': 48})
        for flag in ({'parent_artifact_id':'wrong'}, {'artifact_id':'wrong'}, {'complete':False}, {'partial':True}, {'split':'train'}):
            self.assertIsNone(metric_pair({**base, **flag}, 'rmse', parent_id='p', candidate_id='c'))

    def test_full_candidate_only_summary_may_veto_never_promote(self):
        s = dict(artifact_id='c',metrics=dict(n=30,rmse=2.0))
        self.assertIsNone(metric_pair(s,'rmse'))
        with self.assertRaisesRegex(ValueError,'disagrees'):
            crosscheck_candidate(s,'c','rmse',30,1.)
        crosscheck_candidate(s,'c','rmse',30,2.0000001)
        for bad in (dict(s,artifact_id='other'),dict(s,partial=True),dict(s,split='train'),dict(s,metrics=dict(n=29,rmse=2.0))):
            crosscheck_candidate(bad,'c','rmse',30,1.)
