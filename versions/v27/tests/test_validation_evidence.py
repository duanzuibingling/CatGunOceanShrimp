import math
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'context/app'), str(next((ROOT/'context/wheels').glob('contest_harness*.whl')))]
import contest_submission as c


class EvidenceTests(unittest.TestCase):
    def round(self, rows, **projection):
        return NS(task=dict(public_projection=projection), dataset_key='B',
                  data=NS(validation_rows=lambda: iter(rows)))

    def setUp(self):
        self.rows = [dict(id=f'v{i}', inputs={}, answer=1.) for i in range(30)]

    def test_optional_inventory_is_postfreeze_and_independent(self):
        trace = {}
        self.assertEqual(c.validation_coverage(self.round(self.rows), set(), math.inf, trace), 30)
        self.assertEqual(trace['validation_count_source'], 'sdk_file_inventory')
        for rows, ids in ((self.rows[:21],set()), (self.rows,{'v29'}), (self.rows+self.rows[:1],set())):
            with self.assertRaises(ValueError): c.validation_coverage(self.round(rows), ids, math.inf, {})
        for count in (True,None,-1,0,'30'):
            with self.assertRaises(ValueError):
                c.validation_coverage(self.round(self.rows, validation_rows=count),set(),math.inf,{})

    def test_ab_pair_never_accepts_scored_prefix_or_bad_outputs(self):
        cp = NS(meta={'classes':[]})
        def run(rows, fn, expected=30):
            trace = dict(validation_rows_expected=expected, validation_complete=False)
            with patch.object(c.Model,'load',return_value=cp), patch.object(c,'predictor',side_effect=lambda *args:nullcontext(fn)):
                return c.measure(self.round(rows),('p',None),('q',None),set(),math.inf,trace)
        good = lambda x: {'value':1.}
        self.assertEqual(run(self.rows,good),(0.,0.))
        for rows in (self.rows[:-1], self.rows[:-1]+[self.rows[0]], [*self.rows, dict(self.rows[-1],id='')]):
            with self.assertRaises(ValueError): run(rows,good)
        for bad in (float('nan'),float('inf'),True,-1.):
            with self.assertRaises(ValueError): run(self.rows,lambda x:{'value':bad})

    def test_classification_host_summary_is_bound_and_full(self):
        s = dict(parent_artifact_id='p',artifact_id='q',parent_metrics=dict(n=30,macro_f1=.6),metrics=dict(n=30,macro_f1=.7))
        def pair(summary): return c.host_pair(dict(artifact_id='q',summary=summary),'p',30,'macro_f1')[0]
        self.assertEqual(pair(s),(.6,.7))
        for bad in (dict(metrics=s['metrics']), dict(s,partial=True), dict(s,artifact_id='stale'),
                    dict(s,parent_metrics=dict(n=29,macro_f1=.6)),dict(s,metrics=dict(n=30,macro_f1=.7,complete=False))):
            self.assertIsNone(pair(bad))
