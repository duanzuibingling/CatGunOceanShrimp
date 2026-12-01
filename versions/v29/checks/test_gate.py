"""Run inside the audited image, overlaying app/*.py. No training for these gate tests."""
import sys,time,unittest
sys.path.insert(0,'/app')
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from cfix import contest_submission as sub, c_fullgate as gate

def frame(i):return {'id':str(i),'answer':float(i+1),'inputs':{'settings':[0.]*3,'sensors':[float(i)]+[0.]*20}}

class Gate(unittest.TestCase):
    def call(self, rows, pj, excluded=(), summary=None, deadline=None, pred=None):
        self.cfg={'validation_candidate_id':'c','validation_parent_id':'p'}
        rnd=NS(task={'public_projection':pj},dataset_key='C',data=NS(validation_rows=lambda:iter(rows)))
        with patch.object(gate.c,'batch_predict',side_effect=lambda shift,x,**kw: (pred or (lambda sh,z:z[:,0]+sh))(shift,x)):
            return sub.evaluate(rnd,(0.,),(1.,),set(excluded),deadline or time.monotonic()+10,self.cfg,False,summary)
    def test_stream_all_rows_including_remainder(self):
        self.assertEqual(self.call(map(frame,range(1025)),{'validation_rows':1025}),(1.,0.));self.assertTrue(self.cfg['validation_complete']);self.assertEqual(self.cfg['validation_rows_scored'],1025)
    def test_independent_manifest_not_file_order(self):
        self.assertEqual(self.call(map(frame,reversed(range(24))),{'validation_ids':list(map(str,range(24)))}),(1.,0.))
    def test_host_summary_never_certifies_the_file(self):
        summ={'artifact_id':'c','parent_artifact_id':'p','parent_metrics':{'n':24,'rmse':1},'metrics':{'n':24,'rmse':0}}
        with self.assertRaisesRegex(ValueError,'no_independent_validation_coverage'): self.call(map(frame,range(24)),{},summary=summ)
        self.assertEqual(self.call(map(frame,range(24)),{'validation_rows':24},summary=summ),(1.,0.))
    def test_fail_closed(self):
        rows=list(map(frame,range(25))); manifest={'validation_ids':[r['id'] for r in rows]}; count={'validation_rows':25}
        for release,contract,excluded in [(rows[:-1],count,()),(rows+[frame(25)],count,()),(rows[:-1]+[rows[0]],count,()),(rows,count,{'4'}),(rows,{},()),(rows[:-1]+[frame(77)],manifest,()),(rows,{**manifest,'validation_rows':30},()),(rows,{'validation_rows':True},()),(rows,{'validation_ids':['a']*25},())]:
            with self.subTest(contract=list(contract)):
                with self.assertRaises(ValueError):self.call(release,contract,excluded)
                self.assertFalse(self.cfg['validation_complete'])
    def test_timeout_nan_and_unfinished_second_predictor(self):
        for args in [dict(deadline=time.monotonic()-1),dict(pred=lambda sh,x: np.full(len(x),np.nan) if sh else x[:,0])]:
            with self.assertRaises((ValueError,TimeoutError)): self.call(map(frame,range(25)),{'validation_rows':25},**args)
            self.assertFalse(self.cfg['validation_complete']);self.assertEqual(self.cfg['validation_rows_scored'],0)

if __name__=='__main__':unittest.main(verbosity=2)
