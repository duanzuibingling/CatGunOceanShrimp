"""C budget and lineage regressions; no released rows or weights in these tests."""
import math
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'context/app'), str(next((ROOT/'context/wheels').glob('contest_harness*.whl')))]
import numpy as np
import contest_submission as c


def row(i, split='v'):
    return dict(id=f'{split}{i}', inputs=dict(sensors=[float(i+j) for j in range(21)],
                settings=[float(i%3), .5, -1.]), answer=float(i%13))


class BudgetTests(unittest.TestCase):
    def test_official_starter_pin_and_own_argv(self):
        desc = dict(checkpoint_paths=['checkpoint.npz'], code_paths=['baselines/predict.py'],
                    predict_argv=['python3', '/previous/baselines/predict.py'])
        p = NS(artifact_id='baseline-cpu-c-guide-20261110-v1', descriptor=desc)
        digest = '98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e'
        def kind(d, ext): return c.parent_predictor_kind(p, 'C', d, ext)
        # A starter ID or checkpoint digest alone does not bind its predictor.
        self.assertIsNone(kind(digest, False))
        self.assertIsNone(kind('a'*64, False))
        desc['checkpoint_paths'].append('extra.npz')
        self.assertIsNone(kind(digest, False))
        self.assertIsNone(kind(digest, True))
        desc['checkpoint_paths'].pop()
        p.artifact_id += '-lookalike'
        self.assertIsNone(kind(digest, False))
        desc.update(checkpoint_paths=['checkpoint.npz','extension.npz'], code_paths=[])
        self.assertIsNone(kind(digest, True))
        desc['predict_argv'] = c.PREDICT
        self.assertEqual(kind(digest, True), 'submission_predictor')
        desc['code_paths'] = ['custom.py']
        self.assertIsNone(kind(digest, True))

    def test_whole_release_or_no_pair(self):
        pred = lambda x: x[:,0]
        rows = [row(i) for i in range(33)]
        for bad, ids, reason in [(rows[0], set(), 'duplicate_validation_id'),
                (row(33), {'v33'}, 'training_validation_overlap'),
                (dict(row(33), answer=float('nan')), set(), 'invalid_or_missing_target'),
                (dict(row(33), inputs={'sensors': [True]*21,'settings':[0]*3}), set(), 'invalid_frame_value')]:
            trace = {}
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                c.cv.paired_rmse(iter([*rows,bad]), (pred,pred), ids, math.inf, trace, batch_size=8)
            self.assertEqual(trace['validation_rows_scored'],32)
            self.assertFalse(trace['validation_complete'])
        def expire(x):
            if x[-1,0] == 32:
                clock[0] = 2.
            return pred(x)
        clock, trace = [0.], {}
        with patch.object(c.cv.time, 'monotonic', side_effect=lambda:clock[0]), self.assertRaises(TimeoutError):
            c.cv.paired_rmse(rows, (pred,expire), set(), 1., trace, batch_size=8)
        self.assertFalse(trace['validation_complete'])

    def test_host_pair_is_not_candidate_only_or_partial(self):
        s = dict(parent_artifact_id='p', artifact_id='c', parent_metrics=dict(n=25,rmse=2), metrics=dict(n=25,rmse=1))
        def pair(summary, expected=25):
            return c.host_pair(dict(artifact_id='c',summary=summary),'p',expected,'rmse')[0]
        self.assertEqual(pair(s,25),(2,1))
        for bad in (None, dict(metrics=s['metrics']), dict(s,partial=True), dict(s,parent_artifact_id='wrong'),
                    dict(s,metrics=dict(n=25,rmse=1,complete=False)), dict(s,metrics=dict(n=24,rmse=1))):
            self.assertIsNone(pair(bad))
        self.assertIsNone(pair(s,26))
        self.assertIsNone(pair(s,None))
        for field in ('parent_artifact_id','artifact_id'):
            self.assertIsNone(pair({k:v for k,v in s.items() if k != field}))

    def test_freeze_real_adam_resume_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tr = [row(i,'t') for i in range(64)]
            va = [row(i) for i in range(33)]
            x = np.array([c.cv.values(r['inputs']) for r in tr]); y=np.array([r['answer'] for r in tr])
            base=c.Model('regression',c.cv.PATHS,[],x,y,seed=39,batch_size=16)
            base.meta['profile']='C'; base.fit(x,y,1)
            cp=root/'checkpoint.npz'; base.save(cp)
            descriptor=dict(checkpoint_paths=['checkpoint.npz'],code_paths=[],predict_argv=c.PREDICT)
            rnd=NS(task={'task':'regression'},dataset_key='C',parent=NS(artifact_id='p0',descriptor=descriptor))
            cfg0={'route':'retain','gate_source':'unavailable'}
            for n in (1,2):
                stage=root/str(n); stage.mkdir(); frozen=[]
                def validation():
                    self.assertEqual(len(frozen),1)
                    return iter(va)
                def submit(art,**kw):
                    frozen.append((c.sha(art/'checkpoint.npz'),c.sha(art/'extension.npz')))
                    return {'artifact_id':f'c{n}'}  # Standard reply: no summary.
                rnd.data=NS(training_rows=lambda:iter(tr), validation_rows=validation); rnd.submit_candidate=submit
                ext=None if n==1 else cp.with_name('extension.npz')
                parent=c.Model.load(cp); before=dict(parent.meta)
                ident,pair,cfg,_,_=c.train_c(rnd,stage,cp,ext,c.C_FRAME if ext else None,parent,
                                              time.monotonic(),120,dict(cfg0))
                self.assertEqual(parent.meta,before)
                self.assertEqual(ident,f'c{n}'); self.assertEqual(cfg['actual_route'],c.C_FRAME)
                self.assertTrue(cfg['validation_complete']); self.assertEqual(cfg['validation_rows_scored'],len(va))
                self.assertEqual(cfg['gate_source'],'local_public_validation_for_selection_only')
                self.assertEqual(cfg['host_metric_status'],'no_comparable_host_rmse')
                self.assertEqual(cfg['parent_artifact_id'],rnd.parent.artifact_id)
                self.assertLess(cfg['budget_s']['fit_until'],cfg['budget_s']['submit_by'])
                self.assertLess(cfg['budget_s']['submit_by'],cfg['budget_s']['validation_until'])
                self.assertLess(cfg['budget_s']['validation_until'],120)
                self.assertEqual(cfg['adam_steps_after']-cfg['adam_steps_before'],4 if n==1 else 0)
                self.assertEqual(cfg['extension_epochs'],10)
                if n==1:
                    expected=c.Model.load(cp); expected.fit(x,y,1); expected.save(root/'reference.npz')
                    self.assertEqual(frozen[0][0],c.sha(root/'reference.npz'))
                else:
                    self.assertEqual(frozen[0][0],c.sha(cp)); self.assertGreater(cfg['extension_steps_before'],0)
                # Compare both aggregate values against independent one-row production serving.
                def served(directory, names):
                    context={'artifact':{'checkpoint_paths':names}}
                    err=[]
                    for r in va:
                        sample=NS(task='regression',dataset_key='C',inputs=r['inputs'],context=context)
                        err.append((c.predict(sample,directory)['value']-r['answer'])**2)
                    return math.sqrt(math.fsum(err)/len(err))
                art=stage/'candidate'
                both=['checkpoint.npz','extension.npz']
                np.testing.assert_allclose(pair,[served(cp.parent,descriptor['checkpoint_paths']),served(art,both)],
                                           rtol=1e-13,atol=1e-13)
                self.assertEqual(frozen,[(c.sha(art/'checkpoint.npz'),c.sha(art/'extension.npz'))])
                rnd.parent.artifact_id=ident; descriptor['checkpoint_paths']=both; cp=art/'checkpoint.npz'

    def test_frame_batch_matches_original_equation_and_ties(self):
        rng = np.random.default_rng(7); x=rng.normal(size=(51,24)); x[:,21]=np.resize([2.,1.,0.,-3.,4.],51)
        base=NS(meta={'target_scale':10.},predict=lambda a:np.maximum(0,a[:,0]*5))
        s=c.frame.new_state('test',base)
        for label in (2,0):
            c.frame.add_group(s,label,x[x[:,21]==label])
        s['w2'][:]=rng.normal(size=s['w2'].shape)
        def old(a):
            b=base.predict(a); g=int(abs(s['groups']-a[0,21]).argmin()); f=c.frame.feature_matrix(s,g,a,b)
            h=np.tanh(f@s['w1'][g]+s['b1'][g]); delta=(h@s['w2'][g]+s['b2'][g])*s['target_scale']
            return max(float((b+delta)[0]),0.)
        np.testing.assert_allclose(c.frame.predict_values(base,s,x),[old(a[None]) for a in x],rtol=1e-13,atol=1e-13)

    def test_late_host_and_failed_extension_do_not_invent_a_gate(self):
        rows=[row(i,'t') for i in range(32)]
        x=np.array([c.cv.values(r['inputs']) for r in rows]); y=np.array([r['answer'] for r in rows])
        model=c.Model('regression',c.cv.PATHS,[],x,y); model.meta['profile']='C'
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); cp=root/'checkpoint.npz'; model.save(cp); stage=root/'stage'; stage.mkdir()
            now=[20.]
            def late(art,**kw):
                self.assertEqual([p.name for p in art.iterdir()],['checkpoint.npz'])
                now[0]+=110.
                return {'artifact_id':'frozen'}
            r=NS(task={},dataset_key='C',data=NS(training_rows=lambda:iter(rows),
                 validation_rows=lambda:self.fail('no remaining validation budget')),
                 parent=NS(artifact_id='p'),submit_candidate=late)
            with patch.object(c.time,'monotonic',side_effect=lambda:now[0]), patch.object(c,'c_frame_fit',side_effect=TimeoutError):
                ident,pair,cfg,_,_=c.train_c(r,stage,cp,None,None,model,20.,120.,dict(gate_source='unavailable'))
            self.assertEqual(ident,'frozen'); self.assertIsNone(pair)
            self.assertEqual(cfg['intended_route'],c.C_FRAME); self.assertEqual(cfg['actual_route'],'official-adam')
            self.assertEqual(cfg['fit_attempts'][0]['outcome'],'deadline')
            self.assertEqual(cfg['gate_reason'],'validation:deadline')
            self.assertFalse(cfg['validation_complete']); self.assertEqual(cfg['timings_s']['submit'],110.)

    def test_mid_epoch_timeout_exports_only_last_complete_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); cp=root/'checkpoint.npz'; cp.touch(); out=root/'frame.npz'
            model=NS(meta={'target_scale':1.}); trace={}
            def interrupted(model,state,x,y,args,check):
                c.frame.add_group(state,0,np.ones((2,24))); state['epoch'][...]=1; state['steps'][0]=3
                yield 1
                state['steps'][0]=4; state['b2'][0]=99.
                raise TimeoutError
            with patch.object(c.frame,'training_epochs',side_effect=interrupted):
                c.c_frame_fit(model,cp,None,None,None,out,math.inf,trace)
            state=c.frame.load_extension(out,c.sha(cp),model)
            self.assertEqual((int(state['epoch']),int(state['steps'][0]),float(state['b2'][0])),(1,3,0.))


if __name__ == '__main__':
    unittest.main()
