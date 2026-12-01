"""Independent-review reproducers. Frozen fits are test doubles, never deployed."""
import io, itertools, json, signal, subprocess, sys, tempfile, time, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
sys.path.insert(0,'/app')
import numpy as np
from cfix import contest_submission as sub, decision_gate as dg, c_fullgate as gate
from contest_harness.round import Round
from contest_harness.errors import HarnessError

class ReplayRound:
    # The SDK round object handles candidate serialization, vote and finish/ACK.
    def __init__(self, wall=60):
        frame=json.loads(Path('/start.json').read_text()); frame['wall_seconds']=wall
        self.events=[]; self.frozen={}; self.config=None
        writer=NS(write=self.write,flush=lambda:None)
        reader=NS(readline=lambda *a:json.dumps(self.reply)+'\n')
        self.round=Round(frame,reader,writer)
        self.round.data=NS(training_rows=lambda:itertools.islice(self.rows('/train.jsonl'),10),validation_rows=self.validation)
    def rows(self,path):
        with open(path) as f:
            for line in f: yield json.loads(line)
    def validation(self):
        assert self.events==['candidate_request']
        return self.rows('/validation.jsonl')
    def write(self,s):
        if not s.strip(): return len(s)
        m=json.loads(s); t=m['type']; self.events.append(t)
        if t=='candidate_request':
            import base64
            self.frozen={f['path']:base64.b64decode(f['data_base64']) for f in m['files']}; self.reply=dict(type='candidate_response',id=m['id'],artifact_id='new',summary={})
        elif t=='model_request': self.reply=dict(type='model_response',id=m['id'],call_id='vote',response={'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':'PROMOTE'}}]})
        elif t=='round_complete': self.config=m['record'];self.reply=dict(type='round_ack',accepted=True)
        else: raise AssertionError(t)
        return len(s)

def load(k):
    d=Path('/frozen')/k;return sub.mounted_model(d/'checkpoint.npz',d/'extension.npz')

def cfg():return dict(_finish_deadline=time.monotonic()+60, validation_complete=True,gate_source='local_public_validation_for_selection_only',validation_rows_scored=24,validation_rows_expected=24,validation_parent_id='p',validation_candidate_id='c')

class Regressions(unittest.TestCase):
    def test_missing_independent_coverage_not_cured_by_matching_prefix_summary(self):
        summary=dict(artifact_id='c',parent_artifact_id='p',metrics={'rmse':0,'n':400},parent_metrics={'rmse':1,'n':400})
        with self.assertRaisesRegex(ValueError,'no_independent_validation_coverage'):gate.coverage(NS(task={'public_projection':{}}),cfg(),summary)
    def test_c09_boundary_is_deployment_decision(self):
        with open('/validation.jsonl') as f: xs={i:np.array(sub.cv.values(json.loads(s)['inputs'])) for i,s in enumerate(f) if i in (14403,14166)}
        x=xs[14403]+(xs[14166]-xs[14403])*.820654962585387
        inp={'sensors':x[:21].tolist(),'settings':x[21:].tolist()}; y=218.
        models=tuple(map(load,('C09parent','C09')));ref=tuple(abs(sub.infer(m,inp)['value']-y) for m in models)
        self.assertGreater(ref[1],ref[0]); self.assertAlmostEqual(ref[1],.82698883919602)
        rr=NS(task={'public_projection':{'validation_rows':24}},data=NS(validation_rows=lambda:({'id':str(i),'inputs':inp,'answer':y} for i in range(24))))
        scored=gate.full_pair(rr,*models,set(),time.monotonic()+10,cfg());np.testing.assert_allclose(scored,ref,rtol=0,atol=1e-13)
        self.assertFalse(dg.primary_pass('C',scored))
    def test_late_vote_and_freeze_never_start_followup(self):
        rnd=ReplayRound(); o=rnd.round; o.parent.artifact_id='p'; now=[100.]; trace=cfg();trace['_finish_deadline']=160.
        real=o.model
        def late(*a,**kw):
            receipt=real(*a,**kw);now[0]=162.;return receipt
        with patch.object(time,'monotonic',lambda:now[0]),patch.object(o,'model',late):
            with self.assertRaises((TimeoutError,HarnessError)): dg.complete_round(o,'c',(2.,1.),trace,'test',42)
        self.assertEqual(rnd.events,['model_request'])
        rnd=ReplayRound();o=rnd.round;now[0]=100.;real=o.submit_candidate
        def late_freeze(*a,**kw):
            rec=real(*a,**kw);now[0]=165.;return rec
        def nofit(t,src,cp,ext,out,*args):
            import shutil
            for p in Path('/frozen/C06').iterdir(): shutil.copyfile(p,out/p.name)
        with patch.object(time,'monotonic',lambda:now[0]),patch.object(o,'submit_candidate',late_freeze),patch.object(sub,'worker',nofit):
            with self.assertRaises((TimeoutError,HarnessError)):sub.train(o)
        self.assertEqual(rnd.events,['candidate_request'])
    def test_zero_budget_does_not_start(self):
        rnd=ReplayRound(0)
        with patch.object(sub,'worker',side_effect=AssertionError('unexpected fit')):
            with self.assertRaises((TimeoutError,HarnessError)):sub.train(rnd.round)
        self.assertEqual(rnd.events,[])
    def test_c05_survives_real_worker_kill_and_full_gate(self):
        # Inject only the two fit functions; real fit_worker serialization, timeout,
        # parent recovery, reload, freeze, full gate, vote and finish are exercised.
        body="""
import sys,time,numpy as np
sys.path.insert(0,'/app');from cfix import fit_worker as w
with np.load('/frozen/C05/extension.npz',allow_pickle=False) as z: head=w.c.parts(dict(z),'C05')
w.c.correction.fit=lambda *a:head
w.c.patch06.fit=lambda *a:time.sleep(90)
w.main()
"""
        run=subprocess.run; interrupted=[]
        def kill_after_c05(cmd,**kw):
            src=Path(cmd[4]); report=src.parent/'fit_timing.json'
            args=[sys.executable,'-B','-c',body,*cmd[3:]]
            with subprocess.Popen(args,stdin=subprocess.DEVNULL,stderr=subprocess.PIPE) as proc:
                stop=time.monotonic()+8
                try:
                    while time.monotonic()<stop:
                        if proc.poll() is not None: self.fail(proc.stderr.read().decode())
                        if report.exists() and json.loads(report.read_text())['active']=='C06_fit':
                            proc.kill();proc.wait(2);interrupted.append(True);raise subprocess.TimeoutExpired(args,1)
                        time.sleep(.01)
                    self.fail('worker did not reach C06')
                finally:
                    if proc.poll() is None:proc.kill();proc.wait(2)
        rr=ReplayRound()
        with patch.object(sub.subprocess,'run',kill_after_c05): sub.train(rr.round)
        self.assertEqual(interrupted,[True]); self.assertEqual(rr.events,['candidate_request','model_request','round_complete'])
        trace=rr.config['configuration'];self.assertEqual(trace['fit_plan'],'C06');self.assertEqual(trace['route'],'C05')
        self.assertIn('TimeoutExpired',trace['fallback_reason']);self.assertEqual(trace['interrupted_fit_phase'],'C06_fit')
        self.assertEqual(trace['validation_rows_expected'],23049); self.assertEqual(trace['validation_rows_scored'],23049)
        self.assertTrue(trace['validation_complete']);self.assertEqual(rr.config['selected_artifact_id'],'new')
        for k,v in rr.frozen.items():self.assertEqual(v,(Path('/frozen/C05')/k).read_bytes())
        print('fault-injected C06 kill -> frozen C05:',trace['gate_parent'],trace['gate_candidate'],trace['validation_rows_scored'])
    def test_partial_c05_never_submitted(self):
        rr=ReplayRound()
        def partial(t,src,cp,ext,out,*args):
            import shutil
            incomplete=out.parent/'c05-writing';incomplete.mkdir();shutil.copy(cp,incomplete/'checkpoint.npz')
            raise subprocess.TimeoutExpired(['worker'],1)
        with patch.object(sub,'worker',partial):sub.train(rr.round)
        self.assertEqual(rr.events,['model_request','round_complete']); self.assertNotEqual(rr.config['selected_artifact_id'],'new');self.assertFalse(rr.config['configuration']['gate_eligible'])
    def test_worker_reassesses_time_after_snapshot(self):
        # Real worker path using frozen trained parameters, no real fit. Move only
        # the internal C06 estimate deadline, not the round or parent watchdog.
        rr=ReplayRound(); real_run=subprocess.run
        def reserve_c06(cmd,**kw):
            body="""
import sys,numpy as np
sys.path.insert(0,'/app');from cfix import fit_worker as w
with np.load('/frozen/C05/extension.npz',allow_pickle=False) as z:h=w.c.parts(dict(z),'C05')
w.c.correction.fit=lambda *a:h
def never(*a):raise AssertionError('must not enter C06')
w.c.patch06.fit=never
w.main()
"""
            args=cmd[3:];args[args.index('--fit-until')+1]='0';return real_run([sys.executable,'-B','-c',body,*args],**kw)
        with patch.object(sub.subprocess,'run',reserve_c06):sub.train(rr.round)
        self.assertEqual(rr.config['configuration']['fallback_reason'],'insufficient_remaining_time_for_C06');self.assertEqual(rr.config['selected_artifact_id'],'new')
    def test_real_blocked_ack_and_vote_are_bounded(self):
        for step in ('round_complete','model_request'):
            rr=ReplayRound();o=rr.round;o.parent.artifact_id='p';normal=o._reader.readline; called=[]
            def slow(*a):
                if rr.events[-1]==step:called.append(True);time.sleep(5)
                return normal(*a)
            o._reader.readline=slow; trace=cfg();trace['_finish_deadline']=time.monotonic()+1.30
            start=time.monotonic()
            with self.assertRaisesRegex(HarnessError,'finish_ack|model_receipt'):dg.complete_round(o,'c',(2.,1.),trace,'test',42)
            self.assertLess(time.monotonic()-start,2.5); self.assertEqual(called,[True]);self.assertFalse(o._finished)
            self.assertEqual(rr.events,['model_request','round_complete'] if step=='round_complete' else ['model_request'])
    def test_on_time_explicit_short_wall_still_retains_with_genuine_vote(self):
        rr=ReplayRound(5);sub.train(rr.round);self.assertEqual(rr.events,['model_request','round_complete']);self.assertEqual(rr.config['selected_artifact_id'],rr.round.parent.artifact_id)
    def test_matching_400_row_summary_cannot_promote_through_sdk(self):
        import shutil
        rr=ReplayRound();o=rr.round; o.task['public_projection'].pop('validation_rows',None); rows=list(itertools.islice(rr.rows('/validation.jsonl'),400));y=np.array([sub.cv.target(r) for r in rows]);models=tuple(map(load,('R4guard','C06')))
        pair=[float(np.mean((np.array([sub.infer(m,r['inputs'])['value'] for r in rows])-y)**2)**.5) for m in models]; self.assertLess(pair[1],pair[0])
        def nofit(t,src,cp,ext,out,*args):
            for p in Path('/frozen/C06').iterdir(): shutil.copyfile(p,out/p.name)
        def score_prefix(*a,**kw):
            reply=submit(*a,**kw);reply['summary']=dict(artifact_id='new',parent_artifact_id=o.parent.artifact_id,metrics={'rmse':pair[1],'n':400},parent_metrics={'rmse':pair[0],'n':400});return reply
        submit=o.submit_candidate; o.data.validation_rows=lambda:iter(rows)
        with patch.object(sub,'worker',nofit),patch.object(o,'submit_candidate',score_prefix):sub.train(o)
        trace=rr.config['configuration']; self.assertEqual(trace['model_choice'],'PROMOTE');self.assertFalse(trace['validation_complete']);self.assertEqual(trace['failure_reason'],'no_independent_validation_coverage');self.assertEqual(rr.config['selected_artifact_id'],o.parent.artifact_id)
    def test_eof_never_makes_a_finish_receipt(self):
        rr=ReplayRound();o=rr.round;o.parent.artifact_id='p';o._reader.readline=lambda *a:''
        with self.assertRaises(HarnessError):dg.complete_round(o,'c',(2.,1.),cfg(),'test',42)
        self.assertEqual(rr.events,['model_request']);self.assertFalse(o._finished)
    def test_normal_c06_and_truncation_through_sdk(self):
        # Frozen replay only, with exactly the same live validation/decision paths.
        import shutil
        for n in (23049,9000):
            rr=ReplayRound();rows=rr.validation;rr.round.data.validation_rows=lambda:itertools.islice(rows(),n)
            def nofit(t,src,cp,ext,out,*args):
                for p in Path('/frozen/C06').iterdir():shutil.copyfile(p,out/p.name)
            with patch.object(sub,'worker',nofit):sub.train(rr.round)
            tr=rr.config['configuration'];self.assertEqual(tr['validation_rows_scored'],n);self.assertEqual(tr['validation_rows_expected'],23049)
            self.assertEqual(tr['model_choice'],'PROMOTE');self.assertEqual(tr['validation_complete'],n==23049)
            self.assertEqual(rr.config['selected_artifact_id'],'new' if n==23049 else rr.round.parent.artifact_id)
            if n==23049:
                self.assertAlmostEqual(tr['gate_candidate'],46.50597699530485,places=10)
                print('normal frozen C06:',tr['validation_rows_scored'],tr['gate_parent'],tr['gate_candidate'],'validation seconds',round(tr['timings_s']['gate_measure'],3))
    def test_different_c09_core_is_not_shared(self):
        old=load('C09parent');new=load('C09');self.assertTrue(sub.c.same_c09_core(old,new))
        state=dict(new[1]);key='C05/b1';state[key]=state[key].copy();state[key].flat[0]+=.1
        self.assertFalse(sub.c.same_c09_core(old,(new[0],state,new[2])))
    def test_c06_uses_mounted_guard_not_c05_prediction(self):
        from contextlib import nullcontext
        parent=load('R4guard'); x=np.array([sub.cv.values(r['inputs']) for r in itertools.islice(ReplayRound().rows('/train.jsonl'),32)]);y=np.ones(len(x)); guard=sub.c.batch_predict(*parent,x)
        c05=load('C05'); self.assertGreater(np.max(abs(guard-sub.c.batch_predict(*c05,x))),1e-6)
        for m,s,compiled in (parent,c05):
            s=dict(s);used=[]
            def f06(xx,yy,base):used.append(base.copy());return sub.c.parts(load('C06')[1],'C06')
            with patch.object(sub.c.correction,'fit',return_value=sub.c.parts(c05[1],'C05')), patch.object(sub.c.patch06,'fit',f06):
                sub.c.fit_heads(x,y,m,s,True,short=False,measure=lambda _:nullcontext(),continue_after_c05=lambda _:True)
            self.assertEqual(len(used),1);np.testing.assert_array_equal(used[0],guard);self.assertEqual(str(s['stage']),'C06')
    def test_too_late_to_submit_recovered_c05(self):
        import shutil
        rr=ReplayRound();now=[100.]
        def interrupted(t,src,cp,ext,out,*args):
            shutil.copytree('/frozen/C05',out.parent/'c05-ready');now[0]=150.;raise subprocess.TimeoutExpired(['worker'],1)
        with patch.object(time,'monotonic',lambda:now[0]),patch.object(sub,'worker',interrupted):sub.train(rr.round)
        self.assertEqual(rr.events,['model_request','round_complete']);self.assertEqual(rr.config['selected_artifact_id'],rr.round.parent.artifact_id)
    def test_shared_decision_code_keeps_ab_vote_semantics(self):
        for task,pair in [('A',(.72,.91)),('B',(170.,155.))]:
            rr=ReplayRound();o=rr.round;o.dataset_key=task;o.parent.artifact_id='p';trace=cfg();trace['a_floor_passed']=trace['v16_gate_passed']=True
            with patch.object(dg.c_deadline,'rpc_window',side_effect=AssertionError('C-only timer')):dg.complete_round(o,'c',pair,trace,'smoke',42)
            self.assertEqual(rr.config['selected_artifact_id'],'c');self.assertTrue(o._finished)
