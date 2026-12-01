"""r03 review regressions, frozen artifacts and authorized training inputs only. No fitting."""
import ast, fcntl, itertools, json, os, shutil, subprocess, sys, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
from test_gate_review import ReplayRound,load,sub
from cfix import c_tail_budget as tb

class Review3(unittest.TestCase):
    def test_reload_failure_recovers_verified_c05_only_once(self):
        for damage in ('c06','both','missing'):
            rr=ReplayRound()
            def inject(t,src,cp,ext,out,*args):
                ready=out.parent/'c05-ready'
                if damage!='missing':shutil.copytree('/frozen/C05',ready)
                for path in Path('/frozen/C06').iterdir():shutil.copyfile(path,out/path.name)
                with np.load(out/'extension.npz',allow_pickle=False) as z:s=dict(z)
                s.pop('C06/5_coef');np.savez(out/'extension.npz',**s)
                if damage=='both':(ready/'extension.npz').write_bytes(b'incomplete')
            with patch.object(sub,'worker',inject):sub.train(rr.round)
            tr=rr.config['configuration'];self.assertEqual(rr.events.count('candidate_request'),int(damage=='c06'))
            self.assertEqual(rr.config['selected_artifact_id'],'new' if damage=='c06' else rr.round.parent.artifact_id)
            if damage=='c06':
                self.assertEqual(tr['route'],'C05');self.assertIn('C06_reload_failed',tr['fallback_reason']);self.assertEqual(tr['validation_rows_scored'],23049)
                self.assertEqual(rr.frozen['extension.npz'],Path('/frozen/C05/extension.npz').read_bytes())
    def test_no_retry_after_first_submit(self):
        rr=ReplayRound();calls=[]
        def inject(t,src,cp,ext,out,*args):
            shutil.copytree('/frozen/C05',out.parent/'c05-ready');shutil.copytree('/frozen/C06',out,dirs_exist_ok=True)
        def fail(*a,**kw):calls.append(kw);raise OSError('lost response')
        with patch.object(sub,'worker',inject),patch.object(rr.round,'submit_candidate',fail):
            with self.assertRaises(OSError):sub.train(rr.round)
        self.assertEqual(len(calls),1);self.assertIsNone(rr.config)
    def test_training_plan_and_offset_parent(self):
        model=load('C09parent'); rows=[sub.cv.values(r['inputs']) for i,r in enumerate(ReplayRound().rows('/train.jsonl')) if i<10 or i==24396];x=np.array(rows)
        got=sub.c.offset_parent_predictions(x,model[0],model[1]);ref=[sub.infer(model,{'sensors':v[:21].tolist(),'settings':v[21:].tolist()})['value'] for v in x];np.testing.assert_array_equal(got,ref)
        for stage in ('C08','C09'):
            counts=np.array([1,3,17,1000,10000,102068]);groups=np.repeat(np.arange(6),counts); n=tb.plan(stage,len(groups),11.48);ix=tb.indices(groups,n,1)
            self.assertTrue(1024<=len(ix)==n<len(groups));np.testing.assert_array_equal(np.unique(groups[ix]),np.arange(6));self.assertTrue(np.all(np.diff(ix)>0));np.testing.assert_array_equal(ix,tb.indices(groups,n,1)); self.assertLessEqual(ix[-1],len(groups)-1)
            self.assertEqual(tb.plan(stage,4096,300),4096)
            with self.assertRaises(TimeoutError):tb.plan(stage,len(groups),1)
    def test_tail_worker_selected_rows_and_profile(self):
        # Call the real worker shell but replace the numeric fit functions. The
        # deadline planner, regime sampler, x/y projection, and saves are real.
        from cfix import fit_worker as fw
        n=12000
        rows=list(itertools.islice(ReplayRound().rows('/train.jsonl'),n));xy=np.array([[*sub.cv.values(r['inputs']),sub.cv.target(r)] for r in rows],dtype='<f8')
        for stage in ('C08','C09'):
            with tempfile.TemporaryDirectory() as d:
                d=Path(d); src=d/'train.f64';xy.tofile(src);out=d/'cand';out.mkdir();base=Path('/frozen')/stage; seen=[]
                def fake(x,y,m,s,*a,**kw):seen.append((x.copy(),y.copy()))
                args=['fit','C',str(src),str(base/'checkpoint.npz'),str(out),'8','--extension',str(base/'extension.npz'),'--fit-until',str(time.monotonic()+11.5),'--one-stage']
                with patch.object(sys,'argv',args),patch.object(fw.c,'fit_heads' if stage=='C08' else 'continue_head',fake):fw.main()
                info=json.loads((d/'fit_timing.json').read_text())['fit_info'];self.assertEqual(info['fit_rows_authorized'],n);self.assertEqual(len(seen),1);m,s,_=load(stage); groups=np.rint(xy[:,21]) if stage=='C08' else fw.c.adapter.assignments(xy[:,21],fw.c.parts(s,'adapter')['centers']);ix=tb.indices(groups,info['fit_rows_used'],info['fit_sample_seed']); self.assertLess(len(ix),n)
                np.testing.assert_array_equal(seen[0][0],xy[ix,:24]);np.testing.assert_array_equal(seen[0][1],xy[ix,24]); print('tail projection',stage,info)
    def test_acceptance_rejects_c05_as_c06(self):
        # Import only the pure receipt validator: don't import the offline host on Linux.
        tree=ast.parse(Path('/checks/acceptance.py').read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify_stage');scope={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'acceptance','exec'),scope)
        r=dict(exit_code=0,wall=60,candidate={'artifact_id':'frozen'},events=[('candidate_request',21)],parameters=dict(stage='C05',before='R4guard'),finish=dict(configuration=dict(route='C05',fit_plan='C06',timings_s={'C06_fit':.03},fallback_reason='C06_reload_failed_after_C05:KeyError')))
        scope['verify_stage'](r,'C05','c06-reload')
        with self.assertRaises(AssertionError):scope['verify_stage'](r,'C05','budget')
        r['finish']['configuration'].update(fallback_reason='insufficient_remaining_time_for_C06',timings_s={});scope['verify_stage'](r,'C05','budget')
        with self.assertRaises(AssertionError):scope['verify_stage'](r,'C05','c06-reload')
        with self.assertRaises(AssertionError):scope['verify_stage'](r,'C06')
    def test_real_cli_stalled_protocol_pipe_no_failed_suffix(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d,'frozen_test.py').write_text('''import itertools,shutil
from pathlib import Path
from cfix import contest_submission as sub
def train(rnd):
    it=rnd.data.training_rows;rnd.data.training_rows=lambda:itertools.islice(it(),10)
    def nofit(t,src,cp,ext,out,*args):shutil.copytree('/frozen/C06',out,dirs_exist_ok=True)
    sub.worker=nofit;import contest_submission as public;public.train(rnd)
''');env=dict(os.environ,PYTHONPATH=d+':/app',CONTEST_SUBMISSION='frozen_test');frame=json.loads(Path('/start.json').read_text());frame['wall_seconds']=18;pj=frame['task_contract']['public_projection'];pj.update(train_path='/train.jsonl',validation_rows=24)
            with subprocess.Popen([sys.executable,'-B','/app/harness.py','train'],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as proc:
                try:
                    fcntl.fcntl(proc.stdout.fileno(),fcntl.F_SETPIPE_SZ,4096);start=time.monotonic();proc.stdin.write((json.dumps(frame)+'\n').encode());proc.stdin.flush()
                    self.assertEqual(proc.wait(timeout=18),124);elapsed=time.monotonic()-start;prefix=proc.stdout.read();self.assertIn(b'candidate_request',prefix);self.assertNotIn(b'round_failed',prefix);self.assertNotIn(b'round_complete',prefix);self.assertNotIn(b'\n',prefix);print('blocked CLI',round(elapsed,3),'s; bytes',len(prefix))
                finally:
                    if proc.poll() is None:proc.kill();proc.wait()
    def test_incomplete_c05_schema_neither_publish_nor_submit(self):
        from cfix import fit_worker as fw
        good=load('C05')[1];bad=dict(good);bad['C05/mu']=good['C05/mu'][:1]
        # Independently corrupt the fallback files: a valid 400-ID, regime-0 gate
        # must not be used to certify the model's other five regimes.
        rr=ReplayRound();rows=list(itertools.islice(rr.rows('/validation.jsonl'),400)); pj=rr.round.task['public_projection'];pj.pop('validation_rows');pj['validation_ids']=[r['id'] for r in rows];rr.round.data.validation_rows=lambda:iter(rows)
        def faulty(t,src,cp,ext,out,*args):
            ready=out.parent/'c05-ready';shutil.copytree('/frozen/C05',ready);np.savez(ready/'extension.npz',**bad)
            shutil.copytree('/frozen/C06',out,dirs_exist_ok=True);broken=dict(load('C06')[1]);broken['C05/mu']=bad['C05/mu'];np.savez(out/'extension.npz',**broken)
        with patch.object(sub,'worker',faulty):sub.train(rr.round)
        self.assertEqual(rr.events,['model_request','round_complete']);self.assertIn('invalid_C05_array',rr.config['configuration']['failure_reason']);self.assertEqual(rr.config['selected_artifact_id'],rr.round.parent.artifact_id)
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);out=d/'candidate';out.mkdir();src=d/'train.f64';np.zeros((10,25),dtype='<f8').tofile(src);base=Path('/frozen/R4guard')
            args=['fit','C',str(src),str(base/'checkpoint.npz'),str(out),'7','--one-stage','--extension',str(base/'extension.npz'),'--fit-until',str(time.monotonic()+30)]
            with patch.object(sys,'argv',args),patch.object(fw.c.correction,'fit',return_value=fw.c.parts(bad,'C05')),patch.object(fw.c.patch06,'fit',side_effect=AssertionError('must not enter C06')):
                with self.assertRaisesRegex(ValueError,'invalid_C05_array:mu'):fw.main()
            self.assertFalse((d/'c05-ready').exists())
    def test_bad_zip_method_c06_recovers_before_submission(self):
        import struct
        rr=ReplayRound()
        def faulty(t,src,cp,ext,out,*args):
            shutil.copytree('/frozen/C05',out.parent/'c05-ready');shutil.copytree('/frozen/C06',out,dirs_exist_ok=True)
            p=out/'extension.npz';b=bytearray(p.read_bytes());lh=b.index(b'PK\x03\x04');ch=b.index(b'PK\x01\x02');struct.pack_into('<H',b,lh+8,255);struct.pack_into('<H',b,ch+10,255);p.write_bytes(b)
        with patch.object(sub,'worker',faulty):sub.train(rr.round)
        self.assertEqual(rr.events,['candidate_request','model_request','round_complete']);self.assertEqual(rr.config['configuration']['route'],'C05');self.assertIn('reload_failed',rr.config['configuration']['fallback_reason'])
    def test_expected_retain_checks_parent_and_reason(self):
        tree=ast.parse(Path('/checks/acceptance.py').read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='verify_stage');scope={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'acceptance','exec'),scope)
        r=dict(exit_code=0,finish=dict(configuration=dict(route='retain',gate_eligible=False,actual_parent_id='parent',failure_reason='insufficient_budget_for_tail_stage'),model_call_ids=['call'],selected_artifact_id='parent'))
        scope['verify_stage'](r,'retain',None,'insufficient_budget_for_tail_stage')
        with self.assertRaises(AssertionError):scope['verify_stage'](r,'retain',None,'other')
        r['finish']['selected_artifact_id']='wrong';
        with self.assertRaises(AssertionError):scope['verify_stage'](r,'retain',None,'insufficient_budget_for_tail_stage')
