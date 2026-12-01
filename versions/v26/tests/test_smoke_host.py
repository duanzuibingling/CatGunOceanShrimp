"""Host-only acceptance tests. No container, Docker client or public dataset needed."""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'context/app'), str(next((ROOT/'context/wheels').glob('contest_harness*.whl')))]
import smoke as host
from contest_harness.round import Round
from decision_gate import complete_round
from release_check import load_rows, read, require_default_artifact, verify_rows


class HostTest(unittest.TestCase):
    def test_sdk_candidate_echo_and_distinct_parent_refs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp); (folder/'checkpoint.npz').write_bytes(b'fixed primary')
            ext=folder/'extension.npz'; ext.write_bytes(b'first extension')
            rec=host.artifact('parent',folder)
            primary=host.H(b'fixed primary'); full=rec['artifact_sha256']
            opaque=None
            for style,prefix in [('artifact',False),('file',False),('opaque',False),('opaque',True)]:
                with self.subTest(style=style,prefix=prefix):
                    parent=host.fixture_lineage(rec,folder,style,'A',1,prefix)
                    ref=parent['parent_lineage_ref']
                    if style=='opaque':
                        if prefix: self.assertEqual(ref,'sha256:'+opaque)
                        else: opaque=ref
                        self.assertRegex(opaque,r'^[a-f0-9]{64}$')
                        self.assertNotIn(opaque,(primary,full.removeprefix('sha256:')))
                    else: self.assertEqual(ref,full if style=='artifact' else primary)
                    cfg={k:v for k,v in parent.items() if k!='parent_artifact_sha256'}
                    start=dict(type='start',protocol=host.PROTO,dataset_key='A',round_index=2,task_contract={},
                               prompt='test',prompt_version='1',max_output_tokens=256,model_name='offline',
                               parent_checkpoint_sha256=ref,parent_artifact=rec,artifacts=[rec])
                    frames=[start,dict(type='candidate_response',id=0,artifact_id='candidate')]
                    out=io.StringIO(); rnd=Round.start(io.StringIO(''.join(json.dumps(f)+'\n' for f in frames)),out)
                    rnd.submit_candidate(folder,hypothesis='test',change_summary='test',configuration=cfg,seed=0,
                                         checkpoint_paths=['checkpoint.npz','extension.npz'],predict_argv=host.ARGV)
                    req=json.loads(out.getvalue()); host.check_candidate_request(req,parent)
                    host.check_parent_config(cfg,parent,'finish')
                    if ref!=primary:
                        with self.assertRaisesRegex(ValueError,'echo'):
                            host.check_candidate_request({**req,'parent_checkpoint_sha256':primary},parent)
                        with self.assertRaisesRegex(ValueError,'creation parent_lineage_ref'):
                            host.check_candidate_request({**req,'configuration':{**cfg,'parent_lineage_ref':primary}},parent)
                        with self.assertRaisesRegex(ValueError,'finish parent_checkpoint_sha256'):
                            host.check_parent_config({**cfg,'parent_checkpoint_sha256':ref},parent,'finish')
            ext.write_bytes(b'different extension'); changed=host.artifact('parent',folder)
            lineage=host.fixture_lineage(changed,folder,'opaque','A',1)
            self.assertEqual(lineage['parent_lineage_ref'],opaque)
            self.assertNotEqual(lineage['parent_artifact_sha256'],full)
            self.assertEqual(lineage['parent_checkpoint_sha256'],primary)

    def test_fixtures_against_real_sdk_decisions(self):
        cases = [
            (host.FALLBACK,'default',1,'no_decision',True,'metric_fallback'),
            (host.FALLBACK,'empty',1,'empty_final',True,'metric_fallback'),
            (host.FALLBACK,'default',2,'truncated',True,'metric_fallback'),
            (host.FALLBACK,'recognized',1,'accepted',True,'model_vote'),
            (host.FALLBACK,'veto',1,'accepted',False,'model_vote'),
            (host.FORMAL,'default',1,'accepted_tool',True,'model_tool'),
            (host.FORMAL,'veto',1,'accepted_tool',False,'model_tool'),
            (host.FORMAL,'empty',1,'empty_final',False,'guardrail'),
            (host.FORMAL,'truncated',1,'truncated',False,'guardrail'),
        ]
        for policy, scenario, n, status, take, source in cases:
            with self.subTest(policy=policy,scenario=scenario,n=n), patch.dict(os.environ,ABC_GATE_POLICY=policy):
                wire=host.fixture('C',n,policy,scenario)
                self.assertEqual(host.expected_selection(policy,wire,True),(take,source))
                start=dict(type='start',protocol=host.PROTO,dataset_key='C',round_index=n,task_contract={},
                           prompt='test',prompt_version='1',max_output_tokens=256,model_name='Qwen/Qwen3.5-4B',
                           parent_checkpoint_sha256='digest',parent_artifact=dict(artifact_id='p',artifact={'checkpoint_paths':['cp']}),artifacts=[])
                response=host.model_response('call',start['model_name'],wire,256)
                if policy==host.FORMAL: self.assertIsNone(response['choices'][0]['message']['content'])
                frames=[start,dict(type='model_response',id=0,call_id='call',response=response),dict(type='round_ack',accepted=True)]
                out=io.StringIO(); rnd=Round.start(io.StringIO(''.join(json.dumps(f)+'\n' for f in frames)),out)
                cfg=dict(gate_source='local_public_validation_for_selection_only',validation_rows_expected=25,validation_rows_scored=25,
                         validation_complete=True,validation_parent_id='p',validation_candidate_id='q')
                complete_round(rnd,'q',(12.,10.),cfg,'test',1)
                req,reply=map(json.loads,out.getvalue().splitlines()); record=reply['record']; cfg=record['configuration']
                if policy==host.FORMAL: host.check_tool_request(req)
                self.assertEqual(cfg['model_receipt']['parse_status'],status)
                self.assertEqual((cfg['model_choice'],cfg['model_tool_choice']),tuple(v or 'unrecognized' for v in host.fixture_votes(wire)))
                self.assertEqual((cfg['selection_policy'],cfg['selection_source'],record['selected_artifact_id']),
                                 (policy,source,'q' if take else 'p'))

    def test_frozen_bytes_and_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp); (folder/'checkpoint.npz').write_bytes(b'bound checkpoint')
            ext=folder/'extension.npz'; ext.write_bytes(b'R2 update')
            rec=host.artifact('R2',folder); host.lineage(rec,folder)
            ext.write_bytes(b'R1 update')
            with self.assertRaisesRegex(ValueError,'extension.npz'): host.lineage(rec,folder)
        cfg=dict(validation_rows_expected=3,validation_rows_scored=3,validation_complete=True,
                 validation_parent_id='parent',validation_candidate_id='candidate')
        host.check_coverage(cfg,3,'parent','candidate')
        for key,value in [('validation_rows_expected',2),('validation_rows_scored',2),('validation_rows_scored',3.),
                          ('validation_complete',False),('validation_parent_id','old'),('validation_candidate_id','old')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                host.check_coverage({**cfg,key:value},3,'parent','candidate')

    def test_release_checks_actual_inheritance_and_delta(self):
        for mode in ('default','ten-round'):
            for task in 'ABC':
                for policy in host.POLICIES:
                    with self.subTest(mode=mode,task=task,policy=policy), tempfile.TemporaryDirectory() as tmp:
                        # Vary styles independently of mode: none may change selection or coverage.
                        style={'A':'artifact','B':'file','C':'opaque'}[task]
                        run=dict(policy=policy,mode=mode,scenario='default',parent_ref_style=style,opaque_prefix=style=='opaque')
                        folder=Path(tmp); self.write_suite(folder,task,run)
                        rows=load_rows(folder,task,run)
                        self.assertEqual([r['round'] for r in rows],list(range(1,4 if mode=='default' else 11)))
                        self.assertEqual(rows[2]['candidate_id'] is None,mode=='default')
                        if mode=='ten-round':
                            self.assertTrue(all(r['candidate_id'] is not None for r in rows))
                            self.assertFalse(rows[2]['promoted'])   # Worse after R2.
                            self.assertFalse(rows[3]['promoted'])   # Tie after R2.
                            self.assertTrue(rows[-1]['promoted'])   # Later gain is still eligible.
                            with self.assertRaisesRegex(ValueError,'incomplete rounds'): verify_rows(task,rows[:-1],run)
                        stale={**rows[2]['parent'],'parent_extension_sha256':'wrong'}
                        with self.assertRaisesRegex(ValueError,'bytes/ID'): verify_rows(task,[*rows[:2],{**rows[2],'parent':stale},*rows[3:]],run)
                        with self.assertRaisesRegex(ValueError,'scores'):
                            verify_rows(task,[{**rows[0],'selected_metrics':{'n':0}},*rows[1:]],run)
                        if task=='A' and mode=='default':
                            # A suite cannot become artifact or file evidence just by changing its label.
                            with self.assertRaisesRegex(ValueError,'parent bytes/ID'):
                                load_rows(folder,task,{**run,'parent_ref_style':'file'})
                            start_file=folder/'round2/start.json'; start=read(start_file)
                            host.save(start_file,dict(start,parent_checkpoint_sha256=rows[1]['parent']['parent_checkpoint_sha256']))
                            with self.assertRaisesRegex(ValueError,'start ref'): load_rows(folder,task,run)
                            host.save(start_file,start)
                            (folder/'round1/candidate/extension.npz').write_bytes(b'tampered')
                            with self.assertRaisesRegex(ValueError,'candidate bytes/ID'): load_rows(folder,task,run)

    @staticmethod
    def write_suite(folder,task,run):
        # Tiny real files, synthetic scores. This exercises the release reader, not model performance.
        mode,policy=run['mode'],run['policy']; total=3 if mode=='default' else 10
        def frozen(rec,path,n): return host.fixture_lineage(rec,path,run['parent_ref_style'],task,n,run['opaque_prefix'])
        path=folder/'p0'; path.mkdir(); (path/'checkpoint.npz').write_bytes(b'base'); (path/'baselines').mkdir()
        for name in host.OFFICIAL_CODE: (path/name).write_bytes(b'baseline')
        rec=host.artifact('starter',path,official=True); parent=frozen(rec,path,0)
        key='macro_f1' if task=='A' else 'rmse'; scores={key:.5,'n':24}
        for n in range(1,total+1):
            rd=folder/f'round{n}'; rd.mkdir(); active=n!=3 or total==10
            start=dict(dataset_key=task,round_index=n,rounds_per_dataset=total,parent_artifact=rec,parent_checkpoint_sha256=parent['parent_lineage_ref'],
                       task_contract={'public_projection':{'validation_rows':24 if active else 0} if n!=2 else {}})
            host.save(rd/'start.json',start)
            cfg={k:v for k,v in parent.items() if k!='parent_artifact_sha256'}; pid=rec['artifact_id']; cid=None; take=False
            wire=host.fixture(task,n,policy,'default'); text,tool=host.fixture_votes(wire)
            r=dict(status='PASS',seconds=.1,fixture=dict(zip(('style','value','finish_reason'),wire)),parent=parent,
                   candidate_request_echo=None,host_summary_sent=False,validation_rows_advertised=n!=2)
            if active:
                cd=rd/'candidate'; cd.mkdir(); (cd/'checkpoint.npz').write_bytes(b'bound'); (cd/'extension.npz').write_bytes(bytes([n]))
                cand=host.artifact(f'{task}R{n}',cd); cid=cand['artifact_id']; child=frozen(cand,cd,n)
                gain=-.02 if (task,n)==('A',2) or n==3 else 0 if n==4 else .02
                new={key:scores[key]+gain*(1 if task=='A' else -1),'n':24}; take=gain>0
                r.update(candidate=cand,creation=cfg.copy(),candidate_lineage=child,context_free_matches=True,
                         candidate_request_echo=dict(parent_artifact_id=pid,parent_checkpoint_sha256=start['parent_checkpoint_sha256']),
                         gate=dict(parent_artifact_id=pid,artifact_id=cid,parent_metrics=scores,metrics=new))
                if take: scores,rec,parent=new,cand,child
            cfg.update(model_choice=text,model_tool_choice=tool or 'unrecognized',selection_policy=policy,gate_eligible=take,
                       selection_source=('metric_fallback' if policy==host.FALLBACK else 'model_tool') if take else 'guardrail',
                       gate_source='local_public_validation_for_selection_only' if active else 'unavailable',gate_verdict='pass_better' if take else 'retain',
                       validation_rows_expected=24 if active else None,validation_rows_scored=24 if active else 0,
                       validation_complete=active,validation_parent_id=pid,validation_candidate_id=cid)
            finish=dict(configuration=cfg,selected_artifact_id=rec['artifact_id']); host.save(rd/'finish.json',finish)
            host.save(rd/'receipt.json',dict(r,finish=finish,selected_metrics=scores,selected_lineage=parent))

    def test_release_requires_separate_complete_default_artifact_suite(self):
        def suite(style,mode='default',tasks='ABC'):
            return dict(run=dict(mode=mode,scenario='default',parent_ref_style=style,host_summary=False),
                        rounds={t:[dict(host_summary_sent=False)] for t in tasks})
        optional={'file':suite('file'),'opaque':suite('opaque'),'ten':suite('artifact','ten-round'),'partial':suite('artifact',tasks='AB')}
        with self.assertRaisesRegex(ValueError,'default ABC artifact'): require_default_artifact(optional)
        require_default_artifact(dict(optional,required=suite('artifact')))


if __name__=='__main__': unittest.main()
