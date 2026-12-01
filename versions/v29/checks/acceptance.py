"""Local acceptance on the built image by immutable ID, no application overlays."""
from pathlib import Path
import argparse, sys
import numpy as np
here=Path(__file__).resolve().parent; root=here.parent
sys.path.insert(0,str(root/'audit-c-tail-20261130-113005'))
import test as host
parent_dir=root/'audit-c-r4guard-log-20261130-114444'

def compare(src,dest):
    with np.load(dest/'extension.npz',allow_pickle=False) as new:
        stage=str(new['stage']); assert str(new['checkpoint_sha256'])==host.H((dest/'checkpoint.npz').read_bytes())
        if not (src/'extension.npz').exists(): return {'stage':stage,'before':'official'}
        with np.load(src/'extension.npz',allow_pickle=False) as old:
            assert (src/'checkpoint.npz').read_bytes()==(dest/'checkpoint.npz').read_bytes()
            changed=[k for k in new if k not in ('stage','format','checkpoint_sha256') and (k not in old or not np.array_equal(old[k],new[k]))]; assert changed
            return {'stage':stage,'before':str(old['stage']),'changed':changed}

def verify_stage(r, expected, fallback=None, retain_reason=None):
    cfg=r['finish']['configuration']; assert r['exit_code']==0, 'no SDK finish/ACK'
    assert cfg['route']==expected, (cfg['route'],expected)
    reason=cfg.get('fallback_reason',''); t=cfg.get('timings_s',{})
    entered=t.get('C06_fit',0)>0 or cfg.get('interrupted_fit_phase')=='C06_fit'
    if fallback is None: assert not reason, 'unexpected fallback'
    else:
        assert expected=='C05' and cfg.get('fit_plan')=='C06', 'not a C06-to-C05 fallback'
        if fallback=='budget': assert reason=='insufficient_remaining_time_for_C06' and not entered
        elif fallback=='c06-reload': assert reason.startswith('C06_reload_failed_after_C05:') and t.get('C06_fit',0)>0
        elif fallback=='c06-interrupted': assert reason.startswith('C06_interrupted_after_C05:') and entered
        else: raise ValueError('unknown expected fallback')
    if expected=='retain':
        assert not r.get('candidate') and cfg['gate_eligible'] is False
        assert r['finish']['selected_artifact_id']==cfg['actual_parent_id'] and r['finish']['model_call_ids']
        assert retain_reason and cfg.get('failure_reason')==retain_reason, 'unexpected retain reason'
        return
    assert r['parameters']['stage']==expected and r.get('candidate'), 'frozen stage mismatch'
    assert any(k=='candidate_request' and t<r['wall'] for k,t in r['events']), 'late/missing freeze'
    if r['parameters']['before'] in ('C08','C09'):
        assert 0<cfg['fit_rows_used']<=cfg['fit_rows_planned_max']<=cfg['train_rows']
        assert cfg['fit_rows_authorized']==cfg['train_rows']


def run():
    parser=argparse.ArgumentParser();parser.add_argument('run_id');parser.add_argument('mode',choices=['good','truncated','official','next','underbudget']);parser.add_argument('--prior',type=Path);parser.add_argument('--wall',type=int,default=60);parser.add_argument('--expect-stage',choices=['retain','R4guard','C05','C06','C08','C09']);parser.add_argument('--expect-fallback',choices=['budget','c06-interrupted','c06-reload']);parser.add_argument('--expect-retain-reason');args=parser.parse_args()
    expected=args.expect_stage or {'good':'C06','truncated':'C06','official':'R4guard','underbudget':'retain'}.get(args.mode)
    retain_reason=args.expect_retain_reason or ('insufficient_budget_for_complete_stage' if args.mode=='underbudget' else None)
    if (expected=='retain')!=bool(retain_reason) or (args.expect_fallback and expected!='C05'):
        parser.error('retain requires its precise reason; fallback requires expected C05')
    if args.mode=='next' and (not args.prior or not args.expect_stage): parser.error('next needs --prior and --expect-stage')
    if not args.run_id.isascii() or not all(c.isalnum() or c in '-_' for c in args.run_id) or not args.run_id: parser.error('invalid RunId')
    host.p=here/'evidence'/args.run_id;host.p.mkdir(parents=True,exist_ok=False);host.cmparr=compare
    orig=host.docker
    def docker(name):
        cmd=orig(name);cmd[cmd.index('--cpus')+1]='0.5'
        return cmd
    receipt_image=(here/'evidence/image.id').read_text().strip()
    assert len(receipt_image)==71 and receipt_image.startswith('sha256:')
    host.docker=docker; n=7;parent=host.read(parent_dir/'parent.json')['descriptor'];folder=parent_dir/'local-R4guard'
    if args.mode=='next':
        receipt=host.read(args.prior/'receipt.json');parent=receipt['candidate']; assert parent['artifact_id']==receipt['finish']['selected_artifact_id']; folder=args.prior/'candidate'; n=host.read(args.prior/'start.json')['round_index']+1
    if args.mode=='official':
        parent=host.read(host.template)['parent_artifact'];folder=host.root/'audit-c-tail-20261130-113005/official-parent';n=1
    host.runround(args.mode,n,parent,folder,receipt_image,args.wall)
    r=host.read(host.p/(args.mode+'-r'+str(n))/'receipt.json');f=r['finish'];cfg=f['configuration'];print('RESULT',r['seconds'],cfg.get('fit_plan'),cfg.get('route'), cfg.get('timings_s'),cfg.get('failure_reason'), cfg.get('gate_parent'),cfg.get('gate_candidate'),flush=True)
    verify_stage(r,expected,args.expect_fallback,retain_reason)
    assert r['seconds']<=args.wall, 'round over budget'
    assert cfg['actual_parent_id']==parent['artifact_id'], 'wrong parent'
    if expected=='retain': return
    assert r.get('candidate'), 'no on-time candidate'
    if args.mode=='truncated': assert not cfg['validation_complete'] and not cfg['gate_eligible'] and f['selected_artifact_id']==parent['artifact_id'] and cfg['validation_rows_expected']==23049 and cfg['validation_rows_scored']==9000
    else:
        assert cfg['validation_complete'] and cfg['validation_rows_scored']==cfg['validation_rows_expected']==23049
        assert (f['selected_artifact_id']==r['candidate']['artifact_id'])==(cfg['gate_parent']-cfg['gate_candidate']>1e-8)
if __name__=='__main__':run()
