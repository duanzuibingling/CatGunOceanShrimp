"""Publish aggregate evidence for exactly the tested export; never publish fixtures."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from smoke import (FORMAL, OFFICIAL_IDS, PARENT_REF_STYLES, POLICIES, PUBLIC_COUNTS, R4_SHA, ROUNDS,
                   STARTER_DESCRIPTORS, active_round, artifact, check_candidate_request, check_old_rejection,
                   check_coverage, check_parent_config, check_public_delta, check_scores, expected_selection, fixture,
                   fixture_lineage, fixture_votes)

# v4r3 dist/archive-audit.json, immutable image config digest (not a mutable tag).
V4R3_IMAGE = 'sha256:27461d98d8218f4ff7c1576eee5bc7f4b596da3abcf244e6ed75279ae2f0a2ff'

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def expect(condition, message):
    if not condition:
        raise ValueError(message)


def verify_rows(task, rows, run):
    policy, scenario = run['policy'], run['scenario']
    control = run.get('expect_descriptor_rejection',False)
    expect([r['round'] for r in rows] == list(range(1,ROUNDS[run['mode']]+1)), f'{task}: incomplete rounds')
    previous = None
    for r in rows:
        n, cfg, parent = r['round'], r['configuration'], r['parent']['parent_artifact_id']
        cid, sid = r['candidate_id'], r['selected_id']
        wire = fixture(task,n,policy,scenario)
        text, tool = fixture_votes(wire)
        expect(r['fixture']==dict(zip(('style','value','finish_reason'),wire)) and cfg['selection_policy']==policy
               and cfg['model_choice']==text and cfg.get('model_tool_choice') in ((tool,) if tool else (None,'unrecognized')),
               f'{task} R{n}: wrong policy or vote')
        expect(r['selected_lineage']['parent_artifact_id']==sid and (not previous or r['parent']==previous['selected_lineage']),
               f'{task} R{n}: wrong inherited or selected bytes/ID')
        check_parent_config(cfg,r['parent'],'finish')
        expect(r['start_parent_ref']==r['parent']['parent_lineage_ref'], f'{task} R{n}: wrong start ref')
        eligible = False
        if active_round(run['mode'],n):
            check_candidate_request(dict(r['candidate_request_echo'],configuration=r['creation_parent']),r['parent'])
            expect(r['candidate_lineage']['parent_artifact_id']==cid and (control or r['context_free_equal'] is True),
                   f'{task} R{n}: missing candidate evidence')
            gate, selected = r['independent_public_metrics'], r['selected_metrics']
            p, q = gate['parent_metrics'], gate['metrics']
            count, key = p['n'], 'macro_f1' if task=='A' else 'rmse'
            expect(cid and cid!=parent and (gate['parent_artifact_id'],gate['artifact_id'])==(parent,cid)
                   and count==q['n'] and count>0 and selected==(q if sid==cid else p),f'{task} R{n}: wrong frozen scores')
            expect(not previous or p==previous['selected_metrics'],f'{task} R{n}: wrong replayed parent scores')
            gain=(q[key]-p[key])*(1 if task=='A' else -1); eligible=gain>1e-8
            check_public_delta(run['mode'],scenario,task,n,gain)
            if run.get('starter_descriptor')=='archive-init':
                expect(count==PUBLIC_COUNTS[task], f'{task} R{n}: incomplete independent public coverage')
                if not control:
                    check_scores(cfg,key,gate,'')
                    if not r['host_summary_sent']:
                        kind='verified_r4_official_starter' if parent==OFFICIAL_IDS[task] else 'submission_predictor'
                        expect(cfg.get('local_parent_predictor')==kind,f'{task} R{n}: wrong local parent comparator')
            if control:
                expect(run['mode']=='control' and n==1 and run['starter_descriptor']=='archive-init' and not r['host_summary_sent']
                       and policy==FORMAL and tool=='PROMOTE' and eligible and r['selected_lineage']==r['parent'],
                       f'{task}: invalid old descriptor control')
                check_old_rejection(cfg,parent,sid,count)
                previous=r
                continue
            if n==2: expect(r['validation_rows_advertised'] is False, f'{task}: missing optional-count test')
            expect(cfg['gate_source']==('host_comparable_metrics' if r['host_summary_sent'] else 'local_public_validation_for_selection_only'),
                   f'{task} R{n}: wrong gate source')
        else:
            count=0
            expect(cid is None and r['candidate_request_echo'] is None and cfg['gate_source']=='unavailable'
                   and (not previous or r['selected_metrics']==previous['selected_metrics']),
                   f'{task} R{n}: wrong empty-release replay')
        check_coverage(cfg,count,parent,cid)
        take, source=expected_selection(policy,wire,eligible)
        expect(cfg['gate_eligible'] is eligible and cfg['selection_source']==source and sid==(cid if take else parent)
               and cfg['gate_verdict']==('pass_better' if take else 'retain'),
               f'{task} R{n}: wrong decision')
        expect(r['selected_lineage']==(r['candidate_lineage'] if take else r['parent']),f'{task} R{n}: selected bytes changed')
        previous=r


def load_rows(folder, task, run):
    rows=[]; origin=0; parent=None; path=folder/'p0'
    def frozen(rec,directory,n): return fixture_lineage(rec,directory,run['parent_ref_style'],task,n,run['opaque_prefix'])
    for rp in sorted(folder.glob('round*/receipt.json'),key=lambda p:int(p.parent.name[5:])):
        n=int(rp.parent.name[5:]); r=read(rp); start=read(rp.with_name('start.json'))
        expect(r['status']=='PASS' and (start['dataset_key'],start['round_index'],start['rounds_per_dataset'])==
               (task,n,ROUNDS[run['mode']]), f'{rp}: wrong status or start frame')
        descriptor=run.get('starter_descriptor','three-scripts')
        if parent is None: parent=artifact(OFFICIAL_IDS[task],path,official=True,descriptor=descriptor)
        expect(start['parent_artifact']==parent and r['parent']==frozen(parent,path,origin),f'{rp}: wrong mounted parent bytes/ID')
        finish=read(rp.with_name('finish.json')); sid=finish['selected_artifact_id']; cand=r.get('candidate'); cid=cand['artifact_id'] if cand else None
        expect(finish==r['finish'] and r['validation_rows_advertised'] is ('validation_rows' in start['task_contract']['public_projection']),
               f'{rp}: finish or start projection differs from receipt')
        row=dict(round=n, selected_id=sid, candidate_id=cid, promoted=cid is not None and sid==cid,
                 configuration=finish['configuration'], wall_seconds_observed=r['seconds'], start_parent_ref=start['parent_checkpoint_sha256'])
        for k in ('parent','selected_lineage','fixture','host_summary_sent','validation_rows_advertised','candidate_request_echo'):
            row[k]=r[k]
        if cand:
            cd=rp.parent/'candidate'
            expect(cand==artifact(f'{task}R{n}',cd) and r['candidate_lineage']==frozen(cand,cd,n),f'{rp}: wrong frozen candidate bytes/ID')
            row.update(candidate_lineage=r['candidate_lineage'], creation_parent={k:r['creation'][k] for k in
                       ('parent_artifact_id','parent_lineage_ref','parent_checkpoint_sha256','parent_extension_sha256')})
            if sid==cid: parent,path,origin=cand,cd,n
        if 'selected_metrics' in r: row['selected_metrics']=r['selected_metrics']
        if 'gate' in r: row.update(independent_public_metrics=r['gate'], context_free_equal=r.get('context_free_matches'))
        if descriptor=='archive-init' and cand:
            gate=read(rp.with_name('host-gate.json'))
            expect(gate==r['gate'] and gate.get('parent_predict_argv')==start['parent_artifact']['artifact']['predict_argv']
                   and gate.get('candidate_predict_argv')==cand['artifact']['predict_argv'], f'{rp}: independent argv evidence mismatch')
        rows.append(row)
    verify_rows(task,rows,run)
    return rows


def require_default_artifact(suites):
    expect(any(v['run']['parent_ref_style']=='artifact' and v['run']['mode']=='default' and v['run']['scenario']=='default'
               and not v['run']['host_summary'] and set(v['rounds'])=={'A','B','C'}
               and all(not r['host_summary_sent'] for rows in v['rounds'].values() for r in rows)
               for v in suites.values()), 'missing complete local default ABC artifact run')


def require_descriptor_regression(suites, controls):
    # Both R1 starts must bind exactly the same representative manifest, bytes and wire ref.
    for new in suites.values():
        run=new['run']; rounds=new['rounds']
        if not (run.get('starter_descriptor')=='archive-init' and run['mode'] in ('default','ten-round')
                and not run['host_summary'] and set(rounds)==set(OFFICIAL_IDS)):
            continue
        for old in controls.values():
            if set(old['rounds'])!=set(rounds): continue
            for task,rows in rounds.items():
                r1,r2=rows[:2]; neg=old['rounds'][task][0]
                if not (r1['parent']==neg['parent'] and r1['fixture']==neg['fixture'] and r1['parent']['parent_artifact_id']==OFFICIAL_IDS[task]
                        and r1['independent_public_metrics']['parent_metrics']==neg['independent_public_metrics']['parent_metrics']
                        and not any(r['host_summary_sent'] for r in rows) and r1['promoted'] and r2['parent']==r1['candidate_lineage']
                        and r2['candidate_id'] and r2['configuration']['validation_complete'] is True): break
            else: return
    raise ValueError('missing matched archive-init ABC old rejection and final-image R1 promotion/R2 inheritance')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('tar', type=Path)
    p.add_argument('audit', type=Path)
    p.add_argument('suites', type=Path, nargs='+', help='final image suites and, for v4r4, matched v4r3 --expect-descriptor-rejection suite')
    p.add_argument('--verify-only', action='store_true', help='verify the TAR and receipts without writing any files')
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    out = args.tar.parent
    audit = read(args.audit)
    expect(audit['passed'] and audit['sha256'] == digest(args.tar), 'unverified archive hash')
    expect(audit['bytes'] == args.tar.stat().st_size, 'archive size mismatch')
    policy = audit['selection_policy']
    expect(policy in POLICIES, 'unknown archive policy')
    suites, controls = {}, {}
    for suite in args.suites:
        status = read(suite/'status.json')
        control=status.get('expect_descriptor_rejection',False)
        expect(type(control) is bool and status.get('starter_descriptor','three-scripts') in STARTER_DESCRIPTORS,'bad descriptor fixture')
        image=V4R3_IMAGE if control else audit['image_id']
        expect(status['passed'] and status['image'] == image and status['r4_sha256']==R4_SHA,
               f'wrong image, R4, or failed suite: {suite.name}')
        expect(suite.name not in suites and suite.name not in controls and status['policy']==policy, 'duplicate suite or TAR/suite policy mismatch')
        expect(status.get('parent_ref_style') in PARENT_REF_STYLES and type(status.get('opaque_prefix')) is bool
               and (not status['opaque_prefix'] or status['parent_ref_style']=='opaque') and status['mode'] in ROUNDS,
               f'{suite.name}: missing or invalid parent ref fixture/mode')
        tasks = {}
        for result in status['tasks']:
            task = result['task']
            expect(task in {'A','B','C'} and task not in tasks and result['status'] == 'PASS', str(result))
            rows = load_rows(suite/task,task,status)
            expect(result['rounds']==[dict(round=r['round'],status='PASS',selected=r['selected_id']) for r in rows],
                   f'status/receipts mismatch: {suite}/{task}')
            tasks[task] = rows
        (controls if control else suites)[suite.name] = dict(run=status, rounds=tasks)
    require_default_artifact(suites)
    # The legacy v4r3 export predates the fixture; offline metric-fallback suites are not formal submissions.
    if policy==FORMAL and audit['image_id']!=V4R3_IMAGE or controls: require_descriptor_regression(suites,controls)
    if args.verify_only:
        print(f"Verified {args.tar.name} ({audit['sha256']}), {len(suites)} final suite(s), {len(controls)} old control(s); no files written.")
        return
    basic = {'local_only': True, 'selection_policy':policy, 'r4_sha256':R4_SHA,
             'data_scope':'Pinned public R4; ten-round repeats the same release, not ten independent validation sets.',
             'evidence_scope':'Offline SDK host, synthetic model responses/refs and representative starter descriptors. Only official IDs are taken from a platform report; no claim about a private descriptor or hidden score.',
             'developer_zip_sha256':'dcbf491a0b05b55ebe6dc79a8e1f00804c6a30654462a794729e75276b3e0aec',
             'archive':args.tar.name,'sha256':audit['sha256'],'bytes':audit['bytes'],'image_id':audit['image_id'],
             'tag':audit['repo_tags'],'architecture':audit['architecture'],'suites':suites,'old_descriptor_controls':controls}
    (out/f'acceptance-{policy}.json').write_text(json.dumps(basic,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/(args.tar.name+'.sha256')).write_text(f"{audit['sha256']}  {args.tar.name}\n", encoding='ascii')
    source = [root/f for f in ('smoke.py','audit_archive.py','release_check.py','digest_replay.py',
                               'native_gate_replay.py','starter_audit.py','check_bundle_mounts.py','run-local.ps1')]
    source += list((root/'tests').glob('test_*.py'))
    source += [p for p in (root/'context').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    with zipfile.ZipFile(out/'offline-source.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(source):
            z.write(f, f.relative_to(root).as_posix())
    print(json.dumps({k:v for k,v in basic.items() if k not in ('suites','old_descriptor_controls')},ensure_ascii=False))


if __name__=='__main__':
    main()
