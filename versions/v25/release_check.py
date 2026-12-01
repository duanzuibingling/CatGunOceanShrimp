"""Publish aggregate evidence for exactly the tested export; never publish fixtures."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def expect(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('tar', type=Path)
    p.add_argument('audit', type=Path)
    p.add_argument('suites', type=Path, nargs='+')
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    out = args.tar.parent
    audit = read(args.audit)
    expect(audit['passed'] and audit['sha256'] == digest(args.tar), 'unverified archive hash')
    expect(audit['bytes'] == args.tar.stat().st_size, 'archive size mismatch')
    suites = {}
    for suite in args.suites:
        status = read(suite/'status.json')
        expect(status['passed'] and status['image'] == audit['image_id'], f'wrong image or failed suite: {suite.name}')
        tasks = {}
        for result in status['tasks']:
            task = result['task']
            expect(task in {'A','B','C'} and task not in tasks and result['status'] == 'PASS', str(result))
            rows = []
            for rp in sorted((suite/task).glob('round*/receipt.json')):
                r = read(rp)
                expect(r['status'] == 'PASS', str(rp))
                finish = r['finish']; cfg = finish['configuration']
                # Distinguish the candidate that was measured from the artifact actually selected.
                cid = (r.get('candidate') or {}).get('artifact_id')
                promote = cid is not None and finish['selected_artifact_id'] == cid
                row = dict(round=int(rp.parent.name[5:]), selected_id=finish['selected_artifact_id'],
                           candidate_id=cid, promoted=promote, configuration=cfg, wall_seconds_observed=r['seconds'])
                for k in ('parent','selected_lineage','fixture','host_summary_sent'):
                    if k in r:
                        row[k] = r[k]
                if 'gate' in r:
                    row.update(independent_public_metrics=r['gate'], context_free_equal=r.get('context_free_matches'))
                rows.append(row)
            expect(rows, f'missing receipts: {suite}/{task}')
            tasks[task] = rows
        suites[suite.name] = dict(run=status, rounds=tasks)
    candidates = [v['rounds'] for v in suites.values() if v['run']['mode']=='default' and set(v['rounds'])=={'A','B','C'}]
    expect(candidates, 'missing complete default ABC run')
    primary=candidates[0]
    for task, rows in primary.items():
        expect(len(rows) >= 2 and rows[0]['promoted'], f'{task}: missing real candidate adoption')
        expect(rows[0]['configuration']['gate_source']=='local_public_validation_for_selection_only', f'{task}: host summary shortcut')
        expect(not rows[1]['promoted'] and rows[1]['selected_id']==rows[0]['selected_id'], f'{task}: wrong post-promotion retention')
        expect(len(rows)==3 and rows[1]['parent']==rows[0]['selected_lineage']==rows[1]['selected_lineage']==rows[2]['parent']==rows[2]['selected_lineage'], f'{task}: retained lineage mismatch')
    basic = {'local_only': True, 'r4_sha256':'70c14c9a693683f9ed714c4f15dcba27834cbd1a01f783c40b090a15139b79bc',
             'developer_zip_sha256':'dcbf491a0b05b55ebe6dc79a8e1f00804c6a30654462a794729e75276b3e0aec',
             'archive':args.tar.name,'sha256':audit['sha256'],'bytes':audit['bytes'],'image_id':audit['image_id'],
             'tag':audit['repo_tags'],'architecture':audit['architecture'],'suites':suites}
    (out/'acceptance.json').write_text(json.dumps(basic,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/(args.tar.name+'.sha256')).write_text(f"{audit['sha256']}  {args.tar.name}\n", encoding='ascii')
    source = [root/f for f in ('smoke.py','audit_archive.py','release_check.py')]
    source += list((root/'tests').glob('test_*.py'))
    source += [p for p in (root/'context').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    with zipfile.ZipFile(out/'offline-source.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(source):
            z.write(f, f.relative_to(root).as_posix())
    print(json.dumps({k:v for k,v in basic.items() if k not in ('suites',)},ensure_ascii=False))


if __name__=='__main__':
    main()
