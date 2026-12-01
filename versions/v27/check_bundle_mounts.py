"""Exercise the image's SDK reader against the full published baselines/ trees."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile


INSIDE = '''
import json,sys
from pathlib import Path
from contest_harness.round import ParentView
from contest_submission import mounted_parent, parent_predictor_kind, sha
frame = json.load(sys.stdin)
p = ParentView(frame)
p.root = Path('/previous')
cp, ext = mounted_parent(p)
trace = {}
kind = parent_predictor_kind(p, frame['dataset_key'], sha(cp), ext is not None, trace)
assert kind == 'verified_r4_official_starter' and trace['parent_check'] == 'starter_id_and_bytes', trace
print(json.dumps(dict(kind=kind, **trace)))
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('image')
    ap.add_argument('repo', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--frame', choices=list('ABC'), help='print one wire frame for a native Docker CLI driver')
    ap.add_argument('--inside', action='store_true', help='print the fixed SDK check for a native Docker CLI driver')
    args = ap.parse_args()
    if args.inside:
        print(INSIDE)
        return
    results = {}
    image = args.image if args.frame else subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',args.image], text=True).strip()
    for t in args.frame or 'ABC':
        zpath, = args.repo.glob(f'cpu-{t.lower()}-*-20261110-v1.zip')
        with zipfile.ZipFile(zpath) as z:
            info = json.loads(z.read('baseline-info.json'))
            code = sorted(p for p in z.namelist() if p.startswith('baselines/') and not p.endswith('/'))
            files = [dict(path=p,sha256=hashlib.sha256(z.read(p)).hexdigest()) for p in ['checkpoint.npz',*code]]
        d = dict(checkpoint_paths=['checkpoint.npz'],code_paths=code,
                 predict_argv=['python','/model/baselines/predict.py','--checkpoint','/model/checkpoint.npz'])
        wire = dict(dataset_key=t, parent_checkpoint_sha256=info['checkpoint_sha256'],
                    parent_artifact=dict(artifact_id='baseline-'+info['id'],artifact=d,files=files))
        if args.frame:
            print(json.dumps(wire))
            return
        folder = (args.repo/'data/official'/t).resolve(strict=True)
        cmd = ['docker','run','--rm','-i','--network','none','--read-only','--cap-drop','ALL','--mount',
               f'type=bind,src={folder},dst=/previous,readonly','--entrypoint','python',image,'-B','-c',INSIDE]
        results[t] = json.loads(subprocess.check_output(cmd,input=json.dumps(wire).encode(),timeout=45))
    report = dict(passed=True,image=image,scope='Synthetic full baselines/ declaration; real ZIP member digests, physical official mirrors, SDK ParentView.path. Not a captured platform descriptor.',tasks=results)
    args.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
