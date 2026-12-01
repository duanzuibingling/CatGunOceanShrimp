"""Replay the parent-digest failure with archived public fixtures, never with a live gateway."""
import argparse
import copy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

from smoke import bind, H, J, model_response


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def native(frames, folder, scratch):
    from contest_harness.errors import HarnessError
    from contest_harness.round import Round
    import contest_submission as app
    # The SDK normally mounts these at /previous and /workspace on Linux.
    # Only redirect directories; use the real SDK parser, manifest check and train entry.
    out = io.StringIO()
    rnd = Round.start(io.StringIO(frames), out)
    rnd.parent.root = folder
    td = tempfile.TemporaryDirectory
    def workspace(*args, **kw):
        require(kw.get('dir') == '/workspace', 'unanticipated scratch directory')
        return td(*args, **{**kw, 'dir':scratch})
    try:
        with patch.object(app.tempfile, 'TemporaryDirectory', workspace):
            app.train(rnd)
    except HarnessError as exc:
        require(out.getvalue() == '', 'invalid parent emitted RPC')
        return [dict(type='round_failed',error=exc.code)], exc.detail, 1
    require(rnd._finished, 'native round not acknowledged')
    return [json.loads(x) for x in out.getvalue().splitlines()], '', 0


def container(frames, folder, image):
    cmd = ['docker','run','--rm','-i','--pull=never','--read-only','--network','none',
           '--cap-drop','ALL','--tmpfs','/tmp','--tmpfs','/workspace',*bind(folder,'/previous'),image,'train']
    p = subprocess.run(cmd, input=frames.encode(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    return [json.loads(x) for x in p.stdout.splitlines()], p.stderr.decode(errors='replace'), p.returncode


def run(a):
    root = Path(__file__).resolve().parent
    sys.path[:0] = [str(root/'context/app'), str(next((root/'context/wheels').glob('contest_harness*.whl')))]
    os.environ['ABC_GATE_POLICY'] = 'model_decision'
    if a.image:
        a.image = subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',a.image],text=True).strip()
    require(not a.out.exists(), 'use a fresh output path'); a.out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for task,n in [('A',2),('B',2),('C',1)]:
        source = a.suite/task
        start = json.loads((source/f'round{n}'/'start.json').read_bytes())
        src_parent = source/('p0' if n==1 else 'round1/candidate')
        rec = start['parent_artifact']
        hashes = {x['path']: x['sha256'].removeprefix('sha256:') for x in rec['files']}
        require(all(H((src_parent/p).read_bytes()) == v for p,v in hashes.items()), 'invalid reference fixture')
        original, artifact = hashes['checkpoint.npz'], rec['artifact_sha256']
        require(artifact.removeprefix('sha256:')!=original,'need distinct digests')
        opaque = H(('standalone protocol reference:'+task).encode())
        cases = [(artifact,None,'old-mismatch')] if a.old else [
            (artifact,None,'artifact'), (opaque,None,'opaque'), ('sha256:'+original,None,'file'),
            (artifact,'checkpoint.npz','tamper-checkpoint')]
        if not a.old and 'extension.npz' in hashes:
            cases.append((artifact,'extension.npz','tamper-extension'))
        for ref, corrupt, label in cases:
            f = copy.deepcopy(start); f['parent_checkpoint_sha256'] = ref
            folder_parent = a.out.parent.resolve()
            with tempfile.TemporaryDirectory(prefix='replay-',dir=folder_parent) as wd:
                wd=Path(wd); folder=wd/'parent'; shutil.copytree(src_parent,folder)
                if corrupt:
                    with (folder/corrupt).open('r+b') as s:
                        b=s.read(1); s.seek(0); s.write(bytes([b[0]^1]))
                missing=Path('/data') if a.image else wd/'no-release'
                f['task_contract']['public_projection']=dict(train_path=str(missing/'train.jsonl'),validation_path=str(missing/'validation.jsonl'))
                call='offline-replay-call'; response=model_response(call,f['model_name'],('tool','RETAIN','tool_calls'),256)
                reply=dict(type='model_response',id=0,call_id=call,response=response)
                wire='\n'.join(map(J,[f,reply,dict(type='round_ack',accepted=True)]))+'\n'
                frames,stderr,rc=container(wire,folder,a.image) if a.image else native(wire,folder,wd)
                if corrupt or a.old:
                    code='PARTICIPANT_EXCEPTION' if a.old else 'PARENT_DIGEST_MISMATCH'
                    clue='Primary checkpoint does not match the round parent digest' if a.old else corrupt
                    require(rc!=0 and clue in stderr and frames==[dict(type='round_failed',error=code)], (task,label,frames,stderr))
                    observed=code
                else:
                    require(rc==0 and [m['type'] for m in frames]==['model_request','round_complete'],(task,label,frames,stderr))
                    record=frames[1]['record']; cfg=record['configuration']
                    require(record['selected_artifact_id']==rec['artifact_id'] and record['model_call_ids']==[call] and
                            cfg['parent_lineage_ref']==ref and cfg['parent_checkpoint_sha256']==original and
                            cfg['parent_extension_sha256']==hashes.get('extension.npz'),'wrong selected parent or file hashes')
                    observed='round_complete'
                records.append(dict(task=task,round=n,case=label,wire_ref=ref,primary_sha256=original,
                                    parent_id=rec['artifact_id'],observed=observed))
    report=dict(passed=True,backend='docker' if a.image else 'native',image=a.image,cases=records)
    a.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(f"{report['backend']} replay: {len(records)} cases passed")


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',type=Path,required=True,help='completed default R4 smoke suite (source parents only)')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--image',help='use the unmodified image entrypoint instead of native code')
    p.add_argument('--old',action='store_true',help='require the previous image to fail its single-file assumption')
    a=p.parse_args()
    if a.old and not a.image: p.error('--old requires a previous --image')
    run(a)
