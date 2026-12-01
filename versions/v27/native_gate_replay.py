"""Windows-native, offline R1 regression; run with the pinned Windows repro-env.

The SDK and the submission are real. Only the host, mount paths, and model
response are simulated. No archived candidate, metric, or decision is sent
to the submission. --v4r3-control expects the old descriptor rejection.
"""
import argparse
from collections import deque
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from unittest.mock import patch
import zipfile

sys.dont_write_bytecode = True
from smoke import (H, J, artifact, check_candidate_request, check_coverage,
                   check_parent_config, check_tool_request, fixture_lineage, metrics,
                   model_response, need, unpack)

ROOT = Path(__file__).resolve().parent
R3 = ROOT.parent / 'abc-devkit-v4r3-20261130'
SUITE = R3 / 'evidence/abc-artifact'
INIT = 'baselines/__init__.py'
OFFICIAL = ['baselines/data.py', 'baselines/model.py', 'baselines/predict.py']
EXTRA_SHA = '3363d6112a78e5b4de3508da13e543708fc6a9019c65f3c8bcecb5178a321d7a'
# Published local R4 R1 report (dist/ABC-v4r3-20261130), at displayed precision.
REFERENCE = {
    'A': (445, 1244, '0.714030', '0.905347', 'abc.gas-pair.v1'),
    'B': (7032, 1679, '681.159833', '586.146931', 'bearing-mode-residual-v1'),
    'C': (113089, 23049, '52.868573', '47.290116', 'abc.c.regime_residual.v1'),
}
THREAD_ENV = {k: '1' for k in ('BASELINE_CPU_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def readj(path):
    return json.loads(path.read_bytes())


def source_hash(folder):
    return H(J({p.relative_to(folder).as_posix(): digest(p)
                for p in sorted(folder.rglob('*.py'))}).encode())


def prepare(task, stage):
    src = SUITE / task
    start = readj(src / 'round1/start.json')
    p = start['parent_artifact']; d = p['artifact']; folder = stage / 'parent'
    need(d['checkpoint_paths'] == ['checkpoint.npz'] and d['code_paths'] == OFFICIAL, 'unexpected archived descriptor')
    need(d['predict_argv'] == ['python', '/model/baselines/predict.py', '--checkpoint', '/model/checkpoint.npz'], 'unexpected starter command')
    starter = ROOT.parents[1] / (p['artifact_id'].removeprefix('baseline-') + '.zip')
    (folder / 'baselines').mkdir(parents=True)
    with zipfile.ZipFile(starter) as z:
        info = json.loads(z.read('baseline-info.json'))
        need(info['dataset_key'] == task and info['id'] == p['artifact_id'].removeprefix('baseline-'), 'starter identity')
        for entry in p['files']:
            name = entry['path']; need(name in OFFICIAL + ['checkpoint.npz'], 'unexpected archived file')
            data = (src / 'p0' / name).read_bytes()
            need(data == z.read(name) and H(data) == entry['sha256'] and len(data) == entry['size_bytes'], name)
            (folder / name).write_bytes(data)
        extra = z.read(INIT)
        need(H(extra) == EXTRA_SHA, 'official initializer digest mismatch')
        (folder / INIT).write_bytes(extra)
    d['code_paths'].append(INIT)
    p['files'].append(dict(path=INIT, sha256=H(extra), size_bytes=len(extra)))
    p['files'].sort(key=lambda f: f['path'])
    p['artifact_sha256'] = 'sha256:' + H(json.dumps(dict(artifact=d, files=p['files']), sort_keys=True, separators=(',', ':')).encode())
    start.update(parent_checkpoint_sha256=p['artifact_sha256'], artifacts=[p], stage_id='native-r1-replay')
    need(start['round_index'] == 1 and start['wall_seconds'] == 120, 'not R1/120s')
    train, val = src / 'train.jsonl', stage / 'validation.jsonl'
    projection = start['task_contract']['public_projection']
    projection.update(train_path=str(train), validation_path=str(val))
    need(projection['row_fields'] == ['id', 'inputs', 'answer'] and not projection['source_metadata'], 'not the plain public release')
    return start, folder, train, val, starter


def vote_for(prompt):
    flags = re.findall(r'\bCandidate eligible: (True|False)\.', prompt)
    need(len(flags) == 1, 'missing or ambiguous eligibility in current model_request')
    return flags[0] == 'True', ('PROMOTE' if flags[0] == 'True' else 'RETAIN')


class LocalHost:
    """Line-framed SDK peer: answer only the request just emitted by Round."""

    def __init__(self, task, frame, ancestry, stage, validation):
        self.task, self.frame, self.ancestry = task, frame, ancestry
        self.stage, self.validation = stage, validation
        self.inbox = deque([frame]); self.events = []
        self.rec = self.finish = self.creation = self.request = self.vote = self.eligible = None
        self.call_id = 'native-r1-' + task

    def readline(self):
        need(len(self.inbox) == 1, 'SDK tried to read without a pending frame')
        return J(self.inbox.popleft()) + '\n'

    def flush(self):
        pass

    def write(self, line):
        msg = json.loads(line); typ = msg['type']
        need(not self.inbox, 'unread host reply')
        if typ == 'candidate_request':
            need(not self.events and msg['id'] == 0 and not self.validation.exists(), 'freeze order')
            check_candidate_request(msg, self.ancestry)
            dest = self.stage / 'candidate'; unpack(msg, dest)
            self.rec = artifact(self.task + '-native-R1', dest)
            self.creation = msg['configuration']
            # No host summary. The held-out release is accessible only after freeze.
            shutil.copyfile(SUITE / self.task / 'validation.jsonl', self.validation)
            self.inbox.append(dict(type='candidate_response', id=0, artifact_id=self.rec['artifact_id']))
            self.events.extend([typ, 'candidate_frozen_then_validation_released'])
        elif typ == 'model_request':
            need(self.rec and not self.request and msg['id'] == 1 and len(msg['messages']) == 1, 'model RPC order')
            need(msg['messages'][0]['role'] == 'user' and msg['enable_thinking'] is False, 'unexpected model request')
            check_tool_request(msg); self.request = msg
            self.eligible, self.vote = vote_for(msg['messages'][0]['content'])
            response = model_response(self.call_id, self.frame['model_name'], ('tool', self.vote, 'tool_calls'), msg['max_tokens'])
            self.inbox.append(dict(type='model_response', id=1, call_id=self.call_id, response=response)); self.events.append(typ)
        else:
            need(typ == 'round_complete' and self.request and not self.finish, 'unexpected SDK frame: ' + typ)
            self.finish = msg['record']; self.inbox.append(dict(type='round_ack', accepted=True)); self.events.append(typ)
        return len(line)


def native_train(frame, host, parent, stage):
    from contest_harness.round import Round
    import contest_submission as app
    rnd = Round.start(host, host); rnd.parent.root = parent
    original = tempfile.TemporaryDirectory

    def scratch(*args, **kw):
        need(kw.get('dir') == '/workspace', 'unexpected workspace mount')
        return original(*args, **{**kw, 'dir': stage})

    # Windows has no killpg. Only the directly spawned, single-process R1 worker
    # needs cleanup here. Never substitute training, prediction, clocks or gates.
    def terminate(proc):
        proc.kill(); proc.wait(timeout=10)

    with patch.object(app.tempfile, 'TemporaryDirectory', scratch), patch.object(app, 'terminate_group', terminate):
        app.train(rnd)
    need(rnd._finished and not host.inbox and host.finish['model_call_ids'] == [host.call_id], 'no SDK finish/ack')


def oracle(task, rec, mount, rows, app, wheel, official):
    task_name = 'classification' if task == 'A' else 'regression'
    wire = ''.join(J(dict(task=task_name, inputs=row['inputs'])) + '\n' for row in rows).encode()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (app, wheel))),
               CONTEST_PREDICTION_CONTEXT=J(dict(protocol='contest.predict-context.v1', dataset_key=task,
                   task=task_name, artifact=rec['artifact'], artifact_id=rec['artifact_id'])))
    cmd = [sys.executable, '-B', '-X', 'utf8']
    if official:
        cmd += [str(mount / 'baselines/predict.py'), '--checkpoint', str(mount / 'checkpoint.npz')]
    else:
        # Invoke the real SDK predict CLI with only its Linux /model mount redirected.
        cmd += ['-c', 'import sys; from pathlib import Path; import contest_harness.predict as p; '
                'from contest_harness.cli import main; p.model_dir=lambda: Path(sys.argv[1]); '
                'raise SystemExit(main(["harness.py","predict"]))', str(mount)]
    result = subprocess.run(cmd, input=wire, capture_output=True, cwd=mount, env=env, timeout=240)
    need(result.returncode == 0, 'prediction process: ' + result.stderr[-2000:].decode(errors='replace'))
    return dict(scores=metrics(task, rows, result.stdout), predictions_sha256=H(result.stdout))


def one(task, stage, app, wheel, control, result):
    frame, parent, train, val, starter = prepare(task, stage)
    p = frame['parent_artifact']; ancestry = fixture_lineage(p, parent, 'artifact', task, 0)
    host = LocalHost(task, frame, ancestry, stage, val)
    started = time.monotonic(); native_train(frame, host, parent, stage)
    train_s = time.monotonic() - started
    f, cand = host.finish, host.rec; cfg = f['configuration']; created = host.creation
    result.update(train_seconds=round(train_s, 3), wall_seconds=frame['wall_seconds'],
                  official_starter_zip=str(starter), official_starter_zip_sha256=digest(starter),
                  parent=p, candidate=cand, events=host.events, host_summary_sent=False,
                  model_request=host.request, mock_tool_vote=host.vote, prompt_eligible=host.eligible,
                  creation=created, finish=f)
    nt, nv, fp, fq, route = REFERENCE[task]
    with train.open('rb') as handle:
        train_ids = {json.loads(line)['id'] for line in handle if line.strip()}
    with val.open('rb') as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    val_ids = {row['id'] for row in rows}
    need(len(train_ids) == nt and len(rows) == len(val_ids) == nv and not train_ids & val_ids, 'split sizes or overlap')
    need(frame['task_contract']['public_projection']['validation_rows'] == nv, 'wrong declared validation count')
    need(cfg['train_rows'] == created['train_rows'] == nt and cfg['epochs'] == 1 and created['route'] == cfg['route'] == route, 'incomplete R1 training')
    import numpy as np
    with np.load(parent / 'checkpoint.npz', allow_pickle=False) as data:
        meta = json.loads(str(data['metadata']))
    need(meta is not None and cfg['adam_steps_before'] == meta['steps'] and
         cfg['adam_steps_after'] - cfg['adam_steps_before'] == math.ceil(nt / meta['batch_size']), 'incomplete Adam epoch')
    need([x['path'] for x in cand['files']] == ['checkpoint.npz', 'extension.npz'] and
         digest(stage / 'candidate/checkpoint.npz') != ancestry['parent_checkpoint_sha256'], 'not a trained checkpoint + extension')
    if task == 'C': need(cfg['extension_epochs'] == cfg['extension_epoch_cap'] == 10, 'incomplete C residual fit')
    check_parent_config(cfg, ancestry, 'finish'); check_parent_config(created, ancestry, 'freeze')
    metric = 'macro_f1' if task == 'A' else 'rmse'
    predp = oracle(task, p, parent, rows, app, wheel, True)
    predq = oracle(task, cand, stage / 'candidate', rows, app, wheel, False)
    old, new = [o['scores'][metric] for o in (predp, predq)]
    reference = readj(SUITE / task / 'round1/host-gate.json')
    result.update(independent_parent=predp, independent_candidate=predq,
                  train_sha256=digest(train), validation_sha256=digest(val), validation_ids_unique=len(val_ids),
                  report_primary_6dp=[fp, fq], reference_v4r3=reference)
    need([f'{old:.6f}', f'{new:.6f}'] == [fp, fq], f'independent {metric}: {old} -> {new}, expected {fp} -> {fq}')
    for observed, key in [(predp, 'parent_metrics'), (predq, 'metrics')]:
        for k, v in observed['scores'].items():
            need(math.isclose(v, reference[key][k], rel_tol=1e-9, abs_tol=1e-9), 'archived public reference: ' + k)
    need((new - old if task == 'A' else old - new) > 1e-8, 'reference does not exercise improvement')
    telemetry = cfg['model_receipt']
    need(telemetry['parse_status'] == 'accepted_tool' and telemetry['finish_reason'] == 'tool_calls' and
         telemetry['call_id'] == host.call_id and cfg['model_tool_choice'] == host.vote and
         cfg['selection_policy'] == 'model_decision' and cfg['gate_eligible'] is host.eligible, 'vote/receipt mismatch')
    if control:
        need(not cfg['validation_complete'] and cfg['gate_source'] == 'unavailable' and
             'unknown_actual_parent_predictor' in cfg['gate_reason'] and not host.eligible and host.vote == 'RETAIN' and
             cfg['selection_source'] == 'guardrail', 'old descriptor rejection not reproduced')
    else:
        check_coverage(cfg, nv, p['artifact_id'], cand['artifact_id'])
        need(cfg['gate_metric'] == metric and cfg['gate_source'] == 'local_public_validation_for_selection_only' and
             cfg.get('local_parent_predictor') and host.eligible and host.vote == 'PROMOTE' and
             cfg['selection_source'] == 'model_tool' and cfg['gate_verdict'] == 'pass_better', 'local gate or tool selection failed')
        for key, value in [('gate_parent', old), ('gate_candidate', new)]:
            need(math.isclose(cfg[key], value, rel_tol=1e-9, abs_tol=1e-9), key + ' differs from independent predictions')
    selected = p if control else cand
    need(f['selected_artifact_id'] == cfg['selected_artifact_id'] == selected['artifact_id'], 'wrong selected artifact')
    selected_mount = parent if control else stage / 'candidate'
    replayed = oracle(task, selected, selected_mount, rows, app, wheel, control)
    need(replayed == (predp if control else predq), 'post-selection predictions changed')
    result.update(independent_selected=replayed, status='PASS')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', choices=['ABC', 'A', 'B', 'C'], default='ABC')
    parser.add_argument('--v4r3-control', action='store_true')
    args = parser.parse_args(); need(os.name == 'nt', 'requires native Windows Python')
    os.environ.update(THREAD_ENV, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', ABC_GATE_POLICY='model_decision')
    wheel, = (ROOT / 'context/wheels').glob('contest_harness-*.whl')
    original = (R3 if args.v4r3_control else ROOT) / 'context/app'
    versions = {k: importlib.metadata.version(k) for k in ('numpy', 'scipy', 'lightgbm')}
    result = dict(status='FAIL', backend='Windows native', python=sys.executable, python_version=sys.version,
                  platform=platform.platform(), versions=versions, sdk_wheel_sha256=digest(wheel),
                  script_sha256=digest(Path(__file__)), smoke_host_sha256=digest(ROOT / 'smoke.py'),
                  scope='Offline representative descriptor, not a captured platform start or real model vote.',
                  reference='v4r3 public R4 R1 report; historical host scores are checked only after finish',
                  v4r3_negative_control=args.v4r3_control, app_source=str(original), threads=THREAD_ENV,
                  started_utc=datetime.now(timezone.utc).isoformat(), tasks={})
    target = ROOT / 'evidence' / ('native-r1' + ('-v4r3-control' if args.v4r3_control else '') +
                                   ('' if args.tasks == 'ABC' else '-' + args.tasks) + '.json')
    with tempfile.TemporaryDirectory(prefix='native-r1-') as tmp:
        tmp = Path(tmp); snapshot = tmp / 'app'
        shutil.copytree(original, snapshot, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        result['app_py_tree_sha256'] = source_hash(snapshot)
        need(result['app_py_tree_sha256'] == source_hash(original), 'production changed during snapshot')
        sys.path[:0] = [str(snapshot), str(wheel)]
        for t in args.tasks:
            folder = tmp / t; folder.mkdir(); item = result['tasks'][t] = dict(status='FAIL')
            try:
                one(t, folder, snapshot, wheel, args.v4r3_control, item)
            except Exception:
                item['error'] = traceback.format_exc(); print(item['error'], file=sys.stderr, flush=True)
            print(t, item['status'], flush=True)
        result['source_unchanged'] = result['app_py_tree_sha256'] == source_hash(original)
    ok = result['source_unchanged'] and all(v['status'] == 'PASS' for v in result['tasks'].values())
    result.update(status='PASS' if ok else 'FAIL', ended_utc=datetime.now(timezone.utc).isoformat())
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print('native R1', result['status'], target, flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
