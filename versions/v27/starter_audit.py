"""Offline starter audit. Writes only evidence/starter-packages.json."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import zipfile

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REPORT = ROOT / 'work/trial_20261118/run_report_pretty.json'
DIAG = ROOT / 'results/ABC-devkit-v4-trial-20261129-224748/逐轮诊断.md'
OUT = HERE / 'evidence/starter-packages.json'
PACKS = dict(A='cpu-a-guide-20261110-v1.zip', B='cpu-b-rul-20261110-v1.zip', C='cpu-c-guide-20261110-v1.zip')
VERSIONS = ('v4r3', 'v4r4')
ARGV = ['python', '/model/baselines/predict.py', '--checkpoint', '/model/checkpoint.npz']


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def public_score(k, manifest, checkpoint, val_sha):
    # Only read existing mirrors, after binding imported source and model inputs to ZIP bytes.
    source = ROOT / 'data/official/A'
    for name in ('baselines/__init__.py', 'baselines/data.py', 'baselines/model.py'):
        require(sha((source / name).read_bytes()) == manifest[name], name)
    directory = ROOT / 'data/official' / k
    cp, val = directory / 'checkpoint.npz', directory / 'public/validation.jsonl'
    require(sha(cp.read_bytes()) == checkpoint and sha(val.read_bytes()) == val_sha, 'mirror: ' + k)
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from baselines.data import read_dataset
    from baselines.model import Model
    import numpy as np
    model = Model.load(cp)
    classes = model.meta['classes']
    data = read_dataset(val, model.meta['task'], classes, model.meta['paths'])
    y, pred = data['y'], model.predict(data['x'])
    if k == 'A':
        size = len(classes)
        counts = np.bincount(y * size + pred.argmax(axis=1), minlength=size**2).reshape(size, size)
        denom = counts.sum(0) + counts.sum(1)
        score = np.divide(2 * counts.diagonal(), denom, out=np.zeros(size), where=denom != 0).mean()
    else:
        score = np.sqrt(np.mean((y - pred)**2))
    return len(y), float(score)


def real_first_rounds():
    data = json.loads(REPORT.read_bytes())
    require(data['run']['status'] == 'completed' and data['run']['mode'] == 'trial', 'report status')
    rounds = {ds['key']: next(r for r in ds['rounds'] if r['round_index'] == 1)
              for ds in data['report']['workspace_report']['datasets']}
    require(rounds.keys() == PACKS.keys(), 'report datasets')
    # The Nov 29 transcription separates parent (left) and candidate (right).
    row, = (s for s in DIAG.read_text(encoding='utf-8-sig').splitlines() if s.startswith('| 1 |'))
    by_task = {}
    for k, cell in zip(PACKS, row.strip('|').split('|')[1:], strict=True):
        match = re.fullmatch(r'\s*(\d+\.\d{6})\s*→\s*\d+\.\d{6}\s*', cell)
        require(match is not None, 'unexpected transcription: ' + k)
        r, metric = rounds[k], 'macro_f1' if k == 'A' else 'rmse'
        kept = r['parent_artifact_id'] == r['selected_artifact_id']
        gate = re.search(r'\bparent ' + metric + r'=(\d+\.\d{6})', r['configuration']['gate_detail'])
        require(gate is not None, 'missing parent field: ' + k)
        by_task[k] = dict(parent_id=r['parent_artifact_id'], selected_id=r['selected_artifact_id'],
                          selected_metric_if_parent=r['validation_metrics'][metric] if kept else None,
                          harness_gate_parent_6dp=gate[1], nov29_transcribed_parent_6dp=match[1])
    return data['run']['id'], by_task


def package(k, ref):
    p = ROOT / PACKS[k]
    with zipfile.ZipFile(p) as z:
        info = json.loads(z.read('baseline-info.json'))
        train = json.loads(z.read('training.json'))
        names = sorted(f.filename for f in z.infolist() if not f.is_dir() and f.filename.startswith('baselines/'))
        require(names and len(names) == len(set(names)), 'empty or duplicate code members')
        files = {n: sha(z.read(n)) for n in names}
        cp, val = sha(z.read('checkpoint.npz')), sha(z.read('public/validation.jsonl'))
    n, score = public_score(k, files, cp, val)
    metric = 'macro_f1' if k == 'A' else 'rmse'
    checks = dict(dataset=info['dataset_key'] == k, historical_id=ref['parent_id'] == 'baseline-' + info['id'],
                  checkpoint=info['checkpoint_sha256'] == train['checkpoint_sha256'] == 'sha256:' + cp,
                  training_sources=all(files['baselines/' + name] == v.removeprefix('sha256:')
                                       for name, v in train['source_sha256'].items()),
                  validation_inputs=n == train['validation_rows'] and train['validation_sha256'] == 'sha256:' + val,
                  package_score=math.isclose(score, train['validation_after'][metric], abs_tol=1e-9, rel_tol=0),
                  historical_score=format(score, '.6f') == ref['harness_gate_parent_6dp'] == ref['nov29_transcribed_parent_6dp'])
    if ref['selected_metric_if_parent'] is not None:
        checks['selected_parent_score'] = math.isclose(score, ref['selected_metric_if_parent'], abs_tol=1e-9, rel_tol=0)
    desc = dict(checkpoint_paths=['checkpoint.npz'], code_paths=names, predict_argv=ARGV)
    fixture = dict(artifact_id=ref['parent_id'], descriptor=desc, checkpoint_sha256=cp, code_sha256_by_path=files)
    return fixture, dict(zip=p.name, zip_sha256=sha(p.read_bytes()), historical=ref,
                         metric=metric, validation_rows=n, public_validation_sha256=val,
                         recomputed_public_score=score, package_validation_after=train['validation_after'][metric],
                         descriptor_sha256=sha(canonical(desc)), fixture=fixture, checks=checks)


def worker(version):
    app = HERE.parent / f'abc-devkit-{version}-20261130/context/app'
    wheel, = (app.parent / 'wheels').glob('contest_harness-*.whl')
    sys.path[:0] = [str(app), str(wheel)]
    import contest_submission as impl
    require(Path(impl.__file__).resolve() == app / 'contest_submission.py', 'wrong implementation')
    sources = {'contest_submission.py': sha((app / 'contest_submission.py').read_bytes())}
    if version == 'v4r4':
        import parent_identity as identity
        require(Path(identity.__file__).resolve() == app / 'parent_identity.py', 'wrong identity module')
        sources['parent_identity.py'] = sha((app / 'parent_identity.py').read_bytes())
    wire = sys.stdin.buffer.read()
    results = {}
    for k, f in json.loads(wire).items():
        desc, files = f['descriptor'], f['code_sha256_by_path']
        trace = {}
        with zipfile.ZipFile(ROOT / PACKS[k]) as z:
            code = sorted(x.filename for x in z.infolist() if not x.is_dir() and x.filename.startswith('baselines/'))
            require(code == desc['code_paths'] and set(code) == set(files), 'not the full declaration')
            require(all(sha(z.read(n)) == files[n] for n in code), 'fixture bytes changed')
            digest = impl.sha(zipfile.Path(z, 'checkpoint.npz'))
            require(digest == f['checkpoint_sha256'], 'checkpoint changed')
            parent = SimpleNamespace(artifact_id=f['artifact_id'], descriptor=desc, path=lambda n: zipfile.Path(z, n))
            args = (parent, k, digest, False)
            kind = impl.parent_predictor_kind(*args, trace) if version == 'v4r4' else impl.parent_predictor_kind(*args)
        results[k] = dict(kind=kind, trace=trace, descriptor_sha256=sha(canonical(desc)))
        if version == 'v4r4':
            pins = identity.FILES | (identity.B_OVERRIDES if k == 'B' else {})
            results[k].update(unlisted_files=sorted(files.keys() - pins.keys()),
                              mismatched_pins=sorted(n for n in files.keys() & pins.keys() if files[n] != pins[n]))
    print(json.dumps(dict(pid=os.getpid(), input_sha256=sha(wire), source_sha256=sources, results=results)))


def main():
    run_id, refs = real_first_rounds()
    fixtures, packages = {}, {}
    for k in PACKS:
        fixtures[k], packages[k] = package(k, refs[k])
    wire = canonical(fixtures)
    workers = {}
    for v in VERSIONS:
        cmd = [sys.executable, '-I', '-B', str(Path(__file__).resolve()), '--worker', v]
        workers[v] = json.loads(subprocess.run(cmd, input=wire, stdout=subprocess.PIPE, timeout=90, check=True).stdout)
        require(workers[v]['input_sha256'] == sha(wire), 'worker input mismatch')
    verdicts = {}
    for k in PACKS:
        old, new = [workers[v]['results'][k] for v in VERSIONS]
        require(old['descriptor_sha256'] == new['descriptor_sha256'] == packages[k]['descriptor_sha256'], 'descriptor mismatch')
        verdicts[k] = all(packages[k]['checks'].values()) and old['kind'] is None and new['kind'] == 'verified_r4_official_starter'
    a, b = (fixtures[k]['code_sha256_by_path'] for k in 'AB')
    result = dict(schema='starter-package-audit.v1', passed=all(verdicts.values()), passed_by_dataset=verdicts,
                  scope='Real historical IDs and public metrics. Descriptors and argv are synthetic, not live receipts. No training.',
                  historical_sources=[dict(path=str(REPORT.relative_to(ROOT)), sha256=sha(REPORT.read_bytes()), run_id=run_id),
                                      dict(path=str(DIAG.relative_to(ROOT)), sha256=sha(DIAG.read_bytes()), source='Nov 29 trial report transcription')],
                  b_vs_a=dict(changed=sorted(n for n in a.keys() & b.keys() if a[n] != b[n]), added=sorted(b.keys() - a.keys())),
                  packages=packages, workers=workers)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(verdicts))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--worker' and sys.argv[2] in VERSIONS:
        worker(sys.argv[2])
    elif len(sys.argv) == 1:
        raise SystemExit(main())
    else:
        raise SystemExit('usage: starter_audit.py')
