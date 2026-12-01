"""ABC v4 methods wired to the official contest_harness 1.0.2 contract."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

import numpy as np
from contest_harness.errors import HarnessError

APP = Path(__file__).resolve().parent
PLUGINS = APP / 'methods/plugins'
sys.path.insert(0, str(APP / 'official/A'))  # identical model/data modules in the three R4 starters
from baselines.data import flatten, read_dataset
from baselines.model import Model

TASKS = ('classification', 'regression')
FORMATS = {
    'abc.gas-pair.v1': ('A', 'A/plugin.py'),
    'abc.b.rul-interval.v1': ('B', 'B/interval/plugin.py'),
    'bearing-mode-residual-v1': ('B', 'B/plugin.py'),
    'abc.c.four-branch.v1': ('C', 'C/ensemble/plugin.py'),
    'abc.c.regime_residual.v1': ('C', 'C/plugin.py'),
}
A_EXT, B_INTERVAL, B_POOLED, C_ENSEMBLE, C_FRAME = FORMATS
PREDICT = ['python', '/app/harness.py', 'predict']


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def file_under(base, name):
    if not isinstance(name, str) or '\\' in name or any(x in ('', '.', '..') for x in name.split('/')):
        raise ValueError('Invalid artifact path')
    base = base.resolve(strict=True)
    candidate = base / name
    p = candidate.resolve(strict=True)
    if not p.is_relative_to(base) or candidate.is_symlink() or not p.is_file():
        raise ValueError('Artifact path is not a mounted regular file')
    return p


def artifact_names(paths):
    checkpoints = [p for p in paths if Path(p).name == 'checkpoint.npz']
    extensions = [p for p in paths if Path(p).name == 'extension.npz']
    if len(checkpoints) != 1 or len(extensions) > 1:
        raise ValueError('Expected an official-format checkpoint and at most one extension')
    return checkpoints[0], extensions[0] if extensions else None


def format_of(ext, task):
    if ext is None:
        return None
    with ZipFile(ext) as z:
        entries = z.infolist()
        if sum(e.file_size for e in entries) > 64 * 1024**2 or len(entries) > 2048:
            raise ValueError('Oversized extension')
    with np.load(ext, allow_pickle=False) as a:
        keys = [k for k in ('format', 'version') if k in a.files]
        if len(keys) != 1 or a[keys[0]].ndim != 0:
            raise ValueError('Invalid extension version')
        f = str(a[keys[0]])
        if f not in FORMATS or FORMATS[f][0] != task:
            raise ValueError('Unsupported extension for this task')
        return f


def command(fmt, mode, checkpoint):
    dataset, rel = FORMATS[fmt]
    args = [sys.executable, '-B', str(PLUGINS / rel), mode, '--official', str(APP / 'official' / dataset),
            '--checkpoint', str(checkpoint)]
    if fmt == B_INTERVAL:
        args += ['--runtime-b', str(PLUGINS / 'B')]
    return args


def terminate_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run_fit(args, timeout):
    with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          start_new_session=True) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except BaseException:
            terminate_group(proc)
            raise
        if proc.returncode:
            # Do not send subprocess logs or row contents to the model gateway.
            print(err.decode('utf-8', errors='replace')[-3500:], file=sys.stderr)
            raise ValueError('Plugin fit failed')
        return json.loads(out.splitlines()[-1])


def serve_local(model, inputs):
    paths, values = flatten(inputs)
    if paths != model.meta['paths']:
        raise ValueError('Request feature schema differs from checkpoint')
    p = model.predict(np.asarray([values]))[0]
    if model.meta['task'] == 'regression':
        return {'value': float(p)}
    scores = [float(v) for v in p]
    best = max(range(len(scores)), key=scores.__getitem__)
    if scores.count(scores[best]) > 1:
        scores[best] = math.nextafter(scores[best], 1.0)
    return [{'label': k, 'score': v} for k, v in zip(model.meta['classes'], scores, strict=True)]


def by_extension(fmt, cp, ext):
    return subprocess.Popen(command(fmt, 'predict', cp) + ['--extension', str(ext)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, start_new_session=True)


def ask_player(proc, inputs):
    proc.stdin.write((json.dumps({'inputs': inputs}, allow_nan=False, separators=(',', ':')) + '\n').encode())
    proc.stdin.flush()
    raw = proc.stdout.readline()
    if not raw:
        raise ValueError('The extension did not return a prediction')
    return json.loads(raw)['outputs']


def fix_tie(pred):
    if not isinstance(pred, list):
        return pred
    scores = [x['score'] for x in pred]
    best = max(range(len(scores)), key=scores.__getitem__)
    if scores.count(scores[best]) > 1:
        pred[best]['score'] = math.nextafter(scores[best], 1.0)
    return pred


@contextmanager
def predictor(cp, ext, model):
    if ext is None:
        yield lambda inputs: serve_local(model, inputs)
        return
    proc = by_extension(format_of(ext, model.meta['profile']), cp, ext)
    try:
        yield lambda inputs: fix_tie(ask_player(proc, inputs))
    finally:
        if proc.stdin:
            proc.stdin.close()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            terminate_group(proc)
        if proc.stdout:
            proc.stdout.close()


@lru_cache(maxsize=1)
def reader(cp, ext):
    model = Model.load(cp)
    worker = by_extension(format_of(ext, model.meta['profile']), cp, ext) if ext else None
    return model, worker


# The SDK invokes predict per sample in a single process. Closing stdin on normal
# process exit also terminates the streaming worker; there is no sample history.
def predict(sample, model_dir):
    if sample.context is not None:
        cp_name, ex_name = artifact_names(sample.context['artifact']['checkpoint_paths'])
    else:
        cp_name = 'checkpoint.npz'
        ex_name = 'extension.npz' if (model_dir / 'extension.npz').exists() else None
    cp = file_under(model_dir, cp_name)
    ext = file_under(model_dir, ex_name) if ex_name else None
    model, worker = reader(cp, ext)
    if model.meta['task'] != sample.task or sample.dataset_key not in (None, model.meta['profile']):
        raise ValueError('Selected checkpoint is not for this prediction task')
    return fix_tie(ask_player(worker, sample.inputs)) if worker else serve_local(model, sample.inputs)


def project(rnd, dest):
    projection = rnd.task.get('public_projection') or {}
    declared = projection.get('row_fields') or []
    metadata = projection.get('source_metadata') is True or 'meta' in declared
    task = rnd.dataset_key
    names = {'A': (), 'B': ('bearing', 'snapshot'), 'C': ('source_subset', 'unit', 'cycle')}[task]
    ids, labels, groups = set(), Counter(), defaultdict(list)
    c_seen, c_tail, c_dupe = set(), set(), False
    c_meta_count = 0
    with dest.open('x', encoding='utf-8') as f:
        for row in rnd.data.training_rows():
            item = {k: row[k] for k in ('id', 'inputs', 'answer')}
            if item['id'] in ids:
                raise ValueError('Duplicate training ID')
            ids.add(item['id'])
            if task == 'A':
                labels[item['answer']] += 1
            m = row.get('meta')
            if metadata and names and isinstance(m, dict):
                item['meta'] = {k: m[k] for k in names if k in m}
                if task == 'B' and isinstance(m.get('bearing'), str) and m['bearing']:
                    groups[m['bearing']].append((m.get('snapshot'), item['answer']))
                if task == 'C' and isinstance(m.get('source_subset'), str) and m['source_subset'] and type(m.get('unit')) is int and type(m.get('cycle')) is int:
                    g = (m['source_subset'], m['unit'])
                    ident = (*g, m['cycle'])
                    c_dupe = c_dupe or ident in c_seen
                    c_seen.add(ident)
                    groups[g] = None
                    c_meta_count += 1
                    if type(item['answer']) in (float, int) and item['answer'] < 25:
                        c_tail.add(g)
            f.write(json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
    complete = 0
    if task == 'B':
        for group in groups.values():
            n = len(group)
            if all(type(i) is int and i > 0 and y == n - i for i, y in group) and len({i for i, _ in group}) == n:
                complete += 1
    return ids, labels, complete, (bool(ids) and c_meta_count == len(ids) and not c_dupe), (len(groups) >= 5 and c_tail == set(groups))


def initial_choice(task, labels, complete, c_meta, c_terminal, seconds):
    if task == 'A':
        if (labels['Ethanol'] and labels['Acetaldehyde']) or (labels['Acetone'] and labels['Toluene']):
            return A_EXT, 'authorized class-pair support'
        return None, 'insufficient supported class pairs'
    if task == 'B':
        return ((B_INTERVAL, 'at least six authorized complete bearing trajectories') if complete >= 6 else
                (B_POOLED, 'no six complete authorized bearing trajectories; use current-frame residual'))
    return ((C_ENSEMBLE, 'authorized complete engine history and sufficient round budget')
            if c_meta and c_terminal and seconds >= 460 else
            (C_FRAME, 'complete engine history or cold-fit budget unavailable; use current-frame residual'))


def advanced_fit(fmt, stage, cp, extension, source, budget):
    target = stage / ('temp-extension.npz' if fmt in (C_FRAME, C_ENSEMBLE) else 'plugin-out')
    args = command(fmt, 'train', cp) + ['--train', str(source), '--output', str(target)]
    if fmt == C_ENSEMBLE:
        args += ['--jobs', '2']
    if extension:
        args += ['--resume-extension' if fmt in (C_FRAME, C_ENSEMBLE) else '--extension', str(extension)]
    rec = run_fit(args, budget)
    if rec.get('retained') is True:
        raise ValueError('Plugin elected not to fit a new extension')
    train_hash = rec.get('train_sha256', rec.get('training_sha256', ''))
    if train_hash.removeprefix('sha256:') != sha(source):
        raise ValueError('Fit training digest mismatch')
    out = target if target.is_file() else target / 'extension.npz'
    if rec.get('extension_sha256', '').removeprefix('sha256:') != sha(out):
        raise ValueError('Extension digest mismatch')
    return out


def primary(task, truth, pred, classes):
    if task == 'A':
        tc, pc = Counter(truth), Counter(pred)
        tp = Counter(y for y, p in zip(truth, pred, strict=True) if y == p)
        return math.fsum(2 * tp[k] / (tc[k] + pc[k]) if tc[k] + pc[k] else 0 for k in classes) / len(classes)
    return math.sqrt(math.fsum((p-y)**2 for p,y in zip(pred, truth, strict=True)) / len(truth))


def measure(rnd, parent, candidate, ids, deadline):
    model = Model.load(parent[0])
    cls = model.meta['classes']
    truth, old, new, seen = [], [], [], set()
    with predictor(*parent, model) as p, predictor(*candidate, Model.load(candidate[0])) as q:
        for row in rnd.data.validation_rows():
            if time.monotonic() >= deadline:
                return None
            if row['id'] in ids or row['id'] in seen:
                return None
            seen.add(row['id'])
            y = row['answer']
            values = (p(row['inputs']), q(row['inputs']))
            if rnd.dataset_key == 'A':
                if y not in cls:
                    return None
                a, b = (max(v, key=lambda k: k['score'])['label'] for v in values)
            else:
                if type(y) not in (int, float) or not math.isfinite(y) or y < 0:
                    return None
                a, b = (v['value'] for v in values)
            truth.append(y); old.append(a); new.append(b)
    if len(truth) < 24 or (rnd.dataset_key == 'A' and len(set(truth)) < 2):
        return None
    return (primary(rnd.dataset_key, truth, old, cls), primary(rnd.dataset_key, truth, new, cls))


def metric_pair(summary, metric):
    if not isinstance(summary, dict):
        return None
    items = [summary.get('parent_metrics'), summary.get('metrics')]
    vals = [part.get(metric) if isinstance(part, dict) else None for part in items]
    return tuple(vals) if all(type(x) in (int, float) and math.isfinite(x) and x >= 0 and (metric != 'macro_f1' or x <= 1) for x in vals) else None


def complete_round(rnd, candidate_id, pair, cfg, change, seed):
    key = 'macro_f1' if rnd.dataset_key == 'A' else 'rmse'
    advantage = ((pair[1]-pair[0]) if rnd.dataset_key == 'A' else (pair[0]-pair[1])) if pair is not None else None
    eligible = candidate_id is not None and advantage is not None and advantage > 1e-8
    context = (f'{key}: parent={pair[0]:.8g}, candidate={pair[1]:.8g}; validation source={cfg["gate_source"]}.'
               if pair is not None else 'No comparable validation pair is available.')
    prompt = (f'Round {rnd.round_index}, task {rnd.dataset_key}. Route: {cfg.get("route", "retain")}. '
              f'{context} Policy: promote only when the candidate improves {key}; otherwise retain the actual parent. '
              f'{"The candidate is eligible." if eligible else "The candidate is not eligible."} Answer exactly PROMOTE or RETAIN.')
    response = rnd.model([{'role': 'user', 'content': prompt}], max_tokens=min(32, rnd.max_output_tokens), temperature=0)
    decision = re.fullmatch(r'\s*(PROMOTE|RETAIN)\s*[.!。]?\s*', response.text or '', re.IGNORECASE)
    take = bool(eligible and decision and decision[1].upper() == 'PROMOTE')
    cfg = dict(cfg, gate_source=cfg.get('gate_source', 'unavailable'), gate_verdict='pass_better' if take else 'retain',
               model_choice=decision[1].upper() if decision else 'unrecognized')
    reason = ('Candidate improved on the comparable public metric and model recommended promotion.' if take else
              'Retained actual parent: absent comparable improvement, refused promotion, or unavailable fit.')
    rnd.finish(selected_artifact_id=candidate_id if take else rnd.parent.artifact_id,
               hypothesis='Round-local continuation may improve the frozen task metric without reusing unapproved data.',
               reason=reason, configuration=cfg, change_summary=change, seed=seed, history_ids=[],
               model_call_ids=list(rnd.call_ids))


def train(rnd):
    start = time.monotonic()
    wall = rnd.wall_seconds if type(rnd.wall_seconds) in (int, float) and rnd.wall_seconds > 0 else 120
    deadline = start + wall
    cfg = {'route': 'retain', 'gate_source': 'unavailable'}
    change = 'No new candidate; actual selected parent retained.'
    candidate_id = pair = None
    seed = 0
    task = rnd.dataset_key
    if task not in ('A','B','C') or rnd.task.get('task') != ('classification' if task == 'A' else 'regression'):
        raise ValueError('Unsupported task contract')
    cp_name, ext_name = artifact_names(rnd.parent.descriptor['checkpoint_paths'])
    cp = rnd.parent.path(cp_name)
    ext = rnd.parent.path(ext_name) if ext_name else None
    if sha(cp) != rnd.parent.checkpoint_sha256.removeprefix('sha256:'):
        raise ValueError('Primary checkpoint does not match the round parent digest')
    model = Model.load(cp)
    if model.meta['profile'] != task or model.meta['task'] != rnd.task['task']:
        raise ValueError('Checkpoint task mismatch')
    seed = int(model.meta['seed'])
    current = format_of(ext, task)
    # Only the documented workspace is used for round outputs. All scratch stays outside the image.
    with tempfile.TemporaryDirectory(prefix='abc-v4-', dir='/workspace') as temp:
        stage = Path(temp)
        src = stage / 'train.jsonl'
        try:
            ids, labels, complete, c_meta, c_terminal = project(rnd, src)
        except HarnessError as exc:
            if exc.code != 'DATA_FILE_MISSING':
                raise
            ids, labels, complete, c_meta, c_terminal = set(), Counter(), 0, False, False
        cfg.update(train_rows=len(ids), parent_checkpoint_sha256=sha(cp), parent_extension_sha256=sha(ext) if ext else None)
        if ids and deadline - time.monotonic() > 15:
            first = stage / 'next-checkpoint.npz'
            route, why = initial_choice(task, labels, complete, c_meta, c_terminal, deadline - time.monotonic())
            if ext is None:
                d = read_dataset(src, model.meta['task'], model.meta['classes'], model.meta['paths'])
                before = model.meta['steps']
                model.fit(d['x'], d['y'], 1)
                if model.meta['steps'] <= before:
                    raise ValueError('No optimizer continuation')
                model.save(first)
                cfg.update(adam_steps_before=before, adam_steps_after=model.meta['steps'], epochs=1)
            else:
                first = cp
                route, why = current, 'continue the actual selected extension with its bound checkpoint'
                if (route == B_INTERVAL and complete < 6) or (route == C_ENSEMBLE and not c_meta) or (route == A_EXT and not initial_choice(task, labels, complete, c_meta, c_terminal, 0)[0]):
                    route, why = None, 'current release lacks support to continue the selected extension safely'
            new_ext = None
            if route and deadline - time.monotonic() > 18:
                try:
                    new_ext = advanced_fit(route, stage, first, ext, src, max(1, deadline-time.monotonic()-(45 if route == C_ENSEMBLE else 14)))
                except (ValueError, subprocess.TimeoutExpired) as exc:
                    print(f'ABC {task} {route} fit unavailable: {type(exc).__name__}', file=sys.stderr)
                    if ext is None and route in (B_INTERVAL, C_ENSEMBLE) and deadline - time.monotonic() > 20:
                        fallback = B_POOLED if task == 'B' else C_FRAME
                        route, why = fallback, 'advanced fit unavailable; use current-frame residual'
                        # Both C training modes emit the same filename; use fresh scratch.
                        retry = stage / 'fallback'; retry.mkdir()
                        try:
                            new_ext = advanced_fit(route, retry, first, None, src, max(1, deadline-time.monotonic()-14))
                        except (ValueError, subprocess.TimeoutExpired) as fallback_error:
                            print(f'ABC {task} fallback fit unavailable: {type(fallback_error).__name__}', file=sys.stderr)
            if (ext is None or new_ext is not None) and deadline - time.monotonic() > 8:
                art = stage / 'candidate'; art.mkdir()
                out_cp = art / 'checkpoint.npz'; shutil.copyfile(first, out_cp)
                out_ext = art / 'extension.npz' if new_ext is not None else None
                if out_ext:
                    shutil.copyfile(new_ext, out_ext)
                cfg.update(route=route if out_ext else 'official-adam', route_reason=why, train_sha256=sha(src))
                change = ('Continuing actual parent extension.' if ext else 'Continued actual parent Adam for one epoch.')
                if out_ext:
                    change += ' Fitted round-local extension ' + route + '.'
                submitted = rnd.submit_candidate(art, hypothesis='Held-out performance may improve after round-local training.',
                    change_summary=change, configuration=cfg, seed=seed,
                    checkpoint_paths=['checkpoint.npz'] + (['extension.npz'] if out_ext else []), predict_argv=PREDICT)
                candidate_id = submitted['artifact_id']
                key = 'macro_f1' if task == 'A' else 'rmse'
                pair = metric_pair(submitted.get('summary'), key)
                if pair is not None:
                    cfg['gate_source'] = 'host_comparable_metrics'
                elif deadline - time.monotonic() > 12 and (ext is None or rnd.parent.descriptor.get('predict_argv') == PREDICT):
                    # No fitting or candidate writes occur after validation is first read.
                    try:
                        pair = measure(rnd, (cp, ext), (out_cp, out_ext), ids, deadline-8)
                    except (HarnessError, ValueError, BrokenPipeError) as exc:
                        print(f'ABC {task} comparison unavailable: {type(exc).__name__}', file=sys.stderr)
                    if pair is not None:
                        cfg['gate_source'] = 'local_public_validation_for_selection_only'
    complete_round(rnd, candidate_id, pair, cfg, change, seed)
