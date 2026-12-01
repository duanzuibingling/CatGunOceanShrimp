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
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from contest_harness.errors import HarnessError

APP = Path(__file__).resolve().parent
PLUGINS = APP / 'methods/plugins'
sys.path.insert(0, str(APP / 'official/A'))  # identical model/data modules in the three R4 starters
from baselines.data import flatten, read_dataset
from baselines.model import Model
import c_validation as cv
from methods.plugins.C import plugin as frame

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


# The SDK uses one immutable read-only model mount for the prediction process.
@lru_cache(maxsize=4)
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


def mounted_parent(parent):
    # The SDK verifies each declared file against its receipt. The host lineage
    # reference belongs to the round protocol, not necessarily to this one file.
    cp_name, ext_name = artifact_names(parent.descriptor['checkpoint_paths'])
    return parent.path(cp_name), parent.path(ext_name) if ext_name else None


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
    fmt = format_of(ext, model.meta['profile']) if ext else None
    if model.meta['profile'] == 'C' and fmt in (None, C_FRAME):
        calc = c_predictor(model, cp, ext, fmt)
        return model, lambda inputs: {'value': float(calc(np.asarray([cv.values(inputs)], dtype=np.float64))[0])}
    worker = by_extension(fmt, cp, ext) if ext else None
    return model, (lambda inputs: fix_tie(ask_player(worker, inputs))) if worker else (lambda inputs: serve_local(model, inputs))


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
    model, infer = reader(cp, ext)
    if model.meta['task'] != sample.task or sample.dataset_key not in (None, model.meta['profile']):
        raise ValueError('Selected checkpoint is not for this prediction task')
    return infer(sample.inputs)


def project(rnd, dest, *, c_batches=None, deadline=None):
    projection = rnd.task.get('public_projection') or {}
    declared = projection.get('row_fields') or []
    metadata = projection.get('source_metadata') is True or 'meta' in declared
    task = rnd.dataset_key
    names = {'A': (), 'B': ('bearing', 'snapshot'), 'C': ('source_subset', 'unit', 'cycle')}[task]
    ids, labels, groups = set(), Counter(), defaultdict(list)
    c_seen, c_tail, c_dupe = set(), set(), False
    c_meta_count = 0
    block = []
    with dest.open('x', encoding='utf-8') as f:
        for row in rnd.data.training_rows():
            if c_batches is not None:
                cv.check_time(deadline)
                if not isinstance(row.get('id'), str) or not row['id']:
                    raise ValueError('invalid_training_id')
                block.append([*cv.values(row['inputs']), cv.target(row)])
                if len(block) == 512:
                    if f.tell() > 128 * 1024**2:
                        raise ValueError('oversized_training_release')
                    c_batches.append(np.asarray(block, dtype=np.float64))
                    block.clear()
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
        if c_batches is not None:
            if f.tell() > 128 * 1024**2:
                raise ValueError('oversized_training_release')
            if block:
                c_batches.append(np.asarray(block, dtype=np.float64))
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


def validation_coverage(rnd, train_ids, deadline, cfg):
    projection = rnd.task.get('public_projection') or {}
    if 'validation_rows' in projection:
        n, source = projection['validation_rows'], 'task_contract'
    else:
        # SDK 1.0.2 guarantees a read-only release, not a declared count.
        # Count it separately after freeze; never infer coverage from a scored prefix.
        seen = set()
        for row in rnd.data.validation_rows():
            cv.check_time(deadline)
            k = row.get('id')
            if type(k) is not str or not k or k in seen or k in train_ids:
                raise ValueError('invalid_release_identity')
            seen.add(k)
        cv.check_time(deadline)
        n, source = len(seen), 'sdk_file_inventory'
    if type(n) is not int or n < 24:
        raise ValueError('invalid_validation_count')
    cfg.update(validation_rows_expected=n, validation_count_source=source)
    return n


def measure(rnd, parent, candidate, ids, deadline, trace):
    model = Model.load(parent[0])
    cls = model.meta['classes']
    truth, old, new, seen = [], [], [], set()
    with predictor(*parent, model) as p, predictor(*candidate, Model.load(candidate[0])) as q:
        for row in rnd.data.validation_rows():
            cv.check_time(deadline)
            if type(row.get('id')) is not str or not row['id'] or row['id'] in ids or row['id'] in seen:
                raise ValueError('invalid_validation_id')
            seen.add(row['id'])
            y = row['answer']
            values = (p(row['inputs']), q(row['inputs']))
            if rnd.dataset_key == 'A':
                if y not in cls:
                    raise ValueError('invalid_validation_class')
                for v in values:
                    if (not isinstance(v, list) or len(v) != len(cls) or {x['label'] for x in v} != set(cls)
                            or not all(type(x['score']) in (int,float) and 0 <= x['score'] <= 1 for x in v)):
                        raise ValueError('invalid_prediction')
                a, b = (max(v, key=lambda k: k['score'])['label'] for v in values)
            else:
                if type(y) not in (int, float) or not math.isfinite(y) or y < 0:
                    raise ValueError('invalid_or_missing_target')
                a, b = (v['value'] for v in values)
                if not all(type(v) in (int,float) and math.isfinite(v) and v >= 0 for v in (a,b)):
                    raise ValueError('invalid_prediction')
            truth.append(y); old.append(a); new.append(b)
            trace['validation_rows_scored'] = len(truth)
    cv.check_time(deadline)
    if len(truth) != trace['validation_rows_expected']:
        raise ValueError('validation_count_mismatch')
    if len(truth) < 24 or (rnd.dataset_key == 'A' and len(set(truth)) < 2):
        raise ValueError('insufficient_validation_coverage')
    return (primary(rnd.dataset_key, truth, old, cls), primary(rnd.dataset_key, truth, new, cls))


from summary_metrics import metric_pair, crosscheck_candidate


def c_predictor(model, cp, ext, fmt, deadline=None):
    if model.meta['paths'] != cv.PATHS or model.meta['profile'] != 'C' or model.meta['task'] != 'regression':
        raise ValueError('incompatible_c_checkpoint')
    if fmt is None and ext is None:
        return model.predict
    if fmt == C_FRAME:
        state = frame.load_extension(ext, sha(cp), model)
        return lambda x: frame.predict_values(model, state, x)
    if fmt == C_ENSEMBLE:
        from methods.plugins.C.ensemble.plugin import predict_member, read_members
        members = read_members(ext, sha(cp))
        def infer(x):
            # Float32 multi-stage heads: preserve the deployed one-row reduction order.
            result = []
            for i in range(len(x)):
                cv.check_time(deadline)
                result.append(np.mean([predict_member(x[i:i+1], model, s) for s in members], axis=0)[0])
            return np.asarray(result)
        return infer
    raise ValueError('unsupported_c_predictor')


def host_pair(submitted, parent_id, expected_n, metric):
    summary = submitted.get('summary')
    pair = metric_pair(summary, metric, parent_id=parent_id, candidate_id=submitted['artifact_id'])
    if pair is None:
        return None, 'no_comparable_host_' + metric
    if summary.get('parent_artifact_id') != parent_id or summary.get('artifact_id') != submitted['artifact_id']:
        return None, 'unbound_host_pair'
    parts = [summary['parent_metrics'], summary['metrics']]
    counts = [p.get('n') for p in parts]
    if type(expected_n) is not int or expected_n < 24 or not all(type(n) is int and n == expected_n for n in counts):
        return None, 'unmatched_host_coverage'
    return pair, 'paired_host_' + metric


def parent_predictor_kind(parent, task, digest, has_extension):
    desc = parent.descriptor
    paths = desc.get('checkpoint_paths')
    if not isinstance(paths, list) or len(paths) != (2 if has_extension else 1):
        return None
    # This is a provenance pin, not a model. The SDK verified the declared files;
    # digest was calculated on the mounted checkpoint that Model.load actually read.
    if desc.get('code_paths') == [] and desc.get('predict_argv') == PREDICT:
        return 'submission_predictor'
    starter = {'A':'fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757',
               'B':'c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4',
               'C':'98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e'}.get(task)
    pins = {'baselines/data.py':'6099e312829ac3aaf48209ec1f618532c4a8552fedf73f09cf31c8876261db65',
            'baselines/model.py':'325026d80747eb36f39c8df1be02b640ae21b3cd082827c66aacbdf273dd61c5',
            'baselines/predict.py':'80e6787cd862dfefd85cd6bfcd73b5577dd90e202dd3d5bb9f18a52761807452'}
    argv = desc.get('predict_argv')
    if (has_extension or paths != ['checkpoint.npz'] or digest != starter or not isinstance(argv, list)
        or len(argv) != 4 or argv[0] not in ('python','python3')
        or argv[1:] != ['/model/baselines/predict.py','--checkpoint','/model/checkpoint.npz']
        or set(desc.get('code_paths') or []) != set(pins)):
        return None
    if all(sha(parent.path(name)) == expected for name, expected in pins.items()):
        return 'verified_r4_official_starter'
    return None


@contextmanager
def c_phase(cfg, name):
    begin = time.monotonic()
    try:
        yield
    finally:
        cfg['timings_s'][name] = round(time.monotonic() - begin, 4)


def c_frame_fit(model, cp, ext, x, y, out, deadline, cfg):
    digest = sha(cp)
    state = frame.load_extension(ext, digest, model) if ext else frame.new_state(digest, model)
    before = int(state['steps'].sum())
    args = SimpleNamespace(epochs=10, batch_size=256, learning_rate=.002)
    last, longest, count = None, 0., 0
    begin = time.monotonic()
    try:
        for _ in frame.training_epochs(model, state, x, y, args, lambda: cv.check_time(deadline)):
            cv.check_time(deadline)
            last = {k: v.copy() for k, v in state.items()}
            count += 1
            now = time.monotonic()
            longest = max(longest, now - begin)
            if now + 2 * longest >= deadline:
                break
            begin = now
    except TimeoutError:
        if last is None:
            raise
    if last is None or int(last['steps'].sum()) <= before:
        raise ValueError('no_complete_residual_epoch')
    frame.save_new(last, out)
    cfg.update(extension_epochs=count, extension_epoch_cap=args.epochs, extension_steps_before=before,
               extension_steps_after=int(last['steps'].sum()))
    return out


def c_failure(exc):
    if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
        return 'deadline'
    if isinstance(exc, HarnessError):
        return exc.code
    # Only allow diagnostic codes, never row contents or host paths in receipts.
    return str(exc) if isinstance(exc, ValueError) and re.fullmatch('[a-z_]{1,64}', str(exc)) else type(exc).__name__


def train_c(rnd, stage, cp, ext, current, parent_model, start, wall, cfg):
    """One frozen candidate; no validation input is touched during training or fallback."""
    end = start + wall
    # Reserve slices before work starts, not fixed seconds subtracted from an exhausted fit.
    finish_reserve = min(60., max(8., wall / 8))
    gate_end = end - finish_reserve
    submit_by = gate_end - min(150., wall / 4)
    fit_end = submit_by - min(60., wall / 8)
    clock = time.monotonic
    seed = int(parent_model.meta['seed'])
    change = 'No new candidate; actual selected parent retained.'
    candidate_id = pair = None
    cfg.update(parent_artifact_id=rnd.parent.artifact_id, parent_route=current or 'official',
               intended_route=current or C_FRAME, actual_route='retain', fit_outcome='not_started',
               gate_reason='no_frozen_candidate', validation_complete=False, timings_s={}, fit_attempts=[], train_rows=0,
               budget_s=dict(wall=wall, fit_until=round(fit_end-start, 3), submit_by=round(submit_by-start, 3),
                             validation_until=round(gate_end-start, 3), finish_reserve=finish_reserve))
    phase = 'project'
    try:
        if parent_model.meta['paths'] != cv.PATHS:
            raise ValueError('incompatible_c_checkpoint')
        cfg.update(parent_checkpoint_sha256=sha(cp), parent_extension_sha256=sha(ext) if ext else None)
        src = stage / 'train.jsonl'
        with c_phase(cfg, phase):
            cv.check_time(fit_end)
            blocks = []
            ids, labels, complete, meta, terminal = project(rnd, src, c_batches=blocks, deadline=fit_end)
            if not ids:
                raise ValueError('empty_training_release')
            matrix = np.concatenate(blocks)
            del blocks
            x, y = matrix[:, :24], matrix[:, 24]
            cfg.update(train_rows=len(ids), train_sha256=sha(src))
        route, why = initial_choice('C', labels, complete, meta, terminal, end-clock())
        if ext:
            route, why = current, 'Continue the selected extension on its bound checkpoint.'
        cfg.update(intended_route=route, route_reason=why)
        if route == C_ENSEMBLE and (not meta or not terminal or fit_end-clock() < 300):
            if ext:
                raise ValueError('ensemble_continuation_unsupported_or_underbudget')
            route = C_FRAME
            cfg['fit_attempts'].append(dict(route=C_ENSEMBLE, outcome='skipped_budget_or_history'))

        phase = 'adam'
        art = stage / 'candidate'; art.mkdir()
        out_cp = art / 'checkpoint.npz'
        out_ext = None
        with c_phase(cfg, phase):
            cv.check_time(fit_end)
            before = parent_model.meta['steps']
            if ext:
                shutil.copyfile(cp, out_cp)
                model = parent_model  # Only the residual optimizer changes.
            else:
                model = Model.load(cp)  # Never train the instance used as the parent comparator.
                forward = model.forward
                def bounded_forward(batch):
                    cv.check_time(fit_end)
                    return forward(batch)
                model.forward = bounded_forward
                try:
                    model.fit(x, y, 1)
                finally:
                    del model.forward
                if model.meta['steps'] - before != math.ceil(len(y)/model.meta['batch_size']):
                    raise ValueError('incomplete_official_adam_epoch')
                model.save(out_cp)
            cfg.update(adam_steps_before=before, adam_steps_after=model.meta['steps'], epochs=int(ext is None))

        phase = 'extension_fit'
        routes = [route, C_FRAME] if route == C_ENSEMBLE and ext is None else [route]
        for attempt in routes:
            t = clock()
            # Keep half of the last minute for the cheap cold fallback.
            cutoff = fit_end - min(30., max(0., fit_end-t)/2) if len(routes) == 2 and attempt == C_ENSEMBLE else fit_end
            try:
                cv.check_time(cutoff)
                if attempt == C_FRAME:
                    new = c_frame_fit(model, out_cp, ext, x, y, stage/'frame.npz', cutoff, cfg)
                else:
                    new = advanced_fit(attempt, stage, out_cp, ext, src, cutoff-clock())
                # Same scratch filesystem. A failed write must not leave an undeclared partial file in art.
                out_ext = new.rename(art / 'extension.npz')
                cfg['fit_attempts'].append(dict(route=attempt, outcome='fitted', seconds=round(clock()-t, 4)))
                break
            except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
                cfg['fit_attempts'].append(dict(route=attempt, outcome=c_failure(exc), seconds=round(clock()-t, 4)))
                if ext:
                    cfg['timings_s'][phase] = round(clock()-t, 4)
                    raise  # Never silently discard or rebind the selected parent extension.
        cfg['timings_s'][phase] = round(sum(a.get('seconds', 0) for a in cfg['fit_attempts']), 4)
        actual = attempt if out_ext else 'official-adam'
        change = 'Continued the selected parent extension.' if ext else 'Continued the actual parent for one official Adam epoch.'
        if out_ext:
            change += ' Fitted round-local extension ' + actual + '.'
        cfg.update(route=actual, actual_route=actual, fit_outcome='fitted' if out_ext else 'adam_only_fallback')
        phase = 'submit'
        cv.check_time(submit_by)
        with c_phase(cfg, phase):
            submitted = rnd.submit_candidate(art, hypothesis='Round-local training may improve held-out RMSE.',
                change_summary=change, configuration=cfg, seed=seed,
                checkpoint_paths=['checkpoint.npz'] + (['extension.npz'] if out_ext else []), predict_argv=PREDICT)
        candidate_id = submitted['artifact_id']
        phase = 'validation'
        with c_phase(cfg, phase):
            cv.check_time(gate_end)
            expected = validation_coverage(rnd, ids, gate_end, cfg)
            pair, host_reason = host_pair(submitted, rnd.parent.artifact_id, expected, 'rmse')
            cfg['host_metric_status'] = host_reason
            if pair is not None:
                cfg.update(gate_source='host_comparable_metrics', gate_reason=host_reason,
                           validation_rows_scored=submitted['summary']['metrics']['n'], validation_complete=True)
            else:
                if clock() >= gate_end:
                    raise ValueError('no_validation_budget_after_submit')
                kind = parent_predictor_kind(rnd.parent, 'C', cfg['parent_checkpoint_sha256'], ext is not None)
                if kind is None:
                    raise ValueError('unknown_actual_parent_predictor')
                cfg['local_parent_predictor'] = kind
                p = c_predictor(parent_model, cp, ext, current, gate_end)
                q = c_predictor(Model.load(out_cp), out_cp, out_ext, actual if out_ext else None, gate_end)
                scores = cv.paired_rmse(rnd.data.validation_rows(), (p, q), ids, gate_end, cfg)
                if cfg['validation_rows_scored'] != expected:
                    cfg['validation_complete'] = False
                    raise ValueError('validation_count_mismatch')
                crosscheck_candidate(submitted.get('summary'), candidate_id, 'rmse', expected, scores[1])
                pair = scores
                cfg.update(gate_source='local_public_validation_for_selection_only', gate_reason='full_paired_rmse')
            cfg.update(parent_rmse=pair[0], candidate_rmse=pair[1])
            cfg.update(validation_parent_id=rnd.parent.artifact_id, validation_candidate_id=candidate_id)
    except (HarnessError, ValueError, OSError, KeyError, OverflowError, FloatingPointError, subprocess.TimeoutExpired) as exc:
        if phase == 'submit' and not isinstance(exc, TimeoutError):
            raise  # A broken SDK transaction cannot safely be retried.
        reason = c_failure(exc)
        if phase == 'validation':
            pair = None
            cfg.update(validation_complete=False, gate_source='unavailable')
        if candidate_id is None:
            cfg.update(route='retain', actual_route='retain', fit_outcome=phase + ':' + reason)
            change = 'No frozen candidate; actual selected parent retained.'
        cfg['gate_reason'] = phase + ':' + reason
    cfg['timings_s']['before_decision'] = round(clock()-start, 4)
    return candidate_id, pair, cfg, change, seed


from decision_gate import complete_round


def train(rnd):
    start = time.monotonic()
    wall = rnd.wall_seconds if type(rnd.wall_seconds) in (int, float) and math.isfinite(rnd.wall_seconds) and rnd.wall_seconds > 0 else 120
    deadline = start + wall
    cfg = dict(route='retain', gate_source='unavailable', validation_complete=False,
               validation_rows_expected=None, validation_rows_scored=0, parent_artifact_id=rnd.parent.artifact_id,
               parent_lineage_ref=rnd.parent.checkpoint_sha256)
    change = 'No new candidate; actual selected parent retained.'
    candidate_id = pair = None
    seed = 0
    task = rnd.dataset_key
    if task not in ('A','B','C') or rnd.task.get('task') != ('classification' if task == 'A' else 'regression'):
        raise ValueError('Unsupported task contract')
    cp, ext = mounted_parent(rnd.parent)
    model = Model.load(cp)
    if model.meta['profile'] != task or model.meta['task'] != rnd.task['task']:
        raise ValueError('Checkpoint task mismatch')
    seed = int(model.meta['seed'])
    current = format_of(ext, task)
    # Only the documented workspace is used for round outputs. All scratch stays outside the image.
    if task == 'C':
        with tempfile.TemporaryDirectory(prefix='abc-v4-', dir='/workspace') as temp:
            result = train_c(rnd, Path(temp), cp, ext, current, model, start, wall, cfg)
        return complete_round(rnd, *result)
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
                if (route == B_INTERVAL and complete < 6) or (route == A_EXT and not initial_choice(task, labels, complete, c_meta, c_terminal, 0)[0]):
                    route, why = None, 'current release lacks support to continue the selected extension safely'
            new_ext = None
            if route and deadline - time.monotonic() > 18:
                try:
                    new_ext = advanced_fit(route, stage, first, ext, src, max(1, deadline-time.monotonic()-14))
                except (ValueError, subprocess.TimeoutExpired) as exc:
                    print(f'ABC {task} {route} fit unavailable: {type(exc).__name__}', file=sys.stderr)
                    if ext is None and route == B_INTERVAL and deadline - time.monotonic() > 20:
                        route, why = B_POOLED, 'advanced fit unavailable; use current-frame residual'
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
                try:
                    cv.check_time(deadline-8)
                    n = validation_coverage(rnd, ids, deadline-8, cfg)
                    pair, cfg['host_metric_status'] = host_pair(submitted, rnd.parent.artifact_id, n, key)
                    if pair is not None:
                        cfg.update(gate_source='host_comparable_metrics', validation_rows_scored=n)
                    else:
                        kind = parent_predictor_kind(rnd.parent, task, cfg['parent_checkpoint_sha256'], ext is not None)
                        if not kind:
                            raise ValueError('unknown_actual_parent_predictor')
                        cfg['local_parent_predictor'] = kind
                        pair = measure(rnd, (cp, ext), (out_cp, out_ext), ids, deadline-8, cfg)
                        crosscheck_candidate(submitted.get('summary'), candidate_id, key, n, pair[1])
                        cfg['gate_source'] = 'local_public_validation_for_selection_only'
                    cv.check_time(deadline-8)
                    cfg.update(validation_complete=True, validation_parent_id=rnd.parent.artifact_id,
                               validation_candidate_id=candidate_id)
                except (HarnessError, ValueError, OSError, KeyError, TypeError, OverflowError, FloatingPointError) as exc:
                    pair = None
                    cfg.update(gate_source='unavailable', gate_reason=c_failure(exc))
    complete_round(rnd, candidate_id, pair, cfg, change, seed)
