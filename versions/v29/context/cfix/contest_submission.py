"""Platform v21 A / v16 final2b B / R4 C09. All fits start from the mounted parent."""
import json, math, os, subprocess, sys, tempfile, time
from collections import Counter
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np
import v4
from contest_harness.errors import HarnessError
import a_numeric as an, a_worker, b_numeric as bn, c_validation as cv
from cfix import c09_runtime as c
import parent_identity
from cfix import decision_gate
from contextlib import nullcontext
from cfix import c_deadline
from cfix import c_tail_budget as tb
from zipfile import BadZipFile, ZipFile
from cfix import c_fullgate as cg

TASKS = ('classification','regression')
APP_DIR = Path(__file__).resolve().parent
class EncryptedCandidateArchive(ValueError):
    """A locally produced C candidate declares a password-protected NPZ member."""


def check_candidate_npz(path):
    # Read only the central directory used by the NPZ loader, never member data.
    # An unrelated loader RuntimeError must not trigger fallback.
    with ZipFile(path) as archive:
        if any(member.flag_bits & 1 for member in archive.infolist()):
            raise EncryptedCandidateArchive('encrypted_candidate_npz:' + path.name)


def artifacts(paths):
    if not isinstance(paths,(list,tuple)) or len(set(paths)) != len(paths): raise ValueError('invalid declaration')
    cps = [p for p in paths if PurePosixPath(p).name=='checkpoint.npz']
    exs = [p for p in paths if PurePosixPath(p).name=='extension.npz']
    if len(cps)!=1 or len(exs)>1: raise ValueError('unsupported checkpoint layout')
    return cps[0],exs[0] if exs else None

@lru_cache(maxsize=4)
def mounted_model(cp, ext):
    m = v4.Model.load(cp); t = m.meta['profile']; state = compiled = None
    if t == 'A':
        if ext or m.meta['task'] != 'classification': raise ValueError('A checkpoint format')
        state = an.load_ckpt(cp)
    elif t == 'B':
        if ext or m.meta.get('b_transform','identity') != 'identity': raise ValueError('not v16 raw B')
    elif t == 'C' and m.meta['paths']==cv.PATHS:
        if ext:
            with np.load(ext,allow_pickle=False) as z: state=dict(z)
            if str(state['format'])!=c.FORMAT or str(state['checkpoint_sha256'])!=v4.sha(cp) or str(state['stage']) not in c.DEPTH:
                raise ValueError('invalid C extension binding')
            compiled=c.stages(state)
    else: raise ValueError('unsupported profile/schema')
    return m,state,compiled

def infer(model, inputs):
    m,state,compiled=model; t=m.meta['profile']
    if t=='C':
        x=cv.values(inputs)
        v = m.predict(np.asarray([x]))[0] if state is None else c.predict_one(m,state,compiled,x)
    else:
        vec,paths=an.features_with_paths(inputs)
        if paths!=m.meta['paths']: raise ValueError('prediction schema')
        if t=='A':
            h=np.tanh(np.clip((vec-state['mean'])/state['scale'],-10,10)@state['w1']+state['b1'])
            return an.scores(state,(h@state['w2']+state['b2']).reshape(-1))
        v=m.predict(vec[None,:])[0]
        if m.meta.get('clip_max'): v=min(v,m.meta['clip_max'])
    if not math.isfinite(v) or v<0: raise ValueError('invalid RUL')
    return {'value':float(v)}

@lru_cache(maxsize=4)
def reader(root, paths):
    cp,ext=artifacts(paths)
    return mounted_model(v4.file_under(root,cp),v4.file_under(root,ext) if ext else None)

def predict(sample,model_dir):
    paths=sample.context['artifact']['checkpoint_paths'] if sample.context is not None else ['checkpoint.npz']+(['extension.npz'] if (model_dir/'extension.npz').exists() else [])
    model=reader(model_dir,tuple(paths)); m=model[0]
    if sample.task!=m.meta['task'] or sample.dataset_key not in (None,m.meta['profile']): raise ValueError('task mismatch')
    return infer(model,sample.inputs)

def project(t, row, m, meta):
    inp=row['inputs']; y=row['answer']; item={'inputs':inp,'answer':y}
    if t=='C': cv.values(inp)
    elif an.features_with_paths(inp)[1]!=m.meta['paths']: raise ValueError('feature schema')
    if t=='A':
        if type(y) is not str or y not in m.meta['classes']: raise ValueError('unknown class')
    else: cv.target(row)
    if t=='B' and meta and isinstance(row.get('meta'),dict): item['meta']={'bearing':row['meta'].get('bearing')}
    return item

def distinct(row, seen, excluded=()):
    k=row['id']
    if type(k) is not str or not k or k in seen or k in excluded: raise ValueError('invalid row identity')
    seen.add(k)

def _evaluate_full(rnd, old, new, ids, deadline, cfg, meta):
    t=rnd.dataset_key; m=old[0]; seen=set(); truth=[]; preds=([],[]); groups=[]
    projection=rnd.task.get('public_projection') or {}; inventory=None
    if 'validation_rows' in projection:
        expected=projection['validation_rows']
    else:
        inventory=set()
        for row in rnd.data.validation_rows():
            cv.check_time(deadline); distinct(row,inventory,ids)
        expected=len(inventory)
    for row in rnd.data.validation_rows():
        cv.check_time(deadline); distinct(row,seen,ids); item=project(t,row,m,meta)
        truth.append(item['answer']); groups.append(str((item.get('meta') or {}).get('bearing')) if t=='B' else '')
        for store,model in zip(preds,(old,new),strict=True):
            result=infer(model,item['inputs']); store.append(max(result,key=lambda x:x['score'])['label'] if t=='A' else result['value'])
    cv.check_time(deadline); n=len(truth)
    if (inventory is not None and seen!=inventory) or type(expected) is not int or n!=expected or n<(24 if t=='C' else 30): raise ValueError('incomplete validation')
    if t=='A' and len(set(truth))<2: raise ValueError('insufficient classes')
    if t=='A':
        def score(pred):
            tc,pc=Counter(truth),Counter(pred); tp=Counter(y for y,p in zip(truth,pred) if y==p)
            return math.fsum(2*tp[k]/(tc[k]+pc[k]) if tc[k]+pc[k] else 0. for k in m.meta['classes'])/len(m.meta['classes'])
        pair=tuple(map(score,preds)); cfg['a_floor_passed']=pair[1]>=.60
    else:
        sq=[np.square(np.asarray(p)-truth) for p in preds]
        pair=tuple(math.sqrt(math.fsum(s)/n) for s in sq)
        if t=='B':
            g=np.asarray(groups); worst=[max(math.sqrt(math.fsum(s[g==k])/sum(g==k)) for k in set(groups)) for s in sq]
            cfg.update(v16_gate_passed=bool(pair[1]<.995*pair[0] and worst[1]<=1.02*worst[0]),parent_worst=worst[0],candidate_worst=worst[1])
    cv.check_time(deadline)
    cfg.update(validation_complete=True,validation_rows_scored=n,validation_rows_expected=expected,validation_count_source='task_contract' if inventory is None else 'sdk_release_id_inventory',gate_source='local_public_validation_for_selection_only')
    return pair



def evaluate(rnd, old, new, ids, deadline, cfg, meta, summary=None):
    if rnd.dataset_key == 'C':
        return cg.full_pair(rnd, old, new, ids, deadline, cfg, summary)
    return _evaluate_full(rnd, old, new, ids, deadline, cfg, meta)

def worker(t,src,cp,ext,out,digest,index,wall,remaining,short=False):
    env=os.environ.copy()
    if t=='C':
        cmd=[sys.executable,'-B',str(APP_DIR/'fit_worker.py'),'C',str(src),str(cp),str(out),str(index)]
        if ext: cmd+=['--extension',str(ext)]
        # Direct R4guard -> C06 also publishes a recoverable private C05.
        cmd+=['--one-stage','--fit-until',str(time.monotonic()+remaining)]
        if short: cmd+=['--short-c05']
    else:
        env['PYTHONHOME']='/opt/v16/usr/local'; env.pop('PYTHONPATH',None)
        cmd=['/opt/v16/lib/ld-musl-x86_64.so.1','--library-path','/opt/v16/lib:/opt/v16/usr/local/lib','/opt/v16/usr/local/bin/python3.12','-B',f'/app/{t.lower()}_worker.py',str(src),str(cp),str(out)]
        if t=='A': cmd.append(digest)
        cmd.append(str(index))
    subprocess.run(cmd,env=env,timeout=remaining,check=True,stdin=subprocess.DEVNULL)


def train(rnd):
    t=rnd.dataset_key; started=time.monotonic()
    wall=float((120 if rnd.wall_seconds is None else rnd.wall_seconds) if t=='C' else (rnd.wall_seconds or 120))
    end=started+wall
    with c_deadline.process_window(end) if t=='C' else nullcontext():
        return _train(rnd,t,started,wall,end)


def _train(rnd,t,started,wall,end):
    if t=='C': c_deadline.check(end,'round_start')
    if t not in ('A','B','C'): raise ValueError('unknown task')
    p=rnd.parent; cfg=dict(route='retain',actual_parent_id=p.artifact_id,parent_lineage_ref=p.checkpoint_sha256,validation_complete=False,gate_source='unavailable',_finish_deadline=end)
    cand=pair=None; seed=0; change='Retained actual parent.'; phase='parent'
    tmpdir='/workspace' if os.path.isdir('/workspace') else None
    _guard = Exception if t=='C' else (ValueError,OSError,KeyError,ArithmeticError,subprocess.SubprocessError,HarnessError)
    with tempfile.TemporaryDirectory(prefix='fusion-',dir=tmpdir) as tmp:
        try:
            cn,en=artifacts(p.descriptor['checkpoint_paths']); cp=p.path(cn); ext=p.path(en) if en else None
            digest=v4.sha(cp); kind=parent_identity.identify(p,t,digest,ext is not None,v4.sha,cfg)
            if kind is None: raise ValueError('unrecognized parent predictor')
            old=mounted_model(cp,ext); m=old[0]
            if m.meta['profile']!=t or m.meta['task']!=rnd.task['task']: raise ValueError('parent task mismatch')
            cfg.update(parent_kind=kind,checkpoint_file_sha256=digest,parent_extension_sha256=v4.sha(ext) if ext else None,adam_steps_before=int(m.meta['steps']))
            seed=1000+int(m.meta['epochs']) if t=='A' else int(m.meta['seed']); phase='release'
            src=Path(tmp)/'train.jsonl'; out=Path(tmp)/'candidate'; out.mkdir(); ids=set(); pj=rnd.task.get('public_projection') or {}
            meta=pj.get('source_metadata') is True or 'meta' in (pj.get('row_fields') or [])
            if t=='C':
                # Current release only. Fixed-width scratch avoids a second JSON encode/decode of every frame.
                src=Path(tmp)/'train.f64'; chunk=[]
                with src.open('xb') as f:
                    for row in rnd.data.training_rows():
                        cv.check_time(end-10); distinct(row,ids)
                        chunk.append([*cv.values(row['inputs']),cv.target(row)])
                        if len(chunk)==512:
                            np.asarray(chunk,dtype='<f8').tofile(f); chunk.clear()
                    if chunk: np.asarray(chunk,dtype='<f8').tofile(f)
            else:
                with src.open('x',encoding='utf8') as f:
                    for row in rnd.data.training_rows():
                        cv.check_time(end-10); distinct(row,ids); item=project(t,row,m,meta)
                        f.write(json.dumps(item,allow_nan=False,separators=(',',':'))+'\n')
            if len(ids)<2: raise ValueError('too few authorized rows')
            cfg['train_rows']=len(ids); phase='fit'
            cfg.setdefault('timings_s',{})['data_write']=round(time.monotonic()-started,3)
            short=False
            if t=='C':
                # Deadlines are absolute, not a fixed percentage of the original wall budget.
                # The actual validation count must still be independently certified after freeze.
                count=pj.get('validation_rows')
                if type(count) is not int or count<=0:
                    keys=pj.get('validation_ids'); count=len(keys) if isinstance(keys,list) and keys else max(24000,len(ids)//4)
                stage=str(old[1]['stage']) if ext else 'official'
                # One full exact C09 core (~26 s for 23k rows at 0.5 CPU). The
                # continuation changes offsets only; unequal cores never share scores.
                rows_per_second=700. if stage in ('C08','C09') else 4000.
                reserve={'validation':max(3.,2.+count/rows_per_second),'submission':3.,'vote_and_finish':8.,'reload':1.}
                submit_by=end-sum(reserve[k] for k in ('validation','submission','vote_and_finish'))
                cfg['post_fit_reserve_s']=reserve; remaining=end-time.monotonic()-sum(reserve.values())
                scale=max(.05,len(ids)/113089.)
                short=stage=='R4guard' and remaining<38.*scale
                target={'official':'R4guard','R4guard':'C05' if short else 'C06','C05':'C06','C06':'C08','C08':'C09','C09':'C09'}[stage]
                cfg.update(fit_plan=target,
                           fit_budget_s=round(remaining,3))
                if stage in ('C08','C09'):
                    cfg['fit_rows_planned_max']=tb.plan(stage,len(ids),remaining)
                # Measured at 0.5 CPU on the reference release: guard+C05 ~24s,
                # guard+C06 from a mounted C05 ~10s. Do not start a known overrun.
                min_fit = {'R4guard':26., 'C05':11.}.get(stage, 1.)
                if remaining < max(1., min_fit*scale):
                    raise TimeoutError('insufficient_budget_for_complete_stage')
            else:
                reserve=min(20,max(10,wall*.15)); remaining=min(end-time.monotonic()-reserve,wall)
            if remaining<1: raise TimeoutError('fit budget')
            timings=cfg['timings_s']; profile=Path(tmp)/'fit_timing.json'
            try:
                with cg.timed(timings,'fit'):
                    worker(t,src,cp,ext,out,digest,rnd.round_index,wall,remaining,short)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                # The killed child has been reaped. Never use its working directory.
                ready=Path(tmp)/'c05-ready'
                if not (t=='C' and stage=='R4guard' and target=='C06' and ready.is_dir()): raise
                cv.check_time(submit_by)
                out=ready; cfg['fallback_reason']='C06_interrupted_after_C05:'+type(exc).__name__
            finally:
                if t=='C' and profile.exists():
                    progress=json.loads(profile.read_text()); timings.update(progress['timings']); cfg.update(progress.get('fit_info',{}))
                    if progress['active']: cfg['interrupted_fit_phase']=progress['active']
            def checked(folder,expected):
                nc=folder/'checkpoint.npz'; ne=folder/'extension.npz' if t=='C' else None
                if t=='C':
                    check_candidate_npz(nc)
                    check_candidate_npz(ne)
                try: model=mounted_model(nc,ne)
                except NotImplementedError as exc: raise ValueError('unsupported_candidate_encoding') from exc
                steps=int(model[0].meta['steps'])
                if (not ext and steps<=cfg['adam_steps_before']) or (ext and (steps!=cfg['adam_steps_before'] or v4.sha(nc)!=digest)):
                    raise ValueError('invalid optimizer lineage')
                if t=='C':
                    st=model[1]; result=str(st['stage'])
                    if result not in expected: raise ValueError('unexpected_candidate_stage')
                    if ext:
                        ignore={'stage','format','checkpoint_sha256'}
                        inherited=set(old[1])-ignore-({'offset'} if stage=='C09' else set())
                        if any(k not in st or not np.array_equal(st[k],old[1][k]) for k in inherited):
                            raise ValueError('lost_parent_parameters')
                        if not any(k not in old[1] or not np.array_equal(v,old[1][k]) for k,v in st.items() if k not in ignore):
                            raise ValueError('no_parameter_change')
                    probe=np.fromfile(src,dtype='<f8',count=25)[:24].reshape(1,24)
                    if any(v.dtype.kind in 'fc' and not np.isfinite(v).all() for v in st.values()):
                        raise ValueError('nonfinite extension')
                    if result in ('C05','C06','C08','C09'):
                        c.verify_c05_deployment(model[0],st,model[2],probe)
                    if result=='C06':
                        # Probe each C06 local head: the first training row alone
                        # may never exercise a missing array in the last regime.
                        centers=np.asarray(st['C06/centers']);
                        if centers.ndim!=1 or not len(centers) or len(np.unique(centers))!=len(centers):
                            raise ValueError('invalid C06 regime declarations')
                        probe=np.repeat(probe,len(centers),axis=0);probe[:,21]=centers
                    pred=c.batch_predict(*model,probe)
                    if pred.shape!=(len(probe),) or not np.isfinite(pred).all() or (pred<0).any(): raise ValueError('candidate_reload_prediction')
                    cv.check_time(submit_by)
                return model,steps,ne
            with cg.timed(timings,'reload'):
                direct=(t=='C' and stage=='R4guard' and target=='C06'); ready=Path(tmp)/'c05-ready'
                expected=({'C05'} if 'fallback_reason' in cfg else {target,'C05'} if direct else {target}) if t=='C' else ()
                try: new,after,ne=checked(out,expected)
                except (OSError,ValueError,IndexError,KeyError,TypeError,EOFError,ArithmeticError,BadZipFile) as exc:
                    # No SDK request has been sent. Never salvage from a partial folder,
                    # an expired round, a different stage, or after a submission attempt.
                    if isinstance(exc,TimeoutError) or not direct or out==ready or not ready.is_dir(): raise
                    cv.check_time(submit_by)
                    out=ready; new,after,ne=checked(ready,{'C05'})
                    cfg['fallback_reason']='C06_reload_failed_after_C05:'+type(exc).__name__
                if direct and str(new[1]['stage'])=='C05' and 'fallback_reason' not in cfg:
                    cfg['fallback_reason']='insufficient_remaining_time_for_C06'
            if t=='A':
                nm=new[0].meta; cold=digest==a_worker.STARTER
                cfg.update(route=nm.get('a_route') or ('v21.a.rare3x' if cold else 'v21.a.continue'),epochs=nm.get('a_epochs_this_round'),lr=nm.get('a_lr_this_round'),weighted_rows=int(nm['a_rare3x_weighted_rows']) if cold else len(ids))
            route=cfg['route'] if t=='A' else 'v16.b.raw' if t=='B' else str(new[1]['stage'])
            candidate_change=f"{route}: continued from actual mounted parent."
            candidate_cfg={k:v for k,v in cfg.items() if not k.startswith('_')}
            candidate_cfg.update(route=route,adam_steps_after=after)
            request=dict(hypothesis='Round-local continuation may improve the public metric.',change_summary=candidate_change,
                         configuration=candidate_cfg,seed=seed,checkpoint_paths=['checkpoint.npz']+(['extension.npz'] if ne else []),
                         code_paths=[],predict_argv=v4.PREDICT)
            phase='pre_submit'
            with cg.timed(timings,'submit_and_receipt'), (c_deadline.rpc_window(end-8.,'candidate_receipt') if t=='C' else nullcontext()):
                # The earlier cutoff gates SDK entry, not receipt of an already-sent request.
                if t=='C' and time.monotonic()>=submit_by:
                    cfg['unsubmitted_stage']=route
                    raise TimeoutError('insufficient_budget_before_candidate_submit')
                phase='submit'
                sub=rnd.submit_candidate(out,**request)
            cfg.update(route=route,adam_steps_after=after); change=candidate_change
            cand=sub['artifact_id']; phase='validation'; cfg.update(validation_candidate_id=cand,validation_parent_id=p.artifact_id)
            with cg.timed(timings,'gate_measure'):
                pair=evaluate(rnd,old,new,ids,end-8,cfg,meta,sub.get('summary'))
            from summary_metrics import crosscheck_pair
            crosscheck_pair(sub.get('summary'),p.artifact_id,cand,'macro_f1' if t=='A' else 'rmse',cfg['validation_rows_scored'],pair,t,(cfg['parent_worst'],cfg['candidate_worst']) if t=='B' else None)
        except _guard as exc:
            if phase=='submit' or (isinstance(exc,HarnessError) and phase in ('parent','pre_submit')): raise
            if t=='C': cfg['failure_reason']=str(exc)[:180] if isinstance(exc,(ValueError,TimeoutError)) else type(exc).__name__
            cfg.update(failure_phase=phase,failure_type=type(exc).__name__,validation_complete=False,gate_source='unavailable'); pair=None
        cfg.setdefault('timings_s',{})['before_vote' if t=='C' else 'total']=round(time.monotonic()-started,3)
        decision_gate.complete_round(rnd,cand,pair,cfg,change,seed)
