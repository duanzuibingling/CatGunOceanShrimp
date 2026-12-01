"""Platform v21 A / v16 final2b B / R4 C09. All fits start from the mounted parent."""
import json, math, os, subprocess, sys, tempfile, time
from collections import Counter
from functools import lru_cache
from pathlib import Path, PurePosixPath

import numpy as np
import v4
from contest_harness.errors import HarnessError
import a_numeric as an, a_worker, b_numeric as bn, c09_runtime as c, c_validation as cv
import decision_gate, parent_identity

TASKS = ('classification','regression')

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

def evaluate(rnd, old, new, ids, deadline, cfg, meta):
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

def worker(t,src,cp,ext,out,digest,index,wall,remaining):
    env=os.environ.copy()
    if t=='C':
        cmd=[sys.executable,'-B','/app/fit_worker.py','C',str(src),str(cp),str(out),str(index)]
        if ext: cmd+=['--extension',str(ext)]
        if wall<=180: cmd+=['--one-stage']
    else:
        env['PYTHONHOME']='/opt/v16/usr/local'; env.pop('PYTHONPATH',None)
        cmd=['/opt/v16/lib/ld-musl-x86_64.so.1','--library-path','/opt/v16/lib:/opt/v16/usr/local/lib','/opt/v16/usr/local/bin/python3.12','-B',f'/app/{t.lower()}_worker.py',str(src),str(cp),str(out)]
        if t=='A': cmd.append(digest)
        cmd.append(str(index))
    subprocess.run(cmd,env=env,timeout=remaining,check=True,stdin=subprocess.DEVNULL)

def train(rnd):
    t=rnd.dataset_key; wall=float(rnd.wall_seconds or 120); end=time.monotonic()+wall
    if t not in ('A','B','C'): raise ValueError('unknown task')
    p=rnd.parent; cfg=dict(route='retain',actual_parent_id=p.artifact_id,parent_lineage_ref=p.checkpoint_sha256,validation_complete=False,gate_source='unavailable',_finish_deadline=end)
    cand=pair=None; seed=0; change='Retained actual parent.'; phase='parent'
    with tempfile.TemporaryDirectory(prefix='fusion-',dir='/workspace') as tmp:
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
            with src.open('x',encoding='utf8') as f:
                for row in rnd.data.training_rows():
                    cv.check_time(end-10); distinct(row,ids); item=project(t,row,m,meta)
                    f.write(json.dumps(item,allow_nan=False,separators=(',',':'))+'\n')
            if len(ids)<2: raise ValueError('too few authorized rows')
            cfg['train_rows']=len(ids); phase='fit'; reserve=min(95,max(30,wall*.25)) if t=='C' else min(20,max(10,wall*.15)); remaining=end-time.monotonic()-reserve
            if remaining<1: raise TimeoutError('fit budget')
            worker(t,src,cp,ext,out,digest,rnd.round_index,wall,remaining)
            nc=out/'checkpoint.npz'; ne=out/'extension.npz' if t=='C' else None; new=mounted_model(nc,ne); after=int(new[0].meta['steps'])
            if (not ext and after<=cfg['adam_steps_before']) or (ext and (after!=cfg['adam_steps_before'] or v4.sha(nc)!=digest)): raise ValueError('invalid optimizer lineage')
            if t=='A':
                cold,epochs,lr=a_worker.recipe(digest,rnd.round_index); cfg.update(route='v21.a.rare3x' if cold else 'v21.a.continue',epochs=epochs,lr=lr,weighted_rows=int(new[0].meta['a_rare3x_weighted_rows']) if cold else len(ids))
            else: cfg['route']='v16.b.raw' if t=='B' else str(new[1]['stage'])
            cfg['adam_steps_after']=after; change=f"{cfg['route']}: continued from actual mounted parent."; phase='submit'
            sub=rnd.submit_candidate(out,hypothesis='Round-local continuation may improve the public metric.',change_summary=change,configuration={k:v for k,v in cfg.items() if not k.startswith('_')},seed=seed,checkpoint_paths=['checkpoint.npz']+(['extension.npz'] if ne else []),code_paths=[],predict_argv=v4.PREDICT)
            cand=sub['artifact_id']; phase='validation'; cfg.update(validation_candidate_id=cand,validation_parent_id=p.artifact_id)
            pair=evaluate(rnd,old,new,ids,end-8,cfg,meta)
            from summary_metrics import crosscheck_pair
            crosscheck_pair(sub.get('summary'),p.artifact_id,cand,'macro_f1' if t=='A' else 'rmse',cfg['validation_rows_scored'],pair,t,(cfg['parent_worst'],cfg['candidate_worst']) if t=='B' else None)
        except (ValueError,OSError,KeyError,ArithmeticError,subprocess.SubprocessError,HarnessError) as exc:
            if phase=='submit' or (isinstance(exc,HarnessError) and phase=='parent'): raise
            cfg.update(failure_phase=phase,failure_type=type(exc).__name__,validation_complete=False,gate_source='unavailable'); pair=None
        decision_gate.complete_round(rnd,cand,pair,cfg,change,seed)
