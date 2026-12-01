"""The R4 C09 single-frame chain; no artifact lookup beyond the mounted parent."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'c09'))
import adapter, adapter_numeric, correction, patch06, residual, fit09, boost09, layers

FORMAT = 'fusion.c09.v1'
ORDER = ('C05','C06','C08','C09')
APPLY = (correction.apply, patch06.apply, residual.apply, boost09.apply)
DEPTH={'R4guard':0,'C05':1,'C06':2,'C08':3,'C09':4}

def pack(state, key, arrays):
    state.update({key+'/'+k:v for k,v in arrays.items()})

def parts(state, key):
    return {k.split('/',1)[1]:v for k,v in state.items() if k.startswith(key+'/')}

def stages(s):
    return parts(s,'adapter'), [parts(s,k) for k in ORDER]

def _unoffset_one(m, s, compiled, x):
    a, heads = compiled
    x = np.asarray(x, dtype=float).reshape(1,24)
    b = layers.r4single(x,m,a,s['limits'])[2]
    stage=str(s['stage']); depth=DEPTH[stage]
    for f,h in zip(APPLY[:depth],heads[:depth],strict=True): b=f(x,b,h)
    return b


def predict_one(m, s, compiled, x):
    x = np.asarray(x, dtype=float).reshape(1,24)
    b = _unoffset_one(m,s,compiled,x)
    if str(s['stage'])=='C09':
        b=np.maximum(0., b+s['offset'][adapter.assignments(x[:,21],compiled[0]['centers'])])
    return float(b[0])


def verify_c05_deployment(m,state,compiled,frame):
    # Validation releases need not contain every operating regime. Certify the
    # declared C05 schema and exercise the single-frame predictor independently.
    head=parts(state,'C05'); centers=head['centers']
    if centers.ndim!=1 or not len(centers) or not np.isfinite(centers).all() or not np.all(np.diff(centers)>0):
        raise ValueError('invalid_C05_centers')
    n=len(centers); shapes={'mu':(n,21),'sd':(n,21),'zca':(n,21,21),'slope':(n,4),
        'noise':(n,4),'limits':(n,4),'w1':(47+n,96),'b1':(96,),'w2':(96,48),
        'b2':(48,),'w3':(48,12),'b3':(12,)}
    for key,shape in shapes.items():
        val=head[key]
        if val.shape!=shape or val.dtype.kind!='f' or not np.isfinite(val).all():
            raise ValueError('invalid_C05_array:'+key)
    if (head['sd']<=0).any() or (head['noise']<=0).any(): raise ValueError('invalid_C05_scale')
    probe=np.asarray(frame,dtype=float).reshape(24).copy()
    for center in centers:
        probe[21]=center
        value=predict_one(m,state,compiled,probe)
        if not np.isfinite(value) or value<0: raise ValueError('invalid_C05_regime_prediction')


def same_c09_core(old,new):
    # mounted_model already validated each checkpoint against this extension's digest.
    if len(old)!=3 or len(new)!=3: return False
    a,b=old[1],new[1]
    return (a is not None and b is not None and str(a['stage'])=='C09' and str(b['stage'])=='C09'
            and a.keys()==b.keys() and all(a[k].dtype==b[k].dtype and a[k].shape==b[k].shape
            and a[k].tobytes()==b[k].tobytes() for k in a if k!='offset'))


def c09_offset_pair(old,new,x,deadline):
    # Identical frozen cores ONLY. Share within one frame, before clipping; the
    # two offsets are applied independently just as in predict_one. No batch BLAS.
    from c_validation import check_time
    m,s,compiled=old
    outputs=np.empty((2,len(x)),dtype=float)
    for i,row in enumerate(x):
        if i%8==0: check_time(deadline)
        row=row.reshape(1,24); b=_unoffset_one(m,s,compiled,row)
        k=adapter.assignments(row[:,21],compiled[0]['centers'])
        for j, state in enumerate((s,new[1])):
            outputs[j,i]=np.maximum(0.,b+state['offset'][k])[0]
    return outputs

def fit_guard(x,y,m):
    a=adapter_numeric.fit(x,y,m.predict(x)); s={'limits':layers.guard_fit(x,m,a),'stage':np.array('R4guard')}
    pack(s,'adapter',a); return s

def guard_batch(m, a, limits, x):
    base = m.predict(x)
    groups = adapter.assignments(x[:,21], a['centers']); result = np.empty(len(x))
    for k in np.unique(groups):
        mask = groups == k; b = base[mask]; h = adapter.basis(x[mask], b, k, a)
        d = a['offset'][k] + ((h-a['fm'][k])/a['fs'][k]) @ a['coef'][k]
        result[mask] = np.maximum(0., b + np.clip(d, *limits[k]))
    return result


def batch_predict(m, s, compiled, x, *, deadline=None):
    # Tiny BLAS differences upstream of a C09 tree split can flip a leaf.
    # Score each C09 row using the entire deployed single-frame arithmetic.
    if s is not None and str(s['stage']) == 'C09':
        from c_validation import check_time
        result = np.empty(len(x), dtype=np.float64)
        for i, row in enumerate(x):
            if deadline is not None and i % 8 == 0: check_time(deadline)
            result[i] = predict_one(m, s, compiled, row)
        return result
    if s is None: return m.predict(x)
    a, heads = compiled
    b = guard_batch(m, a, s['limits'], x)
    stage = str(s['stage'])
    for fn, head in zip(APPLY[:DEPTH[stage]], heads): b = fn(x,b,head)
    return b


def blocks(x, fn):
    return np.concatenate([fn(i,x[i:i+512]) for i in range(0,len(x),512)])


def fit_heads(x,y,m,s,one_stage=False, *, short=False, measure, continue_after_c05):
    a=parts(s,'adapter')
    with measure('parent_prediction'):
        b=blocks(x, lambda i,z: guard_batch(m,a,s['limits'],z))
    if str(s['stage'])=='R4guard':
        with measure('C05_fit'): pack(s,'C05',correction.fit(x,y,b))
        s['stage']=np.array('C05')
        if short or not continue_after_c05(s): return
    if str(s['stage'])=='C05':
        # C06 is fitted WITH the original R4guard values; C05 is applied only at inference.
        with measure('C06_fit'): pack(s,'C06',patch06.fit(x,y,b))
        s['stage']=np.array('C06')
        if one_stage: return
    for f,k in zip(APPLY[:2],ORDER[:2]):
        h=parts(s,k); b=blocks(x,lambda i,z:f(z,b[i:i+len(z)],h))
    if str(s['stage'])=='C06':
        with measure('C08_fit'): pack(s,'C08',residual.fit(x,y,b))
        s['stage']=np.array('C08')
        if one_stage: return
    h=parts(s,'C08'); b=blocks(x,lambda i,z:residual.apply(z,b[i:i+len(z)],h))
    with measure('C09_fit'): pack(s,'C09',fit09.fit(x,y,b))
    s.update(stage=np.array('C09'),offset=np.zeros(len(a['centers'])))

def offset_parent_predictions(x,m,s,deadline=None):
    compiled=stages(s)
    return blocks(x,lambda i,z:batch_predict(m,s,compiled,z,deadline=deadline))


def continue_head(x,y,m,s,deadline=None):
    # This is the actual mounted parent's prediction INCLUDING its old offset,
    # clamp and single-frame tree decisions. Do not apply the old offset twice.
    old=s['offset'].copy(); new=old.copy()
    pred=offset_parent_predictions(x,m,s,deadline)
    idx=adapter.assignments(x[:,21],parts(s,'adapter')['centers'])
    err=y-pred
    for k in np.unique(idx):
        mask=idx==k
        new[k]=np.clip(old[k]+.25*err[mask].sum()/(mask.sum()+64),-5.,5.)
    s['offset']=new
