"""The R4 C09 single-frame chain; no artifact lookup beyond the mounted parent."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent / 'c09'))
import adapter, adapter_numeric, correction, patch06, residual, fit09, boost09, layers

FORMAT = 'fusion.c09.v1'
ORDER = ('C05','C06','C08','C09')
APPLY = (correction.apply, patch06.apply, residual.apply, boost09.apply)
DEPTH={'R4guard':0,'C06':2,'C08':3,'C09':4}

def pack(state, key, arrays):
    state.update({key+'/'+k:v for k,v in arrays.items()})

def parts(state, key):
    return {k.split('/',1)[1]:v for k,v in state.items() if k.startswith(key+'/')}

def stages(s):
    return parts(s,'adapter'), [parts(s,k) for k in ORDER]

def predict_one(m, s, compiled, x):
    a, heads = compiled
    x = np.asarray(x, dtype=float).reshape(1,24)
    b = layers.r4single(x,m,a,s['limits'])[2]
    stage=str(s['stage']); depth=DEPTH[stage]
    for f,h in zip(APPLY[:depth],heads[:depth],strict=True): b=f(x,b,h)
    if stage=='C09':
        b=np.maximum(0., b+s['offset'][adapter.assignments(x[:,21],a['centers'])])
    return float(b[0])

def fit_guard(x,y,m):
    a=adapter_numeric.fit(x,y,m.predict(x)); s={'limits':layers.guard_fit(x,m,a),'stage':np.array('R4guard')}
    pack(s,'adapter',a); return s

def fit_heads(x,y,m,s,one_stage=False):
    a=parts(s,'adapter'); b=layers.r4single(x,m,a,s['limits'])[2]
    if str(s['stage'])=='R4guard':
        pack(s,'C05',correction.fit(x,y,b)); pack(s,'C06',patch06.fit(x,y,b)); s['stage']=np.array('C06')
        if one_stage: return
    for f,k in zip(APPLY[:2],ORDER[:2]): b=layers.single(f,x,b,parts(s,k))
    if str(s['stage'])=='C06':
        pack(s,'C08',residual.fit(x,y,b)); s['stage']=np.array('C08')
        if one_stage: return
    b=layers.single(residual.apply,x,b,parts(s,'C08')); pack(s,'C09',fit09.fit(x,y,b))
    s.update(stage=np.array('C09'),offset=np.zeros(len(a['centers'])))

def continue_head(x,y,m,s):
    a,heads=stages(s); b=layers.r4single(x,m,a,s['limits'])[2]
    for f,h in zip(APPLY,heads,strict=True): b=layers.single(f,x,b,h)
    idx=adapter.assignments(x[:,21],a['centers']); old=s['offset'].copy()
    err=y-np.maximum(0.,b+old[idx]); new=old.copy()
    for k in np.unique(idx):
        mask=idx==k
        new[k]=np.clip(old[k]+.25*err[mask].sum()/(mask.sum()+64),-5.,5.)
    s['offset']=new
