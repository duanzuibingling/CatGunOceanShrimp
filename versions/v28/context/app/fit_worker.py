"""Isolated, deadline-killable training. No validation path is passed here."""
import argparse, json, os
from pathlib import Path
import numpy as np
import v4
import c09_runtime as c

def save_ext(folder, cp, state):
    state.update(format=np.array(c.FORMAT), checkpoint_sha256=np.array(v4.sha(cp)))
    if any(a.dtype.kind in 'fc' and not np.isfinite(a).all() for a in state.values()):
        raise ValueError('nonfinite state')
    tmp=folder/'partial.npz'; np.savez(tmp,**state); os.replace(tmp,folder/'extension.npz')

def main():
    import shutil
    p=argparse.ArgumentParser(); p.add_argument('task'); p.add_argument('source',type=Path); p.add_argument('checkpoint',type=Path)
    p.add_argument('output',type=Path); p.add_argument('round',type=int); p.add_argument('--extension',type=Path); p.add_argument('--one-stage',action='store_true'); a=p.parse_args()
    cp=a.output/'checkpoint.npz'; m=v4.Model.load(a.checkpoint)
    with a.source.open(encoding='utf8') as f: rows=[json.loads(line) for line in f]
    if a.task!='C': raise ValueError('C worker only')
    from c_validation import values,target
    x=np.asarray([values(r['inputs']) for r in rows]); y=np.asarray([target(r) for r in rows],dtype=float); del rows
    if a.extension is None:
        m.fit(x,y,1); m.fit(x,y,1); m.save(cp)
        s=c.fit_guard(x,y,m); save_ext(a.output,cp,s)
        if a.one_stage:return
    else:
        with np.load(a.extension,allow_pickle=False) as z: s=dict(z)
        if str(s['format'])!=c.FORMAT or str(s['checkpoint_sha256'])!=v4.sha(a.checkpoint): raise ValueError('C parent binding')
        shutil.copyfile(a.checkpoint,cp)
    if str(s['stage']) in ('R4guard','C06','C08'): c.fit_heads(x,y,m,s,a.one_stage)
    elif str(s['stage'])=='C09': c.continue_head(x,y,m,s)
    else: raise ValueError('unknown stage')
    save_ext(a.output,cp,s)

if __name__=='__main__': main()
