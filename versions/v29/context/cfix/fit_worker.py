"""Isolated, deadline-killable training. No validation path is passed here."""
import argparse, hashlib, json, os, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
# The worker is launched as a script; resolve shared modules in the base /app.
import sys
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import v4
from cfix import c09_runtime as c
from cfix import c_tail_budget as tb

def save_ext(folder, cp, state):
    state.update(format=np.array(c.FORMAT), checkpoint_sha256=np.array(v4.sha(cp)))
    if any(a.dtype.kind in 'fc' and not np.isfinite(a).all() for a in state.values()):
        raise ValueError('nonfinite state')
    tmp=folder/'partial.npz'; np.savez(tmp,**state); os.replace(tmp,folder/'extension.npz')

def main():
    import shutil
    p=argparse.ArgumentParser(); p.add_argument('task'); p.add_argument('source',type=Path); p.add_argument('checkpoint',type=Path)
    p.add_argument('output',type=Path); p.add_argument('round',type=int); p.add_argument('--extension',type=Path); p.add_argument('--one-stage',action='store_true'); p.add_argument('--short-c05',action='store_true'); p.add_argument('--fit-until',type=float,required=True); a=p.parse_args()
    cp=a.output/'checkpoint.npz'; m=v4.Model.load(a.checkpoint)
    if a.task!='C': raise ValueError('C worker only')
    x_y=np.fromfile(a.source, dtype='<f8').reshape(-1,25)
    x=np.ascontiguousarray(x_y[:,:24]); y=np.ascontiguousarray(x_y[:,24]); del x_y
    profile = a.output.parent/'fit_timing.json'; stats={}; fit_info={}
    def record(active):
        tmp=profile.with_suffix('.tmp'); tmp.write_text(json.dumps({'active':active, 'timings':stats,'fit_info':fit_info})); os.replace(tmp,profile)
    @contextmanager
    def measure(phase):
        start=time.monotonic(); record(phase)
        try: yield
        except BaseException:
            stats[phase]=time.monotonic()-start; record(phase); raise
        else:
            stats[phase]=time.monotonic()-start; record(None)
    if a.extension is None:
        with measure('adam_fit'): m.fit(x,y,1); m.fit(x,y,1); m.save(cp)
        with measure('guard_fit'): s=c.fit_guard(x,y,m)
        with measure('save'): save_ext(a.output,cp,s)
        if a.one_stage:return
    else:
        with np.load(a.extension,allow_pickle=False) as z: s=dict(z)
        if str(s['format'])!=c.FORMAT or str(s['checkpoint_sha256'])!=v4.sha(a.checkpoint): raise ValueError('C parent binding')
        shutil.copyfile(a.checkpoint,cp)
    stage=str(s['stage'])
    if stage in ('C08','C09'):
        n=len(x); seconds=a.fit_until-time.monotonic(); take=tb.plan(stage,n,seconds)
        # fit09 itself defines C08->C09 regimes using rounded setting 0.
        # Offset continuation must retain the mounted adapter's assignments.
        groups=(np.rint(x[:,21]) if stage=='C08' else
                c.adapter.assignments(x[:,21],c.parts(s,'adapter')['centers']))
        seed=int(m.meta['seed'])+int(a.round); ix=tb.indices(groups,take,seed)
        fit_info.update(training_projection='full' if take==n else 'regime_stratified',
                        fit_rows_authorized=n,fit_rows_used=take,fit_sample_seed=seed,
                        fit_index_sha256=hashlib.sha256(ix.astype('<i8',copy=False).tobytes()).hexdigest(),
                        fit_regimes=int(len(np.unique(groups))),tail_seconds_at_plan=round(seconds,3))
        record(None)
        if take<n: x,y=x[ix],y[ix]
    def continue_after_c05(state):
        # The directory is private to this invocation; publish both files or neither.
        temp = a.output.parent/'c05-writing'; ready = a.output.parent/'c05-ready'
        with measure('C05_publish'):
            temp.mkdir(); cp05=temp/'checkpoint.npz'; shutil.copyfile(cp,cp05)
            save_ext(temp,cp05,state)
            with np.load(temp/'extension.npz',allow_pickle=False) as z: saved=dict(z)
            if str(saved['stage']) != 'C05' or str(saved['checkpoint_sha256']) != v4.sha(cp05):
                raise ValueError('invalid_C05_snapshot')
            reloaded = v4.Model.load(cp05)
            c.verify_c05_deployment(reloaded,saved,c.stages(saved),x[0])
            os.rename(temp,ready)  # Same filesystem, after close + successful reload.
        return a.fit_until-time.monotonic() >= max(1.,10. * len(x)/113089.)
    if str(s['stage']) in ('R4guard','C05','C06','C08'):
        c.fit_heads(x,y,m,s,a.one_stage,short=a.short_c05,measure=measure,continue_after_c05=continue_after_c05)
    elif str(s['stage'])=='C09':
        with measure('C09_offset_fit'): c.continue_head(x,y,m,s,deadline=a.fit_until)
    else: raise ValueError('unknown stage')
    with measure('save'): save_ext(a.output,cp,s)

if __name__=='__main__': main()
