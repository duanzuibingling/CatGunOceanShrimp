"""Read-only SDK predictor comparison; never calls train or copies weights to the image."""
import argparse, collections, hashlib, json, math, subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

p=argparse.ArgumentParser(); p.add_argument('image'); p.add_argument('output',type=Path); args=p.parse_args()
root=Path(__file__).resolve().parents[2]; r4=root/'R4-CPU-20261129-run01'; old=root/'abc-fusion-20261130-r01/evidence/full-03'
A='sha256:69c79d73a95afe71d11ed18d2d91a0f1fd737587050787c2a69129ba4a9d92a0'
B='sha256:2f4014bb51450c3a9bebd5e072ad61907909df99db86b4cb20c1236a8b0bbb3e'
C='sha256:8ae83c94a98756794091548ef2c426271108fd0d9598e5b6247b52bdbd42c1aa'
image=sp.check_output(['docker','image','inspect','--format','{{.Id}}',args.image],text=True).strip()

def invoke(t, files, img, data):
    cmd=['docker','run','--rm','--pull=never','--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges','--cpus','2','--memory','3g','-i']
    for name,path in files.items(): cmd+=['--mount',f'type=bind,src={path},dst=/model/{name},readonly']
    r=sp.run(cmd+[img,'predict'],input=data,stdout=sp.PIPE,stderr=sp.PIPE,timeout=220)
    if r.returncode: raise RuntimeError(r.stderr.decode(errors='replace')[-2500:])
    return [json.loads(l)['outputs'] for l in r.stdout.splitlines()]

def check(t):
    rows=[json.loads(l) for l in (r4/t/'official/public/validation.jsonl').read_bytes().splitlines()]; y=[row['answer'] for row in rows]; task='classification' if t=='A' else 'regression'
    raw=b''.join((json.dumps({'task':task,'inputs':r['inputs']},separators=(',',':'))+'\n').encode() for r in rows)
    reference={'A':A,'B':B,'C':C}[t]; later={'A':Path('D:/竞赛/work/formal-v21-lab-20261129/A/results/rare3x.npz'),'B':old/'B/round2/candidate/checkpoint.npz','C':old/'C/round1/candidate/checkpoint.npz'}[t]
    results={}
    for stage,cp in [('official',r4/t/'official/checkpoint.npz'),('frozen',later)]:
        files={'checkpoint.npz':cp}
        if stage=='frozen' and t=='C': files['extension.npz']=cp.with_name('extension.npz')
        a,b=[invoke(t,files,img,raw) for img in (image,reference)]
        assert len(a)==len(b)==len(y)
        if t=='A':
            labels={v['label'] for v in a[0]}; assert len(labels)==6
            for r,s in zip(a,b,strict=True):
                assert len(r)==len(s)==6 and [v['label'] for v in r]==[v['label'] for v in s] and {v['label'] for v in r}==labels
            delta=max(abs(i['score']-j['score']) for r,s in zip(a,b) for i,j in zip(r,s)); pick=lambda r:max(r,key=lambda v:v['score'])['label']; pred=list(map(pick,a)); assert pred==list(map(pick,b))
            tc,pc=collections.Counter(y),collections.Counter(pred); tp=collections.Counter(v for v,w in zip(y,pred) if v==w); metric=sum(2*tp[k]/(tc[k]+pc[k]) if tc[k]+pc[k] else 0 for k in labels)/6
            extra=dict(acetaldehyde_recalled=tp['Acetaldehyde'],acetaldehyde_total=tc['Acetaldehyde'])
        else:
            pred=[v['value'] for v in a]; assert all(math.isfinite(v) and v>=0 for v in pred)
            delta=max(abs(v-w['value']) for v,w in zip(pred,b)); dif=[v-w for v,w in zip(pred,y)]; metric=math.sqrt(math.fsum(d*d for d in dif)/len(y)); extra=dict(max_over=max(dif),mae=math.fsum(map(abs,dif))/len(y))
        assert delta<1e-9,(t,stage,delta)
        results[stage]=dict(n=len(y),primary=metric,max_prediction_difference=delta,**extra,files={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in files.items()}); print(t,stage,results[stage],flush=True)
    return t,dict(reference_image=reference,results=results)

with ThreadPoolExecutor(3) as pool: results=dict(pool.map(check,'ABC'))
args.output.write_text(json.dumps(dict(image=image,no_fit=True,tasks=results),indent=2)+'\n',encoding='utf8')
