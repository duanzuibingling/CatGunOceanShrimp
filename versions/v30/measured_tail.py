"""The local host actually measures both predictors before emitting candidate_response."""
import subprocess, sys, hashlib, json, math, time
from pathlib import Path
from acceptance import host, compare, here, root
index=int(sys.argv[1]) if len(sys.argv)>1 else 1; assert index == 8
image=(here/'evidence/image.id').read_text().strip(); host.p=here/'evidence'/('measured-r'+str(index));host.p.mkdir(exist_ok=False);host.cmparr=compare
parent=host.read(host.template)['parent_artifact'];folder=root/'audit-c-tail-20261130-113005/official-parent';orig=host.docker
chain=host.read(here/'evidence/chain/results.json');winner=next(x['select'] for x in chain if x['n']==index-1);at=next(x['n'] for x in chain if x['candidate']==winner);ev=(here/'evidence/measured-r1/fullhost-r1' if at==1 else here/'evidence/chain'/('chain-r'+str(at)));parent=host.read(ev/'candidate.json');assert parent['artifact_id']==winner;folder=ev/'candidate'
host.docker=lambda name:[('4' if x=='2' else x) for x in orig(name)]
rows=[json.loads(l) for l in (host.src/'validation.jsonl').read_bytes().splitlines()];data=b''.join((host.J({'task':'regression','inputs':r['inputs']})+'\n').encode() for r in rows); n=len(rows);assert n==23049
def measure(desc, where):
    ctx=dict(protocol='contest.predict-context.v1',dataset_key='C',task='regression',artifact=desc['artifact'],artifact_id=desc['artifact_id']);cmd=['docker','run','--rm','-i','--pull=never','--network','none','--read-only','--cpus','4','--cap-drop','ALL',*host.bind(where,'/model'),'-e','CONTEST_PREDICTION_CONTEXT='+host.J(ctx),image,'predict']; start=time.monotonic();raw=subprocess.run(cmd,input=data,capture_output=True,timeout=75,check=True).stdout;elapsed=time.monotonic()-start;v=[json.loads(l)['outputs']['value'] for l in raw.splitlines()];assert len(v)==n and all(math.isfinite(x) and x>=0 for x in v);return dict(rmse=math.sqrt(math.fsum((x-r['answer'])**2 for x,r in zip(v,rows,strict=True))/n),seconds=elapsed,stdout_sha256=hashlib.sha256(raw).hexdigest())
freeze=host.freeze
def on_freeze(msg,dest,index):
    cand=freeze(msg,dest,index); result=dict(n=n,parent_hashes=[f['sha256'] for f in parent['files']],candidate_hashes=[f['sha256'] for f in cand['files']],parent=measure(parent,folder),candidate=measure(cand,dest));host.save(host.p/'pair-r8.json',result);return cand
host.freeze=on_freeze
host.runround('fullhost',index,parent,folder,image,60)
r=host.read(host.p/('fullhost-r'+str(index))/'receipt.json');cfg=r['finish']['configuration'];assert r['exit_code']==0 and r['seconds']<60 and cfg['validation_rows_scored']==cfg['validation_rows_expected']==n and ((cfg['gate_candidate']+1e-8<cfg['gate_parent'])==(r['finish']['selected_artifact_id']==r['candidate']['artifact_id'])) and cfg['model_choice']=='PROMOTE';print(r['events'],host.read(host.p/'pair-r8.json'),flush=True)
