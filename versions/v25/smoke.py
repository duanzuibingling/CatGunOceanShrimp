"""Offline SDK host. Run with Python 3.10+, Docker CLI and a fresh bind-mountable --out."""
import argparse, base64, collections, hashlib, io, json, math, os, re, shutil, subprocess as sp, threading, time, uuid, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R4_SHA = '70c14c9a693683f9ed714c4f15dcba27834cbd1a01f783c40b090a15139b79bc'
J = lambda v: json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
H = lambda b: hashlib.sha256(b).hexdigest()
PROTO = 'contest.harness.workspace.v2'
ARGV = ['python','/app/harness.py','predict']; CLASSES = ['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene']


def need(ok, message):
    if not ok: raise ValueError(message)


def save(p,v):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8'); tmp.replace(p)


def bind(p, dst):
    src = p.resolve()
    if os.environ.get('SMOKE_DOCKER_HOST_D'):
        src = Path(os.environ['SMOKE_DOCKER_HOST_D']) / src.relative_to('/fixture-d')
    return ['--mount', f'type=bind,src={src},dst={dst},readonly']


def docker(name):
    return ['docker','run','--rm','-i','--name',name,'--pull=never','--network','none','--read-only',
            '--cpus','2','--memory','8g','--cap-drop','ALL','--security-opt','no-new-privileges',
            '--tmpfs','/workspace:rw,nosuid,nodev,size=768m','--tmpfs','/tmp:rw,nosuid,nodev,size=128m']


def stop(name): sp.run(['docker','rm','-f',name],stdout=sp.DEVNULL,stderr=sp.DEVNULL,timeout=15)


def once(name,args,data,log,sec):
    try:
        with log.open('wb') as err:
            r=sp.run(docker(name)+args,input=data,stdout=sp.PIPE,stderr=err,timeout=sec,check=True)
        return r.stdout
    except BaseException:
        stop(name); raise


OFFICIAL_CODE=['baselines/'+s+'.py' for s in ('data','model','predict')]
OFFICIAL_ARGV=['python','/model/baselines/predict.py','--checkpoint','/model/checkpoint.npz']


def artifact(name,d,official=False):
    files=[dict(path=p.relative_to(d).as_posix(),sha256=H(p.read_bytes()),size_bytes=p.stat().st_size)
           for p in sorted(d.rglob('*')) if p.is_file()]
    cp=['checkpoint.npz']+(['extension.npz'] if (d/'extension.npz').exists() else [])
    code=OFFICIAL_CODE if official else []
    need({f['path'] for f in files}==set(cp+code) and not (official and len(cp)!=1),'unexpected artifact files')
    ad=dict(checkpoint_paths=cp,code_paths=code,predict_argv=OFFICIAL_ARGV if official else ARGV)
    dig=H(json.dumps(dict(artifact=ad,files=files),sort_keys=True,separators=(',', ':')).encode())
    return dict(artifact_id=name if official else name+'-'+dig[:18],artifact=ad,files=files,artifact_sha256='sha256:'+dig)


def lineage(rec, folder):
    hashes={f['path']:f['sha256'] for f in rec['files']}
    for path,digest in hashes.items():
        need(H((folder/path).read_bytes())==digest,'mounted artifact differs from frozen receipt: '+path)
    need((folder/'extension.npz').exists()==('extension.npz' in hashes),'undeclared extension')
    return dict(parent_artifact_id=rec['artifact_id'],parent_checkpoint_sha256=hashes['checkpoint.npz'],
                parent_extension_sha256=hashes.get('extension.npz'))


def unpack(msg, dest):
    dest.mkdir()
    names=[]
    for item in msg['files']:
        p=item['path']; need(p in ('checkpoint.npz','extension.npz') and p not in names,'candidate files not minimal')
        raw=base64.b64decode(item['data_base64'],validate=True)
        (dest/p).write_bytes(raw); names.append(p)
    need(msg['artifact']['checkpoint_paths']==['checkpoint.npz']+(['extension.npz'] if 'extension.npz' in names else []),'manifest/bytes mismatch')
    need(msg['artifact']['predict_argv']==ARGV and msg['artifact']['code_paths']==[],'bad entry point')
    need(sum(p.stat().st_size for p in dest.iterdir())<=64*1024**2,'artifact size')


def winner(t,v):
    if t=='A':
        need(len(v)==6 and {x['label'] for x in v}==set(CLASSES),'wrong gas classes')
        return max(v,key=lambda u:u['score'])['label']
    need(type(v['value']) in (int,float) and math.isfinite(v['value']) and v['value']>=0,'invalid RUL')
    return v['value']


def metrics(t, rows, raw):
    lines=raw.splitlines(); need(len(lines)==len(rows)>0,'response count')
    y=[r['answer'] for r in rows]; p=[winner(t,json.loads(l)['outputs']) for l in lines]
    if t!='A':
        d=[b-x for x,b in zip(y,p,strict=True)]
        return dict(n=len(y),rmse=math.sqrt(math.fsum(v*v for v in d)/len(d)),mae=math.fsum(map(abs,d))/len(d))
    yc,pc=map(collections.Counter,(y,p)); tp=collections.Counter(k for k,l in zip(y,p,strict=True) if k==l)
    return dict(n=len(y),macro_f1=math.fsum(2*tp[k]/(yc[k]+pc[k]) if yc[k]+pc[k] else 0 for k in CLASSES)/6,
                accuracy=sum(tp.values())/len(y))


def predict(name,t,rec,folder,rows,ev,sec,context=True):
    task='classification' if t=='A' else 'regression'
    e=[]
    if context:
        ctx=dict(protocol='contest.predict-context.v1',dataset_key=t,task=task,artifact=rec['artifact'],artifact_id=rec['artifact_id'])
        e=['-e','CONTEST_PREDICTION_CONTEXT='+J(ctx)]
    data=''.join(J(dict(task=task,inputs=r['inputs']))+'\n' for r in rows).encode()
    argv=rec['artifact']['predict_argv']
    return once(name,bind(folder,'/model')+e+['--entrypoint',argv[0],IMAGE,*argv[1:]],data,ev/(name+'.stderr'),sec)


def fixture(t,n):
    if n==2 and t=='C': return ('PROMOTE','structured','length')
    if n==2 and t=='B': return ('RETAIN','structured','stop')
    return ('PROMOTE','legacy' if (t,n)==('B',1) else 'structured','stop')


def model_response(call, model, scenario, cap):
    vote,style,reason=scenario
    content=vote if style=='legacy' else J({'decision':vote})
    tokens=cap if reason=='length' else min(8,cap)
    return dict(id='chatcmpl-'+call,model=model,object='chat.completion',created=0,
                choices=[dict(index=0,message=dict(role='assistant',content=content),finish_reason=reason)],
                usage=dict(prompt_tokens=83,completion_tokens=tokens,total_tokens=83+tokens))


def check_scores(cfg,key,gate,prompt):
    expected=[gate[k][key] for k in ('parent_metrics','metrics')]
    def compare(values,rel):
        need(all(type(x) in (int,float) and math.isfinite(x) and math.isclose(x,y,rel_tol=rel,abs_tol=1e-8)
                 for x,y in zip(values,expected,strict=True)),f'{key} gate {values} != independent predictions {expected}')
    found=False
    for keys in [('gate_parent','gate_candidate'),('parent_'+key,'candidate_'+key)]:
        if any(k in cfg for k in keys):
            compare([cfg.get(k) for k in keys],1e-7); found=True
    if not found:
        number=r'([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)'
        m=re.search(re.escape(key)+r': parent='+number+r', candidate='+number,prompt)
        need(m is not None,'no comparable numeric gate evidence in config or model request')
        compare(list(map(float,m.groups())),1e-7)


def round_(t, n, parent, folder, view, rows, ev, train_count, rich, report_summary, train_expected):
    begin=time.monotonic(); sec=a.wall_seconds or (800 if rich and t=='C' else 240)
    # Independent streaming prediction can be slower than the in-process gate. Do not charge
    # host oracle time to the submission in the default (no-summary) protocol.
    oracle_sec=max(300,sec)
    session='abcv4-'+uuid.uuid4().hex[:9]; task='classification' if t=='A' else 'regression'
    key='macro_f1' if t=='A' else 'rmse'
    ancestry=lineage(parent,folder); parent_hash=ancestry['parent_checkpoint_sha256']; scenario=fixture(t,n)
    start=dict(type='start',protocol=PROTO,run_id=session,dataset_key=t,round_index=n,rounds_per_dataset=3 if a.mode=='default' else 1,
        stage_id='offline-smoke',task_contract=dict(dataset_key=t,task=task,metric=key,metric_direction='higher' if t=='A' else 'lower',
            public_projection=dict(train_path='/data/train.jsonl',validation_path='/data/validation.jsonl',
                row_fields=['id','inputs','answer']+(['meta'] if rich else []),source_metadata=rich,validation_rows=len(rows) if train_expected else 0)),
        prompt='Use the current release. This host is an offline simulator.',prompt_version='v4-offline',model_name='Qwen/Qwen3.5-4B',
        max_output_tokens=256,parent_checkpoint_sha256=parent_hash,parent_artifact=parent,artifacts=[parent],wall_seconds=sec)
    transcript=[]; calls=[]; cand=None; creation=None; finish=None; gate=None; canddir=ev/'candidate'
    prompt=''; rpc=None; rpc_seq=0
    def measure():
        return dict(parent_artifact_id=parent['artifact_id'],artifact_id=cand['artifact_id'],
                    parent_metrics=metrics(t,rows,predict(session+'-p',t,parent,folder,rows,ev,oracle_sec)),
                    metrics=metrics(t,rows,predict(session+'-q',t,cand,canddir,rows,ev,oracle_sec)))
    save(ev/'start.json',start)
    with (ev/'train.stderr').open('wb') as err:
        proc=sp.Popen(docker(session)+bind(folder,'/previous')+bind(view,'/data')+[IMAGE,'train'],stdin=sp.PIPE,stdout=sp.PIPE,stderr=err)
        timer=threading.Timer(sec+25, lambda: stop(session)); timer.daemon=True; timer.start()
        try:
            def send(v): proc.stdin.write((J(v)+'\n').encode()); proc.stdin.flush()
            send(start)
            for line in proc.stdout:
                msg=json.loads(line); typ=msg['type']; transcript.append(typ)
                if typ=='round_complete':
                    finish=msg['record']; need(finish['model_call_ids']==calls and len(calls)==1,'missing true SDK RPC receipt')
                    need(finish['selected_artifact_id'] in {parent['artifact_id'],cand['artifact_id'] if cand else ''},'unknown selection')
                    send(dict(type='round_ack',accepted=True)); break
                need(typ in ('candidate_request','model_request'),'unexpected '+typ)
                need(msg['id']==rpc_seq,'out-of-order request id'); rpc_seq+=1
                response=dict(type=typ.replace('_request','_response'),id=msg['id'])
                if typ=='candidate_request':
                    need(train_expected and cand is None and not (view/'validation.jsonl').exists() and not calls, 'unexpected candidate/order')
                    need(msg['parent_checkpoint_sha256']==parent_hash and msg['parent_artifact_id']==parent['artifact_id'],'wrong lineage')
                    unpack(msg,canddir); cand=artifact(t+'R'+str(n),canddir); creation=msg['configuration']
                    response['artifact_id']=cand['artifact_id']
                    if report_summary:
                        gate=measure(); response['summary']=gate
                    os.replace(ev/'validation.pending',view/'validation.jsonl')
                    transcript.append('candidate_frozen_then_validation_released')
                else:
                    need(not calls and (cand is not None)==train_expected,'wrong model RPC phase')
                    need(len(msg['messages'])==1 and msg['messages'][0]['role']=='user','nonaggregate model RPC')
                    prompt=msg['messages'][0]['content']; need(len(prompt)<1500,'oversized model RPC')
                    cap=msg['max_tokens']; need(type(cap) is int and 1<=cap<=start['max_output_tokens'],'invalid request budget')
                    call=session+'-1'; calls.append(call)
                    response.update(call_id=call,response=model_response(call,start['model_name'],scenario,cap))
                    rpc=dict(request=msg,response=response); save(ev/'model-rpc.json',rpc)
                send(response)
            proc.stdin.close(); left=proc.stdout.read(); code=proc.wait(timeout=sec+10)
            need(code==0 and not left.strip() and finish is not None,'SDK train failed: '+str(ev/'train.stderr'))
        finally:
            timer.cancel()
            if proc.poll() is None: stop(session); proc.kill(); proc.wait()
    need(bool(cand)==train_expected,'candidate unexpected')
    cfg=finish['configuration']; tele=cfg['model_receipt']; vote,style,reason=scenario
    save(ev/'finish.json',finish)
    need(cfg['train_rows']==train_count,'training row count mismatch')
    for k,v in ancestry.items():
        if k!='parent_artifact_id' or k in cfg: need(k in cfg and cfg[k]==v,'incorrect finish '+k)
    parsed='truncated' if reason=='length' else 'accepted'
    need(tele['call_id']==calls[0] and tele['parse_status']==parsed and tele['finish_reason']==reason,'model receipt mismatch')
    need(cfg['model_choice']==('unrecognized' if reason=='length' else vote),'wrong model choice')
    result=dict(status='PASS',transcript=transcript,finish=finish,parent=ancestry,wall_seconds=sec,
                host_summary_sent=report_summary and train_expected,fixture=dict(vote=vote,style=style,finish_reason=reason))
    if not train_expected:
        need(finish['selected_artifact_id']==parent['artifact_id'] and cfg['gate_source']=='unavailable' and not cfg['gate_eligible'],
             'empty-release guard did not retain actual parent')
        return dict(result,seconds=time.monotonic()-begin),None,None
    if gate is None: gate=measure()
    save(ev/'host-gate.json',gate)
    score=gate['metrics'][key]-gate['parent_metrics'][key]; eligible=(score if t=='A' else -score)>1e-8
    take=eligible and vote=='PROMOTE' and reason=='stop'
    need(finish['selected_artifact_id']==(cand if take else parent)['artifact_id'],'incorrect voting/metric policy')
    need(cfg['gate_eligible'] is eligible and cfg['gate_verdict']==('pass_better' if take else 'retain'),'wrong gate verdict')
    check_scores(cfg,key,gate,prompt)
    need(finish['configuration']['gate_source']==('host_comparable_metrics' if report_summary else 'local_public_validation_for_selection_only'),'missing gate source')
    if a.mode=='default':
        gain=score if t=='A' else -score
        if n==2 and t=='A': need(gain < -1e-8,'worse-candidate refusal not exercised')
        else: need(eligible,'expected independently better candidate; positive/veto path not exercised')
    if t=='C':
        need(cfg['validation_rows_scored']==len(rows) and cfg['validation_complete'] is True,'partial C gate')
        if not report_summary:
            expected='verified_r4_official_starter' if n==1 else 'submission_predictor'
            need(cfg['local_parent_predictor']==expected,'C used wrong parent comparator')
    verification=predict(session+'-nc',t,cand,canddir,rows[:20],ev,sec,False)
    with_context=predict(session+'-wc',t,cand,canddir,rows[:20],ev,sec,True)
    need(verification==with_context,'context-free path changed answers')
    return dict(result,candidate=cand,creation=creation,gate=gate,
                context_free_matches=True,seconds=time.monotonic()-begin),cand,canddir


def one(t):
    folder=a.out/t; rich=a.mode=='enriched'; guard=a.mode=='guards'
    with zipfile.ZipFile(a.r4) as r:
        target,=[n for n in r.namelist() if n.startswith('01-starts/'+t+'/') and n.endswith('.zip')]
        with zipfile.ZipFile(io.BytesIO(r.read(target))) as s:
            info=json.loads(s.read('baseline-info.json')); need(info['dataset_key']==t,'wrong starter')
            p0=folder/'p0'; p0.mkdir(); (p0/'checkpoint.npz').write_bytes(s.read('checkpoint.npz'))
            need('sha256:'+H((p0/'checkpoint.npz').read_bytes())==info['checkpoint_sha256'],'official starter digest mismatch')
            (p0/'baselines').mkdir()
            for path in OFFICIAL_CODE: (p0/path).write_bytes(s.read(path))
            p=artifact('baseline-'+info['id'],p0,official=True)
            train_count=0; rows=[]
            if not guard:
                for split in ('train','validation'):
                    with s.open('public/'+split+'.jsonl') as src,(folder/(split+'.jsonl')).open('wb') as dst:
                        for raw in src:
                            if not raw.strip(): continue
                            row=json.loads(raw); public={k:row[k] for k in ('id','inputs','answer')}
                            if rich and 'meta' in row: public['meta']=row['meta']
                            dst.write((J(public)+'\n').encode())
                            if split=='train': train_count+=1
                            else: rows.append(public)
                need(train_count and rows,'empty R4 split')
                if t=='C': need((train_count,len(rows))==(113089,23049),'wrong C release')
    expected_parent=lineage(p,p0); selected_r1=None; reports=[]
    for n in ((1,2,3) if a.mode=='default' else (1,)):
        ev=folder/('round'+str(n)); ev.mkdir(); view=ev/'data'; view.mkdir()
        active=not guard and n!=3
        need(lineage(p,p0)==expected_parent,'selected parent bytes/ID changed between rounds')
        if n>=2: need(expected_parent==selected_r1,'did not inherit the real selected R1 parent')
        if active:
            shutil.copyfile(folder/'train.jsonl',view/'train.jsonl')
            shutil.copyfile(folder/'validation.jsonl',ev/'validation.pending')
        result,cand,cd=round_(t,n,p,p0,view,rows,ev,train_count if active else 0,rich,a.host_summary or rich,active)
        if active:
            expected={'A':'abc.gas-pair.v1','B':'abc.b.rul-interval.v1' if rich else 'bearing-mode-residual-v1',
                      'C':'abc.c.four-branch.v1' if rich else 'abc.c.regime_residual.v1'}[t]
            for k,v in expected_parent.items():
                if k!='parent_artifact_id' or k in result['creation']:
                    need(k in result['creation'] and result['creation'][k]==v,'wrong submitted '+k)
            need(result['creation']['route']==expected,'unexpected method '+str(result['creation']))
            need((cd/'extension.npz').exists(),'extension not fitted')
            cp=H((cd/'checkpoint.npz').read_bytes()); pp=H((p0/'checkpoint.npz').read_bytes())
            if len(p['artifact']['checkpoint_paths'])==1:
                need(cp!=pp and result['creation']['adam_steps_after']>result['creation']['adam_steps_before'],'no initial Adam resume')
            else:
                need(cp==pp and result['creation']['parent_extension_sha256']==H((p0/'extension.npz').read_bytes()),'extension binding changed')
                need(H((cd/'extension.npz').read_bytes())!=H((p0/'extension.npz').read_bytes()),'extension did not update')
            if result['finish']['selected_artifact_id']==cand['artifact_id']:
                p,p0=cand,cd
        expected_parent=lineage(p,p0)
        need(expected_parent['parent_artifact_id']==result['finish']['selected_artifact_id'],'selected lineage mismatch')
        if n==1: selected_r1=expected_parent.copy()
        result['selected_lineage']=expected_parent; save(ev/'receipt.json',result)
        reports.append(dict(round=n,status='PASS',selected=result['finish']['selected_artifact_id']))
        save(folder/'status.json',dict(task=t,status='RUNNING',rounds=reports))
        print(t,n,'PASS',result.get('creation',{}).get('route'),round(result['seconds'],1),flush=True)
    return dict(task=t,status='PASS',rounds=reports)


def wrap(t):
    folder=a.out/t; folder.mkdir(); status=folder/'status.json'; save(status,dict(task=t,status='RUNNING',rounds=[]))
    try: result=one(t)
    except Exception as exc:
        result=json.loads(status.read_bytes()); result.update(status='FAIL',error=repr(exc),failed_round=len(result['rounds'])+1)
        print(t,'FAIL',repr(exc),flush=True)
    save(status,result); return result


def main():
    global a,IMAGE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',required=True,help='already loaded local tag or image ID')
    parser.add_argument('--r4',type=Path,required=True,help='pinned public R4 ZIP')
    parser.add_argument('--out',type=Path,required=True,help='fresh directory visible to the Docker daemon')
    parser.add_argument('--mode',choices=('default','enriched','guards'),default='default')
    parser.add_argument('--tasks',default='ABC',help='nonrepeating subset of ABC')
    parser.add_argument('--wall-seconds','--wall_seconds',type=int,help='train start-frame budget (default 240; enriched C 800)')
    parser.add_argument('--host-summary',action='store_true',help='send paired host scores at freeze (implicit for enriched)')
    parser.add_argument('--jobs',type=int,choices=(1,2,3),default=1,help='parallel tasks; default 1')
    a=parser.parse_args()
    if not re.fullmatch('[ABC]{1,3}',a.tasks) or len(set(a.tasks))!=len(a.tasks): parser.error('invalid --tasks')
    if a.wall_seconds is not None and a.wall_seconds<1: parser.error('--wall-seconds must be positive')
    need(H(a.r4.read_bytes())==R4_SHA,'R4 SHA-256 mismatch'); a.out.mkdir(parents=True)
    IMAGE=sp.check_output(['docker','image','inspect','--format','{{.Id}}',a.image],timeout=30).decode().strip()
    raw=once('abcv4-describe-'+uuid.uuid4().hex[:8],[IMAGE,'describe'],b'',a.out/'describe.stderr',30)
    desc=json.loads(raw); need(desc==dict(protocol=PROTO,model_access='host_gateway_rpc',sdk='contest_harness',sdk_version='1.0.2',tasks=['classification','regression']),'unexpected describe')
    with ThreadPoolExecutor(max_workers=a.jobs) as pool: result=list(pool.map(wrap,a.tasks))
    ok=all(v['status']=='PASS' for v in result)
    save(a.out/'status.json',dict(passed=ok,mode=a.mode,image=IMAGE,r4_sha256=R4_SHA,wall_seconds=a.wall_seconds,
                                  host_summary=a.host_summary or a.mode=='enriched',describe=desc,tasks=result))
    return 0 if ok else 1


if __name__=='__main__': raise SystemExit(main())
