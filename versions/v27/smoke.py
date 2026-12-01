"""Offline SDK host. Run with Python 3.10+, Docker CLI and a fresh bind-mountable --out."""
import argparse, base64, collections, hashlib, io, json, math, os, re, shutil, subprocess as sp, threading, time, uuid, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R4_SHA = '70c14c9a693683f9ed714c4f15dcba27834cbd1a01f783c40b090a15139b79bc'
J = lambda v: json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
H = lambda b: hashlib.sha256(b).hexdigest()
PROTO = 'contest.harness.workspace.v2'
ARGV = ['python','/app/harness.py','predict']; CLASSES = ['Ethanol','Ethylene','Ammonia','Acetaldehyde','Acetone','Toluene']
FALLBACK = 'verified_metric_fallback'
FORMAL = 'model_decision'
POLICIES = (FALLBACK, FORMAL)
PARENT_REF_STYLES = ('artifact', 'file', 'opaque')
STARTER_DESCRIPTORS = ('three-scripts', 'archive-init')
# Observed R1 parent_artifact_id in work/trial_v25_report.json. IDs are real;
# neither this report nor the R4 ZIP establishes the private platform descriptor.
OFFICIAL_IDS = {'A':'baseline-cpu-a-guide-20261110-v1','B':'baseline-cpu-b-rul-20261110-v1',
                'C':'baseline-cpu-c-guide-20261110-v1'}
PUBLIC_COUNTS = {'A':1244,'B':1679,'C':23049}
INIT_PATH = 'baselines/__init__.py'
INIT_SHA = '3363d6112a78e5b4de3508da13e543708fc6a9019c65f3c8bcecb5178a321d7a'
ROUNDS = {'default': 3, 'enriched': 1, 'guards': 1, 'control': 1, 'ten-round': 10}


def active_round(mode, n):
    return mode != 'guards' and not (mode == 'default' and n == 3)


def check_public_delta(mode, scenario, task, n, gain):
    # Negative control assumes R1 was promoted; veto/empty fixtures can retain R0.
    if mode=='control' or (mode in ('default','ten-round') and (n==1 or n==2 and scenario in ('default','recognized'))):
        worse = (task,n)==('A',2)
        need(gain < -1e-8 if worse else gain > 1e-8, f'{task} R{n}: expected public delta not exercised')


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


def starter_code(descriptor):
    need(descriptor in STARTER_DESCRIPTORS, 'unknown starter descriptor')
    return OFFICIAL_CODE+([INIT_PATH] if descriptor=='archive-init' else [])


def artifact(name,d,official=False,descriptor='three-scripts'):
    files=[dict(path=p.relative_to(d).as_posix(),sha256=H(p.read_bytes()),size_bytes=p.stat().st_size)
           for p in sorted(d.rglob('*')) if p.is_file()]
    cp=['checkpoint.npz']+(['extension.npz'] if (d/'extension.npz').exists() else [])
    code=starter_code(descriptor) if official else []
    if INIT_PATH in code:
        need(H((d/INIT_PATH).read_bytes())==INIT_SHA,'not the pinned R4 package initializer')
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


def fixture_lineage(rec, folder, style, task, origin, opaque_prefix=False):
    actual = lineage(rec, folder)
    full, primary = rec['artifact_sha256'], actual['parent_checkpoint_sha256']
    if style == 'artifact': ref = full
    elif style == 'file': ref = primary
    elif style == 'opaque':
        # Fixture identifier from the issuing slot, not from any artifact bytes or digest.
        token = H(f'offline-opaque-v1:{task}:{origin}'.encode('ascii'))
        need(token not in (primary, full.removeprefix('sha256:')), 'opaque digest collision')
        ref = ('sha256:' if opaque_prefix else '') + token
    else: raise ValueError('unknown parent ref style')
    return dict(actual, parent_artifact_sha256=full, parent_lineage_ref=ref)


def check_parent_config(cfg, ancestry, phase):
    for k in ('parent_artifact_id','parent_checkpoint_sha256','parent_extension_sha256','parent_lineage_ref'):
        need(k in cfg and cfg[k]==ancestry[k],f'incorrect {phase} {k}')


def check_candidate_request(msg, ancestry):
    need(msg['parent_checkpoint_sha256']==ancestry['parent_lineage_ref'] and
         msg['parent_artifact_id']==ancestry['parent_artifact_id'],'wrong candidate_request parent echo')
    check_parent_config(msg['configuration'], ancestry, 'creation')


def unpack(msg, dest):
    dest.mkdir()
    names=[]
    for item in msg['files']:
        p=item['path']; need(p in ('checkpoint.npz','extension.npz') and p not in names,'candidate files not minimal')
        raw=base64.b64decode(item['data_base64'],validate=True)
        (dest/p).write_bytes(raw); names.append(p)
    need('checkpoint.npz' in names and msg['artifact']['checkpoint_paths']==['checkpoint.npz']+(['extension.npz'] if 'extension.npz' in names else []),'manifest/bytes mismatch')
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
    lineage(rec,folder)  # Check the mounted bytes against the receipt, including the official predictor.
    task='classification' if t=='A' else 'regression'
    e=[]
    if context:
        ctx=dict(protocol='contest.predict-context.v1',dataset_key=t,task=task,artifact=rec['artifact'],artifact_id=rec['artifact_id'])
        e=['-e','CONTEST_PREDICTION_CONTEXT='+J(ctx)]
    data=''.join(J(dict(task=task,inputs=r['inputs']))+'\n' for r in rows).encode()
    argv=rec['artifact']['predict_argv']
    return once(name,bind(folder,'/model')+e+['--entrypoint',argv[0],IMAGE,*argv[1:]],data,ev/(name+'.stderr'),sec)


def fixture(t,n,policy,scenario):
    # (wire style, payload, finish reason). Even an apparently complete call/word
    # is not a vote if the gateway says it was truncated.
    if scenario=='empty': return ('empty',None,'stop')
    if scenario=='truncated': return ('tool' if policy==FORMAL else 'text','PROMOTE','length')
    if scenario in ('recognized','veto'):
        vote='RETAIN' if scenario=='veto' else 'PROMOTE'
        if policy==FORMAL: return ('tool',vote,'tool_calls')
        return ('structured' if t!='B' else 'text',vote,'stop')
    if policy==FORMAL: return ('tool','PROMOTE','tool_calls')
    if n==2 and t=='C': return ('text','RETAIN','length')
    if n==2: return ('empty',None,'stop')
    return ('text','No final decision.','stop')


def model_response(call, model, scenario, cap):
    style,value,reason=scenario
    content=J({'decision':value}) if style=='structured' else value
    msg=dict(role='assistant',content=None if style=='tool' else content)
    if style=='tool':
        msg['tool_calls']=[dict(id='tool-'+call,type='function',function=dict(name='record_decision',arguments=J({'decision':value})))]
    tokens=cap if reason=='length' else min(8,cap)
    return dict(id='chatcmpl-'+call,model=model,object='chat.completion',created=0,
                choices=[dict(index=0,message=msg,finish_reason=reason)],
                usage=dict(prompt_tokens=83,completion_tokens=tokens,total_tokens=83+tokens))


def check_tool_request(request):
    tools=request.get('tools')
    need(isinstance(tools,list) and len(tools)==1 and tools[0].get('type')=='function','expected one decision tool')
    func=tools[0]['function']; params=func['parameters']
    need(func['name']=='record_decision' and params['type']=='object' and 'decision' in params['required'] and
         set(params['properties']['decision']['enum'])=={'PROMOTE','RETAIN'},'incorrect record_decision schema')
    need(request.get('tool_choice')==dict(type='function',function=dict(name='record_decision')),'expected named tool_choice')


def fixture_votes(scenario):
    style,value,reason=scenario
    text=value if reason=='stop' and style in ('structured','text') and value in ('PROMOTE','RETAIN') else 'unrecognized'
    tool=value if style=='tool' and reason=='tool_calls' else None
    return text,tool


def expected_selection(policy,scenario,eligible):
    text,tool=fixture_votes(scenario)
    if not eligible: return False,'guardrail'
    if text!='unrecognized': return text=='PROMOTE','model_vote'
    if tool: return tool=='PROMOTE','model_tool'
    if policy==FALLBACK: return True,'metric_fallback'
    return False,'guardrail'


def check_old_rejection(cfg, parent_id, selected_id, count):
    need(cfg.get('gate_reason') in ('unknown_actual_parent_predictor','validation:unknown_actual_parent_predictor')
         and cfg['gate_source']=='unavailable' and cfg['gate_eligible'] is False and cfg['validation_complete'] is False
         and cfg['validation_rows_expected']==count and cfg['validation_rows_scored']==0
         and cfg['gate_parent'] is None and cfg['gate_candidate'] is None and cfg['gate_verdict']=='retain'
         and cfg['selection_source']=='guardrail' and selected_id==parent_id,'expected precise old descriptor rejection')


def check_coverage(cfg,count,parent_id,candidate_id):
    if candidate_id is None:
        # No frozen pair, therefore no inventory or claimed validation result.
        expected=cfg['validation_rows_expected']
        need(count==0 and (expected is None or type(expected) is int and expected==0)
             and type(cfg['validation_rows_scored']) is int and cfg['validation_rows_scored']==0
             and cfg['validation_complete'] is False and cfg.get('validation_parent_id') in (None,parent_id)
             and cfg.get('validation_candidate_id') is None,'spurious empty-release validation')
        return
    for k,v in dict(validation_rows_expected=count,validation_rows_scored=count,validation_complete=True,
                    validation_parent_id=parent_id,validation_candidate_id=candidate_id).items():
        need(k in cfg and type(cfg[k]) is type(v) and cfg[k]==v,f'incorrect {k}: {cfg.get(k)!r} != {v!r}')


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


def round_(t, n, parent, ancestry, folder, view, rows, ev, train_count, rich, report_summary, train_expected):
    begin=time.monotonic(); sec=a.wall_seconds or (800 if rich and t=='C' else 240)
    # Independent streaming prediction can be slower than the in-process gate. Do not charge
    # host oracle time to the submission in the default (no-summary) protocol.
    oracle_sec=max(300,sec)
    session='abcv4-'+uuid.uuid4().hex[:9]; task='classification' if t=='A' else 'regression'
    key='macro_f1' if t=='A' else 'rmse'
    scenario=fixture(t,n,a.policy,a.scenario)
    start=dict(type='start',protocol=PROTO,run_id=session,dataset_key=t,round_index=n,rounds_per_dataset=ROUNDS[a.mode],
        stage_id='offline-smoke',task_contract=dict(dataset_key=t,task=task,metric=key,metric_direction='higher' if t=='A' else 'lower',
            public_projection=dict(train_path='/data/train.jsonl',validation_path='/data/validation.jsonl',
                row_fields=['id','inputs','answer']+(['meta'] if rich else []),source_metadata=rich,validation_rows=len(rows) if train_expected else 0)),
        prompt='Use the current release. This host is an offline simulator.',prompt_version='v4-offline',model_name='Qwen/Qwen3.5-4B',
        max_output_tokens=256,parent_checkpoint_sha256=ancestry['parent_lineage_ref'],parent_artifact=parent,artifacts=[parent],wall_seconds=sec)
    projection=start['task_contract']['public_projection']
    if n==2: del projection['validation_rows']  # Optional in production; the local gate must count the real file.
    transcript=[]; calls=[]; cand=None; creation=None; finish=None; gate=None; canddir=ev/'candidate'
    prompt=''; rpc=None; rpc_seq=0; candidate_echo=None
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
                    check_candidate_request(msg,ancestry)
                    candidate_echo={k:msg[k] for k in ('parent_checkpoint_sha256','parent_artifact_id')}
                    unpack(msg,canddir); cand=artifact(t+'R'+str(n),canddir); creation=msg['configuration']
                    response['artifact_id']=cand['artifact_id']
                    if report_summary:
                        gate=measure(); response['summary']=gate
                    os.replace(ev/'validation.pending',view/'validation.jsonl')
                    transcript.append('candidate_frozen_then_validation_released')
                else:
                    need(not calls and (cand is not None)==train_expected,'wrong model RPC phase')
                    if a.policy==FORMAL: check_tool_request(msg)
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
    cfg=finish['configuration']; tele=cfg['model_receipt']; style,value,reason=scenario
    save(ev/'finish.json',finish)
    need(cfg['train_rows']==train_count and cfg['selection_policy']==a.policy,'training row count or image policy mismatch')
    check_parent_config(cfg,ancestry,'finish')
    text,tool=fixture_votes(scenario)
    parsed=('truncated' if reason=='length' else 'accepted_tool' if tool else 'accepted' if text!='unrecognized'
            else 'empty_final' if style=='empty' else 'no_decision')
    need(tele['call_id']==calls[0] and tele['finish_reason']==reason and tele['parse_status']==parsed,'model receipt mismatch')
    need(cfg['model_choice']==text,'wrong text model choice')
    if tool: need(cfg['model_tool_choice']==tool,'wrong tool vote')
    else: need(cfg.get('model_tool_choice') in (None,'unrecognized'),'invented tool vote')
    if a.expect_descriptor_rejection:
        check_old_rejection(cfg,parent['artifact_id'],finish['selected_artifact_id'],len(rows))
    else:
        check_coverage(cfg,len(rows) if train_expected else 0,parent['artifact_id'],cand['artifact_id'] if cand else None)
    if train_expected and 'validation_rows' not in projection:
        need(cfg['validation_count_source']=='sdk_file_inventory','missing SDK validation file inventory')
    result=dict(status='PASS',transcript=transcript,finish=finish,parent=ancestry,candidate_request_echo=candidate_echo,wall_seconds=sec,
                host_summary_sent=report_summary and train_expected,validation_rows_advertised='validation_rows' in projection,
                fixture=dict(style=style,value=value,finish_reason=reason))
    if not train_expected:
        need(finish['selected_artifact_id']==parent['artifact_id'] and cfg['gate_source']=='unavailable' and cfg['gate_eligible'] is False
             and cfg['selection_source']=='guardrail' and cfg['gate_verdict']=='retain',
             'empty-release guard did not retain actual parent')
        return dict(result,seconds=time.monotonic()-begin),None,None
    if gate is None: gate=measure()
    gate.update(parent_predict_argv=parent['artifact']['predict_argv'],candidate_predict_argv=cand['artifact']['predict_argv'])
    save(ev/'host-gate.json',gate)
    score=gate['metrics'][key]-gate['parent_metrics'][key]; eligible=(score if t=='A' else -score)>1e-8
    if a.expect_descriptor_rejection:
        need(eligible,'old control did not exercise an independently better candidate')
        return dict(result,candidate=cand,creation=creation,gate=gate,seconds=time.monotonic()-begin),cand,canddir
    take,source=expected_selection(a.policy,scenario,eligible)
    need(finish['selected_artifact_id']==(cand if take else parent)['artifact_id'],'incorrect voting/metric policy')
    need(cfg['gate_eligible'] is eligible and cfg['gate_verdict']==('pass_better' if take else 'retain') and cfg['selection_source']==source,
         'wrong gate eligibility/verdict/selection source')
    check_scores(cfg,key,gate,prompt)
    need(finish['configuration']['gate_source']==('host_comparable_metrics' if report_summary else 'local_public_validation_for_selection_only'),'missing gate source')
    check_public_delta(a.mode,a.scenario,t,n,score if t=='A' else -score)
    if not report_summary:
        expected='verified_r4_official_starter' if parent['artifact']['code_paths'] else 'submission_predictor'
        need(cfg['local_parent_predictor']==expected,f'{t} used wrong parent comparator')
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
            for path in starter_code(a.starter_descriptor): (p0/path).write_bytes(s.read(path))
            need('baseline-'+info['id']==OFFICIAL_IDS[t],'unexpected R4 starter id')
            p=artifact(OFFICIAL_IDS[t],p0,official=True,descriptor=a.starter_descriptor)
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
                need(train_count and len(rows)==PUBLIC_COUNTS[t],'incomplete R4 split')
                if t=='C': need((train_count,len(rows))==(113089,23049),'wrong C release')
    def frozen(rec, path, origin): return fixture_lineage(rec,path,a.parent_ref_style,t,origin,a.opaque_prefix)
    origin=0; expected_parent=frozen(p,p0,origin); previous_metrics=None; reports=[]
    for n in range(1,ROUNDS[a.mode]+1):
        ev=folder/('round'+str(n)); ev.mkdir(); view=ev/'data'; view.mkdir()
        active=active_round(a.mode,n)
        need(frozen(p,p0,origin)==expected_parent,'selected parent bytes/ID changed between rounds')
        if active:
            shutil.copyfile(folder/'train.jsonl',view/'train.jsonl')
            shutil.copyfile(folder/'validation.jsonl',ev/'validation.pending')
        result,cand,cd=round_(t,n,p,expected_parent,p0,view,rows,ev,train_count if active else 0,rich,a.host_summary or rich,active)
        if active:
            if previous_metrics is not None:
                need(result['gate']['parent_metrics']==previous_metrics,'parent replay differs from previous selection')
            expected={'A':'abc.gas-pair.v1','B':'abc.b.rul-interval.v1' if rich else 'bearing-mode-residual-v1',
                      'C':'abc.c.four-branch.v1' if rich else 'abc.c.regime_residual.v1'}[t]
            need(result['creation']['route']==expected,'unexpected method '+str(result['creation']))
            need((cd/'extension.npz').exists(),'extension not fitted')
            cp=H((cd/'checkpoint.npz').read_bytes()); pp=H((p0/'checkpoint.npz').read_bytes())
            if len(p['artifact']['checkpoint_paths'])==1:
                need(cp!=pp and result['creation']['adam_steps_after']>result['creation']['adam_steps_before'],'no initial Adam resume')
            else:
                need(cp==pp and result['creation']['parent_extension_sha256']==H((p0/'extension.npz').read_bytes()),'extension binding changed')
                need(H((cd/'extension.npz').read_bytes())!=H((p0/'extension.npz').read_bytes()),'extension did not update')
            result['candidate_lineage']=frozen(cand,cd,n)
            if result['finish']['selected_artifact_id']==cand['artifact_id']:
                p,p0,origin=cand,cd,n
                expected_parent=result['candidate_lineage']
            expected_metrics=result['gate']['metrics' if p is cand else 'parent_metrics']
        else:
            expected_metrics=previous_metrics
        need(expected_parent['parent_artifact_id']==result['finish']['selected_artifact_id'],'selected lineage mismatch')
        if rows:
            # A separate full prediction after finish, also on R3 when train/validation are not released.
            begin=time.monotonic()
            raw=predict('abcv4-selected-'+uuid.uuid4().hex[:9],t,p,p0,rows,ev,max(300,result['wall_seconds']))
            previous_metrics=metrics(t,rows,raw)
            need(previous_metrics==expected_metrics,'selected public replay does not match frozen scores')
            result['selected_metrics']=previous_metrics
            result['seconds']+=time.monotonic()-begin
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
    parser.add_argument('--mode',choices=ROUNDS,default='default',
                        help='default: two active rounds + one empty; ten-round: same R4 in all ten; control: one full public round; guards: empty')
    parser.add_argument('--parent-ref-style',choices=PARENT_REF_STYLES,default='artifact',
                        help='start-frame ref: synthetic full artifact digest (default), bare primary file digest, or independent opaque fixture')
    parser.add_argument('--starter-descriptor',choices=STARTER_DESCRIPTORS,default='three-scripts',
                        help='representative offline R1 descriptor; archive-init also declares the exact R4 package initializer')
    parser.add_argument('--expect-descriptor-rejection',action='store_true',
                        help='old image negative control only: archive-init, control mode, model_decision, no summary')
    parser.add_argument('--opaque-prefix',action='store_true',help='include the literal sha256: prefix on opaque refs')
    parser.add_argument('--policy',choices=POLICIES,default=FALLBACK,help='expected image policy (never passed to submission)')
    parser.add_argument('--scenario',choices=('default','recognized','veto','empty','truncated'),default='default',
                        help='default: unusable text or formal named tool vote; use --mode control for a single-round contrast')
    parser.add_argument('--tasks',default='ABC',help='nonrepeating subset of ABC')
    parser.add_argument('--wall-seconds','--wall_seconds',type=int,help='train start-frame budget (default 240; enriched C 800)')
    parser.add_argument('--host-summary',action='store_true',help='send paired host scores at freeze (implicit for enriched)')
    parser.add_argument('--jobs',type=int,choices=(1,2,3),default=1,help='parallel tasks; default 1')
    a=parser.parse_args()
    if a.expect_descriptor_rejection and not (a.starter_descriptor=='archive-init' and a.mode=='control' and
            a.policy==FORMAL and a.scenario in ('default','recognized') and not a.host_summary):
        parser.error('--expect-descriptor-rejection needs archive-init, control, model_decision, a PROMOTE fixture and no summary')
    if a.opaque_prefix and a.parent_ref_style!='opaque': parser.error('--opaque-prefix requires --parent-ref-style=opaque')
    if not re.fullmatch('[ABC]{1,3}',a.tasks) or len(set(a.tasks))!=len(a.tasks): parser.error('invalid --tasks')
    if a.wall_seconds is not None and a.wall_seconds<1: parser.error('--wall-seconds must be positive')
    need(H(a.r4.read_bytes())==R4_SHA,'R4 SHA-256 mismatch'); a.out.mkdir(parents=True)
    IMAGE=sp.check_output(['docker','image','inspect','--format','{{.Id}}',a.image],timeout=30).decode().strip()
    raw=once('abcv4-describe-'+uuid.uuid4().hex[:8],[IMAGE,'describe'],b'',a.out/'describe.stderr',30)
    desc=json.loads(raw); need(desc==dict(protocol=PROTO,model_access='host_gateway_rpc',sdk='contest_harness',sdk_version='1.0.2',tasks=['classification','regression']),'unexpected describe')
    with ThreadPoolExecutor(max_workers=a.jobs) as pool: result=list(pool.map(wrap,a.tasks))
    ok=all(v['status']=='PASS' for v in result)
    save(a.out/'status.json',dict(passed=ok,mode=a.mode,policy=a.policy,scenario=a.scenario,image=IMAGE,r4_sha256=R4_SHA,wall_seconds=a.wall_seconds,
                                  parent_ref_style=a.parent_ref_style,opaque_prefix=a.opaque_prefix,starter_descriptor=a.starter_descriptor,
                                  expect_descriptor_rejection=a.expect_descriptor_rejection,
                                  host_summary=a.host_summary or a.mode=='enriched',describe=desc,tasks=result))
    return 0 if ok else 1


if __name__=='__main__': raise SystemExit(main())
