"""Controlled late replies, real default container CLI and fits. The host alone enforces its safety timeout."""
from pathlib import Path
import subprocess, json, time, threading, uuid, shutil, os, sys
from acceptance import host, here, root, compare
out=here/'evidence'/'late-s01';out.mkdir(); view=out/'view';view.mkdir();os.link(host.src/'train.jsonl',view/'train.jsonl');parent=host.read(host.template)['parent_artifact'];folder=root/'audit-c-tail-20261130-113005/official-parent';host.verify(parent,folder)
image=(here/'evidence/image.id').read_text().strip();name='audit-'+uuid.uuid4().hex[:12];frame=host.read(host.template);frame.update(run_id=name,round_index=1,wall_seconds=12,parent_artifact=parent,parent_checkpoint_sha256=parent['artifact_sha256'],artifacts=[parent]);host.save(out/'start.json',frame)
cmd=host.docker(name);cmd[cmd.index('--cpus')+1]='4';cmd+=host.bind(view,'/data')+host.bind(folder,'/previous')+[image,'train'];host.save(out/'command.json',cmd);ev=[];start=time.monotonic();now=lambda:round(time.monotonic()-start,3);cid=None;call='local-vote-'+name; cfg=None;seq=[]
with (out/'stderr.txt').open('wb') as err:
 p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err);timer=threading.Timer(75,lambda: subprocess.run(['docker','rm','-f',name],capture_output=True));timer.daemon=True;timer.start()
 def tx(msg):p.stdin.write((json.dumps(msg,separators=(',',':'))+'\n').encode());p.stdin.flush();ev.append([msg['type'],now()])
 try:
  tx(frame)
  for line in p.stdout:
   m=json.loads(line);k=m['type'];seq.append(k);ev.append([k,now()]);
   if k=='candidate_request':
    assert not cid and m['parent_artifact_id']==parent['artifact_id'] and not (view/'validation.jsonl').exists();cold=host.freeze(m,out/'candidate',1);cid=cold['artifact_id'];assert cold['files'] and compare(folder,out/'candidate')['stage']=='R4guard'
    # Deliberately hold the complete request a full 14s (greater than the entire
    # 12s advertised wall), independent of training duration and process startup.
    time.sleep(14);os.link(host.src/'validation.jsonl',view/'validation.jsonl');tx(dict(type='candidate_response',id=m['id'],artifact_id=cid,summary={}))
   elif k=='model_request':
    assert cid;time.sleep(2);tx(dict(type='model_response',id=m['id'],call_id=call,response={'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':'PROMOTE'}}]}))
   elif k=='round_complete':
    f=m['record'];cfg=f['configuration'];assert f['model_call_ids']==[call] and f['selected_artifact_id']==cid and cfg['validation_complete'] is True and cfg['validation_rows_scored']==cfg['validation_rows_expected']==23049;assert cfg['gate_candidate']<50 and cfg['gate_eligible'];time.sleep(2);tx(dict(type='round_ack',accepted=True));break
   else:raise ValueError(k)
  p.stdin.close();assert p.stdout.read()==b'';rc=p.wait(timeout=5);assert rc==0 and seq==['candidate_request','model_request','round_complete'];host.save(out/'result.json',dict(image=image,cpus=4,wall_hint=12,candidate_delay_from_request_s=14,model_delay_s=2,ack_delay_s=2,events=ev,exit_code=rc,rows=cfg['validation_rows_scored'],selected=cid,rmse=cfg['gate_candidate'],seconds=now()));print(ev,rc,cfg['gate_candidate'])
 finally:
  timer.cancel();
  if p.poll() is None:subprocess.run(['docker','rm','-f',name],capture_output=True);p.wait(timeout=10)
