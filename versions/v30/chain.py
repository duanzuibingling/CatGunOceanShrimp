"""Rounds 2..10 following the selected, already measured R1. Same public release, not independent drift stages."""
from acceptance import here, root, host, compare
from pathlib import Path
import json
image=(here/'evidence/image.id').read_text().strip();host.p=here/'evidence/chain';host.p.mkdir(exist_ok=False);orig=host.docker
host.docker=lambda name:[('4' if x=='2' else x) for x in orig(name)];host.cmparr=compare
first=here/'evidence/measured-r1/fullhost-r1'; ref=host.read(first/'receipt.json');parent=ref['candidate'];folder=first/'candidate';report=[];assert parent['artifact_id']==ref['finish']['selected_artifact_id'] and ref['exit_code']==0 and ref['image']==image
for n in range(1,11):
 if n==1: r=ref
 else:
  actual=parent['artifact_id'];parent,folder=host.runround('chain',n,parent,folder,image,60);r=host.read(host.p/('chain-r'+str(n))/'receipt.json');assert r['finish']['configuration']['actual_parent_id']==actual and r['finish']['selected_artifact_id']==parent['artifact_id'];assert r['image']==image
 f=r['finish'];c=f['configuration'];assert r['exit_code']==0 and f['model_call_ids'] and c['validation_rows_scored']==c['validation_rows_expected']==23049 and c['validation_complete'] and r.get('candidate');v=c['gate_candidate'] if f['selected_artifact_id']==r['candidate']['artifact_id'] else c['gate_parent']; report.append(dict(n=n,actual=c['actual_parent_id'],candidate=r['candidate']['artifact_id'],select=f['selected_artifact_id'],route=c['route'],exit_code=r['exit_code'],rows=c['validation_rows_scored'],rmse=v,seconds=r['seconds']));host.save(host.p/'results.json',report);print(n,v,flush=True)
