"""In-image wiring test with SDK ParentView. Worker is replaced ONLY in this test process."""
import hashlib,json,shutil,sys
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0,'/app')
import contest_submission as s
from contest_harness.round import ParentView

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def parent(cp,identifier):
    ad=dict(checkpoint_paths=['checkpoint.npz'],code_paths=[],predict_argv=s.v4.PREDICT)
    obj=ParentView(dict(parent_checkpoint_sha256='host-opaque-lineage-ref',parent_artifact=dict(artifact_id=identifier,artifact=ad,files=[dict(path='checkpoint.npz',sha256=digest(cp))])))
    obj.root=cp.parent; return obj

class TestRound:
    dataset_key='A'; task=dict(task='classification',public_projection={'validation_rows':1244}); wall_seconds=120; model_name='offline'; max_output_tokens=128
    def __init__(self,p,index):
        self.parent=p; self.round_index=index; self.call_ids=[]; self.submitted=False; self.data=self
    def training_rows(self):
        with Path('/source/train.jsonl').open() as f:
            yield from map(json.loads,f)
    def validation_rows(self):
        assert self.submitted
        with Path('/source/validation.jsonl').open() as f:
            yield from map(json.loads,f)
    def submit_candidate(self,out,**kw):
        assert not self.submitted and kw['checkpoint_paths']==['checkpoint.npz'] and digest(out/'checkpoint.npz')==digest(Path('/frozen/checkpoint.npz'))
        self.submitted=True;self.creation=kw['configuration'];return dict(artifact_id='offline-verified-candidate',summary={})
    def model(self,messages,**opts):
        assert opts['max_tokens']<=self.max_output_tokens
        self.call_ids.append('fixture-1');return NS(call_id='fixture-1',response={'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':'PROMOTE'}}]})
    def finish(self,**kw):self.result=kw

history=[]
def frozen_worker(t,src,cp,ext,out,sha,index,wall,remaining):
    assert t=='A' and ext is None and sha==digest(cp) and remaining>0
    rows=[json.loads(l) for l in src.read_bytes().splitlines()];assert len(rows)==445 and all(set(row)=={'inputs','answer'} for row in rows)
    history.append((index,sha,s.a_worker.recipe(sha,index)))
    if index==2:raise ValueError('fixture intentionally supplies no next candidate')
    shutil.copyfile('/frozen/checkpoint.npz',out/'checkpoint.npz')

s.worker=frozen_worker
p0=parent(Path('/initial/checkpoint.npz'),'official-start'); r1=TestRound(p0,1);s.train(r1)
assert r1.result['selected_artifact_id']=='offline-verified-candidate' and r1.creation['route']=='v21.a.rare3x' and r1.creation['weighted_rows']==653
r2=TestRound(parent(Path('/frozen/checkpoint.npz'),r1.result['selected_artifact_id']),2);s.train(r2)
assert r2.result['selected_artifact_id']==r1.result['selected_artifact_id'] and not r2.submitted and history[1][2][0] is False
print(json.dumps(dict(no_fit=True,simulation='pre-existing candidate substituted at worker boundary; SDK ParentView real',rounds=history,scored=r1.result['configuration']['validation_rows_scored'],parent=r1.result['configuration']['gate_parent'],candidate=r1.result['configuration']['gate_candidate'],second_round_select=r2.result['selected_artifact_id'])))
