"""Verify base lineage, every blob and the strict allowlist of final layer content."""
import argparse,hashlib,io,json,posixpath,re,tarfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('base',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
app=Path(__file__).resolve().parents[1]/'context/app'
def digest(f): return hashlib.file_digest(f,'sha256').hexdigest()
def filehash(p):
    with p.open('rb') as f:return digest(f)
def need(ok,m):
    if not ok: raise ValueError(m)
need(filehash(a.base)=='428438c40674f6753e457c45025a99e079e1c0039f0e4ff012e60614acccf883','unexpected base tar')
with tarfile.open(a.base,'r:') as t: base=json.load(t.extractfile('manifest.json'))[0]
expected={p.relative_to(app).as_posix():filehash(p) for p in app.rglob('*') if p.is_file()}; observed={};runtime={}
black={'.npz','.npy','.safetensors','.pth','.pt','.pkl','.pickle','.ckpt','.whl','.jsonl','.csv','.onnx','.h5','.parquet','.zip','.tar','.xlsx','.exe','.pem','.key'}
with tarfile.open(a.archive,'r:') as t:
    names=t.getnames();need(len(names)==len(set(names)),'duplicate outer name')
    for e in t.getmembers():
        need(not e.name.startswith('/') and '..' not in e.name.split('/') and (e.isfile() or e.isdir()),'bad archive entry')
        if e.isfile() and e.name.startswith('blobs/sha256/'):
            with t.extractfile(e) as f:need(digest(f)==e.name.split('/')[-1],'blob hash mismatch')
    manifests=json.load(t.extractfile('manifest.json'));need(len(manifests)==1,'multi-image tar');m=manifests[0];cfg=json.load(t.extractfile(m['Config']));layers=m['Layers'];nb=len(base['Layers'])
    need(layers[:nb]==base['Layers'] and len(layers) in (nb+2,nb+3),'unexpected layers');need(cfg['architecture']=='amd64' and cfg['os']=='linux' and cfg['config']['Entrypoint']==['python','/app/harness.py'] and not cfg['config'].get('Cmd'),'container contract')
    need(not any(re.match(r'(?i)(CONTEST_|.*(?:TOKEN|PASSWORD|SECRET|API_KEY))',v) for v in cfg['config']['Env']),'credential ENV')
    for i,l in enumerate(layers[nb:]):
        with t.extractfile(l) as fp,tarfile.open(fileobj=fp,mode='r|*') as lt:
            for e in lt:
                name=e.name.removeprefix('./'); path=Path(name);need(not name.startswith('/') and '\\' not in name and '..' not in name.split('/'),'unsafe path')
                if i==2: need(e.isdir() and name.rstrip('/')=='etc','unexpected verification-layer content')
                if e.isdir():continue
                need(path.suffix.lower() not in black and not re.search(r'(?:^|/)(?:\.git|\.env|\.ssh|\.netrc|credentials|train\.jsonl|validation\.jsonl)(?:/|$)',name),'unexpected payload '+name)
                if i==1:
                    need(name.startswith('app/') and name[4:] in expected and e.isfile() and name[4:] not in observed,'unexpected app '+name)
                    with lt.extractfile(e) as f:observed[name[4:]]=digest(f)
                else:
                    need(name.startswith('opt/v16/') and ('/site-packages/' not in name or re.search(r'/site-packages/numpy(?:/|\.libs/|-2\.0\.2\.dist-info/)',name)),'unexpected runtime '+name)
                    if e.issym():need(not e.linkname.startswith('/') and '..' not in e.linkname.split('/'),'invalid symlink'); continue
                    need(e.isfile(),'invalid runtime member');runtime[name]=e.size
    need(observed==expected,'application allowlist mismatch');need(any('numpy-2.0.2.dist-info/LICENSE' in n for n in runtime),'NumPy license missing')
need(a.archive.stat().st_size<2_000_000_000,'submission size exceeds bound')
result=dict(passed=True,sha256=filehash(a.archive),bytes=a.archive.stat().st_size,image_id='sha256:'+m['Config'].split('/')[-1],base_layers=nb,extra_layers=len(layers)-nb,source_sha256=observed,v16_runtime_files=len(runtime),model_or_data_hits=0,base_sha256=filehash(a.base))
a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(result['sha256'],result['bytes'])
