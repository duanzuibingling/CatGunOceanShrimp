"""Audit Docker image archive against an allowlisted application tree; no extract."""
import argparse, hashlib, io, json, posixpath, re, tarfile
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('app',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
sha=lambda b:hashlib.sha256(b).hexdigest()

def require(ok,msg):
    if not ok: raise ValueError(msg)

def digest(f): return hashlib.file_digest(f,'sha256').hexdigest()

def normalize(n):
    while n.startswith('./'): n=n[2:]
    require(not n.startswith('/') and '\\' not in n and '..' not in n.split('/'), f'unsafe tar path: {n}')
    return n.rstrip('/')

with tarfile.open(a.archive,'r:') as outer:
    names=[normalize(m.name) for m in outer.getmembers()]
    require(len(names)==len(set(names)), 'duplicates in outer tar')
    for m in outer.getmembers():
        n=normalize(m.name)
        require(m.isdir() or m.isfile(), f'invalid outer type: {n}')
        if m.isfile() and n.startswith('blobs/sha256/'):
            with outer.extractfile(m) as f: require(digest(f)==n.rsplit('/',1)[1], 'blob digest mismatch '+n)
    docker=json.load(outer.extractfile('manifest.json')); require(len(docker)==1,'one image required')
    entry=docker[0]; config=json.load(outer.extractfile(entry['Config'])); image_id=entry['Config'].rsplit('/',1)[-1]
    require(config['os']=='linux' and config['architecture']=='amd64' and config['config']['Entrypoint']==['python','/app/harness.py'],'bad image identity/entrypoint')
    require(not config['config'].get('Cmd') and config['config']['WorkingDir']=='/app','unexpected default command/cwd')
    env=config['config']['Env']; require(not any(re.match(r'(?i)(CONTEST_|.*(?:TOKEN|PASSWORD|SECRET|API_KEY))',v) for v in env),'credentials or contest overrides in ENV')
    policies=[v.partition('=')[2] for v in env if v.startswith('ABC_GATE_POLICY=')]
    require(len(policies)==1 and policies[0] in ('model_decision','verified_metric_fallback'), 'unknown gate policy')
    require(config['config']['Labels'].get('org.abc.gate-policy')==policies[0], 'gate policy label differs from runtime')
    app={}; data_like=[]; layers=[]; all_files=set(); dependency_resources={}
    allowed_dependency_resources={
        'usr/local/lib/python3.12/ensurepip/_bundled/pip-25.0.1-py3-none-any.whl',
        'usr/local/lib/python3.12/lib2to3/Grammar3.12.16.final.0.pickle',
        'usr/local/lib/python3.12/lib2to3/PatternGrammar3.12.16.final.0.pickle',
        'usr/local/lib/python3.12/site-packages/scipy/stats/_sobol_direction_numbers.npz',
    }
    forbidden_suffixes={'.npz','.npy','.jsonl','.safetensors','.pt','.pth','.pkl','.pickle','.joblib','.ckpt','.parquet','.xlsx','.nc','.onnx','.h5','.whl'}
    for item in entry['Layers']:
        count=0; by_layer=set()
        with outer.extractfile(item) as fp, tarfile.open(fileobj=fp,mode='r|*') as layer:
            for m in layer:
                n=normalize(m.name); require(n not in by_layer or m.isdir(), 'duplicate layer member '+n); by_layer.add(n)
                if m.isdir(): continue
                count+=1; all_files.add(n)
                base=posixpath.basename(n); suffix=posixpath.splitext(base)[-1].lower()
                if suffix in forbidden_suffixes and not (suffix=='.pth' and n.startswith('usr/local/lib/python3.12/site-packages/') and base=='distutils-precedence.pth'):
                    if n in allowed_dependency_resources and m.isfile():
                        with layer.extractfile(m) as f: dependency_resources[n]=digest(f)
                    else:
                        data_like.append(n)
                if re.search(r'(^|/)(id_rsa|id_ed25519|\.env|\.netrc|\.aws|\.ssh|\.git|validation\.jsonl|train\.jsonl)(/|$)',n):
                    data_like.append(n)
                if n.startswith('app/'):
                    require(m.isfile() and n not in app, 'unsafe or overlaid app member '+n)
                    with layer.extractfile(m) as f: app[n[4:]]=digest(f)
                if n.split('/',1)[0] in ('data','model','previous','state','workspace'):
                    data_like.append(n)
        layers.append({'member':item,'files_or_links':count,'tar_member_bytes':outer.getmember(item).size})
    require(not data_like, f'Unexpected model/data/credential-like files: {data_like[:50]} ({len(data_like)} hits)')
    expected={'/'.join(f.relative_to(a.app).parts):sha(f.read_bytes()) for f in a.app.rglob('*') if f.is_file()}
    require(all(n.endswith('.py') for n in expected) and app==expected, 'app differs from allowlist')
    require(sum('contest_harness-1.0.2.dist-info/METADATA' in n for n in all_files)==1,'SDK not installed')
    for x in ('numpy','scipy','lightgbm'):
        require(any(f'/{x}-' in n and ('LICENSE' in n or 'COPYING' in n) for n in all_files),'missing dependency licenses for '+x)
    require({'usr/share/doc/libgomp1', 'usr/share/doc/gcc-14-base/copyright'} <= all_files,'OpenMP copyright file absent')
    with a.archive.open('rb') as f: tar_sha=digest(f)
    result=dict(passed=True,bytes=a.archive.stat().st_size,sha256=tar_sha,image_id='sha256:'+image_id,repo_tags=entry['RepoTags'],
                architecture='linux/amd64',entrypoint=config['config']['Entrypoint'],layers=layers,selection_policy=policies[0],
                app_files=app,dependency_resources=dependency_resources,embedded_model_data_credential_path_hits=data_like)
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8'); print(a.out)
