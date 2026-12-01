"""Identify supported parent predictors using SDK-mounted bytes, not a round digest."""
from pathlib import PurePosixPath


STARTERS = {
    'A': ('baseline-cpu-a-guide-20261110-v1', 'fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757'),
    'B': ('baseline-cpu-b-rul-20261110-v1', 'c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4'),
    'C': ('baseline-cpu-c-guide-20261110-v1', '98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e'),
}
# Published CPU starter packages have identical prediction code, but some B
# training, test and documentation files differ from A/C.
FILES = {
    'baselines/data.py': '6099e312829ac3aaf48209ec1f618532c4a8552fedf73f09cf31c8876261db65',
    'baselines/model.py': '325026d80747eb36f39c8df1be02b640ae21b3cd082827c66aacbdf273dd61c5',
    'baselines/predict.py': '80e6787cd862dfefd85cd6bfcd73b5577dd90e202dd3d5bb9f18a52761807452',
    'baselines/__init__.py': '3363d6112a78e5b4de3508da13e543708fc6a9019c65f3c8bcecb5178a321d7a',
    'baselines/train.py': '77043a0a944efff434a690fbe4749e9fe5601c38f98e58df116a2ef6ba13ba0a',
    'baselines/tests/test_baselines.py': '48ba0e64a2ac0653a9e403dba973fefef640e8336e3a117f4a01ca37cef2e717',
    'baselines/configs/A.json': 'a358949911cfcb38b5d483acad41843243fe264b26f0470e1c64c495da4ab202',
    'baselines/configs/B.json': '7713f9e6be1de10b93932d8cb768808c3b3614f584cda74707eb36580d480290',
    'baselines/configs/C.json': 'bbdfc7cac9cea81fe578db9ab1e1b398140723bb1c70353d9a9de4544187f4d3',
    'baselines/README.md': '7609de3678ea30123b247b03189472fca658c3c3bcc80457b024c92baffce62a',
    'baselines/requirements.txt': 'e77e7045d01a9431264f9262c6b199d8e7988c139276a5266a3cf689588ad66e',
}
CORE = {'baselines/data.py', 'baselines/model.py', 'baselines/predict.py'}
B_OVERRIDES = {
    'baselines/docs/A.md': 'bf5c38e346e0edd50d0e1df9649ab6183110e4ca46fc4dcab54785255d060b0d',
    'baselines/docs/B.md': '9cfe5fda1ba7117703cd11263ed87d49ecffffe2584f2edc221a81304ebe1045',
    'baselines/docs/C.md': '3044f9db05e71928ed2bff8e1f37e90c51a4515433e4cd52c9c5f1063f79ec41',
    'baselines/docs/TRAINING_GUIDE.md': '3448a764e890546b9e79c791c0d263cc5f8af8319d432a7778d581e97350e5e8',
    'baselines/README.md': '2e680d4ece2aa7f74783d239d240a48f31fad54211118655ae0c174a6e7b9cf6',
    'baselines/configs/B.json': 'ecbee0f2dd0a6ec9b262f1fd830f8031b79b202cebfd56c12e47f10b19c87b06',
    'baselines/tests/test_baselines.py': 'f3feaa85a513225e78ee5fb7664e3d4c00e7da63c8a6923e26fa27db16dab57b',
    'baselines/train.py': '6257f0b13f1f0614f06f602ae59fa3da4d6e242497cf7e98ae7dece878d38a6b',
}
# Non-executable documents may also be declared by an official starter. They
# are not predictors or training inputs. Only accept their exact package bytes.
DOCS = {
    'START.md': ('83635bfc5b0abef76643f915121176d9b6c77a510441b9670e6d493be84e94ad','79887c2a06e2216018587a1d817a77292f9b599d16f50f91528f858ffaa0f9f5','e2e9116fe71a344f5d00040e2f7ee34711fee9190a00d1d020a3157b2944fddb'),
    'TASK.md': ('bf5c38e346e0edd50d0e1df9649ab6183110e4ca46fc4dcab54785255d060b0d','9cfe5fda1ba7117703cd11263ed87d49ecffffe2584f2edc221a81304ebe1045','3044f9db05e71928ed2bff8e1f37e90c51a4515433e4cd52c9c5f1063f79ec41'),
    'TRAINING_GUIDE.md': ('3448a764e890546b9e79c791c0d263cc5f8af8319d432a7778d581e97350e5e8',)*3,
    'baseline-info.json': ('b1c153e293e52557855e2cd6b0a1bb730674a00e54055070ff45e5e9b1014da8','9397c73820cc4974cbdedfcd7c43b5912ac00b2950df4d789f286cc6df3db35c','59fa764ce82421cef46b139710fcd0234078add55c8339e793ed54b5dd6714ad'),
    'training.json': ('b777b81418df1d181aeaed3ec17a5e0cb8af7a93b2c545f321f98ef59ca5ebb9','969147417d96ad86d4d5d2ef1811099ac878ea8991635e963590408d19b2fbd7','026a024b313080688bc43a3046f8a843935d8b70d69f50202039541f46a45796'),
    'history.jsonl': ('247e260ff79452ee0b9411d3a1fd2e5f414b5e1f83e9b39156317279041261b1','039f9ee34ac4ac57f83c15ad9f1dd279dcd9a88b681996c6de65e07ac8ad9521','78ceda04816568804a19dceb8ad438fed872612adaf81e3b3662d57e4c1264da'),
}


def identify(parent, task, digest, extension, sha, trace):
    d = parent.descriptor
    paths, code, argv = (d.get(k) for k in ('checkpoint_paths', 'code_paths', 'predict_argv'))
    def result(reason, kind=None):
        trace['parent_check'] = reason
        return kind

    if not isinstance(paths, list) or not isinstance(code, list) or not all(isinstance(x, str) for x in paths + code):
        return result('invalid_declaration')
    if len(set(paths + code)) != len(paths + code):
        return result('duplicate_declaration')
    trace.update(parent_code_files=len(code), parent_checkpoint_files=len(paths))
    ck = [x for x in paths if PurePosixPath(x).name == 'checkpoint.npz']
    ex = [x for x in paths if PurePosixPath(x).name == 'extension.npz']
    if len(ck) != 1 or len(ex) != int(extension):
        return result('checkpoint_layout')
    rest = [p for p in paths if p not in ck + ex] + code
    # Normalize only known interpreter spelling and harmless interpreter flags.
    args = list(argv) if isinstance(argv, list) and all(isinstance(v, str) for v in argv) else []
    python = bool(args and args.pop(0) in ('python','python3','/usr/local/bin/python','/usr/local/bin/python3','/usr/bin/python3'))
    while python and args and args[0] in ('-u','-B'):
        args.pop(0)
    own = python and args == ['/app/harness.py', 'predict']
    expected_id, expected_sha = STARTERS.get(task, (None,None))
    if parent.artifact_id in {v[0] for v in STARTERS.values()}:
        if parent.artifact_id != expected_id or digest != expected_sha or extension:
            return result('starter_identity_disagreement')
    if own and not rest:
        return result('image_entrypoint', 'submission_predictor')

    if extension or expected_sha is None or digest != expected_sha:
        return result('not_pinned_starter')
    named = parent.artifact_id == expected_id
    if not named and any(parent.artifact_id == other[0] for other in STARTERS.values()):
        return result('starter_task_disagreement')

    # An unlisted executable is never run. Check every supplied source against the
    # official distribution even if the host's artifact ID and weights both match.
    pins = FILES | (B_OVERRIDES if task == 'B' else {})
    if named:
        pins.update({p: digests['ABC'.index(task)] for p, digests in DOCS.items()})
    def member(path):
        # SDK paths can be nested inside a bundle; never translate them when
        # opening files. Only normalize for lookup in the public source registry.
        if '/baselines/' in path:
            return 'baselines/' + path.rsplit('/baselines/', 1)[1]
        if path in pins:
            return path
        name = PurePosixPath(path).name
        if named and name in DOCS:
            return name
        return 'baselines/' + path if 'baselines/' + path in pins else path
    members = [member(p) for p in rest]
    if len(members) != len(set(members)) or any(p not in pins for p in members):
        return result('unrecognized_starter_file')
    opaque = argv is None or argv == []
    cp = ck[0]
    def mounted(name): return (name, './'+name, '/model/'+name)
    scripts = {s for p in ['baselines/predict.py', *(p for p in rest if member(p) == 'baselines/predict.py')] for s in mounted(p)}
    direct = (python and len(args) == 3 and args[0] in scripts and
              args[1] == '--checkpoint' and args[2] in mounted(cp))
    module = (python and len(args) == 4 and args[:3] == ['-m','baselines.predict','--checkpoint'] and args[3] in mounted(cp))
    trace['parent_entry_kind'] = ('script' if direct else 'module' if module else 'image' if own else
                                  'host_implicit' if opaque else 'other')
    if not ((direct or module) and (named or CORE.issubset(members)) or named and (own or opaque)):
        return result('unrecognized_starter_entrypoint')
    if any(sha(parent.path(p)) != pins[m] for p, m in zip(rest, members, strict=True)):
        return result('starter_source_disagreement')
    return result('starter_id_and_bytes' if named else 'starter_code_and_bytes', 'verified_r4_official_starter')
