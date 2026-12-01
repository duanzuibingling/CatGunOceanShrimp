import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'context/app'))
from parent_identity import B_OVERRIDES, DOCS, FILES, STARTERS, identify


class StarterContract(unittest.TestCase):
    def kind(self, task='A', *, code=(), argv=(), paths=('checkpoint.npz',), id_=None,
             digest=None, extension=False, edit=None):
        name, pin = STARTERS[task]
        files = FILES | (B_OVERRIDES if task == 'B' else {}) | {k: v['ABC'.index(task)] for k,v in DOCS.items()}
        supplied = {k: v for k, v in files.items()}
        if edit: supplied.update(edit)
        trace = {}
        p = NS(artifact_id=name if id_ is None else id_, path=lambda x: x,
               descriptor=dict(checkpoint_paths=list(paths), code_paths=list(code), predict_argv=list(argv)))
        kind = identify(p, task, pin if digest is None else digest, extension, lambda k: supplied[k], trace)
        return kind, trace['parent_check']

    def test_published_sources_and_auxiliary_files_in_either_role(self):
        for task in STARTERS:
            k = self.kind(task, code=sorted(FILES), paths=('checkpoint.npz', 'baseline-info.json'),
                          argv=('python3', '-B', '-m', 'baselines.predict', '--checkpoint','/model/checkpoint.npz'))
            self.assertEqual(k, ('verified_r4_official_starter','starter_id_and_bytes'))

    def test_implicit_host_starter_requires_id_and_checkpoint(self):
        for task in STARTERS:
            self.assertEqual(self.kind(task)[0], 'verified_r4_official_starter')
            self.assertIsNone(self.kind(task, id_=STARTERS[task][0]+'-copy')[0])
            self.assertIsNone(self.kind(task, digest='0'*64)[0])
        self.assertIsNone(self.kind('B', id_=STARTERS['C'][0])[0])

    def test_different_executable_changed_source_and_unlisted_files_do_not_pass(self):
        self.assertIsNone(self.kind(argv=('python','/model/custom.py'))[0])
        self.assertIsNone(self.kind(code=('baselines/predict.py',),edit={'baselines/predict.py':'0'*64})[0])
        self.assertIsNone(self.kind(code=('baselines/model.py','baselines/other.py'))[0])
        self.assertIsNone(self.kind(code=('baselines/data.py','baselines/data.py'))[0])
        self.assertIsNone(self.kind(paths=('checkpoint.npz','extension.npz'),extension=True)[0])
        self.assertIsNone(self.kind(paths=('checkpoint.npz','unknown.npz'))[0])

    def test_submitted_child_is_not_reinterpreted_as_starter(self):
        own=('python3','/app/harness.py','predict')
        self.assertEqual(self.kind(id_='round-1', digest='f'*64, argv=own, paths=('checkpoint.npz','extension.npz'),
                                   extension=True)[0], 'submission_predictor')
        self.assertIsNone(self.kind(id_='round-1', argv=own, code=('custom.py',))[0])
