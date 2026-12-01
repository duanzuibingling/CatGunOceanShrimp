"""Mounted parent and lineage protocol tests; synthetic bytes, no Docker or host."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'context/app'),
                str(ROOT / 'context/wheels/contest_harness-1.0.2-py3-none-any.whl')]
from contest_harness.errors import HarnessError
from contest_harness.protocol import PROTOCOL
from contest_harness.round import Round
import contest_submission as submission


CP = 'base/checkpoint.npz'
EXT = 'updates/extension.npz'
OPAQUE = 'host-lineage:example/42'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def make_receipt(root, paths):
    files = []
    for name in sorted(set(paths)):
        data = ('synthetic bytes for ' + name).encode()
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        files.append(dict(path=name, sha256=digest(data), size_bytes=len(data)))
    artifact = dict(checkpoint_paths=list(paths), code_paths=[], predict_argv=['synthetic-predict'])
    manifest = json.dumps(dict(artifact=artifact, files=files), sort_keys=True, separators=(',', ':'))
    return dict(artifact_id='synthetic-parent', artifact=artifact, files=files,
                artifact_sha256='sha256:' + digest(manifest.encode()))


def start(root, receipt, lineage=OPAQUE, *replies):
    frame = dict(type='start', protocol=PROTOCOL, prompt='fixture', prompt_version='1',
                 dataset_key='A', round_index=2, task_contract={}, model_name='fixture',
                 max_output_tokens=32, artifacts=[], parent_artifact=receipt,
                 parent_checkpoint_sha256=lineage)
    wire = io.StringIO(''.join(json.dumps(msg) + '\n' for msg in (frame, *replies)))
    output = io.StringIO()
    rnd = Round.start(wire, output)
    rnd.parent.root = root  # Only the mount location changes; ParentView.path is real.
    return rnd, output


class ParentLineageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'previous'

    def test_resolves_declared_files_independently_of_round_lineage(self):
        for paths in ([CP], [EXT, CP]):  # Optional extension; never infer roles from order.
            receipt = make_receipt(self.root, paths)
            file_ref = 'sha256:' + digest((self.root / CP).read_bytes())
            self.assertNotEqual(receipt['artifact_sha256'], file_ref)
            for lineage in (receipt['artifact_sha256'], OPAQUE, file_ref):
                with self.subTest(paths=paths, lineage=lineage):
                    rnd, _ = start(self.root, receipt, lineage)
                    self.assertEqual(submission.mounted_parent(rnd.parent),
                                     (self.root / CP, self.root / EXT if EXT in paths else None))

    def test_changed_file_fails_its_own_sdk_check(self):
        for name in (CP, EXT):
            with self.subTest(changed=name):
                receipt = make_receipt(self.root, [CP, EXT])
                rnd, _ = start(self.root, receipt)
                target = self.root / name
                data = target.read_bytes()
                target.write_bytes(bytes([data[0] ^ 1]) + data[1:])  # Same length as receipted.
                with self.assertRaises(HarnessError) as error:
                    submission.mounted_parent(rnd.parent)
                self.assertEqual((error.exception.code, error.exception.detail),
                                 ('PARENT_DIGEST_MISMATCH', name))

    def test_declared_file_requires_its_own_receipt(self):
        for missing in (None, CP, EXT):
            with self.subTest(missing=missing):
                receipt = make_receipt(self.root, [CP, EXT])
                if missing is None:
                    del receipt['files']
                else:
                    receipt['files'] = [item for item in receipt['files'] if item['path'] != missing]
                rnd, _ = start(self.root, receipt)
                with self.assertRaises(HarnessError) as error:
                    submission.mounted_parent(rnd.parent)
                self.assertEqual(error.exception.code, 'PARENT_FILE_NOT_DECLARED')
                if missing is not None:
                    self.assertEqual(error.exception.detail, missing)

    def test_file_receipt_and_disk_presence_do_not_declare_a_checkpoint_path(self):
        for undeclared in (CP, EXT):
            with self.subTest(undeclared=undeclared):
                receipt = make_receipt(self.root, [CP, EXT])
                receipt['artifact']['checkpoint_paths'].remove(undeclared)
                rnd, _ = start(self.root, receipt)
                with self.assertRaises(HarnessError) as error:
                    rnd.parent.path(undeclared)
                self.assertEqual(error.exception.code, 'PARENT_FILE_NOT_DECLARED')
                if undeclared == CP:
                    with self.assertRaises(ValueError):
                        submission.mounted_parent(rnd.parent)
                else:
                    self.assertEqual(submission.mounted_parent(rnd.parent), (self.root / CP, None))

    def test_rejects_duplicate_and_ambiguous_checkpoint_paths(self):
        for name in (CP, EXT):
            for duplicate in (name, 'other/' + Path(name).name):
                with self.subTest(name=name, duplicate=duplicate):
                    receipt = make_receipt(self.root, [CP, EXT, duplicate])
                    rnd, _ = start(self.root, receipt)
                    with self.assertRaises(ValueError):
                        submission.mounted_parent(rnd.parent)

    def test_submit_candidate_forwards_host_lineage_verbatim(self):
        receipt = make_receipt(self.root, [EXT, CP])
        candidate = self.root.parent / 'candidate'
        candidate.mkdir()
        (candidate / 'checkpoint.npz').write_bytes(b'synthetic candidate')
        reply = dict(type='candidate_response', id=0, artifact_id='synthetic-child')
        for lineage in (receipt['artifact_sha256'], OPAQUE):
            with self.subTest(lineage=lineage):
                rnd, output = start(self.root, receipt, lineage, reply)
                submission.mounted_parent(rnd.parent)
                ack = rnd.submit_candidate(candidate, hypothesis='fixture', change_summary='fixture',
                                           configuration={}, seed=0, checkpoint_paths=['checkpoint.npz'],
                                           predict_argv=['synthetic-predict'])
                request = json.loads(output.getvalue())
                self.assertEqual(request['type'], 'candidate_request')
                self.assertEqual(request['parent_artifact_id'], receipt['artifact_id'])
                self.assertEqual(request['parent_checkpoint_sha256'], lineage)
                self.assertEqual(ack['artifact_id'], reply['artifact_id'])


if __name__ == '__main__':
    unittest.main()
