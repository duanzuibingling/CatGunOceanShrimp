"""r04: encrypted-member metadata in current-round artifacts; replay only, no fit."""
import itertools
import shutil
import struct
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from test_gate_review import ReplayRound, sub


FILES = ('checkpoint.npz', 'extension.npz')
CANDIDATE_EVENTS = ['candidate_request', 'model_request', 'round_complete']
RETAIN_EVENTS = ['model_request', 'round_complete']


def mark_last_member(path):
    # Work only on this replay worker's private copy. Existing member data stay
    # untouched. Identify the *last* central record from parsed directory offsets.
    with ZipFile(path) as z:
        members = z.infolist()
        assert len(members) > 1
        cursor = z.start_dir
        member = members[-1]
    with path.open('r+b') as f:
        for _ in members[:-1]:
            f.seek(cursor)
            header = f.read(46)
            assert header[:4] == b'PK\x01\x02'
            cursor += 46 + sum(struct.unpack_from('<HHH', header, 28))
        for pos, sig, delta in ((cursor, b'PK\x01\x02', 8), (member.header_offset, b'PK\x03\x04', 6)):
            f.seek(pos)
            assert f.read(4) == sig
            f.seek(pos + delta)
            flags, = struct.unpack('<H', f.read(2))
            f.seek(pos + delta)
            f.write(struct.pack('<H', flags | 1))
    with ZipFile(path) as z:
        assert z.getinfo(member.filename).flag_bits & 1
        try:
            z.read(member.filename)
        except RuntimeError as exc:
            if 'encrypted' not in str(exc).lower():
                raise
        else:
            raise AssertionError('fixture must reproduce the standard reader failure')


def frozen_worker(main_damage=None, backup='good'):
    def run(t, src, cp, ext, out, *args):
        shutil.copytree('/frozen/C06', out, dirs_exist_ok=True)
        if backup != 'absent':
            ready = out.parent / 'c05-ready'
            shutil.copytree('/frozen/C05', ready)
            if backup != 'good':
                mark_last_member(ready / backup)
        if main_damage:
            mark_last_member(out / main_damage)
    return run


class RejectEncryptedMember(unittest.TestCase):
    def check_frozen(self, rr, stage):
        self.assertEqual(rr.events, CANDIDATE_EVENTS)
        self.assertEqual(set(rr.frozen), set(FILES))
        for name in FILES:
            self.assertEqual(rr.frozen[name], (Path('/frozen') / stage / name).read_bytes())
        self.assertEqual(rr.config['configuration']['route'], stage)

    def test_encrypted_extension_or_checkpoint_uses_complete_c05(self):
        for filename in FILES:
            with self.subTest(filename=filename):
                rr = ReplayRound()
                with patch.object(sub, 'worker', frozen_worker(filename)):
                    sub.train(rr.round)
                self.check_frozen(rr, 'C05')
                cfg = rr.config['configuration']
                self.assertEqual(cfg['fallback_reason'], 'C06_reload_failed_after_C05:EncryptedCandidateArchive')
                self.assertEqual((cfg['validation_rows_scored'], cfg['validation_rows_expected']), (23049, 23049))
                self.assertTrue(cfg['validation_complete'] and cfg['gate_eligible'])
                self.assertEqual(cfg['validation_parent_id'], rr.round.parent.artifact_id)
                self.assertEqual(cfg['validation_candidate_id'], rr.config['selected_artifact_id'])
                self.assertEqual((cfg['model_choice'], rr.config['selected_artifact_id']), ('PROMOTE', 'new'))
                self.assertLess(cfg['gate_candidate'], cfg['gate_parent'] - 1e-8)
                print('encrypted', filename, '=> C05; full RMSE:', cfg['gate_parent'], cfg['gate_candidate'])

    def test_absent_or_encrypted_spare_never_submitted(self):
        for backup in ('absent', *FILES):
            with self.subTest(backup=backup):
                rr = ReplayRound()
                with patch.object(sub, 'worker', frozen_worker('extension.npz', backup)):
                    sub.train(rr.round)
                self.assertEqual(rr.events, RETAIN_EVENTS)
                self.assertEqual(rr.config['selected_artifact_id'], rr.round.parent.artifact_id)
                cfg = rr.config['configuration']
                self.assertEqual((cfg['failure_type'], cfg['gate_eligible'], cfg['model_choice']),
                                 ('EncryptedCandidateArchive', False, 'PROMOTE'))

    def test_recovery_cannot_promote_truncated_validation(self):
        rr = ReplayRound()
        rr.round.data.validation_rows = lambda: itertools.islice(rr.validation(), 9000)
        with patch.object(sub, 'worker', frozen_worker('extension.npz')):
            sub.train(rr.round)
        self.check_frozen(rr, 'C05')
        cfg = rr.config['configuration']
        self.assertEqual((cfg['validation_rows_scored'], cfg['validation_rows_expected']), (9000, 23049))
        self.assertEqual((cfg['failure_reason'], cfg['validation_complete'], cfg['model_choice']),
                         ('incomplete_validation_release', False, 'PROMOTE'))
        self.assertEqual(rr.config['selected_artifact_id'], rr.round.parent.artifact_id)

    def test_unrelated_runtime_error_not_salvaged(self):
        rr = ReplayRound()
        real_load = sub.mounted_model
        def load(cp, ext):
            if cp.parent.name == 'candidate':
                raise RuntimeError('unrelated loader failure')
            return real_load(cp, ext)
        with patch.object(sub, 'worker', frozen_worker()), patch.object(sub, 'mounted_model', load):
            sub.train(rr.round)
        self.assertEqual(rr.events, RETAIN_EVENTS)
        self.assertEqual(rr.config['configuration']['failure_type'], 'RuntimeError')
        self.assertEqual(rr.config['selected_artifact_id'], rr.round.parent.artifact_id)

    def test_healthy_c06_does_not_consult_spare(self):
        rr = ReplayRound()
        with patch.object(sub, 'worker', frozen_worker(backup='extension.npz')):
            sub.train(rr.round)
        self.check_frozen(rr, 'C06')
        self.assertNotIn('fallback_reason', rr.config['configuration'])

    def test_no_recovery_if_postfit_budget_spent(self):
        rr = ReplayRound()
        clock = [100.]
        run = frozen_worker('extension.npz')
        def late(*args):
            run(*args)
            clock[0] += 46.  # Enough time to retain, not to freeze and validate.
        with patch.object(sub.time, 'monotonic', lambda: clock[0]), patch.object(sub, 'worker', late):
            sub.train(rr.round)
        self.assertEqual(rr.events, RETAIN_EVENTS)
        self.assertEqual(rr.config['configuration']['failure_type'], 'TimeoutError')
        self.assertEqual(rr.config['selected_artifact_id'], rr.round.parent.artifact_id)
