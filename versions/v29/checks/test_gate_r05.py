"""r05: the fit/reload result cannot spend the validation reserve before SDK entry."""
from contextlib import contextmanager
from unittest.mock import patch
import unittest

from test_gate_r04 import frozen_worker, ReplayRound, RETAIN_EVENTS, CANDIDATE_EVENTS, sub


class SubmitReserve(unittest.TestCase):
    def test_pre_submit_reserve_checked_at_sdk_entry(self):
        for damaged, gap in ((None, 0.), ('extension.npz', .4)):
            with self.subTest(damaged=damaged, gap=gap):
                rr = ReplayRound(wall=24)
                now = [100.]
                submit_by = now[0]+24.-(2.+23049/4000.+3.+8.)
                real_window = sub.c_deadline.rpc_window
                @contextmanager
                def paused(end, name):
                    with real_window(end, name):
                        if name == 'candidate_receipt':
                            now[0] = submit_by + gap  # checked reload already returned
                        yield
                with patch.object(sub.time, 'monotonic', lambda: now[0]), patch.object(sub, 'worker', frozen_worker(damaged)), patch.object(sub.c_deadline, 'rpc_window', paused):
                    sub.train(rr.round)
                self.assertEqual(rr.events, RETAIN_EVENTS)
                self.assertEqual(rr.config['selected_artifact_id'], rr.round.parent.artifact_id)
                cfg = rr.config['configuration']
                self.assertEqual((cfg['failure_phase'], cfg['failure_reason'], cfg['route'], cfg['unsubmitted_stage']),
                                 ('pre_submit', 'insufficient_budget_before_candidate_submit', 'retain', 'C05' if damaged else 'C06'))
                self.assertFalse(cfg['validation_complete'] or cfg['gate_eligible'])
                self.assertNotIn('adam_steps_after', cfg)

    def test_on_time_submit_can_receive_ack_after_reserve(self):
        rr = ReplayRound(wall=24)
        now = [100.]
        submit_by = now[0]+24.-(2.+23049/4000.+3.+8.)
        submit = rr.round.submit_candidate
        def receive(*args, **kwargs):
            self.assertLess(now[0], submit_by)
            receipt = submit(*args, **kwargs)
            now[0] = submit_by+.2
            return receipt
        with patch.object(sub.time, 'monotonic', lambda: now[0]), patch.object(sub, 'worker', frozen_worker('extension.npz')), patch.object(rr.round, 'submit_candidate', receive):
            sub.train(rr.round)
        self.assertEqual(rr.events, CANDIDATE_EVENTS)
        cfg = rr.config['configuration']
        self.assertEqual((cfg['route'], cfg['validation_rows_scored'], cfg['validation_complete'], rr.config['selected_artifact_id']),
                         ('C05', 23049, True, 'new'))
