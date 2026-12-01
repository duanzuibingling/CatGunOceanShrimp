"""Offline contract tests: real shipped SDK, in-memory workspace v2 host frames."""
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


CONTEXT = Path(__file__).resolve().parents[1] / 'context'
WHEEL = CONTEXT / 'wheels' / 'contest_harness-1.0.2-py3-none-any.whl'
sys.path[:0] = [str(CONTEXT / 'app'), str(WHEEL)]
from contest_harness import round as sdk
from contest_harness.errors import HarnessError
from decision_gate import complete_round


PARENT = 'actually-selected-in-previous-round'
CANDIDATE = 'frozen-candidate'
MODEL = 'Qwen/Qwen3.5-4B'


def completion(text, **choice_fields):
    return {'choices': [{'message': {'role': 'assistant', 'content': text}, **choice_fields}]}


def model_frame(response):
    return {'id': 0, 'type': 'model_response', 'call_id': 'host-call-42', 'response': response}


def start(model, cap, task, frames):
    first = dict(type='start', protocol=sdk.PROTOCOL, prompt='HOST ADDS THIS ONCE',
                 prompt_version='v1', dataset_key=task, round_index=2, task_contract={},
                 model_name=model, max_output_tokens=cap, parent_checkpoint_sha256='digest',
                 parent_artifact={'artifact_id': PARENT, 'artifact': {'checkpoint_paths': ['cp']}},
                 artifacts=[])
    writer = io.StringIO()
    reader = io.StringIO(''.join(json.dumps(f) + '\n' for f in [first, *frames]))
    return sdk.Round.start(reader, writer), writer


class DecisionGateTest(unittest.TestCase):
    def run_gate(self, response, *, model=MODEL, cap=2048, task='A', pair=(.7, .9),
                 candidate=CANDIDATE, cfg=None):
        rnd, writer = start(model, cap, task, [model_frame(response), {'type': 'round_ack', 'accepted': True}])
        cfg = {'route': 'current-frame', 'gate_source': 'host_comparable_metrics'} if cfg is None else cfg
        before = cfg.copy()
        self.assertIsNone(complete_round(rnd, candidate, pair, cfg, 'round-local fit', 37))
        self.assertEqual(cfg, before)
        req, end = map(json.loads, writer.getvalue().splitlines())
        self.assertEqual(req['type'], 'model_request')
        self.assertEqual(end['type'], 'round_complete')
        record = end['record']
        self.assertEqual(record['model_call_ids'], ['host-call-42'])
        self.assertEqual(record['configuration']['model_receipt']['call_id'], 'host-call-42')
        self.assertEqual(record['history_ids'], [])
        self.assertEqual((record['change_summary'], record['seed']), ('round-local fit', 37))
        return req, record

    def test_complete_structured_bare_and_known_prefix(self):
        for text in (' { "decision": "PROMOTE" }\n', 'PROMOTE', 'Decision: PROMOTE',
                     '  final answer: promote.\n'):
            with self.subTest(text=text):
                _, rec = self.run_gate(completion(text, finish_reason='stop'))
                self.assertEqual(rec['selected_artifact_id'], CANDIDATE)
                self.assertEqual(rec['configuration']['gate_verdict'], 'pass_better')

    def test_retain_vetoes_comparable_improvement(self):
        for text in ('RETAIN', '{"decision":"RETAIN"}', 'Decision: RETAIN.'):
            with self.subTest(text=text):
                _, rec = self.run_gate(completion(text), task='B', pair=(681, 586))
                self.assertEqual(rec['selected_artifact_id'], PARENT)
                self.assertEqual(rec['configuration']['model_choice'], 'RETAIN')

    def test_rejects_contradictions_prose_and_incomplete_json(self):
        for text in ('PROMOTE or RETAIN', 'PROMOTE\nRETAIN', 'Decision: PROMOTE unless...',
                     'Do not PROMOTE', 'My private analysis says PROMOTE', 'RETAIN: PROMOTE',
                     '{"decision":"RETAIN","decision":"PROMOTE"}', '{"decision":"PROMOTE","reason":"retain"}',
                     '{"decision":"PROMOTE"', '{"decision":"PROMOTE"} RETAIN', '{"decision":["PROMOTE"]}',
                     '[{"decision":"PROMOTE"}]', 'PROMOTE' + ' ' * 300, '<think>PROMOTE</think>'):
            with self.subTest(text=text):
                _, rec = self.run_gate(completion(text, finish_reason='stop'))
                self.assertEqual(rec['selected_artifact_id'], PARENT)
                self.assertEqual(rec['configuration']['model_choice'], 'unrecognized')

    def test_no_raw_reasoning_or_reasoning_only_vote(self):
        for final in (None, '', 'RETAIN', 'PROMOTE'):
            response = completion(final, finish_reason='stop')
            response['choices'][0]['message']['reasoning_content'] = 'PRIVATE MARKER: PROMOTE'
            with self.subTest(final=final):
                req, rec = self.run_gate(response)
                self.assertNotIn('PRIVATE MARKER', json.dumps([req, rec]))
                self.assertEqual(rec['selected_artifact_id'], CANDIDATE if final == 'PROMOTE' else PARENT)
                self.assertEqual(rec['configuration']['model_receipt']['final_empty'], not final)

    def test_truncation_with_or_without_usage_vetoes_even_complete_vote(self):
        for end in ('length', 'MAX_TOKENS'):
            for usage in ({}, {'usage': None}, {'usage': {'completion_tokens': 32}}):
                with self.subTest(end=end, usage=usage):
                    _, rec = self.run_gate({**completion('Decision: PROMOTE', finish_reason=end), **usage})
                    diag = rec['configuration']['model_receipt']
                    self.assertEqual(diag['finish_reason'], end.lower())
                    self.assertEqual(diag['parse_status'], 'truncated')
                    self.assertEqual(rec['selected_artifact_id'], PARENT)

    def test_finish_reason_precedence_and_privacy(self):
        for fields, top, expected in [({'finish_reason': 'stop'}, {'finish_reason': 'length'}, 'length'),
                                     ({'native_finish_reason': 'length', 'finish_reason': 'stop'}, {}, 'length'),
                                     ({}, {'finish_reason': 'content_filter'}, 'content_filter'),
                                     ({'finish_reason': 'PRIVATE END MARKER'}, {}, 'unknown'),
                                     ({'finish_reason': ['stop']}, {}, 'unknown')]:
            with self.subTest(fields=fields, top=top):
                _, rec = self.run_gate({**completion('PROMOTE', **fields), **top})
                self.assertEqual(rec['configuration']['model_receipt']['finish_reason'], expected)
                self.assertEqual(rec['selected_artifact_id'], PARENT)
                self.assertNotIn('PRIVATE END MARKER', json.dumps(rec))

    def test_missing_finish_reason_and_usage_are_not_fabricated(self):
        _, rec = self.run_gate(completion('PROMOTE'))  # legacy non-streaming smoke host
        diag = rec['configuration']['model_receipt']
        self.assertEqual(rec['selected_artifact_id'], CANDIDATE)
        self.assertIsNone(diag['finish_reason'])
        self.assertIsNone(diag['completion_tokens'])
        self.assertIsNone(diag['at_token_cap'])
        self.assertFalse(diag['usage_present'])
        response = dict(completion('PROMOTE'), usage={'completion_tokens': 32,
                        'completion_tokens_details': {'reasoning_tokens': 30}})
        _, rec = self.run_gate(response, cap=32)
        diag = rec['configuration']['model_receipt']
        self.assertEqual(diag['parse_status'], 'possible_truncation')
        self.assertTrue(diag['at_token_cap'])
        self.assertEqual(diag['reasoning_tokens'], 30)
        self.assertEqual(rec['selected_artifact_id'], PARENT)

    def test_nonassistant_refusal_tools_multiple_choices_and_errors(self):
        ambiguous = completion('PROMOTE')['choices'] + completion('RETAIN')['choices']
        bad = [{'choices': ambiguous}, {'choices': []}, {'choices': 'PROMOTE'},
               {'choices': [{'message': None}]}, {**completion('PROMOTE'), 'error': 'PRIVATE ERROR'}]
        for msg in ({'role': 'tool'}, {'refusal': 'no'}, {'tool_calls': [{'name': 'vote'}]},
                    {'function_call': {'name': 'vote'}}, {'content': [{'type': 'reasoning', 'text': 'PROMOTE'}]}):
            response = completion('PROMOTE')
            response['choices'][0]['message'].update(msg)
            bad.append(response)
        for response in bad:
            with self.subTest(response=response):
                _, rec = self.run_gate(response)
                self.assertEqual(rec['selected_artifact_id'], PARENT)
                self.assertNotIn('PRIVATE ERROR', json.dumps(rec))

    def test_numeric_guards_protect_the_actual_parent(self):
        cases = [('A', (.7, .69), CANDIDATE), ('A', (.8, .8), CANDIDATE),
                 ('A', (.8, .800000001), CANDIDATE), ('B', (5, 6), CANDIDATE),
                 ('C', None, CANDIDATE), ('C', (6, 5), None), ('C', (6, 5), PARENT)]
        cases += [('A', v, CANDIDATE) for v in [(True, .9), (.5, 1.1), (0, float('nan')),
                  (float('inf'), 0), (-1, .5), (0,), '01', (0, 10**500)]]
        for task, pair, candidate in cases:
            with self.subTest(task=task, pair=pair, candidate=candidate):
                _, rec = self.run_gate(completion('PROMOTE'), task=task, pair=pair, candidate=candidate)
                self.assertEqual(rec['selected_artifact_id'], PARENT)
                self.assertFalse(rec['configuration']['gate_eligible'])
                self.assertEqual(rec['configuration']['model_choice'], 'PROMOTE')
        for task in ('B', 'C'):
            _, rec = self.run_gate(completion('PROMOTE'), task=task, pair=(6, 5))
            self.assertEqual(rec['selected_artifact_id'], CANDIDATE)
            self.assertEqual(rec['configuration']['gate_metric'], 'rmse')

    def test_request_is_bounded_and_vendor_specific(self):
        for model, cap, expected in [(MODEL, 8192, 256), (MODEL, 128, 128), ('offline-stub', 17, 17)]:
            with self.subTest(model=model, cap=cap):
                req, rec = self.run_gate(completion('RETAIN'), model=model, cap=cap,
                                         cfg={'gate_source': 'host_comparable_metrics', 'route': 'SENSITIVE'})
                keys = {'id', 'type', 'messages', 'max_tokens', 'temperature'}
                if model == MODEL:
                    keys.add('enable_thinking')
                    self.assertIs(req['enable_thinking'], False)
                self.assertEqual(set(req), keys)
                self.assertEqual(req['max_tokens'], expected)
                self.assertEqual(rec['configuration']['model_receipt']['requested_max_tokens'], expected)
                self.assertEqual([m['role'] for m in req['messages']], ['user'])
                self.assertNotIn('HOST ADDS THIS ONCE', str(req))
                self.assertNotIn('SENSITIVE', str(req))

    def test_only_local_option_rejection_can_fall_back(self):
        with patch.object(sdk, '_MODEL_OPTIONS', sdk._MODEL_OPTIONS - {'enable_thinking'}):
            req, rec = self.run_gate(completion('Decision: PROMOTE'))
        self.assertNotIn('enable_thinking', req)
        self.assertEqual(req['id'], 0)  # exactly one RPC emitted
        self.assertEqual(rec['configuration']['model_receipt']['thinking_option'], 'unsupported_locally')
        self.assertEqual(rec['selected_artifact_id'], CANDIDATE)

    def test_failed_or_unacknowledged_rpc_is_never_replayed(self):
        for frames, code, sent in [([], 'HOST_STREAM_CLOSED', ['model_request']),
                                   ([{'id': 0, 'type': 'error'}], 'RPC_MISMATCH', ['model_request']),
                                   ([{'id': 0, 'type': 'model_response'}], 'MODEL_RECEIPT_INVALID', ['model_request']),
                                   ([model_frame(completion('PROMOTE')), {'type': 'round_ack', 'accepted': False}],
                                    'ROUND_ACK_MISSING', ['model_request', 'round_complete'])]:
            with self.subTest(code=code):
                rnd, writer = start(MODEL, 128, 'C', frames)
                with self.assertRaises(HarnessError) as failure:
                    complete_round(rnd, CANDIDATE, (6, 5), {}, 'fit', 37)
                self.assertEqual(failure.exception.code, code)
                self.assertEqual([json.loads(line)['type'] for line in writer.getvalue().splitlines()], sent)


if __name__ == '__main__':
    unittest.main()
