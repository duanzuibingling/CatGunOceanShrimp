"""Offline contract tests: real shipped SDK, in-memory workspace v2 host frames."""
import io
import json
import os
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
FORMAL = 'model_decision'
EXPERIMENT = 'verified_metric_fallback'
HOST = 'host_comparable_metrics'
LOCAL = 'local_public_validation_for_selection_only'


def proof(**overrides):
    return {**dict(gate_source=HOST, validation_complete=True, validation_rows_scored=24,
                   validation_rows_expected=24, validation_parent_id=PARENT, validation_candidate_id=CANDIDATE),
            **overrides}


def completion(text, **choice_fields):
    return {'choices': [{'message': {'role': 'assistant', 'content': text}, **choice_fields}]}


def call(decision):
    return dict(id='tool-call-not-a-model-receipt', type='function',
                function=dict(name='record_decision', arguments=json.dumps({'decision': decision})))


def with_tool(calls, text=None, finish_reason='tool_calls'):
    response = completion(text, finish_reason=finish_reason)
    response['choices'][0]['message']['tool_calls'] = calls
    return response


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
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('ABC_GATE_POLICY', None)

    def run_gate(self, response, *, model=MODEL, cap=2048, task='A', pair=(.7, .9),
                 candidate=CANDIDATE, cfg=None, policy=None):
        rnd, writer = start(model, cap, task, [model_frame(response), {'type': 'round_ack', 'accepted': True}])
        cfg = proof(route='current-frame') if cfg is None else cfg
        before = cfg.copy()
        with patch.dict(os.environ, {} if policy is None else {'ABC_GATE_POLICY': policy}):
            self.assertIsNone(complete_round(rnd, candidate, pair, cfg, 'round-local fit', 37))
        self.assertEqual(cfg, before)
        req, end = map(json.loads, writer.getvalue().splitlines())
        self.assertEqual(req['type'], 'model_request')
        self.assertEqual(end['type'], 'round_complete')
        record = end['record']
        config = record['configuration']
        self.assertEqual(config['selected_artifact_id'], record['selected_artifact_id'])
        self.assertEqual(config['selection_policy'], policy or FORMAL)
        self.assertEqual(config['gate_verdict'], 'retain' if record['selected_artifact_id'] == PARENT else 'pass_better')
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
                self.assertEqual(rec['configuration']['selection_source'], 'model_vote')

    def test_retain_vetoes_comparable_improvement(self):
        for policy in (FORMAL, EXPERIMENT):
            for text in ('RETAIN', '{"decision":"RETAIN"}', 'Decision: RETAIN.'):
                with self.subTest(text=text, policy=policy):
                    _, rec = self.run_gate(completion(text), task='B', pair=(681, 586), policy=policy)
                    self.assertEqual(rec['selected_artifact_id'], PARENT)
                    self.assertEqual(rec['configuration']['model_choice'], 'RETAIN')
                    self.assertEqual(rec['configuration']['selection_source'], 'model_vote')
                    self.assertEqual(rec['configuration']['gate_gain'], 95)

    def test_rejects_contradictions_prose_and_incomplete_json(self):
        for text in ('PROMOTE or RETAIN', 'PROMOTE\nRETAIN', 'Decision: PROMOTE unless...',
                     'Do not PROMOTE', 'My private analysis says PROMOTE', 'RETAIN: PROMOTE',
                     '{"decision":"RETAIN","decision":"PROMOTE"}', '{"decision":"PROMOTE","reason":"retain"}',
                     '{"decision":"PROMOTE"', '{"decision":"PROMOTE"} RETAIN', '{"decision":["PROMOTE"]}',
                     '[{"decision":"PROMOTE"}]', 'PROMOTE' + ' ' * 300, '<think>PROMOTE</think>'):
            with self.subTest(text=text):
                for policy in (FORMAL, EXPERIMENT):
                    _, rec = self.run_gate(completion(text, finish_reason='stop'), policy=policy)
                    self.assertEqual(rec['selected_artifact_id'], PARENT)
                    self.assertEqual(rec['configuration']['model_choice'], 'unrecognized')
                    self.assertEqual(rec['configuration']['selection_source'], 'guardrail')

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
                keys = {'id', 'type', 'messages', 'max_tokens', 'temperature', 'tools', 'tool_choice'}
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

    def test_policy_controls_request_and_unknown_policy_fails_before_rpc(self):
        for policy in (None, FORMAL, EXPERIMENT):
            with self.subTest(policy=policy):
                req, _ = self.run_gate(completion(None), policy=policy)
                if policy == EXPERIMENT:
                    self.assertEqual(set(req), {'type', 'id', 'messages', 'max_tokens', 'temperature', 'enable_thinking'})
                else:
                    self.assertEqual(req['tool_choice'], dict(type='function', function=dict(name='record_decision')))
                    tool, = req['tools']
                    self.assertEqual(tool['type'], 'function')
                    self.assertEqual(tool['function']['name'], 'record_decision')
                    self.assertEqual(tool['function']['parameters'], dict(type='object', additionalProperties=False,
                        required=['decision'], properties={'decision': dict(type='string', enum=['PROMOTE', 'RETAIN'])}))
        for bad in ('', 'unknown', 'MODEL_DECISION', 'model_decision '):
            with self.subTest(bad=bad), patch.dict(os.environ, ABC_GATE_POLICY=bad):
                rnd, writer = start(MODEL, 64, 'A', [])
                with self.assertRaisesRegex(ValueError, 'ABC_GATE_POLICY'):
                    complete_round(rnd, CANDIDATE, (.7, .9), proof(), 'fit', 37)
                self.assertEqual(writer.getvalue(), '')

    def test_only_verified_metric_policy_can_promote_without_a_vote(self):
        for response, status in [(completion(None), 'empty_final'), (completion(' \n'), 'empty_final'),
                (completion('See the public scores.'), 'no_decision'),
                (completion('RETAIN', finish_reason='length'), 'truncated'),
                (completion('{"decision":"PROM', native_finish_reason='max_tokens'), 'truncated'),
                (dict(completion('PROMOTE or RETAIN'), usage={'completion_tokens': 64}), 'possible_truncation')]:
            response['choices'][0]['message']['reasoning_content'] = 'PRIVATE RETAIN'
            for policy in (FORMAL, EXPERIMENT):
                for source in (HOST, LOCAL):
                    with self.subTest(status=status, policy=policy, source=source):
                        _, rec = self.run_gate(response, cap=64, cfg=proof(gate_source=source), policy=policy)
                        cfg = rec['configuration']
                        self.assertNotIn('PRIVATE RETAIN', json.dumps(rec))
                        self.assertTrue(cfg['gate_eligible'])
                        self.assertAlmostEqual(cfg['gate_gain'], .2)
                        self.assertEqual(cfg['model_receipt']['parse_status'], status)
                        self.assertEqual(cfg['model_choice'], 'unrecognized')
                        self.assertEqual(rec['selected_artifact_id'], CANDIDATE if policy == EXPERIMENT else PARENT)
                        self.assertEqual(cfg['selection_source'], 'metric_fallback' if policy == EXPERIMENT else 'guardrail')

    def test_evidence_is_required_for_every_promotion_path(self):
        missing = [{k: v for k, v in proof().items() if k != absent} for absent in proof()]
        bad = [dict(validation_complete=v) for v in (False, 1, 'true')]
        bad += [dict(validation_rows_expected=n, validation_rows_scored=m) for n, m in
                [(0, 0), (-1, -1), (24, 23), (23, 24), (24, 24.), (24., 24), (True, 1), (1, True), ('24', '24')]]
        bad += [dict(gate_source='unavailable'), dict(gate_source=['host_comparable_metrics']),
                dict(validation_parent_id=CANDIDATE), dict(validation_candidate_id=PARENT)]
        for policy, response in [(FORMAL, completion('PROMOTE')), (FORMAL, with_tool([call('PROMOTE')])),
                                 (EXPERIMENT, completion('PROMOTE')), (EXPERIMENT, completion(None))]:
            for cfg in missing + [proof(**overrides) for overrides in bad]:
                with self.subTest(policy=policy, cfg=cfg, response=response):
                    _, rec = self.run_gate(response, policy=policy, cfg=cfg)
                    self.assertEqual(rec['selected_artifact_id'], PARENT)
                    self.assertFalse(rec['configuration']['gate_eligible'])
                    self.assertEqual(rec['configuration']['selection_source'], 'guardrail')
            for pair, candidate in [((.9, .7), CANDIDATE), ((.9, .9), CANDIDATE), ((0., 1e-8), CANDIDATE),
                                    ((.4, float('nan')), CANDIDATE), (None, CANDIDATE), ((.7, .9), PARENT)]:
                with self.subTest(policy=policy, pair=pair, candidate=candidate):
                    _, rec = self.run_gate(response, policy=policy, pair=pair, candidate=candidate,
                                           cfg=proof(validation_candidate_id=candidate))
                    self.assertEqual(rec['selected_artifact_id'], PARENT)
                    self.assertFalse(rec['configuration']['gate_eligible'])
                    if pair is None:
                        self.assertIsNone(rec['configuration']['gate_gain'])

    def test_formal_tool_vote_is_independent_of_text_and_tool_id_is_not_cited(self):
        for decision in ('PROMOTE', 'RETAIN'):
            for text in (None, '', 'See the recorded decision.', decision):
                for reason in ('tool_calls', 'stop'):
                    with self.subTest(text=text, reason=reason, decision=decision):
                        _, rec = self.run_gate(with_tool([call(decision)], text, reason))
                        cfg = rec['configuration']
                        self.assertEqual(rec['selected_artifact_id'], CANDIDATE if decision == 'PROMOTE' else PARENT)
                        self.assertEqual(cfg['selection_source'], 'model_tool')
                        self.assertEqual(cfg['model_choice'], decision if text == decision else 'unrecognized')
                        self.assertEqual(cfg['model_tool_choice'], decision)
                        self.assertNotIn('tool-call-not-a-model-receipt', json.dumps(rec))

    def test_no_promotion_from_bad_or_conflicting_tools(self):
        valid = call('PROMOTE')
        bad_calls = [[], {}, [None], [valid, valid], [call('RETAIN'), valid], [dict(valid, id=' ')],
                     [dict(valid, type='other')], [dict(valid, function=None)], [dict(valid, function={})],
                     [dict(valid, function=dict(valid['function'], name='other'))]]
        for args in (None, {'decision':'PROMOTE'}, 'PROMOTE', '[{"decision":"PROMOTE"}]', '{}',
                     '{"decision":"PROMOTE","extra":null}', '{"decision":"RETAIN","decision":"PROMOTE"}',
                     '{"decision":"PROMOTE","decision":"PROMOTE"}', '{"decision":"promote"}', '{"decision":"PROM'):
            bad_calls.append([dict(valid, function=dict(valid['function'], arguments=args))])
        bad = [with_tool(calls, 'PROMOTE') for calls in bad_calls]
        bad += [with_tool([valid], text) for text in ('RETAIN', 'PROMOTE or RETAIN', 'Do not PROMOTE', 'I refuse.')]
        bad += [with_tool([call('RETAIN')], 'PROMOTE')]
        bad += [with_tool([valid], None, reason) for reason in ('length', 'content_filter', 'error', None, 'eos')]
        bad += [dict(with_tool([valid]), native_finish_reason='length'),
                dict(with_tool([valid], 'PROMOTE', None), usage={'completion_tokens': 256})]
        for response in bad:
            with self.subTest(response=response):
                _, rec = self.run_gate(response)
                self.assertEqual(rec['selected_artifact_id'], PARENT)
                self.assertEqual(rec['configuration']['selection_source'], 'guardrail')
                if rec['configuration']['model_receipt']['parse_status'] in ('truncated', 'possible_truncation'):
                    self.assertEqual(rec['configuration']['model_tool_choice'], 'unrecognized')
                    self.assertEqual(rec['configuration']['model_choice'], 'unrecognized')
        _, rec = self.run_gate(with_tool([valid]), policy=EXPERIMENT)
        self.assertEqual(rec['selected_artifact_id'], PARENT)

    def test_hard_vetoes_override_empty_length_and_token_cap(self):
        for ending in ({'finish_reason': 'stop'}, {'finish_reason':'length'}, {}):
            base = dict(completion(None, **ending), usage={'completion_tokens': 256})
            ch, = base['choices']
            bad = [{}, dict(base, choices=[]), dict(base, choices=[ch, ch]), dict(base, error='PRIVATE'),
                   dict(base, choices=[dict(ch, error='PRIVATE')]), dict(base, native_finish_reason='content_filter'),
                   dict(base, native_finish_reason='error'), dict(base, native_finish_reason='UNKNOWN PRIVATE')]
            for msg in (None, [], {}, {'role':'assistant'}, {'content':None}, dict(role='user', content=''),
                        *[dict(ch['message'], **f) for f in (dict(content=[]), dict(refusal='PRIVATE'),
                            dict(error='PRIVATE'), dict(content=0), dict(function_call={}), dict(tool_calls={}))]):
                bad.append(dict(base, choices=[dict(ch, message=msg)]))
            for response in bad:
                with self.subTest(response=response):
                    _, rec = self.run_gate(response, policy=EXPERIMENT)
                    self.assertEqual(rec['selected_artifact_id'], PARENT)
                    self.assertEqual(rec['configuration']['selection_source'], 'guardrail')
                    self.assertNotIn('PRIVATE', json.dumps(rec))

    def test_free_form_vetoes_never_count_as_neutral_or_as_model_votes(self):
        for text in ('保留父模型。', '我建议拒绝晋升。', '不采用候选', 'Keep the parent.',
                     'Based on the scores, do not adopt the candidate.', 'NO!', '反对'):
            with self.subTest(text=text):
                for policy, reply in [(EXPERIMENT, completion(text)), (FORMAL, with_tool([call('PROMOTE')], text))]:
                    _, rec = self.run_gate(reply, policy=policy)
                    cfg = rec['configuration']
                    self.assertEqual(rec['selected_artifact_id'], PARENT)
                    self.assertEqual(cfg['selection_source'], 'guardrail')
                    self.assertEqual(cfg['model_choice'], 'unrecognized')
        for text in ('YES!', '同意。', '支持晋升', 'Adopt the candidate.'):
            with self.subTest(text=text):
                _, rec = self.run_gate(with_tool([call('RETAIN')], text))
                self.assertEqual(rec['configuration']['model_receipt']['parse_status'], 'conflicting_final')
                self.assertEqual(rec['configuration']['selection_source'], 'guardrail')
                self.assertEqual(rec['selected_artifact_id'], PARENT)
                _, agreeing = self.run_gate(with_tool([call('PROMOTE')], text))
                self.assertEqual(agreeing['configuration']['selection_source'], 'model_tool')
                self.assertEqual(agreeing['configuration']['model_choice'], 'unrecognized')
        _, rec = self.run_gate(completion('不采用候选', finish_reason='length'), policy=EXPERIMENT)
        self.assertEqual(rec['configuration']['selection_source'], 'metric_fallback')

    def test_receipt_history_preserved_and_reused_id_rejected_by_sdk(self):
        first = dict(model_frame(completion('unrelated')), call_id='earlier-host-call')
        for policy, response in [(FORMAL, with_tool([call('PROMOTE')])), (EXPERIMENT, completion(None))]:
            for call_id in ('earlier-host-call', '', None, 42, 'new-host-call'):
                with self.subTest(policy=policy, call_id=call_id), patch.dict(os.environ, ABC_GATE_POLICY=policy):
                    second = dict(model_frame(response), id=1, call_id=call_id)
                    rnd, writer = start(MODEL, 128, 'B', [first, second, {'type':'round_ack', 'accepted':True}])
                    rnd.model([{'role':'user', 'content':'earlier query'}])
                    if call_id == 'new-host-call':
                        complete_round(rnd, CANDIDATE, (6, 5), proof(), 'fit', 37)
                        rec = json.loads(writer.getvalue().splitlines()[-1])['record']
                        self.assertEqual(rec['model_call_ids'], ['earlier-host-call', call_id])
                        self.assertEqual(rec['configuration']['model_receipt']['call_id'], call_id)
                        self.assertEqual(rec['selected_artifact_id'], CANDIDATE)
                    else:
                        with self.assertRaises(HarnessError) as failure:
                            complete_round(rnd, CANDIDATE, (6, 5), proof(), 'fit', 37)
                        self.assertEqual(failure.exception.code, 'MODEL_RECEIPT_INVALID')
                        self.assertEqual([json.loads(s)['type'] for s in writer.getvalue().splitlines()],
                                         ['model_request', 'model_request'])

    def test_unsupported_forced_tool_is_not_downgraded(self):
        rnd, writer = start(MODEL, 128, 'B', [])
        with patch.object(sdk, '_MODEL_OPTIONS', sdk._MODEL_OPTIONS - {'tool_choice'}):
            with self.assertRaises(HarnessError) as failure:
                complete_round(rnd, CANDIDATE, (6, 5), proof(), 'fit', 37)
        self.assertEqual((failure.exception.code, failure.exception.detail), ('MODEL_OPTION_UNSUPPORTED', 'tool_choice'))
        self.assertEqual(writer.getvalue(), '')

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
