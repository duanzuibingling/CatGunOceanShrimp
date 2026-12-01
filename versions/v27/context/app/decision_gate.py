"""One bounded SDK vote on a frozen candidate and comparable public metrics."""
import json
import math
import os
import re

from contest_harness.errors import HarnessError


_BUDGET = 256
_VERIFIED_MODEL = 'Qwen/Qwen3.5-4B'
_BARE = re.compile(r'(?:(?:final decision|decision|final answer|answer):\s*)?'
                   r'(PROMOTE|RETAIN)[.!\u3002]?', re.ASCII | re.IGNORECASE)
_NORMAL_END = ('stop', 'end_turn', 'eos', 'eos_token', 'stop_sequence')
_LENGTH = ('length', 'max_tokens', 'max_output_tokens', 'max_length')
_OTHER_END = ('content_filter', 'function_call', 'error', 'abort')
_MODEL = 'model_decision'
_EXPERIMENT = 'verified_metric_fallback'
_PUBLIC_SOURCES = ('host_comparable_metrics', 'local_public_validation_for_selection_only')
_NO_VOTE = ('empty_final', 'no_decision', 'truncated', 'possible_truncation')
_TOOL = 'record_decision'
_DECISIONS = ('PROMOTE', 'RETAIN')
_DECISION_OR_REFUSAL = re.compile(r"\b(?:promote|retain|reject(?:ed)?|refus(?:e|ed|al)|declin(?:e|ed)|cannot|can't|unable to)\b",
                                  re.IGNORECASE)
_VETO_TEXT = re.compile(r"\b(?:keep\s+(?:(?:the|current|actual)\s+)*parent|"
                        r"(?:do\s+not|don['’]t|never)\s+(?:adopt|select|accept))\b|"
                        r"(?:保留|沿用|维持)\s*(?:当前|原有)?父(?:模型|件|版本)?|"
                        r"(?:拒绝|反对|不(?:予|要|应|建议|推荐|同意|支持)?)\s*(?:晋升|采用|选择|接受|提升)", re.I)
_FOR_CANDIDATE = re.compile(r'\b(?:adopt|select|accept)\s+(?:the\s+)?candidate\b|'
                            r'(?:采用|选择|接受)候选|(?:支持|同意|建议)晋升', re.I)
_YES = ('yes', 'agree', 'i agree', 'approve', 'approved', '同意', '支持', '是', '赞成', '晋升')
_NO = ('no', 'disagree', 'i disagree', 'oppose', '反对', '不同意', '不支持', '否', '不赞成', '否决', '拒绝')


def selection_policy():
    policy = os.environ.get('ABC_GATE_POLICY', _MODEL)
    if policy not in (_MODEL, _EXPERIMENT):
        raise ValueError('unknown ABC_GATE_POLICY: expected model_decision or verified_metric_fallback')
    return policy


def _json_vote(text):
    if not isinstance(text, str) or len(text) > 256 or not text.lstrip().startswith('{'):
        return None
    try:
        # Preserve object pairs: even duplicate, identical decision keys are invalid.
        fields = json.loads(text, object_pairs_hook=tuple)
    except ValueError:
        return None
    if len(fields) == 1 and fields[0][0] == 'decision' and fields[0][1] in _DECISIONS:
        return fields[0][1]
    return None


def _vote(text):
    if not isinstance(text, str) or len(text) > 256:
        return None
    match = _BARE.fullmatch(text.strip())
    return match[1].upper() if match else _json_vote(text)


def _tool_vote(calls):
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return None
    call = calls[0]
    if call.get('type') != 'function' or not isinstance(call.get('id'), str) or not call['id'].strip():
        return None
    fn = call.get('function')
    return _json_vote(fn.get('arguments')) if isinstance(fn, dict) and fn.get('name') == _TOOL else None


def _token_count(obj, name):
    value = obj.get(name) if isinstance(obj, dict) else None
    return value if type(value) is int and 0 <= value < 2**63 else None


def _finish_reason(choice, response, policy):
    # A few gateways preserve a second, provider-native reason. A conflicting length
    # signal vetoes the vote even when usage is absent and the visible word looks whole.
    reasons = []
    for source in (choice, response):
        for field in ('finish_reason', 'native_finish_reason'):
            value = source.get(field)
            if value is not None:
                value = value.strip().lower() if isinstance(value, str) else 'unknown'
                reasons.append(value if value in _NORMAL_END + _LENGTH + _OTHER_END + ('tool_calls',) else 'unknown')
    # Hard failures override length; length overrides both forms of decision.
    vetoes = _OTHER_END + ('unknown',) + (('tool_calls',) if policy == _EXPERIMENT else ())
    reason = next((r for r in reasons if r in vetoes), None)
    reason = reason or next((r for r in reasons if r in _LENGTH), None)
    return reason or next((r for r in ('tool_calls', 'stop') if r in reasons), reasons[0] if reasons else None)


def _parse_final(text, calls, reason):
    vote = _vote(text)
    # Free-form polarity may veto fallback or a conflicting tool, never supply a vote.
    visible = (text or '').strip()
    polarity = visible.rstrip('.!。！').strip().casefold()
    ambiguous = (not vote and (visible.startswith(('{', '[', '<', '`')) or _DECISION_OR_REFUSAL.search(visible)))
    against = polarity in _NO or _VETO_TEXT.search(visible)
    if calls:
        tool_vote = _tool_vote(calls) if reason in ('tool_calls', 'stop') else None
        if not tool_vote:
            return 'invalid_tool', vote, None
        for_candidate = polarity in _YES or _FOR_CANDIDATE.search(_VETO_TEXT.sub('', visible))
        if (ambiguous or (vote and vote != tool_vote) or (against and tool_vote == 'PROMOTE')
                or (for_candidate and tool_vote == 'RETAIN')):
            return 'conflicting_final', vote, tool_vote
        return 'accepted_tool', vote, tool_vote
    if vote:
        return 'accepted', vote, None
    if ambiguous or against:
        return 'invalid_final', None, None
    return ('no_decision' if visible else 'empty_final'), None, None


def _read_receipt(receipt, budget, policy):
    response = receipt.response
    choices = response.get('choices')
    single = isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict)
    choice = choices[0] if single else {}
    msg = choice.get('message')
    msg = msg if isinstance(msg, dict) else {}
    text = msg.get('content')
    calls = msg.get('tool_calls')
    has_calls = calls not in (None, [])
    final_empty = not isinstance(text, str) or not text.strip()
    usage = response.get('usage')
    completion = _token_count(usage, 'completion_tokens')
    details = usage.get('completion_tokens_details') if isinstance(usage, dict) else None
    reason = _finish_reason(choice, response, policy)

    at_cap = None if completion is None else completion >= budget
    vote = tool_vote = None
    if (not single or msg.get('role') != 'assistant' or (text is not None and not isinstance(text, str))
            or (calls is not None and not isinstance(calls, list))
            or (msg.get('reasoning_content') is not None and not isinstance(msg['reasoning_content'], str))
            or ('content' not in msg and not has_calls and not isinstance(msg.get('reasoning_content'), str))
            or any('error' in src or src.get('refusal') not in (None, '') or src.get('function_call') is not None
                   for src in (msg, choice, response))):
        status = 'invalid_message'
    elif reason in _OTHER_END or reason == 'unknown':
        status = 'nonfinal_finish'
    elif (has_calls and policy != _MODEL) or (reason == 'tool_calls' and not has_calls):
        status = 'invalid_tool'
    elif reason in _LENGTH:
        status = 'truncated'
    elif reason is None and at_cap:
        status = 'possible_truncation'
    else:
        status, vote, tool_vote = _parse_final(text, calls, reason)

    return vote, tool_vote, dict(call_id=receipt.call_id, finish_reason=reason, parse_status=status,
                                final_empty=final_empty, final_chars=len(text) if isinstance(text, str) else None,
                                completion_tokens=completion, reasoning_tokens=_token_count(details, 'reasoning_tokens'),
                                usage_present=isinstance(usage, dict), at_token_cap=at_cap)


def _request(rnd, prompt, budget, policy):
    messages = [{'role': 'user', 'content': prompt}]
    options = dict(max_tokens=budget, temperature=0)
    if policy == _MODEL:
        parameters = dict(type='object', properties={'decision': dict(type='string', enum=list(_DECISIONS))},
                          required=['decision'], additionalProperties=False)
        options.update(tools=[dict(type='function', function=dict(name=_TOOL, parameters=parameters))],
                       tool_choice=dict(type='function', function=dict(name=_TOOL)))
    if rnd.model_name == _VERIFIED_MODEL:
        try:
            return rnd.model(messages, **options, enable_thinking=False), 'disable_requested'
        except HarnessError as exc:
            # SDK Round.model checks this option before _rpc. Never replay a sent
            # request after transport, gateway or receipt errors (billing is unknown).
            if (exc.code, exc.detail) != ('MODEL_OPTION_UNSUPPORTED', 'enable_thinking'):
                raise
        return rnd.model(messages, **options), 'unsupported_locally'
    return rnd.model(messages, **options), 'not_requested'


def _valid_pair(pair, classification):
    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
        return False
    return all(type(x) in (float, int) and 0 <= x <= (1 if classification else 1.7976931348623157e308)
               and math.isfinite(x) for x in pair)


def _complete_validation(cfg, parent, candidate_id):
    scored, expected = cfg.get('validation_rows_scored'), cfg.get('validation_rows_expected')
    return (cfg.get('validation_complete') is True and type(scored) is int and type(expected) is int
            and scored == expected and scored > 0 and cfg.get('gate_source') in _PUBLIC_SOURCES
            and cfg.get('validation_parent_id') == parent and cfg.get('validation_candidate_id') == candidate_id)


def complete_round(rnd, candidate_id, pair, cfg, change, seed):
    """Finish exactly once with a genuine SDK receipt; return None like the old call."""
    policy = selection_policy()
    classification = rnd.dataset_key == 'A'
    metric = 'macro_f1' if classification else 'rmse'
    parent = rnd.parent.artifact_id
    comparable = _valid_pair(pair, classification)
    has_candidate = isinstance(candidate_id, str) and bool(candidate_id.strip()) and candidate_id != parent
    gain = (pair[1] - pair[0] if classification else pair[0] - pair[1]) if comparable else None
    complete = _complete_validation(cfg, parent, candidate_id)
    eligible = has_candidate and comparable and complete and gain > 1e-8
    evidence = (f'{metric}: parent={pair[0]!r}, candidate={pair[1]!r}.' if comparable else
                'No comparable validation pair.')
    prompt = (f'Round {rnd.round_index}, task {rnd.dataset_key}. {evidence} '
              f'{"Higher" if classification else "Lower"} is better. '
              f'Candidate eligible: {eligible}. Use your judgment: PROMOTE selects the candidate; '
              'RETAIN keeps the actual parent. Never promote without a comparable improvement. ')
    prompt += ('Call record_decision once with your decision.' if policy == _MODEL else
               'Return only one JSON object with the key "decision" and value "PROMOTE" or "RETAIN".')
    budget = min(_BUDGET, rnd.max_output_tokens)
    receipt, thinking = _request(rnd, prompt, budget, policy)
    vote, tool_vote, telemetry = _read_receipt(receipt, budget, policy)
    status = telemetry['parse_status']
    source, selected = 'guardrail', parent
    if not has_candidate:
        reason = 'Retained actual parent: no distinct submitted candidate.'
    elif not comparable:
        reason = 'Retained actual parent: no comparable public metric pair.'
    elif not complete:
        reason = 'Retained actual parent: no complete public validation bound to this parent and candidate.'
    elif not eligible:
        reason = 'Retained actual parent: public metric did not improve beyond the gate threshold.'
    elif status in ('accepted', 'accepted_tool'):
        source = 'model_tool' if status == 'accepted_tool' else 'model_vote'
        if (tool_vote if status == 'accepted_tool' else vote) == 'PROMOTE':
            selected = candidate_id
            reason = 'Promoted candidate: complete public metric improved and the model voted PROMOTE.'
        else:
            reason = 'Retained actual parent: the model voted RETAIN.'
    elif policy == _EXPERIMENT and status in _NO_VOTE:
        source, selected = 'metric_fallback', candidate_id
        reason = 'Promoted on complete public metric improvement alone: ' + status + '.'
    else:
        reason = 'Retained actual parent: no usable final model decision (' + status + ').'
    telemetry.update(requested_max_tokens=budget, round_max_output_tokens=rnd.max_output_tokens,
                     thinking_option=thinking)
    config = dict(cfg, gate_source=cfg.get('gate_source', 'unavailable'),
                  gate_verdict='pass_better' if selected != parent else 'retain', model_choice=vote or 'unrecognized',
                  model_tool_choice=tool_vote or 'unrecognized', selection_policy=policy, selection_source=source,
                  gate_gain=gain, selected_artifact_id=selected,
                  model_receipt=telemetry, gate_metric=metric, gate_parent=pair[0] if comparable else None,
                  gate_candidate=pair[1] if comparable else None, gate_eligible=eligible)
    rnd.finish(selected_artifact_id=selected,
               hypothesis='Round-local continuation may improve the frozen public metric.',
               reason=reason, configuration=config, change_summary=change, seed=seed,
               history_ids=[], model_call_ids=list(rnd.call_ids))
