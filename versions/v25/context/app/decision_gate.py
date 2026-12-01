"""One bounded SDK vote on a frozen candidate and comparable public metrics."""
import json
import math
import re

from contest_harness.errors import HarnessError


_BUDGET = 256
_VERIFIED_MODEL = 'Qwen/Qwen3.5-4B'
_BARE = re.compile(r'(?:(?:final decision|decision|final answer|answer):\s*)?'
                   r'(PROMOTE|RETAIN)[.!\u3002]?', re.ASCII | re.IGNORECASE)
_NORMAL_END = ('stop', 'end_turn', 'eos', 'eos_token', 'stop_sequence')
_LENGTH = ('length', 'max_tokens', 'max_output_tokens', 'max_length')
_OTHER_END = ('content_filter', 'tool_calls', 'function_call', 'error', 'abort')


def _vote(text):
    # Parse the whole visible answer; never strip a reasoning block or find a keyword in prose.
    if not isinstance(text, str) or len(text) > 256:
        return None
    text = text.strip()
    match = _BARE.fullmatch(text)
    if match:
        return match[1].upper()
    if not text.startswith('{'):
        return None
    try:
        # Preserve object pairs: even duplicate, identical decision keys are invalid.
        fields = json.loads(text, object_pairs_hook=tuple)
    except ValueError:
        return None
    if len(fields) == 1 and fields[0][0] == 'decision' and fields[0][1] in ('PROMOTE', 'RETAIN'):
        return fields[0][1]
    return None


def _token_count(obj, name):
    value = obj.get(name) if isinstance(obj, dict) else None
    return value if type(value) is int and 0 <= value < 2**63 else None


def _read_receipt(receipt, budget):
    response = receipt.response
    choices = response.get('choices')
    single = isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict)
    choice = choices[0] if single else {}
    msg = choice.get('message')
    msg = msg if isinstance(msg, dict) else {}
    text = msg.get('content')
    final_empty = not isinstance(text, str) or not text.strip()
    usage = response.get('usage')
    completion = _token_count(usage, 'completion_tokens')
    details = usage.get('completion_tokens_details') if isinstance(usage, dict) else None

    # A few gateways preserve a second, provider-native reason. A conflicting length
    # signal vetoes the vote even when usage is absent and the visible word looks whole.
    reasons = []
    for source in (choice, response):
        for field in ('finish_reason', 'native_finish_reason'):
            value = source.get(field)
            if value is not None:
                value = value.strip().lower() if isinstance(value, str) else 'unknown'
                reasons.append(value if value in _NORMAL_END + _LENGTH + _OTHER_END else 'unknown')
    reason = next((r for r in reasons if r in _LENGTH), None)
    if reason is None:
        reason = next((r for r in reasons if r not in _NORMAL_END), reasons[0] if reasons else None)

    at_cap = None if completion is None else completion >= budget
    if reason in _LENGTH:
        status = 'truncated'
    elif reason is not None and reason not in _NORMAL_END:
        status = 'nonfinal_finish'
    elif not reasons and at_cap:
        status = 'possible_truncation'
    elif (not single or msg.get('role', 'assistant') != 'assistant' or 'error' in response
          or msg.get('refusal') or msg.get('tool_calls') or msg.get('function_call')):
        status = 'invalid_message'
    elif final_empty:
        status = 'empty_final'
    else:
        status = 'parse_final'

    vote = _vote(text) if status == 'parse_final' else None
    return vote, dict(call_id=receipt.call_id, finish_reason=reason,
                      parse_status=('accepted' if vote else 'invalid_final') if status == 'parse_final' else status,
                      final_empty=final_empty, final_chars=len(text) if isinstance(text, str) else None,
                      completion_tokens=completion, reasoning_tokens=_token_count(details, 'reasoning_tokens'),
                      usage_present=isinstance(usage, dict), at_token_cap=at_cap)


def _request(rnd, prompt, budget):
    messages = [{'role': 'user', 'content': prompt}]
    options = dict(max_tokens=budget, temperature=0)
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


def complete_round(rnd, candidate_id, pair, cfg, change, seed):
    """Finish exactly once with a genuine SDK receipt; return None like the old call."""
    classification = rnd.dataset_key == 'A'
    metric = 'macro_f1' if classification else 'rmse'
    parent = rnd.parent.artifact_id
    comparable = _valid_pair(pair, classification)
    has_candidate = isinstance(candidate_id, str) and bool(candidate_id.strip()) and candidate_id != parent
    gain = (pair[1] - pair[0] if classification else pair[0] - pair[1]) if comparable else None
    eligible = has_candidate and comparable and gain > 1e-8
    evidence = (f'{metric}: parent={pair[0]!r}, candidate={pair[1]!r}.' if comparable else
                'No comparable validation pair.')
    prompt = (f'Round {rnd.round_index}, task {rnd.dataset_key}. {evidence} '
              f'{"Higher" if classification else "Lower"} is better. '
              f'Candidate eligible: {eligible}. Use your judgment: PROMOTE selects the candidate; '
              'RETAIN keeps the actual parent. Never promote without a comparable improvement. '
              'Return only one JSON object with the key "decision" and value "PROMOTE" or "RETAIN".')
    budget = min(_BUDGET, rnd.max_output_tokens)
    receipt, thinking = _request(rnd, prompt, budget)
    vote, telemetry = _read_receipt(receipt, budget)
    take = eligible and vote == 'PROMOTE'
    if not has_candidate:
        reason = 'Retained actual parent: no distinct submitted candidate.'
    elif not comparable:
        reason = 'Retained actual parent: no comparable public metric pair.'
    elif not eligible:
        reason = 'Retained actual parent: public metric did not improve beyond the gate threshold.'
    elif not vote:
        reason = 'Retained actual parent: no usable final model decision (' + telemetry['parse_status'] + ').'
    elif not take:
        reason = 'Retained actual parent: the model voted RETAIN.'
    else:
        reason = 'Promoted candidate: comparable public metric improved and the model voted PROMOTE.'
    telemetry.update(requested_max_tokens=budget, round_max_output_tokens=rnd.max_output_tokens,
                     thinking_option=thinking)
    config = dict(cfg, gate_source=cfg.get('gate_source', 'unavailable'),
                  gate_verdict='pass_better' if take else 'retain', model_choice=vote or 'unrecognized',
                  model_receipt=telemetry, gate_metric=metric, gate_parent=pair[0] if comparable else None,
                  gate_candidate=pair[1] if comparable else None, gate_eligible=eligible)
    rnd.finish(selected_artifact_id=candidate_id if take else parent,
               hypothesis='Round-local continuation may improve the frozen public metric.',
               reason=reason, configuration=config, change_summary=change, seed=seed,
               history_ids=[], model_call_ids=list(rnd.call_ids))
