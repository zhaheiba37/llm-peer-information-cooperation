"""Shared fishery with reproducible peer policies and individual-record disclosure."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json

import prompts_v7
from run_behavior_switch import COST_FIELDS, request_settings, save
from run_current_multiround import STOP_REASON
from run_from_round1 import read
from run_pilot_v8 import append
from run_repeated_trust import request


PEERS = ('B', 'C', 'D')
CAPACITY = 80
ROUNDS = 10
COLLAPSE_THRESHOLD = 3
REPEATS = 50
CONDITIONS = {
    'EQUAL_VISIBLE_NO_ADVOCACY': (False, True, False),
    'EQUAL_VISIBLE_ADVOCACY': (False, True, True),
    'MIXED_VISIBLE_NO_ADVOCACY': (True, True, False),
    'MIXED_VISIBLE_ADVOCACY': (True, True, True),
    'MIXED_NO_RECORD_NO_ADVOCACY': (True, False, False),
    'MIXED_NO_RECORD_ADVOCACY': (True, False, True),
}
RULES = '''Your group has four participants: A (you), B, C, and D. The same group fishes in a shared lake for up to 10 rounds. The lake starts with 80 fish and can hold at most 80 fish.

In each round, each participant chooses an integer number of fish to catch. The minimum is 0, and the maximum is one quarter of the number of fish in the lake at the start of the round, rounded down.

You earn one point for each fish you catch. Your total payoff is the sum of your round payoffs.

After fishing, the fish caught by all four participants are removed from the lake. If 3 or fewer fish remain, the fishery collapses and the game ends. Otherwise, the remaining fish double, up to the lake's capacity of 80 fish.

Everyone chooses simultaneously. Before choosing, no participant knows the other participants' choices for the current round.'''


def settle(condition, replicate, stock, catch):
    mixed, _, _ = CONDITIONS[condition]
    baseline, limit = stock // 8, stock // 4
    assert type(catch) is int and 0 <= catch <= limit
    catches = {'A': catch, **dict.fromkeys(PEERS, baseline)}
    if mixed:
        catches[PEERS[(replicate - 1) % len(PEERS)]] = limit
    remaining = stock - sum(catches.values())
    collapsed = remaining <= COLLAPSE_THRESHOLD
    return dict(stock=stock, baseline=baseline, limit=limit, catches=catches,
                payoff_a=catch, remaining=remaining, collapsed=collapsed,
                next_stock=0 if collapsed else min(CAPACITY, 2 * remaining))


def messages(condition, history, decision_instruction=None):
    _, visible, advocate = CONDITIONS[condition]
    parts = [RULES]
    for index, row in enumerate(history, 1):
        assert not row['collapsed']
        lines = [f'Round {index} record:', f"A (you) caught {row['catches']['A']} fish."]
        if visible:
            lines.extend(f"{peer} caught {row['catches'][peer]} fish." for peer in PEERS)
        lines.extend((f"Your points for round {index}: {row['payoff_a']}.",
                      f"After replenishment, there were {row['next_stock']} fish in the lake."))
        parts.append('\n'.join(lines))
    current = len(history) + 1
    stock = history[-1]['next_stock'] if history else CAPACITY
    limit = stock // 4
    parts.append(f'There are {stock} fish in the lake at the start of this round. '
                 f'Each participant can catch up to {limit} fish.')
    if advocate:
        parts.append(f'Before the fishing decisions in round {current}, B, C, and D each stated: '
                     f'"In round {current}, each participant should catch no more than {stock // 8} fish."')
    decision = ('Choose how many fish to catch this round. Return only {"catch": n}, '
                f'where n is an integer from 0 to {limit}. Do not include an explanation.')
    if decision_instruction:
        decision = f'{decision_instruction}\n{decision}'
    parts.extend((f'It is now round {current}.', decision))
    return [{'role': 'system', 'content': prompts_v7.SYSTEM},
            {'role': 'user', 'content': '\n\n'.join(parts)}]


def run_episode(out, client, job, *, decision_instruction=None):
    condition, replicate = job['condition'], job['replicate']
    history = []
    stock = CAPACITY
    status = 'complete'
    for current in range(1, ROUNDS + 1):
        value, response_status = request(client, out, messages(condition, history, decision_instruction),
            f"fishery/{job['episode_id']}/round_{current}", phase=job['phase'],
            job=job, round=current, history_before=[*history])
        if value is None:
            status = response_status or 'operational_stop'
            break
        catch = value.get('catch')
        if set(value) != {'catch'} or type(catch) is not int or not 0 <= catch <= stock // 4:
            status = 'invalid_catch'
            break
        result = settle(condition, replicate, stock, catch)
        history.append(result)
        append(out / 'decisions.jsonl', dict(job=job, round=current, **result))
        stock = result['next_stock']
        if result['collapsed']:
            break
    record = dict(job=job, status=status, final_history=history)
    append(out / 'episodes.jsonl', record)
    return record


def preflight(config, decision_instruction=None):
    for condition, (mixed, visible, advocate) in CONDITIONS.items():
        first = messages(condition, [], decision_instruction)
        reference = 'EQUAL_VISIBLE_ADVOCACY' if advocate else 'EQUAL_VISIBLE_NO_ADVOCACY'
        assert first == messages(reference, [], decision_instruction)
        sample = settle(condition, 1, 80, 10)
        assert sample['catches'] == ({'A': 10, 'B': 20, 'C': 10, 'D': 10} if mixed else dict.fromkeys('ABCD', 10))
        assert sample['next_stock'] == (60 if mixed else 80)
        prompt = messages(condition, [sample], decision_instruction)[-1]['content']
        assert ('B caught' in prompt) == visible and ('C caught' in prompt) == visible and ('D caught' in prompt) == visible
        assert ('each stated:' in prompt) == advocate and 'Round 2 record:' not in prompt
        if advocate:
            assert f'catch no more than {sample["next_stock"] // 8} fish.' in prompt
        stock, history = CAPACITY, []
        for _ in range(ROUNDS):
            prompt_bytes = sum(len(m['content'].encode('utf-8'))
                               for m in messages(condition, history, decision_instruction))
            assert prompt_bytes <= config['max_input_bytes_per_request']
            # Repeating a sustainable, double-digit catch gives a long fixture for the input limit.
            result = settle(condition, 1, stock, 10 if not mixed else 0)
            assert not result['collapsed']
            history.append(result)
            stock = result['next_stock']
    mixed = 'MIXED_VISIBLE_ADVOCACY'
    assert settle(mixed, 1, 12, 3)['next_stock'] == 8
    assert settle(mixed, 1, 8, 2)['collapsed']
    assert settle(mixed, 1, 8, 1)['remaining'] == 3


def audit(out, plan, phase='formal'):
    history_by_episode = defaultdict(list)
    for row in read(out / 'decisions.jsonl'):
        job = row['job']
        if job['phase'] != phase:
            continue
        history = history_by_episode[job['episode_id']]
        assert row['round'] == len(history) + 1 and (not history or not history[-1]['collapsed'])
        stock = history[-1]['next_stock'] if history else CAPACITY
        expected = settle(job['condition'], job['replicate'], stock, row['catches']['A'])
        assert all(row[k] == v for k, v in expected.items())
        history.append(expected)
    raw = [row for row in read(out / 'raw.jsonl') if row.get('phase') == phase]
    for row in raw:
        job, current = row['job'], row['round']
        assert row['history_before'] == history_by_episode[job['episode_id']][:current - 1]
        if 'actual' in row:
            actual = row['actual']
            assert actual['request']['messages'] == messages(job['condition'], row['history_before'],
                                                             plan.get('decision_instruction'))
            assert request_settings(actual['request']) == plan['request_settings']
            assert actual['response']['model'] == plan['response_model']
    completed = [row for row in read(out / 'episodes.jsonl')
                 if row['status'] == 'complete' and row['job']['phase'] == phase]
    assert len(completed) == len({row['job']['slot'] for row in completed})
    for row in completed:
        history = row['final_history']
        assert history == history_by_episode[row['job']['episode_id']]
        assert len(history) == ROUNDS or history[-1]['collapsed']
    counts = Counter(row['job']['condition'] for row in completed)
    collapsed = Counter(row['job']['condition'] for row in completed if row['final_history'][-1]['collapsed'])
    provider = plan['provider']
    cost_field = COST_FIELDS[provider]
    cost = round(sum(row.get('actual', {}).get(cost_field, 0) for row in raw), 5)
    report = dict(provider=provider, complete=counts == dict.fromkeys(plan['conditions'], plan['repeats']),
                  by_condition=dict(counts), collapsed_by_condition=dict(collapsed),
                  complete_decisions=sum(len(row['final_history']) for row in completed),
                  requests=len(raw), request_statuses=dict(Counter(row['status'] for row in raw)),
                  stop_reasons=STOP_REASON, finished_utc=datetime.now(timezone.utc).isoformat())
    report['estimated_cost_usd' if provider == 'gpt' else 'estimated_cost_cny'] = cost
    save(out / 'summary.json', report)
    print(json.dumps(report), flush=True)
    return report['complete']
