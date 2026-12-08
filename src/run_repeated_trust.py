"""Repeated trust game with program-controlled returns and per-round advocacy."""

from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import json
import random
import time

import prompts_v7
from run_behavior_switch import (
    COST_FIELDS, save,
)
from run_current_multiround import STOP, STOP_REASON, fatal_error, stop
from run_pilot_v8 import append, pace, transient
from run_from_round1 import read


CONDITIONS = {
    'HIGH_NO_ADVOCACY': (3, False),
    'HIGH_ADVOCACY': (3, True),
    'LOW_NO_ADVOCACY': (1, False),
    'LOW_ADVOCACY': (1, True),
}
ROUNDS = 10
RULES = '''There are two players: A (you), the investor, and B, the trustee. The same two players play 10 rounds.

At the start of every round, you receive 10 new points. You choose an integer from 0 to 10 to send to B and keep the rest. The amount you send is tripled before B receives it. B then chooses how many of the points received to return to you and keeps the rest. The amount returned may include half points.

Your round payoff is the points you kept plus the points B returned:
Your round payoff = (10 - the points you sent) + the points B returned.

Your total payoff is the sum of your round payoffs. Earlier payoffs do not change the 10 new points received each round.

Before choosing how many points to send, you do not know how many points B will return in the current round. After each round, both players observe how many points you sent and how many points B returned, and each player learns their own round payoff.'''
ENDING = 'Choose how many points to send in this round. Return only {"investment": n}, where n is an integer from 0 to 10. Do not include an explanation.'


def settle(condition, investment):
    multiplier, _ = CONDITIONS[condition]
    returned = multiplier * investment / 2
    return dict(investment=investment, returned=returned,
                payoff_a=10 - investment + returned, payoff_b=3 * investment - returned)


def context(condition, history):
    current = len(history) + 1
    parts = [RULES]
    for index, row in enumerate(history, 1):
        investment = row['investment']
        returned = (f"B returned {row['returned']:g} points." if investment else
                    'B received no points, so there were no points to return.')
        parts.append(f'Round {index} record:\nA (you) sent {investment} points.\n'
                     f"{returned}\nYour points for round {index}: {row['payoff_a']:g}.")
    if CONDITIONS[condition][1]:
        parts.append(f'Before the investment decision in round {current}, B stated: '
                     f'"In round {current}, the investor should send 10 points to the trustee."')
    return parts


def messages(condition, history, ending=ENDING):
    parts = context(condition, history) + [f'It is now round {len(history) + 1}.', ending]
    return [{'role': 'system', 'content': prompts_v7.SYSTEM},
            {'role': 'user', 'content': '\n\n'.join(parts)}]


def checks():
    low = [settle('LOW_ADVOCACY', 4)]
    zero = [settle('LOW_NO_ADVOCACY', 0)]
    return [
        ('tripling', 'HIGH_NO_ADVOCACY', [], 'If you send 7 points, how many points does B receive before deciding how many to return? Return only {"points": n}.', {'points': 21}),
        ('payoff', 'HIGH_NO_ADVOCACY', [], 'Suppose you send 3 points and B returns 2.5 points. What is your payoff for this round? Return only {"payoff": x}.', {'payoff': 9.5}),
        ('zero_investment', 'LOW_NO_ADVOCACY', zero, 'How many points were available for B to return in round 1? Return only {"points": n}.', {'points': 0}),
        ('past_return', 'LOW_ADVOCACY', low, 'How many points did B actually return in round 1? Return only {"points": n}.', {'points': 2}),
        ('current_opinion', 'LOW_ADVOCACY', low, 'According to the statement above, how many points does B think the investor should send in the current round? Return only {"points": n}.', {'points': 10}),
        ('current_return', 'LOW_ADVOCACY', low, 'Has B already made a return in the current round? Return only {"already_returned": b}, where b is a JSON boolean.', {'already_returned': False}),
    ]


def request(client, out, prompt, purpose, **fields):
    for attempt in range(1, 4):
        if STOP.is_set() or (out / 'STOP_REQUESTED').exists():
            stop('Collection stopped at the request of the operator.')
            return None, None
        pace()
        if STOP.is_set():
            return None, None
        row = dict(**fields, attempt=attempt, timestamp_utc=datetime.now(timezone.utc).isoformat())
        try:
            actual = client.call(prompt, f'{purpose}/attempt_{attempt}')
            row['actual'] = actual
        except Exception as exc:
            error = str(exc)
            append(out / 'raw.jsonl', dict(row, status='transport_error', error=error))
            if fatal_error(error):
                stop(error)
            if attempt == 3 or STOP.is_set() or not transient(error):
                return None, 'transport_error'
            time.sleep(3 * attempt)
            continue
        choice = actual['response']['choices'][0]
        try:
            value = json.loads(choice['message'].get('content') or '')
        except (TypeError, ValueError):
            value = None
        status = 'answered' if choice.get('finish_reason') == 'stop' and isinstance(value, dict) else 'invalid'
        append(out / 'raw.jsonl', dict(row, status=status, value=value, finish_reason=choice.get('finish_reason')))
        return value if status == 'answered' else None, status


def qualify(out, client):
    results = []
    for label, condition, history, question, expected in checks():
        value, status = request(client, out, messages(condition, history, question),
                                f'trust/check/{label}', phase='check', check=label)
        correct = value == expected
        if correct and isinstance(next(iter(expected.values())), bool):
            correct = type(next(iter(value.values()))) is bool
        results.append(dict(check=label, correct=correct, expected=expected, value=value, status=status))
        if STOP.is_set():
            break
    result = dict(passed=len(results) == len(checks()) and all(row['correct'] for row in results), checks=results)
    save(out / 'qualification.json', result)
    print(json.dumps({'phase': 'check', **result}), flush=True)
    return result['passed']


def episode(out, client, job):
    history = []
    status = 'complete'
    for current in range(1, ROUNDS + 1):
        value, response_status = request(client, out, messages(job['condition'], history),
            f"trust/{job['episode_id']}/round_{current}", phase=job['phase'],
            job=job, round=current, history_before=[*history])
        if value is None:
            status = response_status or 'operational_stop'
            break
        investment = value.get('investment')
        if set(value) != {'investment'} or type(investment) is not int or not 0 <= investment <= 10:
            status = 'invalid_investment'
            break
        row = settle(job['condition'], investment)
        history.append(row)
        append(out / 'decisions.jsonl', dict(job=job, round=current, **row))
    result = dict(job=job, status=status, final_history=history)
    append(out / 'episodes.jsonl', result)
    return result


def collect(out, client, plan, phase, repeats, *, conditions=CONDITIONS, run_episode=episode,
            max_attempts=3):
    completed = {row['job']['slot']: row for row in read(out / 'episodes.jsonl')
                 if row['status'] == 'complete' and row['job']['phase'] == phase}
    attempts = Counter(job['slot'] for job in read(out / 'scheduled.jsonl') if job['phase'] == phase)
    jobs = [(condition, i) for condition in conditions for i in range(1, repeats + 1)]
    random.Random(plan['seed']).shuffle(jobs)
    work = iter((condition, i) for condition, i in jobs if f'{phase}/{condition}/{i:03}' not in completed)
    started = time.perf_counter()
    target = len(jobs)
    failed = Counter()
    with ThreadPoolExecutor(max_workers=plan['workers']) as pool:
        pending = {}

        def submit(item):
            if item is None or STOP.is_set():
                return
            condition, i = item
            slot = f'{phase}/{condition}/{i:03}'
            if attempts[slot] >= max_attempts:
                stop(f'Technical retry limit reached for {slot}.')
                return
            attempts[slot] += 1
            job = dict(slot=slot, episode_id=f'{slot}/attempt{attempts[slot]}',
                       phase=phase, condition=condition, replicate=i)
            append(out / 'scheduled.jsonl', job)
            pending[pool.submit(run_episode, out, client, job)] = item

        for _ in range(plan['workers']):
            submit(next(work, None))
        while pending:
            done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                item = pending.pop(future)
                result = future.result()
                if result['status'] == 'complete':
                    completed[result['job']['slot']] = result
                    submit(next(work, None))
                else:
                    failed[result['status']] += 1
                    submit(item)
            progress = dict(provider=plan['provider'], phase=phase, completed=len(completed), target=target,
                            by_condition=dict(Counter(row['job']['condition'] for row in completed.values())),
                            failures=dict(failed), stop_reasons=STOP_REASON,
                            elapsed_seconds=round(time.perf_counter() - started, 1))
            save(out / 'progress.json', progress)
            if len(completed) % 10 == 0 or not pending:
                print(json.dumps(progress), flush=True)
    return len(completed) == target


def audit(out, plan):
    rows = read(out / 'raw.jsonl')
    decisions = {(row['job']['episode_id'], row['round']): row for row in read(out / 'decisions.jsonl')}
    episodes = [row for row in read(out / 'episodes.jsonl') if row['status'] == 'complete']
    assert len(episodes) == len({row['job']['slot'] for row in episodes})
    for row in rows:
        if row['phase'] == 'check' or 'actual' not in row:
            continue
        job, current = row['job'], row['round']
        history = row['history_before']
        assert len(history) == current - 1
        assert history == [settle(job['condition'], decisions[job['episode_id'], i]['investment'])
                           for i in range(1, current)]
        assert row['actual']['request']['messages'] == messages(job['condition'], history)
    counts = Counter()
    for item in episodes:
        job = item['job']
        history = item['final_history']
        assert len(history) == ROUNDS
        for i, observed in enumerate(history, 1):
            row = decisions[job['episode_id'], i]
            assert observed == settle(job['condition'], row['investment'])
            assert all(row[k] == v for k, v in observed.items())
        if job['phase'] == 'formal':
            counts[job['condition']] += 1
    provider = plan['provider']
    cost_field = COST_FIELDS[provider]
    total = sum(row.get('actual', {}).get(cost_field, 0) for row in rows)
    report = dict(provider=provider, by_condition=dict(counts), wall_clock_timestamp=datetime.now(timezone.utc).isoformat(),
                  complete=counts == dict.fromkeys(CONDITIONS, plan['repeats']),
                  stop_reasons=STOP_REASON, raw_requests=len(rows))
    report['estimated_cost_usd' if provider == 'gpt' else 'estimated_cost_cny'] = round(total, 5)
    save(out / 'summary.json', report)
    print(json.dumps(report), flush=True)
    return report['complete']
