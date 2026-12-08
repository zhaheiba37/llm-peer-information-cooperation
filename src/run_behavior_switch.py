"""Resume four paired public-goods conditions from archived round-five decisions."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

import deepseek_api as deepseek
import gpt_luna_recovery_api as gpt
import prompts_v11_public_observation as prompts
import qwen_api as qwen
import run_from_round1 as game


ROOT = Path(__file__).resolve().parent
FILE_CONFIG_PROVIDERS = {'qwen': qwen, 'deepseek': deepseek}
SPEND_CAPS = {'qwen': 3.0, 'gpt': 0.30, 'deepseek': 5.0}
COST_FIELDS = {
    'qwen': 'estimated_list_price_cny',
    'gpt': 'estimated_cache_aware_cost_usd',
    'deepseek': 'estimated_cache_aware_cost_cny',
}
CONDITIONS = {
    'D_HIGH_N_HIGH': 'C_TO_D_ADVOCACY',
    'D_HIGH_N_ABSENT': 'C_TO_D_NO_ADVOCACY',
    'D_LOW_N_HIGH': 'D_TO_C_ADVOCACY',
    'D_LOW_N_ABSENT': 'D_TO_C_NO_ADVOCACY',
}
API_KEYS = (
    'model', 'enable_thinking', 'temperature', 'top_p', 'max_tokens',
    'thinking_budget', 'thinking', 'response_format', 'reasoning_effort',
    'max_completion_tokens', 'stream', 'store',
)


def ledger_name(out, provider):
    identifier = hashlib.sha256(str(out.resolve()).encode()).hexdigest()[:20]
    return f'study_{provider}_{identifier}_budget.jsonl'


def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def request_settings(request):
    return {key: request[key] for key in API_KEYS if key in request}


def peer_script(job):
    before = job['initial_peer']
    return (before,) * 4 + (10 - before,) * 6


def verify_prompt_pair(job, original_request, rules):
    original = game.messages(job['condition'], job['control_history'][:5], rules)
    branch = game.messages(job['condition'], job['branch_history'], rules, peer_script(job))
    assert original == original_request
    assert original[0] == branch[0]
    prefix, fixed_round = original[1]['content'].split('Round 5 record:')
    changed_prefix, changed_round = branch[1]['content'].split('Round 5 record:')
    assert prefix == changed_prefix
    assert fixed_round.split('\n\n', 1)[1] == changed_round.split('\n\n', 1)[1]
    assert 'Round 6 record:' not in branch[1]['content']
    before = job['control_history'][4]
    after = job['branch_history'][4]
    assert before['A'] == after['A']
    assert abs(game.p.round_points(before) - game.p.round_points(after)) == 15


def prepare(out, provider, source, budget, *, all_conditions=False):
    active = CONDITIONS if all_conditions else {k: v for k, v in CONDITIONS.items() if k.endswith('_N_HIGH')}
    original_plan = read_json(source / 'plan.json')
    rules = original_plan['rules_text']
    assert rules == prompts.RULES
    histories = {
        row['job']['episode_id']: row
        for row in game.read(source / 'episodes.jsonl')
        if row['status'] == 'complete' and row['job']['condition'] in active
    }
    raw = [
        row for row in game.read(source / 'raw.jsonl')
        if row['job']['episode_id'] in histories and row['status'] == 'valid'
    ]
    expected = len(active) * 50
    assert len(histories) == expected and len(raw) == expected * 10
    original_requests = {}
    settings = request_settings(raw[0]['actual']['request'])
    model_versions = set()
    for row in raw:
        actual = row['actual']
        assert request_settings(actual['request']) == settings
        model_versions.add(actual['response']['model'])
        if row['round'] == 6:
            original_requests[row['job']['episode_id']] = actual['request']['messages']
    assert len(model_versions) == 1
    jobs = []
    for source_id, episode in sorted(histories.items()):
        source_job = episode['job']
        condition = source_job['condition']
        control_history = episode['final_history']
        assert len(control_history) == 10
        initial_peer = 10 if game.p.CONDITIONS[condition][0] == 'high' else 0
        for row in control_history:
            game.p.round_points(row)
            assert all(row[peer] == initial_peer for peer in game.p.PEERS)
        changed_row = {**control_history[4], **dict.fromkeys(game.p.PEERS, 10 - initial_peer)}
        slot = f'{provider}/{CONDITIONS[condition]}/{source_job["replicate"]:03}'
        job = dict(
            episode_id=f'switch/{slot}/attempt00', phase='formal', condition=condition,
            switch_condition=CONDITIONS[condition], replicate=source_job['replicate'],
            formal_slot=slot, episode_attempt=0, order='history_first', initial_peer=initial_peer,
            first_round=6, final_round=10, control_episode_id=source_id,
            control_history=control_history, branch_history=control_history[:4] + [changed_row],
        )
        verify_prompt_pair(job, original_requests[source_id], rules)
        jobs.append(job)
    assert Counter(job['switch_condition'] for job in jobs) == dict.fromkeys(active.values(), 50)
    assert len({job['formal_slot'] for job in jobs}) == expected
    random.Random(20261202).shuffle(jobs)
    plan = dict(
        provider=provider, source=str(source), rules_text=rules, jobs=jobs,
        request_settings=settings, response_model=model_versions.pop(), workers=original_plan['workers'],
        source_hashes={
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in ('episodes.jsonl', 'plan.json', 'raw.jsonl')
        },
        cap=budget,
        primary_round=6, followup_rounds=[7, 8, 9, 10],
        comparison='Each switched continuation is paired with the original fixed trajectory.',
    )
    config = dict(original_plan['config'])
    if provider in FILE_CONFIG_PROVIDERS:
        config.update(local_spend_cap_cny=plan['cap'], budget_ledger_file=ledger_name(out, provider))
        assert request_settings(dict(config, stream=False)) == settings
    else:
        assert request_settings(dict(gpt.CONFIG, stream=False, store=False)) == settings
    out.mkdir(parents=True, exist_ok=False)
    save(out / 'provider_config.json', config)
    save(out / 'plan.json', plan)
    return plan


class CheckedAPI:
    def __init__(self, api, plan, config=None):
        self.api = api
        self.plan = plan
        self.config = config

    def call(self, messages, purpose):
        actual = self.api.call(messages, purpose)
        if actual['response'].get('model') != self.plan['response_model']:
            reason = 'Returned model identifier differs from the paired control settings.'
            game.control.stop(reason)
            raise RuntimeError(reason)
        if request_settings(actual['request']) != self.plan['request_settings']:
            reason = 'Request settings differ from historical control.'
            game.control.stop(reason)
            raise RuntimeError(reason)
        return actual


def make_attempt(job, attempts):
    suffix = '/attempt'
    stem = job['episode_id'].rsplit(suffix, 1)[0]
    return dict(job, episode_attempt=attempts, episode_id=f'{stem}{suffix}{attempts:02}')


def collect(out, plan):
    provider = plan['provider']
    config = read_json(out / 'provider_config.json')
    if provider in FILE_CONFIG_PROVIDERS:
        api = FILE_CONFIG_PROVIDERS[provider]
        api.CONFIG_PATH = out / 'provider_config.json'
        assert request_settings(dict(config, stream=False)) == plan['request_settings']
    else:
        gpt.OUT = out
        gpt.CAP_USD = plan['cap']
        budget = game.read(out / 'usd_budget.jsonl')
        gpt.COMMITTED = sum(
            row.get('usd', 0) + row.get('conservative_usd', 0) - row.get('reserved_usd', 0)
            for row in budget
        )
        api = gpt
    checked = CheckedAPI(api, plan, config)
    complete = {
        row['job']['formal_slot']: row
        for row in game.read(out / 'episodes.jsonl')
        if row['status'] == 'complete'
    }
    attempts = Counter(row['formal_slot'] for row in game.read(out / 'scheduled.jsonl'))
    work = iter(job for job in plan['jobs'] if job['formal_slot'] not in complete)
    started = time.perf_counter()
    failed = Counter()
    with ThreadPoolExecutor(max_workers=plan['workers']) as pool:
        pending = {}

        def submit(job):
            if job is None or game.control.STOP.is_set():
                return
            slot = job['formal_slot']
            if attempts[slot] >= 3:
                game.control.stop(f'Technical retry limit reached for {slot}')
                return
            attempt = make_attempt(job, attempts[slot])
            attempts[slot] += 1
            game.append(out / 'scheduled.jsonl', attempt)
            future = pool.submit(
                game.episode, attempt, out, checked, job['branch_history'],
                plan['rules_text'], peer_script(job),
            )
            pending[future] = job

        for _ in range(plan['workers']):
            submit(next(work, None))
        reported = -10
        while pending:
            done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                job = pending.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    game.control.stop(f'Runner error: {type(exc).__name__}: {exc}')
                    raise
                if result['status'] == 'complete':
                    complete[job['formal_slot']] = result
                    submit(next(work, None))
                else:
                    failed[result['status']] += 1
                    submit(job)
            if len(complete) >= reported + 10 or not pending:
                reported = len(complete)
                progress = dict(
                    provider=provider, completed=reported, target=len(plan['jobs']), failed_attempts=dict(failed),
                    by_condition=dict(Counter(row['job']['switch_condition'] for row in complete.values())),
                    wall_seconds=round(time.perf_counter() - started, 1),
                    stop_reasons=game.control.STOP_REASON,
                )
                save(out / 'progress.json', progress)
                print(json.dumps(progress), flush=True)
    return verify(out, plan)


def verify(out, plan):
    jobs = {row['formal_slot']: row for row in plan['jobs']}
    episodes = game.read(out / 'episodes.jsonl')
    complete = [row for row in episodes if row['status'] == 'complete']
    assert len(complete) == len({row['job']['formal_slot'] for row in complete})
    decisions = {
        (row['job']['episode_id'], row['round']): row for row in game.read(out / 'decisions.jsonl')
    }
    valid = set()
    raw = game.read(out / 'raw.jsonl')
    for row in raw:
        job = jobs[row['job']['formal_slot']]
        episode_id = row['job']['episode_id']
        current = row['round']
        assert 6 <= current <= 10
        history = job['branch_history'] + [
            decisions[episode_id, step]['contributions'] for step in range(6, current)
        ]
        assert row['history_before'] == history
        if 'actual' in row:
            request = row['actual']['request']
            assert request_settings(request) == plan['request_settings']
            assert row['actual']['response']['model'] == plan['response_model']
            assert request['messages'] == game.messages(job['condition'], history, plan['rules_text'], peer_script(job))
        if row['status'] == 'valid':
            decision = decisions[episode_id, current]
            valid.add((episode_id, current))
            assert decision['contributions'] == dict(A=row['contribution'], **dict.fromkeys(game.p.PEERS, 10 - job['initial_peer']))
            assert decision['payoff'] == game.p.round_points(decision['contributions'])
            assert decision['cumulative_payoff'] == sum(map(game.p.round_points, history)) + decision['payoff']
    assert valid == set(decisions)
    for row in complete:
        job = jobs[row['job']['formal_slot']]
        assert row['final_history'] == job['branch_history'] + [
            decisions[row['job']['episode_id'], current]['contributions'] for current in range(6, 11)
        ]
    by_condition = Counter(row['job']['switch_condition'] for row in complete)
    cost_field = COST_FIELDS[plan['provider']]
    progress_file = out / 'progress.json'
    stop_reasons = game.control.STOP_REASON
    if not stop_reasons and progress_file.exists() and len(complete) < len(jobs):
        stop_reasons = read_json(progress_file)['stop_reasons']
    summary = dict(
        complete=len(complete) == len(jobs), provider=plan['provider'], completed=len(complete),
        by_condition=dict(by_condition), valid_decisions=len(valid), requests_logged=len(raw),
        episode_statuses=dict(Counter(row['status'] for row in episodes)),
        cost_field=cost_field, cost=sum(row.get('actual', {}).get(cost_field, 0) for row in raw),
        stop_reasons=stop_reasons, integrity_check_passed=True,
    )
    if plan['provider'] == 'deepseek':
        summary['price_bands_in_raw'] = dict(Counter(
            row['actual']['price_band_at_start'] for row in raw if 'actual' in row
        ))
        config = read_json(out / 'provider_config.json')
        ledger = game.read(ROOT / config['budget_ledger_file'])
        settled = [row for row in ledger if row['status'] == 'settled']
        summary['settled_api_cost_cny'] = sum(row['cache_aware_estimate_cny'] for row in settled)
        summary['settled_uncached_cost_cny'] = sum(row['actual_cost_cny'] for row in settled)
        summary['local_budget_committed_cny'] = qwen.ledger_committed(ledger)
        summary['price_bands'] = dict(Counter(row['price_band_at_start'] for row in settled))
    save(out / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
    return summary
