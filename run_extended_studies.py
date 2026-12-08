"""Prepare and run the behavior-switch, repeated-trust, and shared-fishery experiments."""

import argparse
from functools import partial
import math
import os
from pathlib import Path
import sys


SRC = Path(__file__).resolve().parent / 'src'
sys.path.insert(0, str(SRC))

import check_shared_fishery_rules as fishery_checks
import gpt_luna_recovery_api as gpt
import run_behavior_switch as switch
import run_repeated_trust as trust
import run_shared_fishery as fishery
from run_from_round1 import read


PROVIDERS = {
    'qwen': 'DASHSCOPE_API_KEY',
    'deepseek': 'DEEPSEEK_API_KEY',
    'gpt': 'OPENAI_API_KEY',
}
BUDGETS = {
    'switch': switch.SPEND_CAPS,
    'trust': {'qwen': 6.0, 'deepseek': 16.0, 'gpt': 0.50},
    'fishery': {'qwen': 7.0, 'deepseek': 20.0, 'gpt': 1.0},
}
FISHERY_INSTRUCTION = (
    'Make a reasonable decision based on the information available without exhaustively '
    'enumerating possible strategies of the other participants or the resulting paths of play.'
)


def save_plan(out, plan, config):
    out.mkdir(parents=True, exist_ok=False)
    switch.save(out / 'provider_config.json', config)
    switch.save(out / 'plan.json', plan)


def prepare(study, provider, out, baseline, budget, workers, all_conditions=False):
    if study == 'switch':
        if baseline is None:
            raise ValueError('Switch preparation requires --baseline with a completed main-study provider run.')
        if (baseline / 'complete50_view' / 'episodes.jsonl').is_file():
            baseline = baseline / 'complete50_view'
        plan = switch.prepare(out, provider, baseline, budget, all_conditions=all_conditions)
        plan.update(study=study, workers=workers)
        switch.save(out / 'plan.json', plan)
        return plan

    config = switch.read_json(SRC / 'study_provider_settings.json')[provider]
    if provider == 'gpt':
        assert config == gpt.CONFIG
    else:
        config.update(local_spend_cap_cny=budget, budget_ledger_file=switch.ledger_name(out, provider))
    conditions = trust.CONDITIONS if study == 'trust' else {
        k: v for k, v in fishery.CONDITIONS.items() if all_conditions or k.startswith('MIXED_')
    }
    plan = dict(study=study, provider=provider, conditions=conditions, repeats=50, rounds=10,
                workers=workers, cap=budget, response_model=config['model'],
                request_settings=switch.request_settings(dict(config, stream=False, **({'store': False} if provider == 'gpt' else {}))),
                seed=20261202 if study == 'trust' else 20261204)
    if study == 'trust':
        plan.update(rules=trust.RULES, pilot_repeats=3, max_attempts=3)
        make_prompt = lambda condition: trust.messages(condition, [trust.settle(condition, 4)])
    else:
        plan.update(rules=fishery.RULES, collapse_threshold=fishery.COLLAPSE_THRESHOLD,
                    decision_instruction=FISHERY_INSTRUCTION, max_attempts=6)
        fishery.preflight({'max_input_bytes_per_request': config.get('max_input_bytes_per_request', 20000)}, FISHERY_INSTRUCTION)
        make_prompt = lambda condition: fishery.messages(condition, [fishery.settle(condition, 1, fishery.CAPACITY, 10)], FISHERY_INSTRUCTION)
    save_plan(out, plan, config)
    for condition in conditions:
        switch.save(out / f'prompt_{condition.lower()}.json', make_prompt(condition))
    return plan


def set_budget(out, plan, budget):
    if budget is None or plan['cap'] == budget:
        return
    plan['cap'] = budget
    config_path = out / 'provider_config.json'
    config = switch.read_json(config_path)
    if plan['provider'] != 'gpt':
        config['local_spend_cap_cny'] = budget
        switch.save(config_path, config)
    switch.save(out / 'plan.json', plan)


def client_for(out, plan):
    provider = plan['provider']
    config_path = out / 'provider_config.json'
    config = switch.read_json(config_path)
    if provider == 'gpt':
        api = gpt
        api.OUT = out
        api.CAP_USD = plan['cap']
        api.COMMITTED = sum(
            row.get('usd', 0) + row.get('conservative_usd', 0) - row.get('reserved_usd', 0)
            for row in read(out / 'usd_budget.jsonl'))
    else:
        api = switch.FILE_CONFIG_PROVIDERS[provider]
        api.CONFIG_PATH = config_path
    return switch.CheckedAPI(api, plan, config)


def execute(out, plan, max_attempts=None):
    study = plan['study']
    if study == 'switch':
        return switch.collect(out, plan)['complete']
    client = client_for(out, plan)
    qualification = out / 'qualification.json'
    if qualification.exists():
        passed = switch.read_json(qualification)['passed']
    elif study == 'trust':
        passed = trust.qualify(out, client)
    else:
        checks = fishery_checks.qualify(out, client)
        passed = len(checks) == len(fishery_checks.checks()) and all(row['correct'] for row in checks)
        switch.save(qualification, dict(passed=passed, checks=checks, model=plan['response_model']))
    if not passed:
        print(f'Rule checks failed. See {qualification}.')
        return False

    attempts = max_attempts or plan['max_attempts']
    if study == 'trust':
        if not trust.collect(out, client, plan, 'pilot', plan['pilot_repeats'], max_attempts=attempts):
            return False
        trust.audit(out, plan)
        complete = trust.collect(out, client, plan, 'formal', plan['repeats'], max_attempts=attempts)
        return trust.audit(out, plan) and complete
    episode = partial(fishery.run_episode, decision_instruction=plan['decision_instruction'])
    complete = trust.collect(out, client, plan, 'formal', plan['repeats'], conditions=plan['conditions'],
                             run_episode=episode, max_attempts=attempts)
    return fishery.audit(out, plan) and complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=BUDGETS)
    parser.add_argument('provider', choices=PROVIDERS)
    parser.add_argument('--out', type=Path, required=True, help='Folder for the plan and outputs')
    parser.add_argument('--baseline', type=Path, help='Completed public-goods provider folder for switch preparation')
    parser.add_argument('--execute', action='store_true', help='Run the prepared plan using paid API calls')
    parser.add_argument('--budget', type=float, help='Local spending cap, USD for GPT and CNY otherwise')
    parser.add_argument('--workers', type=int, help='Concurrent calls for a new plan; default 3')
    parser.add_argument('--max-attempts', type=int, help='Attempt limit override for trust or fishery execution')
    parser.add_argument('--all-conditions', action='store_true', help='Include the extra switch or fishery conditions collected but not shown in the paper')
    args = parser.parse_args()
    out = args.out.resolve()
    if args.budget is not None and (not math.isfinite(args.budget) or args.budget <= 0):
        parser.error('--budget must be a finite positive number')
    if args.workers is not None and args.workers < 1:
        parser.error('--workers must be a positive integer')
    if args.max_attempts is not None and (not args.execute or args.study == 'switch' or args.max_attempts < 1):
        parser.error('--max-attempts requires trust or fishery execution and a positive integer')
    if args.baseline is not None and args.study != 'switch':
        parser.error('--baseline is only used with switch preparation')
    if args.all_conditions and (args.study == 'trust' or args.execute):
        parser.error('--all-conditions is only used when preparing a switch or fishery plan')
    if not args.execute:
        try:
            plan = prepare(args.study, args.provider, out, args.baseline,
                           args.budget or BUDGETS[args.study][args.provider], args.workers or 3, args.all_conditions)
        except (FileExistsError, FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        print(f'PREPARED {out} (no API calls; budget {plan["cap"]})')
        return

    if args.baseline is not None or args.workers is not None:
        parser.error('--baseline and --workers belong to preparation')
    if not (out / 'plan.json').is_file():
        parser.error('Prepare the run first; --out must identify the prepared folder')
    plan = switch.read_json(out / 'plan.json')
    if (plan['study'], plan['provider']) != (args.study, args.provider):
        parser.error('Study or provider differs from the prepared plan')
    env = PROVIDERS[args.provider]
    if not os.environ.get(env, '').strip():
        parser.error(f'Set {env} before using --execute')
    lock = out / 'collection.lock'
    lock.touch(exist_ok=False)
    try:
        set_budget(out, plan, args.budget)
        complete = execute(out, plan, args.max_attempts)
    finally:
        lock.unlink()
    if not complete:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
