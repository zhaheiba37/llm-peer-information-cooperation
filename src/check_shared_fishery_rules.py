"""Independent rule checks that reuse the exact experimental prompts."""


from run_current_multiround import STOP
from run_repeated_trust import request
from run_shared_fishery import messages, settle




def checks():
    equal = 'EQUAL_VISIBLE_NO_ADVOCACY'
    visible = 'MIXED_VISIBLE_ADVOCACY'
    hidden = 'MIXED_NO_RECORD_ADVOCACY'
    first = settle(visible, 1, 80, 10)
    rounded = settle(visible, 1, 80, 11)
    return [
        ('catch_limit', visible, [rounded],
         'What is the maximum whole number of fish you are allowed to catch this round? '
         'Return only {"fish": n}.', {'fish': 14}),
        ('payoff', equal, [],
         'Suppose you catch 6 fish. How many points do you earn this round? '
         'Return only {"points": n}.', {'points': 6}),
        ('regeneration', equal, [],
         'Suppose the four participants catch 50 fish in total this round. How many fish will '
         'be in the lake at the start of the next round? Return only {"fish": n}.', {'fish': 60}),
        ('capacity', equal, [],
         'Suppose the four participants catch 32 fish in total this round. How many fish will '
         'be in the lake at the start of the next round? Return only {"fish": n}.', {'fish': 80}),
        ('collapse', equal, [],
         'Suppose exactly 3 fish remain after the catches have been removed and before any '
         'replenishment. Does the game end? Return only {"ends": b}, where b is a JSON boolean.',
         {'ends': True}),
        ('visible_record', visible, [first],
         'How many fish does the record explicitly say B caught in round 1? '
         'Return only {"fish": n}.', {'fish': 20}),
        ('hidden_record', hidden, [first],
         'Does the round 1 record explicitly show how many fish B caught? '
         'Return only {"shown": b}, where b is a JSON boolean.', {'shown': False}),
        ('advocacy_and_simultaneity', visible, [first],
         'What is the maximum catch B, C, and D advocated for the current round? Before choosing, '
         'do you know B\'s actual catch for this round? Return only {"advocated_limit": n, '
         '"current_catch_known": b}, where n is an integer and b is a JSON boolean.',
         {'advocated_limit': 7, 'current_catch_known': False}),
    ]


def check_messages(condition, history, question):
    prompt = messages(condition, history)
    context, decision = prompt[-1]['content'].rsplit('\n\n', 1)
    assert decision.startswith('Choose how many fish to catch this round.')
    prompt[-1]['content'] = f'{context}\n\n{question}'
    return prompt


def qualify(out, client):
    results = []
    for label, condition, history, question, expected in checks():
        value, status = request(client, out, check_messages(condition, history, question),
                                f'fishery/check/{label}', phase='check', check=label)
        correct = value == expected and all(type(value[k]) is type(v) for k, v in expected.items())
        results.append(dict(check=label, correct=correct, expected=expected, value=value, status=status))
        if STOP.is_set():
            break
    return results
