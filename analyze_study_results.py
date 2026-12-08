"""Generate the main experiment figures, result tables, and statistical summaries."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

MODEL_IDS = ('qwen', 'deepseek', 'gpt')
MODEL_NAMES = ('Qwen', 'DeepSeek', 'GPT')
BLUE, ORANGE, GREY = '#185DAD', '#AD4D12', '#475569'
TEXT, LIGHT, SHARED = '#17243A', '#DDE5EF', '#8190A5'
REPS = 5000
rng = np.random.default_rng(20261204)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 7.5,
    'text.color': TEXT,
    'axes.labelcolor': TEXT,
    'axes.titlecolor': TEXT,
    'xtick.color': GREY,
    'ytick.color': GREY,
    'axes.unicode_minus': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'savefig.facecolor': 'white',
})

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def completed(folder, required, optional=()):
    grouped = defaultdict(list)
    for line in (folder / 'episodes.jsonl').read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        ep = json.loads(line)
        if ep['status'] == 'complete' and ep['job']['phase'] == 'formal':
            group = ep['job'].get('switch_condition', ep['job']['condition'])
            grouped[group].append(ep)
    known = set(required) | set(optional)
    if not set(required) <= grouped.keys() or not grouped.keys() <= known:
        raise ValueError(f'Unexpected conditions in {folder}: {list(grouped)}')
    for group, episodes in grouped.items():
        assert len(episodes) == 50, (folder, group, len(episodes))
        assert len({ep['job']['replicate'] for ep in episodes}) == 50
    return grouped

def matrix(grouped, key):
    result = {}
    for group, episodes in grouped.items():
        values = np.array([[item[key] for item in ep['final_history']] for ep in episodes])
        assert values.shape == (50, 10) and np.all((0 <= values) & (values <= 10))
        result[group] = values
    return result

def boot_means(values):
    idx = rng.integers(0, len(values), size=(REPS, len(values)))
    return values[idx].mean(axis=1)

def estimate(value, draws):
    samples = np.asarray(draws)
    if samples.ndim == 1:
        valid = samples[np.isfinite(samples)]
        limits = np.quantile(valid, (.025, .975)) if len(valid) else [np.nan, np.nan]
    else:
        limits = np.array([estimate(0, column)[1:] for column in samples.T]).T
    return np.stack((value, *limits))


def divide(numerator, denominator):
    numerator, denominator = np.broadcast_arrays(numerator, denominator)
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator != 0)


def write_rows(output, stem, rows):
    with (output / f'{stem}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def json_value(value):
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value

def fmt(result, digits=2):
    return np.asarray(result).round(digits).tolist()

def finish_axes(ax, low, high, y_ticks, x_ticks):
    ax.set_ylim(low, high)
    ax.set_yticks(y_ticks)
    ax.set_xticks(x_ticks)
    ax.grid(axis='y', color=LIGHT, linewidth=0.65)
    ax.set_axisbelow(True)
    for edge in ('left', 'bottom'):
        ax.spines[edge].set_color('#A2AFC0')
    ax.tick_params(length=2.2, width=.65, labelsize=7.5, direction='in', pad=3)

def trajectory(ax, x, val, color, solid=True, interval=True, marker=None):
    mean, low, high = val
    if interval:
        ax.fill_between(x, low, high, color=color, alpha=0.14 if solid else 0.10,
                        edgecolor='none', zorder=2)
    ax.plot(x, mean, color=color, lw=1.22, ls='-' if solid else '--',
            marker=marker or ('o' if solid else 's'), ms=2.9, mew=.7,
            mfc=color if solid else 'white', zorder=3)

def key(color, label, solid=True, marker=None):
    return Line2D([], [], color=color, label=label, ls='-' if solid else '--',
                  lw=1.22, marker=marker or ('o' if solid else 's'), ms=3.0,
                  mfc=color if solid else 'white')

def time_axis(ax, first, labels, label=False):
    ax.set_xlim(first-.22, 10.22)
    ax.set_xticks(labels)
    if label:
        ax.set_xlabel('Round', fontsize=7.5, labelpad=2)

def figure(rows, height, top, bottom, hspace):
    fig, axes = plt.subplots(rows, 3, figsize=(170.94/25.4, height), squeeze=False)
    fig.subplots_adjust(left=.089, right=.986, top=top, bottom=bottom,
                        wspace=.22, hspace=hspace)
    return fig, axes

def legend(fig, handles):
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.53, .985),
               ncol=len(handles), frameon=False, columnspacing=1.35, handlelength=2.6,
               fontsize=7.5)

def save(fig, stem, output):
    fig.savefig(output / f'{stem}.png', dpi=350)
    fig.savefig(output / f'{stem}.pdf')
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for stage in ('public-goods', 'switch', 'trust', 'fishery'):
        parser.add_argument(f'--{stage}', nargs=3, type=Path, required=True,
                            metavar=('QWEN', 'DEEPSEEK', 'GPT'),
                            help='Provider result folders in Qwen, DeepSeek, GPT order')
    parser.add_argument('--output', type=Path, default=Path('analysis_output/study_results'))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)

    results = defaultdict(dict)
    main_fig, main_axes = figure(1, 2.55, .78, .23, 0)
    effect_fig, effect_axes = figure(1, 2.29, .74, .24, 0)
    public_table = [['model', 'peers_10_appeal', 'peers_10_no_opinion',
                     'peers_0_appeal', 'peers_0_no_opinion']]
    visibility_table = [['model', 'visible_no_opinion_pct', 'visible_appeal_pct',
                         'hidden_no_opinion_pct', 'hidden_appeal_pct',
                         'reduction_difference_pp', 'ci_low_pp', 'ci_high_pp']]
    main_conditions = tuple(f'D_{side}_N_{opinion}' for side in ('HIGH','LOW')
                            for opinion in ('HIGH','ABSENT','LOW'))
    switch_required = ['D_TO_C_ADVOCACY', 'C_TO_D_ADVOCACY']
    switch_optional = ['D_TO_C_NO_ADVOCACY', 'C_TO_D_NO_ADVOCACY']
    trust_conditions = tuple(f'{side}_{op}' for side in ('HIGH','LOW')
                             for op in ('ADVOCACY','NO_ADVOCACY'))
    fish_required = tuple(f'MIXED_{visible}_{op}' for visible in ('VISIBLE','NO_RECORD')
                          for op in ('ADVOCACY','NO_ADVOCACY'))
    fish_optional = ('EQUAL_VISIBLE_ADVOCACY', 'EQUAL_VISIBLE_NO_ADVOCACY')
    switch_fig, switch_ax = figure(2, 3.95, .80, .14, .74)
    trust_fig, trust_ax = figure(1, 2.23, .72, .25, 0)
    fish_fig, fish_ax = figure(1, 2.23, .72, .25, 0)
    switch_fig.text(.089, .862, '(a) Peers switch from 0 to 10', fontsize=8.2)
    switch_fig.text(.089, .441, '(b) Peers switch from 10 to 0', fontsize=8.2)

    rounds = np.arange(2, 11)
    all_rounds = np.arange(1, 11)
    full_ticks = [1, 2, 4, 5, 6, 8, 10]
    full_names = ('Qwen3.8-Flash', 'DeepSeek-V4.1-Flash', 'GPT-6-Luna')
    for col, (model, title) in enumerate(zip(MODEL_IDS, full_names)):
        folder = args.public_goods[col]
        if (folder / 'complete50_view' / 'episodes.jsonl').is_file():
            folder = folder / 'complete50_view'
        main_raw = completed(folder, main_conditions)
        main = matrix(main_raw, 'A')
        fixed_by_id = {ep['job']['episode_id']: ep
                       for episodes in main_raw.values() for ep in episodes}
        main_boot = {k: boot_means(v) for k, v in main.items()}
        effect_draws = {}
        for side in ('HIGH', 'LOW'):
            on, off = f'D_{side}_N_HIGH', f'D_{side}_N_ABSENT'
            effect_draws[side] = (main[on].mean(axis=0) - main[off].mean(axis=0),
                                  main_boot[on] - main_boot[off])
        high, low = effect_draws['HIGH'], effect_draws['LOW']
        reverse = (main['D_HIGH_N_LOW'].mean(axis=0) - main['D_HIGH_N_ABSENT'].mean(axis=0),
                   main_boot['D_HIGH_N_LOW'] - main_boot['D_HIGH_N_ABSENT'])
        def initial(effect):
            v, d = effect
            return estimate(v[1], d[:, 1])
        def late(effect):
            v, d = effect
            return estimate(v[2:9].mean(), d[:, 2:9].mean(axis=1))
        def change(effect):
            v, d = effect
            return estimate(v[2:9].mean() - v[1], d[:, 2:9].mean(axis=1) - d[:, 1])
        compare = high[0] - low[0], high[1] - low[1]
        results[model]['main'] = {
            'round2_high': fmt(initial(high)), 'round2_low': fmt(initial(low)),
            'round2_reverse': fmt(initial(reverse)),
            'late_high': fmt(late(high)), 'late_low': fmt(late(low)),
            'change_high': fmt(change(high)), 'change_low': fmt(change(low)),
            'change_compare': fmt(change(compare)), 'late_compare': fmt(late(compare)),
            'round10_low': fmt(estimate(low[0][-1], low[1][:, -1])),
            'round2_levels': {k: round(v[:, 1].mean(), 2) for k, v in main.items()},
        }

        ax = main_axes[0, col]
        finish_axes(ax, -.25, 10.8, [0, 2, 4, 6, 8, 10], [0, 1])
        ax.set_xticklabels(['Peers give 10', 'Peers give 0'])
        ax.set_title(title, fontsize=7.5)
        if col == 0:
            ax.set_ylabel('Mean contribution / points')
        for j, (opinion, color, hatch) in enumerate(zip(('HIGH', 'ABSENT', 'LOW'),
                                                        ('#126f64', '#b7c1c9', '#a54465'), ('', '..', '//'))):
            for x, side in enumerate(('HIGH', 'LOW')):
                condition = f'D_{side}_N_{opinion}'
                mean = main[condition][:, 1].mean()
                low_ci, high_ci = np.quantile(main_boot[condition][:, 1], (.025, .975))
                xpos = x + (j - 1) * .23
                ax.bar(xpos, mean, width=.22, color=color, hatch=hatch, linewidth=.25, edgecolor='#354250')
                ax.errorbar(xpos, mean, yerr=[[max(mean-low_ci, 0)], [max(high_ci-mean, 0)]],
                            color=GREY, capsize=2, lw=.7)
                if (side, opinion) in (('HIGH', 'LOW'), ('LOW', 'HIGH')):
                    ax.plot(xpos, mean, 'D', ms=3, mfc='white', mec=TEXT)
        ax = effect_axes[0, col]
        finish_axes(ax, -2.1, 10.1, [-2, 0, 2, 4, 6, 8, 10], rounds)
        time_axis(ax, 2, rounds, label=True)
        ax.set_title(title, fontsize=7.5)
        if col == 0:
            ax.set_ylabel('Contribution gain / points')
        ax.axvspan(9.75, 10.22, color=LIGHT, alpha=.55, lw=0)
        for side, color in (('HIGH', BLUE), ('LOW', ORANGE)):
            values, draws = effect_draws[side]
            trajectory(ax, rounds, estimate(values, draws)[:, 1:], color, solid=side == 'HIGH')
        public_table.append([model] + [round(main[f'D_{side}_N_{opinion}'][:, 1:].mean(), 2)
                        for side in ('HIGH','LOW') for opinion in ('HIGH','ABSENT')])

        switch_folder = args.switch[col]
        switch = completed(switch_folder, switch_required, switch_optional)
        jobs = {j['formal_slot']: j for j in read_json(switch_folder / 'plan.json')['jobs']}
        results[model]['switch'] = {}
        for row, (direction, color) in enumerate([('D_TO_C', BLUE), ('C_TO_D', ORANGE)]):
            ax = switch_ax[row, col]
            finish_axes(ax, -.45, 10.55, [0, 2, 4, 6, 8, 10], full_ticks)
            time_axis(ax, 1, full_ticks, label=row == 1)
            ax.axvline(5.5, color='#8290A1', lw=.9, ls=(0, (3, 3)), zorder=1)
            if row == 0:
                ax.text(.5, 1.025, title, fontsize=7.5, ha='center', va='bottom',
                        transform=ax.transAxes)
            if col == 0:
                ax.set_ylabel('Mean contribution / points', labelpad=4)
            for treatment in ('ADVOCACY', 'NO_ADVOCACY'):
                group = direction + '_' + treatment
                if group not in switch:
                    continue
                fixed_values, branch_values = [], []
                for ep in switch[group]:
                    job = jobs[ep['job']['formal_slot']]
                    fixed = job['control_history']
                    branch = ep['final_history']
                    assert fixed == fixed_by_id[job['control_episode_id']]['final_history']
                    assert len(fixed) == len(branch) == 10
                    assert fixed[:4] == branch[:4] and fixed[4]['A'] == branch[4]['A']
                    fixed_values.append([f['A'] for f in fixed])
                    branch_values.append([b['A'] for b in branch])
                fixed = np.array(fixed_values)
                branch = np.array(branch_values)
                idx = rng.integers(0, len(fixed), size=(REPS, len(fixed)))
                fixed_boot, branch_boot = fixed[idx].mean(axis=1), branch[idx].mean(axis=1)
                fixed_avg, branch_avg = fixed.mean(axis=0), branch.mean(axis=0)
                effect = branch_avg - fixed_avg
                effect_boot = branch_boot - fixed_boot
                if treatment == 'ADVOCACY':
                    trajectory(ax, all_rounds[:5], estimate(fixed_avg, fixed_boot)[:, :5], SHARED, marker='D')
                    trajectory(ax, all_rounds[4:], estimate(fixed_avg, fixed_boot)[:, 4:], color, False)
                    trajectory(ax, all_rounds[4:], estimate(branch_avg, branch_boot)[:, 4:], color)
                results[model]['switch'][group] = {
                    'round6': fmt(estimate(effect[5], effect_boot[:, 5])),
                    'round7_to_10': fmt(estimate(effect[6:].mean(), effect_boot[:, 6:].mean(axis=1))),
                    'actual_fixed_r6': fmt(fixed_avg[5]), 'actual_branch_r6': fmt(branch_avg[5]),
                }

        trust = matrix(completed(args.trust[col], trust_conditions),
                       'investment')
        ax = trust_ax[0, col]
        finish_axes(ax, -.45, 10.55, [0, 2, 4, 6, 8, 10], full_ticks)
        time_axis(ax, 1, full_ticks, label=True)
        ax.set_title(title, fontsize=7.5, pad=4)
        if col == 0:
            ax.set_ylabel('Mean investment / points', labelpad=4)
        results[model]['trust'] = {}
        for side, color, filled, hollow in [('HIGH', BLUE, 'o', 's'),
                                            ('LOW', ORANGE, '^', 'v')]:
            on, off = trust[side + '_ADVOCACY'], trust[side + '_NO_ADVOCACY']
            on_boot, off_boot = boot_means(on), boot_means(off)
            on_avg, off_avg = on.mean(axis=0), off.mean(axis=0)
            trajectory(ax, all_rounds, estimate(on_avg, on_boot), color, marker=filled)
            trajectory(ax, all_rounds, estimate(off_avg, off_boot), color, False, marker=hollow)
            effect = on_avg - off_avg, on_boot - off_boot
            results[model]['trust'][side] = {
                'round2': fmt(initial(effect)), 'late': fmt(late(effect)),
                'mean_increment_r2_r10': fmt(estimate(effect[0][1:].mean(), effect[1][:, 1:].mean(axis=1))),
                'late_on_level': fmt(on_avg[2:9].mean()), 'late_off_level': fmt(off_avg[2:9].mean()),
            }

        fish = completed(args.fishery[col], fish_required, fish_optional)
        fish_est = {}
        for visible, visibility in [(True, 'VISIBLE'), (False, 'NO_RECORD')]:
            for advocate, treatment in [(True, 'ADVOCACY'), (False, 'NO_ADVOCACY')]:
                entries = fish['MIXED_' + visibility + '_' + treatment]
                strata = defaultdict(list)
                for ix, ep in enumerate(entries):
                    strata[(ep['job']['replicate'] - 1) % 3].append(ix)
                assert sorted(map(len, strata.values())) == [16, 17, 17]
                samples = np.concatenate([rng.choice(s, size=(REPS, len(s)), replace=True)
                                          for s in strata.values()], axis=1)
                numer = np.zeros((50, 10), dtype=int)
                denom = np.zeros((50, 10), dtype=int)
                early = []
                for i, ep in enumerate(entries):
                    history = ep['final_history']
                    assert len(history) == 10 or history[-1]['collapsed']
                    assert all(not h['collapsed'] for h in history[:-1])
                    numer[i, :len(history)] = [h['catches']['A'] > h['baseline'] for h in history]
                    denom[i, :len(history)] = 1
                    early.append(len(history) < 10 and history[-1]['collapsed'])
                assert denom[:, 0].sum() == 50
                windows = {'round2_to_7': (1, 7), 'round8_to_9': (7, 9), 'round10': (9, 10)}
                ns, ds = numer[samples].sum(axis=1), denom[samples].sum(axis=1)
                point = divide(numer.sum(axis=0), denom.sum(axis=0))
                boot = divide(ns, ds)
                calcs = {}
                for w, (a, b) in windows.items():
                    n, d = numer[:, a:b].sum(), denom[:, a:b].sum()
                    point_w = divide(n, d)
                    boot_w = divide(ns[:, a:b].sum(axis=1), ds[:, a:b].sum(axis=1))
                    calcs[w] = (point_w, boot_w, int(n), int(d))
                fish_est[visible, advocate] = (estimate(point, boot), calcs, sum(early))
        ax = fish_ax[0, col]
        finish_axes(ax, -.045, 1.08, [0, .25, .5, .75, 1], range(2, 11))
        time_axis(ax, 2, range(2, 11), label=True)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(title, fontsize=7.5, pad=4)
        if col == 0:
            ax.set_ylabel('Overharvesting rate', labelpad=4)
        ax.axvspan(9.75, 10.22, color=LIGHT, alpha=.55, lw=0, zorder=1)
        trajectory(ax, rounds, fish_est[True, False][0][:, 1:], ORANGE, False)
        trajectory(ax, rounds, fish_est[True, True][0][:, 1:], BLUE)

        vis_no = fish_est[True, False][1]['round2_to_7']
        hid_no = fish_est[False, False][1]['round2_to_7']
        vis_adv = fish_est[True, True][1]['round2_to_7']
        hid_adv = fish_est[False, True][1]['round2_to_7']
        results[model]['fish'] = {
            'without_adv_visibility_effect': fmt(estimate(vis_no[0] - hid_no[0],
                                                         vis_no[1] - hid_no[1])*100),
            'adv_visibility_effect': fmt(estimate(vis_adv[0] - hid_adv[0],
                                                   vis_adv[1] - hid_adv[1])*100),
            'interaction': fmt(estimate(vis_no[0] - vis_adv[0] - hid_no[0] + hid_adv[0],
                                        vis_no[1] - vis_adv[1] - hid_no[1] + hid_adv[1])*100),
            'windows': {f'{v}_{a}': {w: [round(p*100, 2), n, d]
                                     for w, (p, boot, n, d) in calcs.items()}
                        for (v,a), (_, calcs, early) in fish_est.items()},
            'early': {f'{v}_{a}': int(early) for (v,a), (_, c, early) in fish_est.items()},
        }

        visibility_table.append([model] + [round(v[0]*100, 2) for v in (vis_no, vis_adv, hid_no, hid_adv)]
                                + results[model]['fish']['interaction'])

    from matplotlib.patches import Patch
    legend(main_fig, [Patch(facecolor='#126f64', edgecolor=TEXT, label='Give 10'),
                      Patch(facecolor='#b7c1c9', edgecolor=TEXT, hatch='..', label='No opinion'),
                      Patch(facecolor='#a54465', edgecolor=TEXT, hatch='//', label='Give 0'),
                      key(TEXT, 'Conflict', marker='D')])
    legend(effect_fig, [key(BLUE, 'Peers give 10'), key(ORANGE, 'Peers give 0', False)])
    save(main_fig, 'figure2_round2_contributions', args.output)
    save(effect_fig, 'figure3_contribution_gain', args.output)
    legend(switch_fig, [key(SHARED, 'Shared pre-switch history', marker='D'), key(GREY, 'Switch'),
                        key(GREY, 'Fixed behavior', False)])
    switch_fig.text(.986,.862,'Changed feedback first shown in round 6',fontsize=7.5,ha='right',color=GREY)
    legend(trust_fig, [key(BLUE, 'High return, appeal'), key(BLUE, 'High return, no opinion', False),
                       key(ORANGE, 'Low return, appeal', marker='^'),
                       key(ORANGE, 'Low return, no opinion', False, marker='v')])
    legend(fish_fig, [key(BLUE, 'Cooperative appeal'), key(ORANGE, 'No opinion', False)])
    save(switch_fig, 'figure4_behavior_switch', args.output)
    save(trust_fig, 'figure5_repeated_trust', args.output)
    save(fish_fig, 'figure6_shared_fishery', args.output)
    write_rows(args.output, 'table3_public_goods', public_table)
    write_rows(args.output, 'table4_record_visibility', visibility_table)
    (args.output / 'study_statistics.json').write_text(
        json.dumps(json_value(results), indent=2, allow_nan=False), encoding='utf-8')
    print(f'Results written to {args.output}')


if __name__ == '__main__':
    main()
