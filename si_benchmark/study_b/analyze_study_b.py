"""Study B metrics, table and figure.

- Hypervolume (HV) of the noise-free (F, Rate) of all experiments so far (initial 4 included).
  F and Rate are min-max normalized with the reference-set ranges (F_max fixed at 1),
  reference point (1, 1). Shown as a share of the reference-set maximum HV.
- PCINN win rate against each strategy at each n (ties count half).
- Paired Wilcoxon signed-rank test (two-sided) of the HV, PCINN against each strategy, at each n.
- Number of experiments needed to reach 80 % and 90 % of the maximum HV.
- Exploration checks: share of proposed experiments with true X < 0.05, distance of each new
  point to the nearest earlier point (unit box), near-repeats (distance < 0.02), random fallback picks.

Run (from the benchmark folder): python -m study_b.analyze_study_b [name]   (default name: study_b)
Output: results/<name>_summary.txt, <name>_hv.csv, <name>_table.csv, results/figures/<name>_hv_vs_n.png/.pdf
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common.design_space import to_unit
from common.hypervolume import normalized_hv
from common.plot_style import STYLE, MUTED, setup, plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
ORDER = ('PCINN', 'NN', 'GP-out', 'GP-obj', 'Random')
N_INIT = 4
NEAR = 0.02
TABLE_N = (8, 16, 24)


def hv_curves(df, ranges, hv_max):
    rows = []
    for (s, seed), d in df.groupby(['strategy', 'seed']):
        d = d.sort_values('exp')
        for n in range(N_INIT, len(d) + 1, 2):
            h = normalized_hv(d['F_true'].values[:n], d['Rate_true'].values[:n], ranges)
            rows.append(dict(strategy=s, seed=seed, n=n, hv=h / hv_max))
    return pd.DataFrame(rows)


def exploration(df):
    rows = []
    for (s, seed), d in df.groupby(['strategy', 'seed']):
        d = d.sort_values('exp')
        U = to_unit(d['tau_min'].values, d['R1'].values, d['R2'].values)
        new = d['exp'].values >= N_INIT
        dist = [np.sqrt(((U[:i] - U[i]) ** 2).sum(1)).min() for i in np.where(new)[0]]
        X = d['X_true'].values[new]
        rows.append(dict(strategy=s, seed=seed, nn_dist=np.median(dist), near_repeat=np.mean(np.array(dist) < NEAR),
                         low_X=np.mean(X < 0.05),
                         fallback=d.loc[new, 'fallback'].fillna(0).sum() / 2 if 'fallback' in d else np.nan,
                         run_min=d['run_s'].iloc[0] / 60))
    return pd.DataFrame(rows)


def main(name='study_b'):
    setup()
    df = pd.read_csv(os.path.join(RES, f'{name}_experiments.csv'))
    with open(os.path.join(ROOT, 'reference', 'data', 'reference_summary.json')) as f:
        ref = json.load(f)
    H = hv_curves(df, ref['ranges'], ref['hv_max'])
    E = exploration(df)
    strategies = [s for s in ORDER if s in set(df.strategy)]
    seeds = sorted(df.seed.unique())
    ns = sorted(H.n.unique())

    # Win rate and paired test, PCINN against each strategy
    W = []
    P = H[H.strategy == 'PCINN'].set_index(['seed', 'n']).hv
    for s in strategies:
        if s == 'PCINN':
            continue
        O = H[H.strategy == s].set_index(['seed', 'n']).hv
        j = pd.concat([P.rename('p'), O.rename('o')], axis=1).dropna()
        j['win'] = (j.p > j.o) + 0.5 * (j.p == j.o)
        for n, g in j.groupby(level='n'):
            d = (g.p - g.o).values
            pval = wilcoxon(d).pvalue if len(d) > 1 and np.any(d != 0) else np.nan
            W.append(dict(other=s, n=n, win=g.win.mean(), p=pval))
    W = pd.DataFrame(W)

    # Experiments to reach 80 % and 90 % of the maximum HV
    reach = []
    for (s, seed), g in H.groupby(['strategy', 'seed']):
        row = dict(strategy=s, seed=seed)
        for lvl in (80, 90):
            hit = g[g.hv >= lvl / 100].n
            row[f'n{lvl}'] = hit.min() if len(hit) else np.nan
        reach.append(row)
    R = pd.DataFrame(reach)

    # Text summary
    lines = [f'Study B: {len(seeds)} seeds, strategies {", ".join(strategies)}',
             f'HV as a share of the reference-set maximum ({ref["hv_max"]:.4f}, normalized units)', '']
    t = H.groupby(['n', 'strategy']).hv.median().unstack()[strategies]
    lines += ['Median HV share by number of experiments:', t.round(3).to_string(), '']
    if len(W):
        lines += ['PCINN win rate (share of seeds with higher HV; ties count half):',
                  W.pivot(index='n', columns='other', values='win').round(2).to_string(), '']
        lines += ['Paired Wilcoxon signed-rank test of the HV, PCINN against each strategy (two-sided p):',
                  W.pivot(index='n', columns='other', values='p').apply(
                      lambda c: c.map(lambda v: f'{v:.1e}')).to_string(), '']
    for lvl in (80, 90):
        r = R.groupby('strategy')[f'n{lvl}'].agg(['median', 'count'])
        r['count'] = r['count'].astype(int).astype(str) + f'/{len(seeds)}'
        lines += [f'Experiments to reach {lvl} % of the maximum HV (median over the seeds that reached it; '
                  'seeds reaching it):', r.loc[strategies].to_string(), '']
    b = df.groupby(['strategy', 'seed']).agg(best_F=('F_true', 'min'), best_Rate=('Rate_true', 'max'))
    lines += [f'Best true F and Rate found in {df.exp.max() + 1} experiments (median over seeds); reference set: '
              f'best F {ref["ranges"]["F_min"]:.3f}, best Rate {ref["ranges"]["Rate_max"]:.1f}:',
              b.groupby('strategy').median().loc[strategies].round(3).to_string(), '']
    e = E.groupby('strategy')[['low_X', 'near_repeat', 'nn_dist', 'fallback', 'run_min']].mean()
    lines += ['Exploration (proposed experiments, mean over seeds): share with true X < 0.05, share of '
              f'near-repeats (< {NEAR} from an earlier point in the unit box), median distance to the nearest '
              'earlier point, random fallback picks per run, run time (min):',
              e.loc[strategies].round(3).to_string()]
    txt = '\n'.join(lines)
    print(txt)
    with open(os.path.join(RES, f'{name}_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    H.to_csv(os.path.join(RES, f'{name}_hv.csv'), index=False)

    # Table: HV share, win rate and p at a few n, and experiments to 80 %
    rows = []
    for s in strategies:
        h = H[H.strategy == s]
        row = dict(strategy=s)
        for n in TABLE_N:
            q = h[h.n == n].hv.quantile([0.25, 0.5, 0.75])
            row[f'hv_median_n{n}'], row[f'hv_q25_n{n}'], row[f'hv_q75_n{n}'] = q[0.5], q[0.25], q[0.75]
            if s != 'PCINN' and len(W):
                w = W[(W.other == s) & (W.n == n)]
                row[f'pcinn_win_rate_n{n}'] = float(w.win.iloc[0]) if len(w) else np.nan
                row[f'wilcoxon_p_n{n}'] = float(w.p.iloc[0]) if len(w) else np.nan
        r = R[R.strategy == s].n80
        row['seeds_reaching_80pct'] = int(r.notna().sum())
        row['median_n_to_80pct'] = r.median()
        row['median_best_F'] = b.loc[s].best_F.median()
        row['share_low_X_proposals'] = E[E.strategy == s].low_X.mean()
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(RES, f'{name}_table.csv'), index=False, float_format='%.4g')

    # Figure: HV versus n, and PCINN win rate
    plt.rcParams.update({'font.size': 7, 'lines.linewidth': 1.4, 'lines.markersize': 3.5})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    for s in strategies:
        q = H[H.strategy == s].groupby('n').hv.quantile([0.25, 0.5, 0.75]).unstack()
        st = STYLE[s]
        ax.fill_between(q.index, q[0.25], q[0.75], color=st['color'], alpha=0.15, lw=0)
        ax.plot(q.index, q[0.5], color=st['color'], marker=st['marker'], label=s)
    for lvl in (0.8, 0.9):
        ax.axhline(lvl, color=MUTED, lw=0.8, ls='--')
        ax.text(ns[0], lvl + 0.005, f'{lvl:.0%} of maximum', color=MUTED, fontsize=6.5, va='bottom')
    ax.set_xticks(ns)
    ax.set_xlabel('number of experiments')
    ax.set_ylabel('hypervolume / best possible hypervolume\n(higher is better)')
    ax.set_title('(a) Hypervolume', fontsize=7.5)
    ax = axes[1]
    for s in strategies:
        if s == 'PCINN' or not len(W):
            continue
        w = W[W.other == s].sort_values('n')
        st = STYLE[s]
        ax.plot(w.n, 100 * w.win, color=st['color'], marker=st['marker'])
    ax.axhline(50, color=MUTED, lw=0.8, ls='--')
    ax.set_ylim(-3, 103)
    ax.set_xticks(ns)
    ax.set_xlabel('number of experiments')
    ax.set_ylabel('% of seeds where the PCINN has\nthe higher hypervolume')
    ax.set_title('(b) PCINN win rate against each strategy', fontsize=7.5)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=len(lab), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=1.5)
    out = os.path.join(RES, 'figures')
    os.makedirs(out, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'{name}_hv_vs_n.{ext}'))
    print(os.path.join(out, f'{name}_hv_vs_n.png'))


if __name__ == '__main__':
    main(*sys.argv[1:])
