"""Study A figures and summary table.

Figure 1 (study_a_error_vs_n): prediction error versus n.
  Top row: whole test set. Bottom row: region of interest (test points with true F below the threshold).
Figure 2 (study_a_coverage_vs_n): share of test points whose true value lies inside the
  predicted +/- 1 sigma and +/- 2 sigma bands (whole test set).
Lines: median over training subsets. Bands: interquartile range.
Table (study_a_summary.csv): median and interquartile range of each error at each n.

Run (from the benchmark folder): python -m study_a.plot_study_a [results/study_a_metrics.csv]
Output: results/figures/*.png (300 dpi) and *.pdf, results/study_a_summary.csv
"""
import json
import os
import sys

import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from common.plot_style import STYLE, MUTED, setup, plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS = ('X', 'Mn', 'D', 'F', 'Rate')
LABEL = {'X': 'Conversion X', 'Mn': '$M_n$', 'D': 'Dispersity Đ', 'F': 'Objective F', 'Rate': 'Rate'}
ORDER = ('PCINN', 'NN', 'GP-out', 'GP-obj', 'Analytical')
TICK_LABELS = (3, 5, 10, 20, 30)


def band(ax, d, col, name):
    q = d.groupby('n')[col].quantile([0.25, 0.5, 0.75]).unstack()
    if q.empty or q[0.5].isna().all():
        return
    st = STYLE[name]
    ax.fill_between(q.index, q[0.25], q[0.75], color=st['color'], alpha=0.15, lw=0)
    ax.plot(q.index, q[0.5], color=st['color'], marker=st['marker'], label=name)


def legend(fig, axes):
    """One legend for all panels, in the fixed model order."""
    seen = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, h)
    labs = [m for m in ORDER if m in seen]
    fig.legend([seen[m] for m in labs], labs, loc='lower center', ncol=len(labs),
               bbox_to_anchor=(0.5, 1.0))


def xaxis(ax, ns):
    """Log x axis with a tick at every n and labels at a few n (no overlap)."""
    ax.set_xscale('log')
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) if n in TICK_LABELS else '' for n in ns])
    ax.minorticks_off()


def plain_log_y(ax):
    """Log y axis with plain decimal tick labels (0.02, 0.05, 0.1, ...)."""
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(NullFormatter())


def save(fig, name):
    out = os.path.join(ROOT, 'results', 'figures')
    os.makedirs(out, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out, f'{name}.{ext}'))
    plt.close(fig)
    print(os.path.join(out, name + '.png'))


def summary_table(df):
    cols = [c for c in df.columns if c.startswith(('rmse_', 'cov'))]
    q = df.groupby(['model', 'n'])[cols].quantile([0.25, 0.5, 0.75]).unstack()
    tag = {0.25: 'q25', 0.5: 'median', 0.75: 'q75'}
    q.columns = [f'{c}_{tag[p]}' for c, p in q.columns]
    q = q.dropna(axis=1, how='all').reset_index()
    out = os.path.join(ROOT, 'results', 'study_a_summary.csv')
    q.round(4).to_csv(out, index=False)
    print(out)


def main(path=None):
    setup()
    plt.rcParams.update({'font.size': 7, 'lines.linewidth': 1.4, 'lines.markersize': 3.5})
    df = pd.read_csv(path or os.path.join(ROOT, 'results', 'study_a_metrics.csv'))
    with open(os.path.join(ROOT, 'reference', 'data', 'reference_summary.json')) as f:
        s = json.load(f)
    thr = s['roi_F_threshold']
    n_roi = s[f'test_F_below_0p{int(round(thr * 10))}']
    ns = sorted(df.n.unique())

    # Figure 1: prediction error
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.6), sharex=True)
    for r, pre in enumerate(('rmse_', 'rmse_roi_')):
        for c, k in enumerate(OUTPUTS):
            ax = axes[r, c]
            for m in ORDER:
                if pre + k in df:
                    band(ax, df[df.model == m], pre + k, m)
            xaxis(ax, ns)
            plain_log_y(ax)
            if r == 0:
                ax.set_title(LABEL[k], fontsize=7.5)
            else:
                ax.set_xlabel('training experiments n')
    axes[0, 0].set_ylabel(f'whole test set\n({s["n_test"]} points)')
    axes[1, 0].set_ylabel(f'region of interest\n(F < {thr}, {n_roi} points)')
    legend(fig, axes)
    fig.tight_layout(w_pad=0.6, h_pad=0.6, rect=(0.03, 0, 1, 1))
    fig.supylabel('prediction error = RMSE / range (lower is better)', x=0.005, fontsize=7.5)
    save(fig, 'study_a_error_vs_n')

    # Figure 2: coverage of the uncertainty bands (whole test set)
    fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.4), sharex=True, sharey=True)
    for r, z in enumerate((1, 2)):
        target = 68.3 if z == 1 else 95.4
        for c, k in enumerate(OUTPUTS):
            ax = axes[r, c]
            ax.axhline(target, color=MUTED, lw=0.8, ls='--')
            for m in ORDER:
                col = f'cov{z}_{k}'
                sub = df[df.model == m]
                if col in df and sub[col].notna().any():
                    band(ax, sub.assign(**{col: 100 * sub[col]}), col, m)
            xaxis(ax, ns)
            ax.set_ylim(0, 102)
            if r == 0:
                ax.set_title(LABEL[k], fontsize=7.5)
            else:
                ax.set_xlabel('training experiments n')
        axes[r, 0].set_ylabel(f'% inside ±{z}σ band\n(ideal {target:.0f} %)')
    legend(fig, axes)
    fig.tight_layout(w_pad=0.6, h_pad=0.6)
    save(fig, 'study_a_coverage_vs_n')
    summary_table(df)


if __name__ == '__main__':
    main(*sys.argv[1:])
