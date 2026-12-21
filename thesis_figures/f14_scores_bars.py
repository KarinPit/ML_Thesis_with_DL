"""
Figure 14: scores of the U-Net and the baselines, for all test windows and for the most active ones
(bar chart in the manner of Burq et al., 2026, Fig. 3)

Panels: (a) FSS, the mean over windows; (b) pooled FSS, all windows together; (c) F1 score (also called the
Dice coefficient): how well the cells with lightning overlap, cell by cell. Each for all test windows and for the
(100 − TAIL_PCT) % of windows with the most observed strokes. Error bars: 95 % block-bootstrap intervals.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f14_scores_bars [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f14_scores_bars.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR

F14_MODELS = ['Climatology', 'Persistence', 'CAPE × P', 'Per-cell model', 'U-Net']   # left → right (if present)
F14_SIZE = (W2, 2.55)


def F14_scores(D):
    c = D.core()
    models = [m for m in F14_MODELS if m in c['M']]
    tot = c['obs'].sum((1, 2))
    tail = tot >= np.percentile(tot, TAIL_PCT)
    groups = [('All windows', np.ones_like(tail)), (f'Most active {100 - TAIL_PCT:g} %', tail)]
    res = {}
    for name in models:
        v = D.valid(name, c)
        s = fss_series(c['obs'], c['M'][name], valid=v)
        P = window_parts(c['obs'], c['M'][name], v)
        for g, sel in groups:
            res[(name, g, 'fss')] = mean_ci(s[sel], c['blocks'][sel])
            res[(name, g, 'pooled')] = boot_stat(POOLED_FSS, [P['num'][sel], P['den'][sel]], c['blocks'][sel])
            res[(name, g, 'f1')] = boot_stat(F1_SCORE, [P['h'][sel], P['m'][sel], P['f'][sel]], c['blocks'][sel])
    panels = [('fss', 'FSS (3 × 3 cells), mean of windows'), ('pooled', 'Pooled FSS (3 × 3 cells)'),
              ('f1', 'F1 score (cell by cell)')]
    fig, axs = plt.subplots(1, 3, figsize=F14_SIZE, sharey=True)
    width = 0.8 / len(models)
    for ax, (key, title), let in zip(axs, panels, 'abc'):
        for k, name in enumerate(models):
            for j, (g, _) in enumerate(groups):
                mu, lo, hi = res[(name, g, key)]
                ax.bar(j + (k - (len(models) - 1) / 2) * width, mu, width * 0.9, color=COL[name], edgecolor='0.2',
                       lw=0.4, label=name if j == 0 else None, zorder=2,
                       yerr=[[mu - lo], [hi - mu]] if np.isfinite(lo) else None,
                       error_kw={'lw': 0.7, 'capsize': 1.8, 'capthick': 0.7, 'ecolor': '0.1', 'zorder': 3})
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g for g, _ in groups])
        ax.set_ylim(0, 1); ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
        ax.grid(axis='y', color='0.88', lw=0.5, zorder=0); ax.set_axisbelow(True)
        ax.tick_params(axis='x', length=0)
        ax.set_title(title, fontsize=7.5, pad=4)
        letter(ax, let)
    axs[0].set_ylabel('Score (1 = perfect)')
    fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.985),
               ncol=len(models), handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(w_pad=0.8)
    NUMBERS['F14'] = {f'{a} | {b} | {k}': [round(float(x), 4) for x in v] for (a, b, k), v in res.items()}
    n_tail = int(tail.sum())
    save(fig, 'F14_scores_bars',
         f"Scores of the U-Net and the baselines on the test year{'s' if len(c['te_years']) > 1 else ''} "
         f"{', '.join(map(str, c['te_years']))}, for all {len(tot)} windows and for the {n_tail} windows "
         f"({100 - TAIL_PCT:g} %) with the most observed strokes; an event is ≥ {THR:g} stroke per cell per "
         f"{D.agg} h. (a) Fractions skill score (FSS) over 3 × 3 cells, averaged over the windows. (b) Pooled FSS: "
         "the same score with all windows added together, so that large storms count by their size. (c) F1 score "
         "(the Dice coefficient), 2 × hits / (2 × hits + misses + false alarms), counted cell by cell without a "
         "neighbourhood. The baselines are calibrated with the same quantile mapping as the U-Net; persistence is "
         "the observed lightning of the previous window. Error bars: 95 % intervals from resampling "
         f"{BLOCK_DAYS}-day blocks.")

ITEM, make = 'F14', F14_scores

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
