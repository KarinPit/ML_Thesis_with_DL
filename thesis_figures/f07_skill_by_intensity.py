"""
Figure 7: FSS by lightning intensity and for the most active windows

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f07_skill_by_intensity [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f07_skill_by_intensity.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def F7_intensity(D):
    c = D.core()
    models = _models_for_skill(c)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw={'width_ratios': [1.5, 1]})
    width = 0.8 / len(models)
    res = {}
    labels = [f'{lo:g}–{hi:g}' if np.isfinite(hi) else f'≥ {lo:g}' for lo, hi in INTENSITY_BINS]
    for k, name in enumerate(models):
        for j, (lo, hi) in enumerate(INTENSITY_BINS):
            s = fss_series(c['obs'], c['M'][name], thr=lo, hi=None if not np.isfinite(hi) else hi, valid=D.valid(name, c))
            mu, l, h = mean_ci(s, c['blocks'])
            res[(name, labels[j])] = (mu, l, h)
            ax.bar(j + (k - (len(models) - 1) / 2) * width, mu, width * 0.92, color=COL[name], label=name if j == 0 else None,
                   yerr=[[mu - l], [h - mu]] if np.isfinite(l) else None, error_kw={'lw': 0.7, 'capsize': 1.5})
    ax.set_xticks(range(len(INTENSITY_BINS))); ax.set_xticklabels(labels)
    ax.set_xlabel(f'strokes per cell per {D.agg} h'); ax.set_ylabel('FSS (3 × 3 cells)'); ax.set_ylim(0, 1)
    fig.legend(*ax.get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 0.98), ncol=len(models))
    letter(ax, 'a')
    tot = c['obs'].sum((1, 2))
    tail = tot >= np.percentile(tot, TAIL_PCT)
    for k, name in enumerate(models):
        s = fss_series(c['obs'], c['M'][name], valid=D.valid(name, c))
        for j, sel in enumerate([np.ones_like(tail), tail]):
            mu, l, h = mean_ci(s[sel], c['blocks'][sel])
            res[(name, ['all windows', 'most active'][j])] = (mu, l, h)
            bx.bar(j + (k - (len(models) - 1) / 2) * width, mu, width * 0.92, color=COL[name],
                   yerr=[[mu - l], [h - mu]] if np.isfinite(l) else None, error_kw={'lw': 0.7, 'capsize': 1.5})
    bx.set_xticks([0, 1]); bx.set_xticklabels(['all windows', f'most active {100 - TAIL_PCT} %'])
    bx.set_ylabel('FSS (3 × 3 cells, ≥ 1 stroke)'); bx.set_ylim(0, 1); letter(bx, 'b')
    fig.tight_layout()
    NUMBERS['F7'] = {f'{a} | {b}': [float(x) for x in v] for (a, b), v in res.items()}
    save(fig, 'F07_skill_by_intensity',
         f"(a) FSS (3 × 3 cells) for lightning-intensity bins, in strokes per cell per {D.agg} h (an event is a cell "
         f"inside the bin, as in the MFSS of Jones et al. 2026). (b) FSS for all test windows and for the "
         f"{100 - TAIL_PCT} % of windows with the most observed strokes. Error bars: 95 % block-bootstrap intervals.")

ITEM, make = 'F7', F7_intensity

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
