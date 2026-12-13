"""
Optional O2: learning curve (number of training years)

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.o2_learning_curve [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/o2_learning_curve.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def O2_learning_curve(D):
    c = D.core()
    pts = []
    for n, f in LEARNING_CURVE_FILES.items():
        n = len(c['tr_years']) if n == 'all' else n
        series = _pred_file_fss(D, D.path(f), 'pred_count', c)
        if series is not None:
            pts.append((n, *mean_ci(series, c['blocks'])))
    pts.sort()
    if len(pts) < 3:
        raise Missing('at least 3 of LEARNING_CURVE_FILES')
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    n, m, lo, hi = map(np.array, zip(*pts))
    ax.errorbar(n, m, yerr=[m - lo, hi - m], fmt='-o', color=COL['U-Net'], ms=3, capsize=2, lw=1)
    if 'CAPE × P' in c['M']:
        ax.axhline(np.nanmean(fss_series(c['obs'], c['M']['CAPE × P'])), color=COL['CAPE × P'], ls='--', lw=0.9, label='CAPE × P')
        ax.legend()
    w = D.period_word
    ax.set_xlabel(f'training {w}s'); ax.set_ylabel('FSS (3 × 3 cells)'); ax.set_xticks(n)
    save(fig, 'O2_learning_curve', f"FSS on the test years against the number of training {w}s (the most recent "
                                   f"{w}s before the validation year; 95 % CI). The dashed line is calibrated CAPE × P.")

ITEM, make = 'O2', O2_learning_curve

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
