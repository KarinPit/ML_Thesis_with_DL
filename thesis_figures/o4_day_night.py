"""
Optional O4: FSS by window start time (day / night)

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.o4_day_night [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/o4_day_night.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def O4_day_night(D):
    c = D.core()
    hours = pd.DatetimeIndex(c['times']).hour
    hs = sorted(set(hours))
    if len(hs) < 2:
        raise Missing('windows starting at different hours')
    models = _models_for_skill(c)
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    width = 0.8 / len(models)
    for k, n in enumerate(models):
        s = fss_series(c['obs'], c['M'][n], valid=D.valid(n, c))
        for j, h in enumerate(hs):
            sel = hours == h
            mu, lo, hi = mean_ci(s[sel], c['blocks'][sel])
            ax.bar(j + (k - (len(models) - 1) / 2) * width, mu, width * 0.92, color=COL[n], label=n if j == 0 else None,
                   yerr=[[mu - lo], [hi - mu]] if np.isfinite(lo) else None, error_kw={'lw': 0.7, 'capsize': 1.5})
    ax.set_xticks(range(len(hs))); ax.set_xticklabels([f'{h:02d}–{(h + D.agg) % 24:02d} UTC' for h in hs])
    ax.set_ylabel('FSS (3 × 3 cells)'); ax.set_ylim(0, 1)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6)
    save(fig, 'O4_day_night', "FSS for windows starting at each hour of the day (95 % CI).")

ITEM, make = 'O4', O4_day_night

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
