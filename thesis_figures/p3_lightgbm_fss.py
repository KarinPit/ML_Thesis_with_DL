"""
P3 (paper): FSS of the two LightGBM models through the test year, as a 5-day running mean
  LightGBM, cell                   the inputs of the cell only
  LightGBM, cell + neighbourhood   + the mean of every input over the 3 × 3 and 7 × 7 cells around the cell
                                   (0.75° × 0.75° and 1.75° × 1.75°)
FSS as in Figure 9: 3 × 3 cells, ≥ 1 stroke per 12-h window, calibrated output; the running mean is centred,
10 windows (5 days), at least 4 of them with lightning in the observation or the model.

Run (on EC2, from the repo folder; the LightGBM files come from train_lightgbm.py --features cell / neigh):
    python -m thesis_figures --only P3 --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/p3_lightgbm_fss.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR

P3_RUN = 10                             # windows in the running mean (10 × 12 h = 5 days), as Figure 9
P3_LINES = [('LightGBM (cell)', 'LightGBM, cell inputs only', '#8C613C'),
            ('LightGBM (cell + neighbourhood)',
             'LightGBM, cell inputs + their means over 3 × 3 and 7 × 7 cells (0.75° and 1.75°)', '#B07AA1')]


def P3_lightgbm_fss(D):
    c = D.core()
    have = [x for x in P3_LINES if x[0] in c['M']]
    if not have:
        raise Missing("no LightGBM predictions for the test windows (python train_lightgbm.py --features cell / neigh)")
    t = pd.DatetimeIndex(c['times'])
    years = c['te_years']
    fss = {n: fss_series(c['obs'], c['M'][n]) for n, _, _ in have}
    fig, axs = plt.subplots(len(years), 1, figsize=(W2, 1.9 * len(years) + 0.5), squeeze=False)
    stats = {}
    for k, y in enumerate(years):
        ax, sel = axs[k, 0], t.year == y
        for n, label, colour in have:
            s = fss[n][sel]
            r = pd.Series(s).rolling(P3_RUN, min_periods=4, center=True).mean()
            ax.plot(t[sel], r, color=colour, lw=1.2, label=f"{label} (mean {np.nanmean(s):.2f})")
            stats.setdefault(str(y), {})[n] = float(np.nanmean(s))
        ax.set_ylim(0, 1)
        ax.set_ylabel(f'FSS (3 × 3 cells),\n{P3_RUN // 2}-day running mean')
        ax.set_title(str(y), loc='left', fontweight='bold', fontsize=9)       # above the plot: never on a line
        if (t[sel].max() - t[sel].min()).days > 120:          # whole year: one tick per month
            ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
            ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%b'))
        else:
            ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%d %b'))
        ax.grid(axis='y', color='0.9', lw=0.6)
    fig.tight_layout()
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=1,
               frameon=False, fontsize=8)
    NUMBERS['P3'] = {'running_mean_windows': P3_RUN, 'mean_fss': stats}
    save(fig, 'P3_lightgbm_fss',
         f"FSS (3 × 3 cells, ≥ 1 stroke per {D.agg} h) of the calibrated LightGBM models through each test "
         f"{D.period_word}, as a {P3_RUN // 2}-day running mean: with the inputs of the cell only, and with the inputs "
         "of the cell plus their means over the surrounding 3 × 3 and 7 × 7 cells (0.75° and 1.75°). "
         "The legend gives the mean FSS of all windows.")


ITEM, make = 'P3', P3_lightgbm_fss

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
