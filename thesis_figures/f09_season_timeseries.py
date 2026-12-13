"""
Figure 9: domain totals and FSS through the test year

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f09_season_timeseries [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f09_season_timeseries.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def F9_season(D):
    c = D.core()
    years = c['te_years']
    t = pd.DatetimeIndex(c['times'])
    fig, axs = plt.subplots(2 * len(years), 1, figsize=(W2, 2.0 * len(years) + 0.4), sharex=False,
                            gridspec_kw={'height_ratios': [1.3, 1] * len(years)})
    series = {'Observed': c['obs'].sum((1, 2)), 'U-Net': c['RAW']['U-Net'].sum((1, 2))}
    if 'CAPE × P' in c['RAW']:
        series['CAPE × P'] = c['RAW']['CAPE × P'].sum((1, 2))
    fss = {n: fss_series(c['obs'], c['M'][n], valid=D.valid(n, c)) for n in ['U-Net', 'CAPE × P', 'Climatology'] if n in c['M']}
    stats = {}
    for k, y in enumerate(years):
        sel = t.year == y
        ax, bx = axs[2 * k], axs[2 * k + 1]
        for n, s in series.items():
            ax.plot(t[sel], s[sel] + 1, color=COL[n], lw=1.3 if n == 'Observed' else 1.0, label=n)
        ax.set_yscale('log'); ax.set_ylabel(f'strokes / {D.agg} h\n(domain, +1)')
        ax.text(0.005, 0.97, str(y), transform=ax.transAxes, fontweight='bold', va='top')
        ax.set_xticklabels([])
        for n, s in fss.items():
            r = pd.Series(s[sel]).rolling(10, min_periods=4, center=True).mean()
            bx.plot(t[sel], r, color=COL[n], lw=1.0)
        bx.set_ylim(0, 1); bx.set_ylabel('FSS, 5-day\nrunning mean')
        if (t[sel].max() - t[sel].min()).days > 120:          # whole year: one tick per month
            bx.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
            bx.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%b'))
        else:
            bx.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%d %b'))
        rr = spearmanr(series['Observed'][sel], series['U-Net'][sel])[0]
        stats[str(y)] = {'spearman_domain_total_unet': float(rr)}
        letter(ax, 'abcdef'[2 * k]); letter(bx, 'abcdef'[2 * k + 1])
    fig.tight_layout()
    fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3)
    NUMBERS['F9'] = stats
    save(fig, 'F09_season_timeseries',
         f"Lightning through each test {D.period_word}. Top of each pair: strokes per {D.agg}-h window summed over the domain, "
         "observed and modelled as expected strokes (U-Net Poisson rate; CAPE × P with its fitted constant), log scale. "
         "Bottom: FSS (3 × 3 cells, ≥ 1 stroke) as a 5-day running mean for the calibrated U-Net and baselines. " +
         ' '.join(f"{y}: Spearman r of domain totals {fmt(v['spearman_domain_total_unet'])}." for y, v in stats.items()))

ITEM, make = 'F9', F9_season

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
