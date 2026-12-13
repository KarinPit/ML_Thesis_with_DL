"""
Appendix A1: seasonal maps, observed and U-Net

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.a1_monthly_maps [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/a1_monthly_maps.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def A1_monthly(D):
    c = D.core()
    groups = period_groups(c['months'])                   # months, or DJF/MAM/JJA/SON for the whole year
    by_season = len(set(c['months'])) > 4
    lats, lons = c['lats'], c['lons']
    ext = [lons.min() - 0.125, lons.max() + 0.125, lats.min() - 0.125, lats.max() + 0.125]
    fig, axs = map_axes(len(groups), 2, W2, extra_h=0.3, hspace=0.12, extent=ext)
    pairs = {g: (c['to_density'](c['obs'][sel].mean(0)), c['to_density'](c['RAW']['U-Net'][sel].mean(0)))
             for g, sel in groups}
    pos = np.concatenate([v[v > 0] for pr in pairs.values() for v in pr])
    norm = mcolors.LogNorm(vmin=max(np.percentile(pos, 2), 1e-3), vmax=np.percentile(pos, 99.5))
    for r, (g, _) in enumerate(groups):
        name = g if by_season else pd.to_datetime(g, format='%b').strftime('%B')
        for j, (lab, f) in enumerate(zip(['Observed', 'U-Net'], pairs[g])):
            im = draw_map(axs[r, j], c, np.where(f > 0, f, np.nan), LTG_CMAP, norm, ticks=(r == len(groups) - 1, j == 0))
            axs[r, j].set_title(f"{name}, {lab}", fontsize=7, loc='left', pad=2)
    colorbar(fig, im, axs, 'strokes km$^{-2}$ yr$^{-1}$', extend='both', shrink=0.7)
    save(fig, 'A1_monthly_maps', "Observed (left) and U-Net (right; expected strokes = Poisson rate) mean stroke "
                                 "density for each " + ("season (DJF = Dec–Feb, MAM = Mar–May, JJA = Jun–Aug, "
                                 "SON = Sep–Nov)" if by_season else "month") + " of the test years.")

ITEM, make = 'A1', A1_monthly

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
