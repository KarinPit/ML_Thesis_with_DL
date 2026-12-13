"""
Figure 5: observed density and bias maps (U-Net, CAPE × P)

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f05_bias_maps [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f05_bias_maps.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def _block_ttest(diff, blocks):
    """p-value per cell of a zero-mean test on block means of `diff` (time, lat, lon)."""
    ub, inv = np.unique(blocks, return_inverse=True)
    sums = np.zeros((len(ub),) + diff.shape[1:]); cnt = np.bincount(inv).astype(float)
    np.add.at(sums, inv, diff)
    bm = sums / cnt[:, None, None]
    return ttest_1samp(bm, 0.0, axis=0).pvalue


def F5_bias_maps(D):
    c = D.core()
    obs_d = c['to_density'](c['obs'].mean(0))
    models = [('U-Net', c['RAW']['U-Net'])] + ([('CAPE × P', c['RAW']['CAPE × P'])] if 'CAPE × P' in c['RAW'] else [])
    lats, lons = c['lats'], c['lons']
    ext = [lons.min() - 0.125, lons.max() + 0.125, lats.min() - 0.125, lats.max() + 0.125]
    fig, axs = map_axes(1 + len(models), 1, W2 * 0.78, extra_h=0.2, hspace=0.12, extent=ext)
    pos = obs_d[obs_d > 0]
    im0 = draw_map(axs[0, 0], c, np.where(obs_d > 0, obs_d, np.nan), LTG_CMAP,
                   mcolors.LogNorm(vmin=max(np.percentile(pos, 2), 1e-3), vmax=np.percentile(pos, 99.5)),
                   ticks=(False, True))
    colorbar(fig, im0, axs[0, 0], 'observed\nstrokes km$^{-2}$ yr$^{-1}$', extend='both')
    letter(axs[0, 0], 'a')
    diffs = {n: c['to_density'](m.mean(0)) - obs_d for n, m in models}
    vmax = np.nanpercentile(np.abs(np.concatenate([d.ravel() for d in diffs.values()])), 98)
    lev = mticker.MaxNLocator(nbins=10, symmetric=True).tick_values(-vmax, vmax)
    norm = mcolors.BoundaryNorm(lev, plt.cm.RdBu_r.N, extend='both')
    stats = {}
    for k, (name, m) in enumerate(models, start=1):
        d = diffs[name]
        pmap = _block_ttest(m - c['obs'], c['blocks'])
        ax = axs[k, 0]
        im = draw_map(ax, c, d, plt.cm.RdBu_r, norm, ticks=(k == len(models), True))
        ns = (pmap >= 0.05) | ~np.isfinite(pmap)
        yy, xx = np.where(~ns)                                      # dots = significant
        sk = {'transform': PROJ} if PROJ is not None else {}
        ax.scatter(lons[xx], lats[yy], s=1.2, c='k', marker='.', lw=0, **sk)
        ax.text(0.01, 0.03, f'{name} − observed', transform=ax.transAxes, fontsize=7,
                bbox=dict(fc='white', ec='none', alpha=0.8, pad=1))
        letter(ax, 'abc'[k])
        stats[name] = {'mean_bias': float(np.mean(d)), 'frac_significant': float(1 - ns.mean())}
        last = im
    colorbar(fig, last, axs[1:, 0], 'difference, strokes km$^{-2}$ yr$^{-1}$', extend='both')
    NUMBERS['F5'] = stats
    save(fig, 'F05_bias_maps',
         f"(a) Observed mean WWLLN stroke density on the test years (strokes km⁻² yr⁻¹"
         f"{'' if whole_year() else ', ' + months_label(C.MONTHS) + ' rate'}). "
         "(b) U-Net (expected strokes = Poisson rate, before calibration) minus observed and (c) CAPE × P (constant "
         "fitted on the training years) minus observed. "
         f"Dots mark cells where the difference is significant (p < 0.05, t-test on {BLOCK_DAYS}-day block "
         "means). " + ' '.join(f"{n}: mean bias {fmt(s['mean_bias'], 3)}, significant in {100 * s['frac_significant']:.0f} % of cells."
                               for n, s in stats.items()))

ITEM, make = 'F5', F5_bias_maps

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
