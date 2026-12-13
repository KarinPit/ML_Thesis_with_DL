"""
Appendix A3: every cell and window, observed against U-Net

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.a3_all_pixels [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/a3_all_pixels.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def A3_all_pixels(D):
    c = D.core()
    o = np.log1p(c['obs'].ravel())
    versions = [('expected strokes (Poisson rate)', np.log1p(c['RAW']['U-Net'].ravel())),
                ('calibrated', np.log1p(c['M']['U-Net'].ravel()))]
    hi = max(o.max(), *(p.max() for _, p in versions)) * 1.05
    ticks = [t for t in [0, 1, 10, 100, 1000, 10000] if np.log1p(t) <= hi]
    fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.85, W1 * 0.9), sharey=True)
    r2s = {}
    for k, (ax, (lab, p)) in enumerate(zip(axs, versions)):
        hb = ax.hexbin(o, p, gridsize=50, bins='log', cmap='viridis', mincnt=1, extent=(0, hi, 0, hi), vmin=1, vmax=o.size)
        ax.plot([0, hi], [0, hi], 'k--', lw=0.8)
        ax.set_xticks(np.log1p(ticks)); ax.set_xticklabels(ticks); ax.set_yticks(np.log1p(ticks)); ax.set_yticklabels(ticks)
        ax.set_xlabel(f'observed strokes per cell per {D.agg} h')
        r2s[lab] = 1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)
        ax.set_title(f'U-Net, {lab}\nR² of log(1 + strokes) = {fmt(r2s[lab])}', fontsize=7, loc='left')
        letter(ax, 'ab'[k])
    axs[0].set_ylabel(f'U-Net strokes per cell per {D.agg} h')
    colorbar(fig, hb, axs, 'number of cell-windows (log)')
    save(fig, 'A3_all_pixels', "Observed against U-Net strokes for every cell and test window (log(1 + x) axes). "
                               "(a) Expected strokes (Poisson rate): smooth, it never predicts exactly zero. (b) After "
                               "quantile mapping: most weak values become 0 and the rest cluster near whole numbers "
                               "(horizontal lines), because the observed values it is mapped onto are whole counts.")

ITEM, make = 'A3', A3_all_pixels

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
