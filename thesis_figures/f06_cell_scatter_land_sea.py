"""
Figure 6: mean density per cell, modelled against observed, land and sea

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f06_cell_scatter_land_sea [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f06_cell_scatter_land_sea.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def F6_cell_scatter(D):
    c = D.core()
    if c['lsm'] is None:
        raise Missing('land–sea mask (lsm) in the aggregated data file')
    obs_d = c['to_density'](c['obs'].mean(0))
    models = [('U-Net', c['to_density'](c['RAW']['U-Net'].mean(0)))]
    if 'CAPE × P' in c['RAW']:
        models.append(('CAPE × P', c['to_density'](c['RAW']['CAPE × P'].mean(0))))
    rows = [('land', c['lsm'] >= LAND_LSM), ('sea', c['lsm'] < LAND_LSM)]
    allv = np.concatenate([obs_d.ravel()] + [m.ravel() for _, m in models])
    pos = allv[allv > 0]
    lo, hi = 10 ** np.floor(np.log10(np.percentile(pos, 0.5))), 10 ** np.ceil(np.log10(pos.max()))
    edges = np.linspace(np.log10(lo), np.log10(hi), 41)
    fig, axs = plt.subplots(2, len(models), figsize=(W1 * len(models) * 0.85 + 0.5, 2 * W1 * 0.8), squeeze=False)
    stats, hmax, panels = {}, 1, {}
    for i, (rname, rm) in enumerate(rows):
        for j, (mname, m) in enumerate(models):
            x, y = obs_d[rm], m[rm]
            ok = (x > 0) & (y > 0)
            H, _, _ = np.histogram2d(np.log10(x[ok]), np.log10(y[ok]), bins=[edges, edges])
            panels[(i, j)] = H.T; hmax = max(hmax, H.max())
            lx, ly = np.log10(x[ok]), np.log10(y[ok])
            r2 = 1 - np.sum((ly - lx) ** 2) / np.sum((lx - lx.mean()) ** 2) if ok.sum() > 2 else np.nan
            stats[f'{mname} {rname}'] = {'r': float(pearsonr(lx, ly)[0]) if ok.sum() > 2 else np.nan,
                                         'r2_log_vs_1to1': float(r2), 'n_cells': int(rm.sum())}
    norm = mcolors.LogNorm(vmin=1, vmax=hmax)
    for (i, j), H in panels.items():
        ax = axs[i, j]
        im = ax.pcolormesh(10 ** edges, 10 ** edges, np.ma.masked_less(H, 1), cmap='viridis', norm=norm, rasterized=True)
        ax.plot([lo, hi], [lo, hi], 'k-', lw=0.8)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
        st = stats[f'{models[j][0]} {rows[i][0]}']
        ax.text(0.04, 0.96, f"{models[j][0]}, {rows[i][0]}\nr = {fmt(st['r'])}, R² (1:1) = {fmt(st['r2_log_vs_1to1'])}",
                transform=ax.transAxes, va='top', fontsize=6.5)
        if i == 1:
            ax.set_xlabel('observed, strokes km$^{-2}$ yr$^{-1}$')
        if j == 0:
            ax.set_ylabel('modelled, strokes km$^{-2}$ yr$^{-1}$')
        letter(ax, 'abcd'[i * len(models) + j])
    fig.tight_layout()
    colorbar(fig, im, axs, 'number of cells', shrink=0.6)
    NUMBERS['F6'] = stats
    save(fig, 'F06_cell_scatter_land_sea',
         "Mean stroke density per grid cell on the test years, modelled against observed (log–log), over land "
         f"(top, lsm ≥ {LAND_LSM}) and sea (bottom). Modelled = expected strokes: the U-Net Poisson rate before "
         "calibration, and CAPE × P with its constant fitted on the training years. Colours: number of cells; black line: 1:1. r is the correlation "
         "of the log values; R² measures agreement with the 1:1 line.")

ITEM, make = 'F6', F6_cell_scatter

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
