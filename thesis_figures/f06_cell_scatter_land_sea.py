"""
Figure 6: modelled against observed mean lightning in every grid cell, whole domain, land and sea
(in the manner of Jones et al., 2026, Fig. 4)

3 × 3 panels: one column per model, rows = all cells, land, sea. Each cell's mean stroke density over the test
year is one point (log–log); colours count the cells (filled contours of a 2-D histogram, rainbow as Jones et al.).
Dashed: the 1:1 line; legend: R² of the log values about the 1:1 line.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f06_cell_scatter_land_sea [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f06_cell_scatter_land_sea.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from matplotlib import font_manager

# ── settings for this figure ────────────────────────────────────────────────────────────────
# (title, 'M' = as scored (calibrated) or 'RAW' = model output before calibration, model) — the same as Figure 5
F6_MODELS = [('CAPE × P', 'M', 'CAPE × P'), ('U-Net, uncalibrated', 'RAW', 'U-Net'), ('U-Net', 'M', 'U-Net')]
F6_LAND = LAND_LSM                      # land: land–sea mask ≥ this, sea: below (Jones et al. used 0.9 for land)
F6_BINS = 35                            # bins per axis of the 2-D histogram (log scale)
F6_CMAP = 'rainbow'
F6_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']   # as Figures 5 and 7
F6_PANEL = 1.55                         # side of one panel (in); the figure is then 7.0 in wide (AGU full width)


def _r2_1to1(lx, ly):
    """R² of the log values about the 1:1 line: 1 − Σ(log y − log x)² / Σ(log x − mean)²"""
    return 1 - np.sum((ly - lx) ** 2) / np.sum((lx - lx.mean()) ** 2)


def F6_cell_scatter(D):
    c = D.core()
    if c['lsm'] is None:
        raise Missing('land–sea mask (lsm) in the aggregated data file')
    dens = c['to_density']
    obs_d = dens(c['obs'].mean(0))
    models = [(t, dens((c['M'] if s == 'M' else c['RAW'])[m].mean(0))) for t, s, m in F6_MODELS
              if m in (c['M'] if s == 'M' else c['RAW'])]
    rows = [('', np.ones_like(c['lsm'], dtype=bool)), ('Land', c['lsm'] >= F6_LAND), ('Sea', c['lsm'] < F6_LAND)]
    allv = np.concatenate([obs_d.ravel()] + [m.ravel() for _, m in models])
    pos = allv[allv > 0]
    lo, hi = 10.0 ** np.floor(np.log10(np.percentile(pos, 0.5))), 10.0 ** np.ceil(np.log10(pos.max()))
    edges = np.linspace(np.log10(lo), np.log10(hi), F6_BINS + 1)
    mids = 10 ** ((edges[:-1] + edges[1:]) / 2)
    hists, stats = {}, {}
    for i, (rname, rm) in enumerate(rows):
        for j, (mname, m) in enumerate(models):
            x, y = obs_d[rm], m[rm]
            ok = (x > 0) & (y > 0)
            lx, ly = np.log10(x[ok]), np.log10(y[ok])
            H, _, _ = np.histogram2d(lx, ly, bins=[edges, edges])
            hists[(i, j)] = H.T
            key = f"{mname} | {rname or 'all'}"
            stats[key] = {'R2_1to1_log': float(_r2_1to1(lx, ly)) if ok.sum() > 2 else np.nan,
                          'r_log': float(pearsonr(lx, ly)[0]) if ok.sum() > 2 else np.nan,
                          'n_cells': int(rm.sum()), 'n_left_out_zero': int((~ok).sum())}
    hmax = max(h.max() for h in hists.values())
    levels = np.unique(np.round(np.logspace(0, np.log10(max(hmax, 2)), 9), 3))
    serif = next((f for f in F6_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.titlesize': 9.5,
          'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7, 'axes.spines.top': True,
          'axes.spines.right': True, 'legend.frameon': True}
    P, ncol, nrow = F6_PANEL, len(models), len(rows)
    left, col_w, top, row_h, bottom = 0.62, P + 0.08 + 0.38 + 0.22, 0.25, P + 0.50, 0.45
    W, H = left + ncol * col_w - 0.30, top + nrow * row_h - 0.50 + bottom
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(W, H))
        for i, (rname, _) in enumerate(rows):
            for j, (mname, _) in enumerate(models):
                x0, y0 = left + j * col_w, H - top - P - i * row_h
                ax = fig.add_axes([x0 / W, y0 / H, P / W, P / H])
                Hm = np.ma.masked_less(hists[(i, j)], 1)
                cs = ax.contourf(mids, mids, Hm, levels=levels, cmap=F6_CMAP, norm=mcolors.LogNorm(levels[0], levels[-1]),
                                 extend='max')
                st = stats[f"{mname} | {rname or 'all'}"]
                ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8, label=f"1:1 line (R² = {st['R2_1to1_log']:.2f})")
                ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
                ax.set_aspect('equal')
                ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=10))
                ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=10))
                ax.xaxis.set_minor_locator(mticker.NullLocator()); ax.yaxis.set_minor_locator(mticker.NullLocator())
                ax.legend(loc='upper left', handlelength=1.6, borderpad=0.3, framealpha=0.9)
                ax.set_title(f"{mname}: {rname}" if rname else mname, pad=3)
                if i == nrow - 1:
                    ax.set_xlabel('Observed lightning')
                if j == 0:
                    ax.set_ylabel('Modelled lightning')
                else:                                    # the same axes in every panel: labels on the left only
                    ax.tick_params(labelleft=False)
                cax = fig.add_axes([(x0 + P + 0.08) / W, y0 / H, 0.09 / W, P / H])
                cb = fig.colorbar(cs, cax=cax)
                cb.set_ticks([t for t in (1, 10, 100, 1000) if levels[0] <= t <= levels[-1]])
                cb.ax.yaxis.set_major_formatter(mticker.LogFormatterSciNotation())
                cb.ax.tick_params(labelsize=7); cb.outline.set_linewidth(0.5)
    NUMBERS['F6'] = stats
    te = c['te_years']
    save(fig, 'F06_cell_scatter_land_sea',
         f"Mean stroke density of every grid cell in the test year{'s' if len(te) > 1 else ''} "
         f"{', '.join(map(str, te))}, modelled against observed (strokes km⁻² yr⁻¹, log–log), for all cells (top), "
         f"land (middle, land–sea mask ≥ {F6_LAND:g}) and sea (bottom). Columns: "
         + ', '.join(t for t, _ in models) + ". Colours: number of cells (filled contours of a 2-D histogram). "
         "Dashed: the 1:1 line; R² = 1 − Σ(log y − log x)² / Σ(log x − mean log x)², the agreement of the log values "
         "with the 1:1 line. 'Uncalibrated' is the expected number of strokes (Poisson rate) before quantile "
         "mapping; the other columns show the calibrated predictions that are scored.")

ITEM, make = 'F6', F6_cell_scatter

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
