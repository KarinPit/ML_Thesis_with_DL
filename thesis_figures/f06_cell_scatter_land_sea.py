"""
Figure 6: modelled against observed mean lightning in every grid cell, whole domain, land and sea
(in the manner of Jones et al., 2026, Fig. 4)

3 × 3 panels: one column per model, rows = all cells, land, sea. Each cell's mean stroke density over the test
year is one point (log–log); colours count the cells (filled contours of a 2-D histogram, rainbow as Jones et al.).
Dashed: the 1:1 line; legend: R² of the 1:1 line, the usual coefficient of determination of the modelled against
the observed cell means (F6_R2 = 'standard'; see _r2_standard). The terminal prints all R² values.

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
# (column title, 'RAW' = expected strokes before calibration or 'M' = calibrated, model, group above the columns)
F6_MODELS = [('CAPE × P', 'RAW', 'CAPE × P', 'Uncalibrated'), ('U-Net', 'RAW', 'U-Net', 'Uncalibrated'),
             ('CAPE × P', 'M', 'CAPE × P', 'Calibrated'), ('U-Net', 'M', 'U-Net', 'Calibrated')]
F6_LAND = LAND_LSM                      # land: land–sea mask ≥ this, sea: below (Jones et al. used 0.9 for land)
F6_BINS = 35                            # bins per axis of the 2-D histogram (log scale)
F6_CMAP = 'rainbow'
F6_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']   # as Figures 5 and 7
F6_PANEL = 1.16                         # side of one panel (in); the figure is then ≤ 7.2 in wide (AGU full width)


F6_UNITS = r'(strokes km$^{-2}$ yr$^{-1}$)'          # axis units, as in Figure 1
F6_R2 = 'standard'                      # legend R²: 'standard' = 1 − Σ(y − x)² / Σ(x − mean x)², the usual coefficient of
                                        #   determination (sklearn r2_score(observed, modelled)); 'jones' = the earlier
                                        #   version, divided by the variance of the MODELLED values; 'log' = log values
                                        #   about the 1:1 line
F6_R2_KEY = {'standard': 'R2', 'jones': 'R2_jones', 'log': 'R2_1to1_log'}


def _r2_standard(x, y):
    """the usual R² of the 1:1 line (coefficient of determination): the share of the variance of the OBSERVED cell
    means that the model explains, 1 − Σ(y − x)² / Σ(x − mean x)², x = observed, y = modelled, plain (not log)
    values. Equals sklearn r2_score(observed, modelled). Negative when the model is worse than the observed mean."""
    return 1 - np.sum((y - x) ** 2) / np.sum((x - x.mean()) ** 2)


def _r2_jones(x, y):
    """R² of the 1:1 line exactly as in Jones et al.'s code: sklearn r2_score(modelled, observed) on the plain
    (not log) cell means, all cells of the row: 1 − Σ(y − x)² / Σ(y − mean y), y = modelled, x = observed."""
    return 1 - np.sum((y - x) ** 2) / np.sum((y - y.mean()) ** 2)


def _r2_1to1(lx, ly):
    """R² of the log values about the 1:1 line: 1 − Σ(log y − log x)² / Σ(log x − mean)²"""
    return 1 - np.sum((ly - lx) ** 2) / np.sum((lx - lx.mean()) ** 2)


def F6_cell_scatter(D):
    c = D.core()
    if c['lsm'] is None:
        raise Missing('land–sea mask (lsm) in the aggregated data file')
    dens = c['to_density']
    obs_d = dens(c['obs'].mean(0))
    models = [(f"{t} ({g.lower()})", dens((c['M'] if s == 'M' else c['RAW'])[m].mean(0)), t, g)
              for t, s, m, g in F6_MODELS if m in (c['M'] if s == 'M' else c['RAW'])]
    rows = [('All cells', np.ones_like(c['lsm'], dtype=bool)), ('Land', c['lsm'] >= F6_LAND), ('Sea', c['lsm'] < F6_LAND)]
    allv = np.concatenate([obs_d.ravel()] + [m.ravel() for _, m, *_ in models])
    pos = allv[allv > 0]
    lo, hi = 10.0 ** np.floor(np.log10(np.percentile(pos, 0.5))), 10.0 ** np.ceil(np.log10(pos.max()))
    edges = np.linspace(np.log10(lo), np.log10(hi), F6_BINS + 1)
    mids = 10 ** ((edges[:-1] + edges[1:]) / 2)
    hists, stats = {}, {}
    for i, (rname, rm) in enumerate(rows):
        for j, (mname, m, *_) in enumerate(models):
            x, y = obs_d[rm], m[rm]
            ok = (x > 0) & (y > 0)
            lx, ly = np.log10(x[ok]), np.log10(y[ok])
            H, _, _ = np.histogram2d(lx, ly, bins=[edges, edges])
            hists[(i, j)] = H.T
            key = f"{mname} | {rname}"
            fin = np.isfinite(x) & np.isfinite(y)
            stats[key] = {'R2': float(_r2_standard(x[fin], y[fin])) if fin.sum() > 2 else np.nan,
                          'R2_jones': float(_r2_jones(x[fin], y[fin])) if fin.sum() > 2 else np.nan,
                          'R2_1to1_log': float(_r2_1to1(lx, ly)) if ok.sum() > 2 else np.nan,
                          'r_log': float(pearsonr(lx, ly)[0]) if ok.sum() > 2 else np.nan,
                          'n_cells': int(rm.sum()), 'n_left_out_zero': int((~ok).sum())}
    print(f"\n  F6: R² of the 1:1 line ({F6_R2}), cell means of the test year", flush=True)
    print(f"    {'model':<26}" + ''.join(f'{r:>10}' for r, _ in rows), flush=True)
    for mname, *_ in models:
        print(f"    {mname:<26}" + ''.join(f"{stats[f'{mname} | {r}'][F6_R2_KEY[F6_R2]]:>10.2f}" for r, _ in rows),
              flush=True)
    hmax = max(h.max() for h in hists.values())
    levels = np.unique(np.round(np.logspace(0, np.log10(max(hmax, 2)), 9), 3))
    serif = next((f for f in F6_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.titlesize': 9.5,
          'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7, 'axes.spines.top': True,
          'axes.spines.right': True, 'legend.frameon': True}
    P, ncol, nrow = F6_PANEL, len(models), len(rows)
    groups = [g for g in dict.fromkeys(m[3] for m in models)]
    left, gap, ggap, top, rgap, bottom = 1.0, 0.24, 0.32, 0.62, 0.40, 0.62
    xs, x = [], left
    for j, m in enumerate(models):
        if j:
            x += P + (ggap if m[3] != models[j - 1][3] else gap)
        xs.append(x)
    W = xs[-1] + P + 0.12 + 0.09 + 0.38
    H = top + nrow * P + (nrow - 1) * rgap + bottom
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(W, H))
        for i, (rname, _) in enumerate(rows):
            y0 = H - top - P - i * (P + rgap)
            for j, (mname, _, title, g) in enumerate(models):
                ax = fig.add_axes([xs[j] / W, y0 / H, P / W, P / H])
                Hm = np.ma.masked_less(hists[(i, j)], 1)
                cs = ax.contourf(mids, mids, Hm, levels=levels, cmap=F6_CMAP, norm=mcolors.LogNorm(levels[0], levels[-1]),
                                 extend='max')
                st = stats[f"{mname} | {rname}"]
                ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8, label=f"1:1 (R² = {st[F6_R2_KEY[F6_R2]]:.2f})")
                ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
                ax.set_aspect('equal')
                ax.xaxis.set_major_locator(mticker.LogLocator(base=10, numticks=10))
                ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=10))
                ax.xaxis.set_minor_locator(mticker.NullLocator()); ax.yaxis.set_minor_locator(mticker.NullLocator())
                ax.legend(loc='upper left', handlelength=1.4, borderpad=0.3, framealpha=0.9)
                if i == 0:
                    ax.set_title(title, pad=3)
                if i == nrow - 1:
                    ax.set_xlabel(f'Observed lightning\n{F6_UNITS}')
                if j == 0:
                    ax.set_ylabel(f'Modelled lightning\n{F6_UNITS}')
                    fig.text((xs[0] - 0.86) / W, (y0 + P / 2) / H, rname, rotation=90, ha='center', va='center',
                             fontweight='bold', fontsize=9.5)
                else:                                    # the same axes in every panel: labels on the left only
                    ax.tick_params(labelleft=False)
        for g in groups:                                 # a header over each pair of columns, with a rule
            js = [j for j, m in enumerate(models) if m[3] == g]
            x0, x1 = xs[js[0]], xs[js[-1]] + P
            yh = H - top + 0.30
            fig.add_artist(matplotlib.lines.Line2D([x0 / W, x1 / W], [yh / H, yh / H], color='0.3', lw=0.8))
            fig.text((x0 + x1) / 2 / W, (yh + 0.05) / H, g, ha='center', va='bottom', fontweight='bold', fontsize=10)
        cax = fig.add_axes([(xs[-1] + P + 0.12) / W, (H - top - nrow * P - (nrow - 1) * rgap) / H, 0.09 / W,
                            (nrow * P + (nrow - 1) * rgap) / H])
        cb = fig.colorbar(cs, cax=cax)
        cb.set_ticks([t for t in (1, 10, 100, 1000) if levels[0] <= t <= levels[-1]])
        cb.ax.yaxis.set_major_formatter(mticker.LogFormatterSciNotation())
        cb.set_label('Number of cells'); cb.ax.tick_params(labelsize=7.5); cb.outline.set_linewidth(0.5)
    NUMBERS['F6'] = stats
    te = c['te_years']
    save(fig, 'F06_cell_scatter_land_sea',
         f"Mean stroke density of every grid cell in the test year{'s' if len(te) > 1 else ''} "
         f"{', '.join(map(str, te))}, modelled against observed (strokes km⁻² yr⁻¹, log–log), for all cells (top), "
         f"land (middle, land–sea mask ≥ {F6_LAND:g}) and sea (bottom). Left pair: CAPE × P and the U-Net before "
         "calibration (expected numbers of strokes; CAPE × P with its constant fitted on the training years); right "
         "pair: both after quantile mapping, as scored. Colours: number of cells (filled contours of a 2-D histogram). "
         "Dashed: the 1:1 line; " + {
             'standard': "R² = 1 − Σ(y − x)² / Σ(x − x̄)² over the cell means (x observed, y modelled): the share of the "
                         "variance of the observed cell means that the model explains.",
             'jones': "R² = 1 − Σ(y − x)² / Σ(y − ȳ)² over the cell means (x observed, y modelled).",
             'log': "R² = 1 − Σ(log y − log x)² / Σ(log x − mean log x)², the agreement of the log values with "
                    "the 1:1 line."}[F6_R2])

ITEM, make = 'F6', F6_cell_scatter

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
