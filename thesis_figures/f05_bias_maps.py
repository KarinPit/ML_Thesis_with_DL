"""
Figure 5: where the models give too much or too little lightning (in the manner of Jones et al., 2026, Fig. 3)

2 × 2 maps: (a) observed mean stroke density on the test year (rainbow, log scale); (b)–(d) model minus observed
(red = too much, blue = too little, linear scale, the same in every panel). Grey dots mark cells where the
difference is NOT significant: its 95 % interval, from resampling 7-day blocks of test windows, contains zero.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f05_bias_maps [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f05_bias_maps.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from matplotlib import font_manager
from thesis_figures.f01_lightning_climatology import wwlln_climatology, decade_limits

# ── settings for this figure ────────────────────────────────────────────────────────────────
# (panel title, 'RAW' = expected strokes before calibration or 'M' = calibrated, model); two per row, under the
# observed map: first row uncalibrated, second row calibrated (as Figure 6)
F5_MODELS = [('Uncalibrated CAPE × P', 'RAW', 'CAPE × P'), ('Uncalibrated U-Net', 'RAW', 'U-Net'),
             ('Calibrated CAPE × P', 'M', 'CAPE × P'), ('Calibrated U-Net', 'M', 'U-Net')]
F5_OBS_CMAP = 'rainbow'                 # as Jones et al. (and our Figure 1)
F5_DIFF_CMAP = 'rainbow'                # the colour map of Figure 1 (red: too much, purple: too little; 0 is
                                        # green). 'bwr': red = too much, blue = too little, white = 0
F5_DIFF_LIMIT = 1.0                     # ± colour-scale limit (strokes km⁻² yr⁻¹); None = a round number from the data
F5_OBS_LIMITS = 'F1'                    # observed panel, log scale: 'F1' = the same as Figure 1, or e.g. (1e-5, 1e1)
F5_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']   # as Figure 7
F5_NOT_SIG = '0.45'                     # colour of the dots on cells without a significant difference
F5_LAND = LAND_LSM                      # land: land–sea mask ≥ this, sea: below (as Figure 6)


def _nice(x):
    """a round number ≥ x: 1, 2, 2.5, 5 × 10^k"""
    if not np.isfinite(x) or x <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(x))
    return next(m * e for m in (1, 2, 2.5, 5, 10) if m * e >= x)


def _domain_bias(d, sig, lsm):
    """mean bias (model − observed) of all cells and of the significant cells only (as Jones et al., Table 3), with
    the number and % of significant cells, for all cells, land and sea"""
    doms = [('All cells', np.isfinite(d))]
    if lsm is not None:
        doms += [('Land', np.isfinite(d) & (lsm >= F5_LAND)), ('Sea', np.isfinite(d) & (lsm < F5_LAND))]
    out = {}
    for name, m in doms:
        ms = m & sig
        out[name] = {'n_cells': int(m.sum()), 'n_significant': int(ms.sum()),
                     'pct_significant': float(100 * ms.sum() / max(m.sum(), 1)),
                     'mean_bias': float(d[m].mean()) if m.any() else float('nan'),
                     'mean_bias_significant': float(d[ms].mean()) if ms.any() else float('nan')}
    return out


def _boot_ci_map(d, blocks, n=N_BOOT, seed=0):
    """95 % interval of the mean over windows, for every cell, by resampling whole blocks: (low, high) maps"""
    ub, inv = np.unique(blocks, return_inverse=True)
    sums = np.zeros((len(ub), d[0].size)); np.add.at(sums, inv, d.reshape(len(d), -1))
    cnt = np.bincount(inv).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(ub), (n, len(ub)))
    w = np.zeros((n, len(ub))); np.add.at(w, (np.arange(n)[:, None], idx), 1)   # how often each block is drawn
    boot = (w @ sums) / (w @ cnt)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    return lo.reshape(d.shape[1:]), hi.reshape(d.shape[1:])


def F5_bias_maps(D):
    c = D.core()
    lats, lons = c['lats'], c['lons']
    dens = c['to_density']                                       # strokes per window → strokes km⁻² yr⁻¹
    obs_d = dens(c['obs'].mean(0))
    panels = [(t, (c['M'] if src == 'M' else c['RAW'])[m]) for t, src, m in F5_MODELS
              if m in (c['M'] if src == 'M' else c['RAW'])]
    diffs = {t: dens(p.mean(0)) - obs_d for t, p in panels}
    lim = F5_DIFF_LIMIT or _nice(np.nanpercentile(np.abs(np.concatenate([v.ravel() for v in diffs.values()])), 98))
    serif = next((f for f in F5_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.titlesize': 9.5,
          'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5}
    stats = {}
    with plt.rc_context(rc):
        # five maps of one size: (a) alone in the first row, (b)–(e) two per row; every colour bar on the right
        n = 1 + len(panels)
        nrow = 1 + int(np.ceil((n - 1) / 2))
        asp = (lons.max() - lons.min() + 0.25) / (lats.max() - lats.min() + 0.25)
        L0, GX, TT, TK = 0.45, 0.12, 0.27, 0.24             # left, between columns, title, tick labels
        CG, CW, CL = 0.08, 0.11, 0.72                       # colour bar: gap, width, room for its labels
        mw = (W2 - L0 - GX - CG - CW - CL) / 2
        mh = mw / asp
        W, H = W2, nrow * (TT + mh) + 2 * TK + 0.05          # tick labels under (a) and under the last row
        fig = plt.figure(figsize=(W, H))
        x_a = L0 + (mw + GX) / 2                             # (a) centred over the two columns
        pos = lambda i: (0, None) if i == 0 else ((i + 1) // 2, (i + 1) % 2)     # (row, column)
        top = lambda r: H - (r + 1) * (TT + mh) - (TK if r else 0)   # bottom of the maps of row r (inches)
        kw = {'projection': PROJ} if PROJ is not None else {}
        im_obs = im_diff = None
        for i in range(n):
            r, k = pos(i)
            x = x_a if i == 0 else L0 + k * (mw + GX)
            ax = fig.add_axes([x / W, top(r) / H, mw / W, mh / H], **kw)
            ticks = (r == nrow - 1 or i == 0, k == 0 or i == 0)
            if i == 0:
                lims = decade_limits(wwlln_climatology(c)[0]) if F5_OBS_LIMITS == 'F1' else F5_OBS_LIMITS
                norm = mcolors.LogNorm(*lims)
                cmap = plt.get_cmap(F5_OBS_CMAP)
                # as in Figure 1: values below the colour bar (and cells without strokes) get its lowest colour
                im_obs = draw_map(ax, c, np.clip(obs_d, norm.vmin, norm.vmax), cmap, norm, ticks=ticks)
                ax.set_title('(a) Observed lightning', pad=3, loc='left')
            else:
                title, pred = panels[i - 1]
                d = diffs[title]
                lo, hi = _boot_ci_map(dens(pred - c['obs']), c['blocks'])
                ns = (lo <= 0) & (hi >= 0)
                im_diff = draw_map(ax, c, d, plt.get_cmap(F5_DIFF_CMAP), mcolors.Normalize(-lim, lim), ticks=ticks)
                yy, xx = np.where(ns)
                sk = {'transform': PROJ} if PROJ is not None else {}
                ax.scatter(lons[xx], lats[yy], s=0.45, c=F5_NOT_SIG, marker='.', lw=0, zorder=4, **sk)
                ax.set_title(f"({'abcdefgh'[i]}) {title} − observed", pad=3, loc='left')
                stats[title] = {'mean_bias': float(np.mean(d)), 'mean_ratio': float(np.mean(pred) / max(np.mean(c['obs']), 1e-12)),
                                'frac_significant': float(1 - ns.mean()), 'domains': _domain_bias(d, ~ns, c['lsm'])}
            ax.tick_params(labelsize=7.5)
        # the colour bars, vertical, on the right: (a) beside its map, (b)–(e) beside all their rows
        bars = [(im_obs, x_a + mw + CG, top(0), mh, '(a) Observed\n(strokes km$^{-2}$ yr$^{-1}$)'),
                (im_diff, L0 + 2 * mw + GX + CG, top(nrow - 1), top(1) + mh - top(nrow - 1),
                 '(b)–(e) Model − observed (strokes km$^{-2}$ yr$^{-1}$)')]
        for j, (im, x, y, hgt, lab) in enumerate(bars):
            if im is None:
                continue
            cax = fig.add_axes([x / W, y / H, CW / W, hgt / H])
            cb = fig.colorbar(im, cax=cax, extend='both')
            if j == 0:
                cb.set_ticks([10.0 ** e for e in range(int(np.floor(np.log10(norm.vmin))),
                                                       int(np.ceil(np.log10(norm.vmax))) + 1)])
            else:                                        # −1.00, −0.75 … 1.00, as in Jones et al.
                cb.set_ticks(np.round(np.linspace(-lim, lim, 9), 6))
                cb.ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'{v:.2f}'.replace('-', '−')))
            cb.set_label(lab, fontsize=8); cb.ax.tick_params(labelsize=7.5)
            cb.outline.set_linewidth(0.5)
    NUMBERS['F5'] = {**stats, 'colour_limit': float(lim)}
    print(f"\n  F5 bias by domain (strokes km⁻² yr⁻¹; land: land–sea mask ≥ {F5_LAND:g}):")
    print(f"    {'model':<24}{'domain':<11}{'mean bias':>10}{'mean bias, significant cells':>30}   cells significant")
    for t, s in stats.items():
        for name, v in s['domains'].items():
            print(f"    {t:<24}{name:<11}{v['mean_bias']:>+10.3f}{v['mean_bias_significant']:>+30.3f}   "
                  f"{v['n_significant']:,} of {v['n_cells']:,} ({v['pct_significant']:.1f} %)")
    te = c['te_years']
    save(fig, 'F05_bias_maps',
         f"(a) Observed mean WWLLN stroke density in the test year{'s' if len(te) > 1 else ''} "
         f"{', '.join(map(str, te))} (strokes km⁻² yr⁻¹, log scale). "
         + ' '.join(f"({'abcdefgh'[i + 1]}) {t} minus observed." for i, (t, _) in enumerate(panels))
         + (f" Red: the model gives more lightning than observed; blue: less" if F5_DIFF_CMAP == 'bwr' else
            f" Red: the model gives more lightning than observed; purple: less; green: about the same")
         + f" (linear scale, ±{lim:g} strokes km⁻² yr⁻¹). Grey dots mark cells where the difference is not significant: its 95 % interval, from resampling "
         f"{BLOCK_DAYS}-day blocks of test windows, contains zero. Uncalibrated: the expected numbers of strokes (the "
         "U-Net's Poisson rate; CAPE × P with its constant fitted on the training years); calibrated: after quantile "
         "mapping, as scored. "
         + ' '.join(f"{t}: mean ratio {s['mean_ratio']:.2f}, significant in {100 * s['frac_significant']:.0f} % of "
                    "cells." for t, s in stats.items()))

ITEM, make = 'F5', F5_bias_maps

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
