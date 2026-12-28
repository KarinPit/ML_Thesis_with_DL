"""
Figure 12: independent check with the Israeli network (ILDN) in the box around Israel, in the ILDN test year
(ILDN_SPLIT in common.py). Two figures:

F12_ildn_maps — (a)–(e) mean and (f)–(j) standard deviation over the test windows of the stroke density
(strokes km⁻² yr⁻¹) of ILDN, WWLLN, the U-Net, the U-Net fine-tuned on ILDN and CAPE × P; one log colour bar
for the means and one for the standard deviations.
F12_ildn_series — strokes in the box per window, ILDN (grey area) against one network or model per strip; in the
legend the mean FSS (3 × 3 cells, ≥ 1 stroke) of that network or model against ILDN, as in Table 6.
The models are those of Figure 17 and Table 6 (calibrated to ILDN); WWLLN as detected.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f12_ildn --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f12_ildn.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from thesis_figures.f17_ildn_skill import ildn_estimates
from matplotlib import font_manager
import matplotlib.dates as mdates

# ── settings for this figure ────────────────────────────────────────────────────────────────
F12_MAPS = ['ILDN', 'WWLLN', 'U-Net', 'U-Net, fine-tuned on ILDN', 'CAPE × P']   # if present
F12_LINES = ['WWLLN', 'U-Net', 'U-Net, fine-tuned on ILDN']   # one strip each against ILDN, if present
F12_LINE_COLOURS = {'WWLLN': '#000000', 'U-Net': '#519F3E', 'U-Net, fine-tuned on ILDN': '#1B4D2A',
                    'U-Net, trained on ILDN': '#5E2B7E', 'CAPE × P': '#3B76B0'}   # lines on the grey ILDN area
F12_ILDN_FILL = '#C4C4C4'               # ILDN in the strips: a light grey area, so every line stays visible
F12_TITLES = {'U-Net': 'U-Net trained on WWLLN', 'U-Net, fine-tuned on ILDN': 'U-Net fine-tuned on ILDN'}
F12_CMAP = 'rainbow'                    # as Figure 1
F12_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']
# map layout (inches): 3 maps per row; the slot after the last map of each half holds its colour bar
F12_NCOL, F12_MAP_W = 3, 1.90
F12_LEFT, F12_GAP_X, F12_RIGHT = 0.80, 0.10, 0.08     # left: latitude labels and the 'Mean' / 'Standard deviation'
F12_TITLE_H, F12_TICK_H, F12_HALF_GAP = 0.22, 0.24, 0.06
F12_RC = {'font.size': 8.5, 'axes.titlesize': 8.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
          'legend.fontsize': 7.5, 'axes.labelsize': 8.5, 'mathtext.fontset': 'stix'}
DENSITY_LABEL = 'strokes km$^{-2}$ yr$^{-1}$'


def box_density(D, blat, blon, counts):
    """strokes per cell per window → strokes km⁻² yr⁻¹, with the cell areas of the box (as common.py)"""
    R = 6371.0
    dlat, dlon = abs(np.diff(blat).mean()), abs(np.diff(blon).mean())
    area = (R * np.deg2rad(dlat)) * (R * np.deg2rad(dlon) * np.cos(np.deg2rad(blat)))[:, None] * np.ones((1, len(blon)))
    return counts * (365.25 * 24 / D.agg) / area


def _decades(stack, lo_pct=2):
    pos = np.concatenate([v[np.isfinite(v) & (v > 0)] for v in stack])
    return (10.0 ** np.floor(np.log10(np.percentile(pos, lo_pct))), 10.0 ** np.ceil(np.log10(pos.max())))


def _map_half(fig, W, H, y_top, c, maps, stat, letters, norm, cmap, blat, blon, ext, h, side_label, cb_label):
    """One half of the map figure: the maps of `maps` in rows of F12_NCOL, the colour bar in the next free slot.
    y_top: inches from the top of the figure to the top of this half. Returns the y (inches from the top) of its
    bottom edge."""
    nrow = int(np.ceil((len(maps) + 1) / F12_NCOL))
    last_in_col = {}
    for k in range(len(maps)):
        last_in_col[k % F12_NCOL] = k
    im = None
    for k, n in enumerate(maps):
        row, col = divmod(k, F12_NCOL)
        x = F12_LEFT + col * (F12_MAP_W + F12_GAP_X)
        y = y_top + F12_TITLE_H + row * (F12_TITLE_H + h)
        rect = [x / W, 1 - (y + h) / H, F12_MAP_W / W, h / H]
        ax = fig.add_axes(rect, projection=PROJ) if PROJ is not None else fig.add_axes(rect)
        im = draw_map(ax, c, np.ma.masked_invalid(np.where(stat[n] > 0, stat[n], np.nan)), cmap, norm, extent=ext,
                      lats=blat, lons=blon, ticks=(last_in_col[col] == k, col == 0))
        ax.tick_params(labelsize=7.5, length=2.5)
        if last_in_col[col] != k:
            ax.set_xticklabels([])
        ax.set_title(f"({letters[k]}) {F12_TITLES.get(n, n)}", fontsize=8.5, loc='left', pad=3)
    # the colour bar: horizontal, in the slot after the last map
    k = len(maps)
    row, col = divmod(k, F12_NCOL)
    x = F12_LEFT + col * (F12_MAP_W + F12_GAP_X)
    y = y_top + F12_TITLE_H + row * (F12_TITLE_H + h)
    cw, ch = 0.80 * F12_MAP_W, 0.11
    cax = fig.add_axes([(x + 0.1 * F12_MAP_W) / W, 1 - (y + 0.5 * h + ch / 2) / H, cw / W, ch / H])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend='both')
    cb.ax.xaxis.set_major_locator(mticker.LogLocator(base=10))
    cb.ax.xaxis.set_minor_locator(mticker.LogLocator(base=10, subs=np.arange(2, 10)))
    cb.ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    cb.ax.tick_params(labelsize=7.5)
    cb.set_label(cb_label, fontsize=8.5, labelpad=3)
    cb.ax.xaxis.set_label_position('top')
    bottom = y_top + F12_TITLE_H + (nrow - 1) * (F12_TITLE_H + h) + h
    # the name of the half, rotated, left of the latitude labels
    fig.text(0.12 / W, 1 - (y_top + F12_TITLE_H + (bottom - y_top - F12_TITLE_H) / 2) / H, side_label,
             rotation=90, ha='left', va='center', fontsize=9.5, fontweight='bold')
    return bottom + F12_TICK_H


def F12_ildn(D):
    E = ildn_estimates(D)
    c, r, obs, t, sel = E['c'], E['r'], E['obs'], E['t'], E['sel']
    fields = {'ILDN': obs, 'WWLLN': r['fields']['WWLLN'][sel], **E['est']}
    fss = {n: float(np.nanmean(fss_series(obs, f, valid=E['valid'].get(n)))) for n, f in fields.items() if n != 'ILDN'}
    maps = [n for n in F12_MAPS if n in fields]
    lines = [n for n in F12_LINES if n in fields]
    blat, blon = r['blat'], r['blon']
    dens = {n: box_density(D, blat, blon, np.asarray(fields[n], dtype='float64')) for n in maps}
    mean = {n: np.nanmean(v, 0) for n, v in dens.items()}
    std = {n: np.nanstd(v, 0, ddof=1) for n, v in dens.items()}
    cmap = plt.get_cmap(F12_CMAP).copy(); cmap.set_bad('white'); cmap.set_under(cmap(0)); cmap.set_over(cmap(cmap.N - 1))
    norm_m = mcolors.LogNorm(*_decades(mean.values()))
    norm_s = mcolors.LogNorm(*_decades(std.values()))
    ext = [blon.min() - 0.125, blon.max() + 0.125, blat.min() - 0.125, blat.max() + 0.125]
    h = F12_MAP_W * (ext[3] - ext[2]) / (ext[1] - ext[0])            # equal degrees, as the map projection
    nrow = int(np.ceil((len(maps) + 1) / F12_NCOL))
    half = F12_TITLE_H + nrow * h + (nrow - 1) * F12_TITLE_H + F12_TICK_H
    W = F12_LEFT + F12_NCOL * F12_MAP_W + (F12_NCOL - 1) * F12_GAP_X + F12_RIGHT
    H = 2 * half + F12_HALF_GAP + 0.05
    serif = next((f for f in F12_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    L = 'abcdefghijklmnop'
    with plt.rc_context({'font.family': serif, **F12_RC}):
        # ── the maps: means (a)–(e), standard deviations (f)–(j) ──
        fig = plt.figure(figsize=(W, H))
        y = _map_half(fig, W, H, 0.0, c, maps, mean, L[:len(maps)], norm_m, cmap, blat, blon, ext, h,
                      'Mean', f'Mean ({DENSITY_LABEL})')
        _map_half(fig, W, H, y + F12_HALF_GAP, c, maps, std, L[len(maps):2 * len(maps)], norm_s, cmap, blat, blon,
                  ext, h, 'Standard deviation', f'Standard deviation ({DENSITY_LABEL})')
    per = r['period_common'] if 'common' in r['scores'] else r['period']
    per = '; '.join(p for p in per.split('; ') if int(p[-4:]) in ildn_test_years(c))
    a, e, f_, j = L[0], L[len(maps) - 1], L[len(maps)], L[2 * len(maps) - 1]
    names = ', '.join(f"({L[k]}, {L[k + len(maps)]}) {F12_TITLES.get(n, n)}"
                      for k, n in enumerate(maps))
    save(fig, 'F12_ildn_maps',
         f"Lightning in the box around Israel ({ILDN_BOX[0]:g}–{ILDN_BOX[1]:g}°N, {ILDN_BOX[2]:g}–{ILDN_BOX[3]:g}°E) "
         f"in the test year {per} ({len(t)} windows of {D.agg} h). ({a}–{e}) Mean and ({f_}–{j}) standard deviation "
         f"over the windows of the stroke density of each {D.agg}-h window (strokes km⁻² yr⁻¹): {names}. "
         "ILDN: ground strokes; WWLLN as detected; the models calibrated to ILDN by quantile mapping on the "
         "validation year (Table 6). One logarithmic colour scale for the means and one for the standard deviations; "
         "white: no strokes.")
    with plt.rc_context({'font.family': serif, **F12_RC}):
        # ── the time series: strokes in the box per window, ILDN as a grey area and one line per strip ──
        fig = plt.figure(figsize=(W2, 0.55 + 1.05 * len(lines)))
        gs = fig.add_gridspec(len(lines), 1, hspace=0.55)
        full = pd.date_range(t.min(), t.max(), freq=f'{D.agg}h')   # a regular time axis: gaps stay empty
        on_full = lambda v: pd.Series(v, index=t).reindex(full).values
        il = obs.sum((1, 2)) + 1
        top = max([il.max()] + [fields[n].sum((1, 2)).max() + 1 for n in lines]) * 2
        bxs = []
        for k, n in enumerate(lines):
            bx = fig.add_subplot(gs[k], sharex=bxs[0] if bxs else None)
            bx.fill_between(full, 1, on_full(il), color=F12_ILDN_FILL, lw=0, label='ILDN', zorder=1)
            bx.plot(full, on_full(fields[n].sum((1, 2)) + 1), color=F12_LINE_COLOURS.get(n, '#000000'), lw=0.8,
                    zorder=2, label=f"{F12_TITLES.get(n, n)} (FSS {fss[n]:.2f})")
            bx.set_yscale('log'); bx.set_ylim(0.8, top)
            bx.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=4))
            bx.yaxis.grid(True, ls='--', color='0.88', lw=0.6); bx.set_axisbelow(True)
            bx.text(0, 1.03, f"({L[k]})", transform=bx.transAxes, fontsize=8.5, ha='left', va='bottom')
            bx.legend(loc='lower left', bbox_to_anchor=(0.035, 0.93), ncol=2, frameon=False, borderaxespad=0,
                      handlelength=1.5, columnspacing=1.5, fontsize=7.5)
            if k < len(lines) - 1:
                plt.setp(bx.get_xticklabels(), visible=False)
            bxs.append(bx)
        bxs[len(bxs) // 2].set_ylabel(f'Strokes in the box per {D.agg} h (+1)')
        bx = bxs[-1]
        bx.set_xlim(t.min(), t.max())
        if (t.max() - t.min()).days > 120:                  # a long period: month names, the year below
            bx.xaxis.set_major_locator(mdates.MonthLocator())
            bx.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
            bx.set_xlabel(' – '.join(map(str, sorted({t.min().year, t.max().year}))))
        else:
            bx.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
    save(fig, 'F12_ildn_series',
         f"Strokes in the box around Israel per {D.agg}-h window in the test year {per} (log scale, + 1): ILDN "
         f"(grey area) and ({L[0]}–{L[len(lines) - 1]}) one network or model per panel (line): "
         + ', '.join(f"({L[k]}) {F12_TITLES.get(n, n)}" for k, n in enumerate(lines))
         + f". Legend: mean fractions skill score (FSS; 3 × 3 cells, event ≥ {THR:g} stroke) against ILDN, as in "
         "Table 6. Gaps: windows without ILDN data.")
    box_mean = lambda m: float(np.average(m, weights=np.cos(np.deg2rad(blat))[:, None] * np.ones((1, len(blon)))))
    NUMBERS['F12'] = {'mean_fss_vs_ildn': fss,
                      'box_mean_density': {n: box_mean(mean[n]) for n in maps},
                      'max_mean_density': {n: float(np.nanmax(mean[n])) for n in maps},
                      'box_mean_std': {n: box_mean(std[n]) for n in maps},
                      'max_std': {n: float(np.nanmax(std[n])) for n in maps},
                      'std_over_mean_box': {n: box_mean(std[n]) / max(box_mean(mean[n]), 1e-12) for n in maps}}
    print("\n  Figure 12 — mean FSS against ILDN: " + ', '.join(f"{n} {v:.2f}" for n, v in fss.items()), flush=True)
    print("  Figure 12 maps (strokes km⁻² yr⁻¹)        box mean | max of mean | box-mean SD | max SD | SD/mean",
          flush=True)
    for n in maps:
        print(f"    {n:28s} {box_mean(mean[n]):9.3f} | {np.nanmax(mean[n]):9.3f} | {box_mean(std[n]):9.3f} | "
              f"{np.nanmax(std[n]):9.3f} | {NUMBERS['F12']['std_over_mean_box'][n]:5.1f}", flush=True)


ITEM, make = 'F12', F12_ildn

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
