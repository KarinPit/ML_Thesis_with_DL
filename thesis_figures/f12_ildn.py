"""
Figure 12: independent check with the Israeli network (ILDN) — where and when, the WWLLN-trained U-Net and the
U-Net fine-tuned on ILDN

(a)–(e) Mean lightning in the box around Israel divided by its box mean (so the patterns can be compared although
the networks detect different shares of the strokes): ILDN, WWLLN, the U-Net, the U-Net fine-tuned on ILDN (if that
run exists, ILDN_EXTRA_RUNS in common.py) and CAPE × P; r = Spearman correlation with the ILDN map.
(f) Strokes in the box per window through the period, ILDN against the models (log scale); r in the legend.
If the fine-tuned run exists, everything uses the windows every run covers (its test year).

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f12_ildn --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f12_ildn.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from matplotlib import font_manager
import matplotlib.dates as mdates

# ── settings for this figure ────────────────────────────────────────────────────────────────
F12_MAPS = ['ILDN', 'WWLLN', 'U-Net', 'U-Net, fine-tuned on ILDN', 'CAPE × P']   # if present
F12_LINES = ['WWLLN', 'U-Net', 'U-Net, fine-tuned on ILDN']   # (f), (g) …: one strip each against ILDN, if present
F12_LINE_COLOURS = {'WWLLN': '#000000', 'U-Net': '#519F3E', 'U-Net, fine-tuned on ILDN': '#1B4D2A',
                    'U-Net, trained on ILDN': '#5E2B7E', 'CAPE × P': '#3B76B0'}   # lines on the grey ILDN area
F12_ILDN_FILL = '#C4C4C4'               # ILDN in the strips: a light grey area, so every line stays visible
F12_TITLES = {'U-Net': 'U-Net', 'U-Net, fine-tuned on ILDN': 'Fine-tuned'}
F12_COLOURS = {'ILDN': '#000000', 'WWLLN': '#8C8C8C', 'U-Net': '#519F3E', 'U-Net, fine-tuned on ILDN': '#1B4D2A',
               'CAPE × P': '#3B76B0'}
F12_CMAP = 'rainbow'                    # as Figure 1
F12_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']


def F12_ildn(D):
    c, r = D.core(), _ildn(D)
    g = 'common' if 'common' in r['scores'] else 'all'
    sel = r['common'] if g == 'common' else np.ones(len(r['times']), bool)
    sc = r['scores'][g]
    fields = {'ILDN': r['I'], **r['fields']}
    maps = [n for n in F12_MAPS if n in fields and (n == 'ILDN' or sc.get(n))]
    means = {n: fields[n][sel].mean(0) for n in maps}
    rel = {n: v / max(v.mean(), 1e-12) for n, v in means.items()}
    pos = np.concatenate([v[v > 0] for v in rel.values()])
    norm = mcolors.LogNorm(vmin=10.0 ** np.floor(np.log10(max(np.percentile(pos, 2), 1e-2))),
                           vmax=10.0 ** np.ceil(np.log10(np.percentile(pos, 99.5))))
    cmap = plt.get_cmap(F12_CMAP).copy(); cmap.set_bad('white'); cmap.set_under(cmap(0))
    blat, blon = r['blat'], r['blon']
    ext = [blon.min() - 0.125, blon.max() + 0.125, blat.min() - 0.125, blat.max() + 0.125]
    t = r['times'][sel]
    serif = next((f for f in F12_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.titlesize': 8.5,
          'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'axes.labelsize': 8.5}
    with plt.rc_context(rc):
        lines = [x for x in F12_LINES if x in fields and sc.get(x)]
        fig = plt.figure(figsize=(W2, 2.0 + 0.95 * len(lines)))
        gs = fig.add_gridspec(2, len(maps), height_ratios=[1.6, 0.95 * len(lines)], hspace=0.2, wspace=0.08)
        kw = {'projection': PROJ} if PROJ is not None else {}
        axs = []
        for j, n in enumerate(maps):
            ax = fig.add_subplot(gs[0, j], **kw)
            im = draw_map(ax, c, np.ma.masked_less_equal(rel[n], 0), cmap, norm, extent=ext, lats=blat, lons=blon,
                          ticks=(True, j == 0))
            sub = '\n' + ('' if n == 'ILDN' else f"r = {sc[n]['map_spearman']:.2f}")   # r on its own line
            ax.set_title(f"({'abcdefgh'[j]}) {F12_TITLES.get(n, n)}{sub}", fontsize=8, loc='left', pad=3)
            axs.append(ax)
        cb = fig.colorbar(im, ax=axs, shrink=0.85, pad=0.015, extend='both')
        cb.set_label('Mean ÷ box mean', fontsize=7.5); cb.ax.tick_params(labelsize=7)
        # (f), (g) …: strokes in the box per window, ILDN as a grey area and one model per strip
        strips = gs[1, :].subgridspec(len(lines), 1, hspace=0.55)
        full = pd.date_range(t.min(), t.max(), freq=f'{D.agg}h')   # a regular time axis: gaps stay empty
        on_full = lambda v: pd.Series(v, index=t).reindex(full).values
        il = fields['ILDN'][sel].sum((1, 2)) + 1
        top = max([il.max()] + [fields[n][sel].sum((1, 2)).max() + 1 for n in lines]) * 2
        bxs = []
        for k, n in enumerate(lines):
            bx = fig.add_subplot(strips[k], sharex=bxs[0] if bxs else None)
            bx.fill_between(full, 1, on_full(il), color=F12_ILDN_FILL, lw=0, label='ILDN', zorder=1)
            bx.plot(full, on_full(fields[n][sel].sum((1, 2)) + 1), color=F12_LINE_COLOURS.get(n, '#000000'), lw=0.8, zorder=2,
                    label=f"{n} (r = {sc[n]['spearman_box_total']:.2f})")
            bx.set_yscale('log'); bx.set_ylim(0.8, top)
            bx.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=4))
            bx.yaxis.grid(True, ls='--', color='0.88', lw=0.6); bx.set_axisbelow(True)
            bx.text(0, 1.03, f"({'abcdefgh'[len(maps) + k]})", transform=bx.transAxes, fontsize=8,
                    ha='left', va='bottom')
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
    NUMBERS['F12'] = r['scores']
    per = r['period_common'] if g == 'common' else r['period']
    save(fig, 'F12_ildn',
         f"Independent check with the Israeli Lightning Detection Network (ILDN) in the box {ILDN_BOX[0]:g}–"
         f"{ILDN_BOX[1]:g}°N, {ILDN_BOX[2]:g}–{ILDN_BOX[3]:g}°E, {per} ({int(sel.sum())} windows of {D.agg} h). "
         f"({'a'}–{'abcdefgh'[len(maps) - 1]}) Mean lightning divided by its box mean, so the patterns can be compared "
         "although the networks detect different shares of the strokes; r: Spearman correlation with the ILDN map. "
         f"({'abcdefgh'[len(maps)]}–{'abcdefgh'[len(maps) + len(lines) - 1]}) Strokes in the box per window (log "
         "scale, + 1): ILDN as the grey area and one model or network as the line; r: Spearman correlation with "
         "ILDN. "
         "ILDN: ground strokes; the models as expected strokes before calibration. The U-Net learned WWLLN; the "
         "fine-tuned U-Net started from it and was trained further on ILDN"
         + (f" (validation year {ILDN_SPLIT[0]}). " if ILDN_SPLIT else " (2017–2020, validated on 2022–2023). ")
         + "ILDN detects best near its sensors in Israel, so its map is weighted toward the land and the coast.")

ITEM, make = 'F12', F12_ildn

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
