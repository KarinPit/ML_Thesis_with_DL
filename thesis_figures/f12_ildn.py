"""
Figure 12: comparison with the Israeli network (ILDN)

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f12_ildn [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f12_ildn.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def F12_ildn(D):
    c, r = D.core(), _ildn(D)
    names = ['ILDN', 'WWLLN', 'U-Net'] + (['CAPE × P'] if 'CAPE × P' in r['fields'] else [])
    means = {n: (r['I'] if n == 'ILDN' else r['fields'][n]).mean(0) for n in names}
    rel = {n: v / max(v.mean(), 1e-12) for n, v in means.items()}
    pos = np.concatenate([v[v > 0] for v in rel.values()])
    norm = mcolors.LogNorm(vmin=max(np.percentile(pos, 2), 1e-2), vmax=np.percentile(pos, 99.5))
    years = r['years']
    fig = plt.figure(figsize=(W2, 2.1 + 1.5 * len(years)))
    gs = fig.add_gridspec(1 + len(years), len(names), height_ratios=[1.35] + [1] * len(years), hspace=0.45, wspace=0.08)
    blat, blon = r['blat'], r['blon']
    ext = [blon.min() - 0.125, blon.max() + 0.125, blat.min() - 0.125, blat.max() + 0.125]
    for j, n in enumerate(names):
        kw = {'projection': PROJ} if PROJ is not None else {}
        ax = fig.add_subplot(gs[0, j], **kw)
        im = draw_map(ax, c, np.ma.masked_less_equal(rel[n], 0), LTG_CMAP, norm, extent=ext, lats=blat, lons=blon,
                      ticks=(True, j == 0))
        sub = '' if n == 'ILDN' else f"  r = {fmt(r['scores']['all'][n]['map_spearman'])}"
        ax.set_title(f'{n}{sub}', fontsize=7, loc='left', pad=2)
        letter(ax, 'abcd'[j])
    cb = fig.colorbar(im, ax=fig.axes[:len(names)], shrink=0.8, pad=0.02, extend='both')
    cb.set_label('mean ÷ box mean', fontsize=6.5); cb.ax.tick_params(labelsize=6)
    t = r['times']
    for k, y in enumerate(years):
        ax = fig.add_subplot(gs[1 + k, :])
        m = t.year == y
        for n, s, lw in [('ILDN', r['I'][m].sum((1, 2)), 1.2), ('WWLLN', r['fields']['WWLLN'][m].sum((1, 2)), 1.0),
                         ('U-Net', r['fields']['U-Net'][m].sum((1, 2)), 1.0)]:
            ax.plot(t[m], s + 1, color=COL[n], lw=lw, label=n)
        ax.set_yscale('log'); ax.set_ylabel(f'strokes / {D.agg} h\nin box (+1)')
        sc = r['scores'][str(y)]
        ax.text(0.005, 0.95, f"{y}   Spearman r with ILDN: U-Net {fmt(sc['U-Net']['spearman_box_total'])}, "
                f"WWLLN {fmt(sc['WWLLN']['spearman_box_total'])}", transform=ax.transAxes, va='top', fontsize=6.5)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%d %b'))
        if k == 0:
            ax.legend(loc='upper right', ncol=3)
        letter(ax, 'efgh'[k])
    NUMBERS['F12'] = r['scores']
    save(fig, 'F12_ildn',
         f"Independent comparison with the Israeli Lightning Detection Network (ILDN) in the box "
         f"{ILDN_BOX[0]}–{ILDN_BOX[1]}°N, {ILDN_BOX[2]}–{ILDN_BOX[3]}°E, {r['period']}. "
         "(a–d) Mean lightning divided by its box mean, so patterns are comparable despite different detection "
         "efficiencies; r is the Spearman correlation with the ILDN map. Bottom: strokes per window in the box. "
         "U-Net: expected strokes (Poisson rate before calibration); CAPE × P with its fitted constant. ILDN: ground "
         "strokes (process_ildn.py), only 12-h windows the ILDN files cover. ILDN detects "
         "best near its sensors in Israel, so its map is weighted toward the land and coast.")

ITEM, make = 'F12', F12_ildn

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
