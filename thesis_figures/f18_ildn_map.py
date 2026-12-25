"""
Figure 18: mean ILDN lightning stroke density in the test period, in the box around Israel (ILDN_BOX) —
in the style, colours and units of Figure 1. F18_PANELS = ['ILDN', 'WWLLN'] adds WWLLN for the same windows,
with one colour bar for both.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f18_ildn_map --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f18_ildn_map.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from thesis_figures.f01_lightning_climatology import climatology_figure, decade_limits, F1_CMAP, F1_COAST

# ── settings for this figure ────────────────────────────────────────────────────────────────
F18_PANELS = ['ILDN']                  # ['ILDN', 'WWLLN']: both networks, same windows, one colour bar
F18_TITLE = {1: 'ILDN Lightning', 2: 'Lightning'}   # by number of maps, + the period: 'ILDN Lightning (Jan–Jun 2024)';
                                                     # '' = no title
F18_WIDTH = {1: 4.2, 2: W2}            # figure width (inches) for 1 or 2 maps
F18_TICK_STEP = 1                      # degrees between ticks


def F18_ildn_map(D):
    c, r = D.core(), _ildn(D)
    times = r['times']
    sel = np.isin(times.year, ildn_test_years(c)) & r['common']     # the test windows, as Figures 12 and 17
    if sel.sum() < 1:
        raise Missing('test windows with ILDN data')
    ii = np.where(np.isin(c['lats'], r['blat']))[0]; jj = np.where(np.isin(c['lons'], r['blon']))[0]
    area = c['area'][np.ix_(ii, jj)]
    conv = lambda m: m * (365.25 * 24 / D.agg) / area             # strokes per window → strokes km⁻² yr⁻¹
    src = {'ILDN': r['I'], 'WWLLN': r['fields']['WWLLN']}
    dens = {n: conv(src[n][sel].mean(0)) for n in F18_PANELS}
    lsm = c.get('lsm')
    lsm_b = None if lsm is None else lsm[np.ix_(ii, jj)]
    panels = [dict(field=dens[n], lats=r['blat'], lons=r['blon'], step=F18_TICK_STEP, coast=F1_COAST[1], lsm=lsm_b)
              for n in F18_PANELS]
    per = r['period_common'] if 'common' in r['scores'] else r['period']
    per = '; '.join(p for p in per.split('; ') if int(p[-4:]) in ildn_test_years(c))
    tt = F18_TITLE.get(len(panels), '') if isinstance(F18_TITLE, dict) else F18_TITLE
    title = f"{tt} ({per})" if tt else ''
    allv = np.concatenate([d.ravel() for d in dens.values()])
    fig, axs = climatology_figure(panels, title, decade_limits(allv), cmap=F1_CMAP,
                                 width=F18_WIDTH.get(len(panels), W2))
    if len(panels) == 1:                                    # one map: no panel letter
        for t_ in list(axs[0].texts):
            t_.remove()
    if len(panels) > 1:                                     # name the network above each map
        for ax, n in zip(axs, F18_PANELS):
            ax.set_title(n, fontsize=10, loc='right', pad=4)
    il = dens['ILDN'] if 'ILDN' in dens else conv(r['I'][sel].mean(0))
    land = None if lsm_b is None else lsm_b >= 0.5
    NUMBERS['F18'] = {'period': per, 'windows': int(sel.sum()), 'strokes': int(r['I'][sel].sum()),
                      'mean_density': float(il.mean()), 'max_density': float(il.max()),
                      **({} if land is None else {'land_mean_density': float(il[land].mean()),
                                                  'sea_mean_density': float(il[~land].mean())})}
    k = np.unravel_index(np.argmax(il), il.shape)
    print(f"\n  Figure 18 — ILDN, {per}: {int(sel.sum())} windows, {int(r['I'][sel].sum()):,} strokes; mean density "
          f"{il.mean():.2f}, highest {il.max():.1f} strokes km⁻² yr⁻¹ at {r['blat'][k[0]]:.2f}°N {r['blon'][k[1]]:.2f}°E"
          + ('' if land is None else f"; land {il[land].mean():.2f}, sea {il[~land].mean():.2f}"), flush=True)
    save(fig, 'F18_ildn_map',
         f"Mean ILDN lightning stroke density (ground strokes km⁻² yr⁻¹) in {per} ({int(sel.sum())} windows of "
         f"{D.agg} h with ILDN data), at 0.25° resolution, in the box {ILDN_BOX[0]:g}–{ILDN_BOX[1]:g}°N, "
         f"{ILDN_BOX[2]:g}–{ILDN_BOX[3]:g}°E"
         + (" — (a) ILDN, (b) WWLLN in the same windows, with one colour scale." if len(panels) > 1 else ".")
         + " Cells without strokes have the lowest colour.")

ITEM, make = 'F18', F18_ildn_map

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
