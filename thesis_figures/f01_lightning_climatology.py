"""
Figure 1: mean WWLLN lightning stroke density (Jones et al. 2026, Fig. 1 style)

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f01_lightning_climatology [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f01_lightning_climatology.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


# F01: lightning climatology map in the style of Jones et al. (2026), Fig. 1
F1_YEARS     = 'all'          # 'all' = every year in the data (complete 12-h windows); 'train' = training years only
F1_CMAP      = 'rainbow'      # Jones et al. use 'rainbow'. AGU asks authors to avoid rainbow colour maps:
                              # 'plasma', 'viridis', 'magma' … are perceptually uniform and colour-blind safe
F1_TITLE     = 'Lightning Climatology'   # title above the map, as in Jones et al. ('' = no title)
F1_TITLE_YEARS = True         # add the years of the data to the title: 'Lightning Climatology (2013–2024)'
F1_TICK_STEP = 3              # degrees between latitude / longitude ticks
F1_ILDN_BOX  = False          # also outline the ILDN comparison box


def climatology_map(field, lats, lons, cmap=F1_CMAP, title=F1_TITLE, step=F1_TICK_STEP, box=None,
                     cbar_label='strokes/(km$^2$·yr)', lsm=None, limits=None, figsize=None, coast_scale='50m'):
    """Mean lightning map styled after Jones et al. (2026), Fig. 1: plain-degree ticks with 'latitude' /
    'longitude' axis labels, black coastlines and borders, and a log colour bar of whole decades as tall as the
    map, with minor ticks. Values below the lowest decade (and cells with no strokes) get the lowest colour.
    limits = (low, high) of the colour bar (default: the whole decades around the data); figsize in inches
    (default: full page width); coast_scale = Natural Earth detail ('50m', or '10m' for small areas)."""
    ext = [lons.min() - 0.125, lons.max() + 0.125, lats.min() - 0.125, lats.max() + 0.125]
    if limits is None:
        limits = decade_limits(field)
    lo, hi = limits
    norm = mcolors.LogNorm(vmin=lo, vmax=hi, clip=True)
    cm = plt.get_cmap(cmap).copy()
    f = np.where(np.isfinite(field), np.clip(field, lo, hi), np.nan)
    # sizes measured on Jones et al. (2026) Fig. 1 printed at text width: tick labels ≈ 9.5 pt, axis labels
    # ≈ 11 pt, title ≈ 17 pt, frame / coastlines / ticks ≈ 0.8 pt; colour bar 0.23 in wide, 0.05 in from the map
    fs_tick, fs_lab, fs_title = 9.5, 11, 17
    fig = plt.figure(figsize=figsize or (W2, 3.6 if title else 3.2))
    rect = [0.09, 0.16, 0.80, 0.68 if title else 0.78] if figsize is None else [0.15, 0.13, 0.68, 0.70 if title else 0.78]
    if PROJ is not None:
        ax = fig.add_axes(rect, projection=PROJ)
        im = ax.pcolormesh(lons, lats, f, cmap=cm, norm=norm, shading='nearest', transform=PROJ, rasterized=True)
        ax.set_extent(ext, crs=PROJ)
        if _coast_ok():
            sc = coast_scale
            try:                                          # the finer coastlines are downloaded on first use
                next(iter(cfeature.COASTLINE.with_scale(sc).geometries()))
                next(iter(cfeature.BORDERS.with_scale(sc).geometries()))
            except Exception:
                sc = '50m'
            ax.add_feature(cfeature.COASTLINE.with_scale(sc), linewidth=0.8, edgecolor='black')
            ax.add_feature(cfeature.BORDERS.with_scale(sc), linewidth=0.8, edgecolor='black')
        elif lsm is not None:
            ax.contour(lons, lats, lsm, levels=[0.5], colors='black', linewidths=0.8, transform=PROJ)
        tkw = {'crs': PROJ}
    else:
        ax = fig.add_axes(rect)
        im = ax.pcolormesh(lons, lats, f, cmap=cm, norm=norm, shading='nearest', rasterized=True)
        if lsm is not None:
            ax.contour(lons, lats, lsm, levels=[0.5], colors='black', linewidths=0.8)
        ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_aspect('equal')
        tkw = {}
    if box is not None:
        box_outline(ax, box, color='black', lw=1.0, ls='--')
    xt = np.arange(np.ceil(ext[0] / step) * step, ext[1] + 1e-9, step)
    yt = np.arange(np.ceil(ext[2] / step) * step, ext[3] + 1e-9, step)
    ax.set_xticks(xt, **tkw); ax.set_yticks(yt, **tkw)
    deg = mticker.FuncFormatter(lambda v, _: f'{v:g}°'.replace('-', '−'))
    ax.xaxis.set_major_formatter(deg); ax.yaxis.set_major_formatter(deg)
    ax.tick_params(direction='out', length=3.5, width=0.8, labelsize=fs_tick, colors='black')
    ax.set_xlabel('longitude', fontsize=fs_lab); ax.set_ylabel('latitude', fontsize=fs_lab)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.8); sp.set_edgecolor('black')
    if title:
        ax.set_title(title, fontsize=fs_title, pad=8)
    fig.canvas.draw()                                     # the map's final size (equal-angle aspect)
    b = ax.get_position()
    fw = fig.get_figwidth()
    cax = fig.add_axes([b.x1 + 0.05 / fw, b.y0, 0.23 / fw, b.height])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.yaxis.set_major_locator(mticker.LogLocator(base=10))
    cb.ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=np.arange(2, 10)))
    cb.ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    cb.ax.tick_params(which='major', direction='out', length=3.5, width=0.8, labelsize=fs_tick)
    cb.ax.tick_params(which='minor', direction='out', length=2, width=0.6)
    cb.outline.set_linewidth(0.8)
    cb.set_label(cbar_label, fontsize=fs_tick, labelpad=5)
    return fig, ax


def decade_limits(field):
    """whole decades around the data: from the decade of its 0.5th percentile to the decade above its maximum"""
    pos = field[np.isfinite(field) & (field > 0)]
    return (10.0 ** np.floor(np.log10(np.percentile(pos, 0.5))), 10.0 ** np.ceil(np.log10(pos.max())))


def wwlln_climatology(c):
    """Mean WWLLN stroke density (strokes km⁻² yr⁻¹) over the windows F1_YEARS selects; also the years used
    and the period as text ('2013–2024')."""
    yr = pd.DatetimeIndex(c['ds_times']).year
    if F1_YEARS == 'train':
        idx = c['idx_tr'][np.isin(c['mon_all'][c['idx_tr']], C.MONTHS)]
    else:                                   # every window in the data (complete 12-h windows, inputs and WWLLN)
        idx = np.where(np.isin(c['mon_all'], C.MONTHS))[0]
    yrs = sorted(set(yr[idx].tolist()))
    period = f"{min(yrs)}–{max(yrs)}" if len(yrs) == max(yrs) - min(yrs) + 1 else ', '.join(map(str, yrs))
    return c['to_density'](c['ltg_all'][idx].mean(0)), yrs, period


def F1_study_area(D):
    c = D.core()
    clim, yrs, period = wwlln_climatology(c)
    lats, lons = c['lats'], c['lons']
    title = f"{F1_TITLE} ({period})" if F1_TITLE and F1_TITLE_YEARS else F1_TITLE
    fig, ax = climatology_map(clim, lats, lons, title=title, box=ILDN_BOX if F1_ILDN_BOX else None,
                              lsm=c.get('lsm'))
    NUMBERS['F1'] = {'years': [min(yrs), max(yrs)], 'domain_mean_density': float(np.mean(clim)),
                     'max_density': float(np.max(clim))}
    save(fig, 'F01_lightning_climatology',
         f"Mean WWLLN lightning stroke density (strokes km⁻² yr⁻¹) for {period}"
         + ('' if whole_year() else f" ({months_label(C.MONTHS)})") + " at 0.25° spatial resolution."
         + (" The dashed box is the area of the comparison with the Israeli network (ILDN)." if F1_ILDN_BOX else ''))

ITEM, make = 'F1', F1_study_area

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
