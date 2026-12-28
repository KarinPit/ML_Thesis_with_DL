"""
Figure 1: mean WWLLN lightning stroke density (Jones et al. 2026, Fig. 1 style), two maps side by side:
(a) the whole study domain, (b) the ILDN case-study area around Israel, with one colour bar for both.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f01_lightning_climatology [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f01_lightning_climatology.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


# ── Settings ──────────────────────────────────────────────────────────────────────────────────────
F1_YEARS       = 'all'        # 'all' = every year in the data (complete 12-h windows); 'train' = training years only
F1_CMAP        = 'rainbow'    # Jones et al. use 'rainbow'. AGU asks authors to avoid rainbow colour maps:
                              # 'plasma', 'viridis', 'magma' … are perceptually uniform and colour-blind safe
F1_TITLE       = 'Lightning Climatology'   # one title above both maps, as in Jones et al. ('' = no title)
F1_TITLE_YEARS = True         # add the years of the data to the title: 'Lightning Climatology (2013–2024)'
F1_AREA_B      = ILDN_BOX     # (b): lat_min, lat_max, lon_min, lon_max — the ILDN case-study area (common.py)
F1_BOX_ON_A    = True         # outline area (b) on map (a) with a dashed box
F1_TICK_STEP   = (3, 1)       # degrees between ticks on (a) and on (b)
F1_COAST       = ('50m', '10m')   # Natural Earth detail of coastlines / borders on (a) and (b)
F1_WIDTH       = W2           # figure width (inches): full page width
F1_CBAR_LABEL  = 'strokes/(km$^2$·yr)'
F1_LAYOUT      = 'stacked'    # 'stacked': (a) across the page with the colour bar, (b) larger below it;
                              # 'side': (a) and (b) side by side (older version, small maps)
F1_B_HEIGHT    = 2.6          # 'stacked': height of map (b) in inches

# Sizes measured on Jones et al. (2026) Fig. 1 printed at text width: tick labels ≈ 9.5 pt, axis labels ≈ 11 pt,
# title ≈ 17 pt; frame, coastlines and ticks ≈ 0.8 pt; colour bar 0.23 in wide, 0.05 in from the map
FS_TICK, FS_LAB, FS_TITLE, FS_LETTER = 9.5, 11, 17, 11
LW = 0.8
CBAR_W, CBAR_GAP = 0.23, 0.05
# space around the maps (inches): left of (a) for its tick labels and 'latitude'; between the maps for the tick
# labels of (b); right of the colour bar for its labels; below for tick labels and 'longitude'; above for the
# panel letters and the title
M_LEFT, M_GAP, M_CBAR_LABELS, M_BOTTOM, M_TOP, M_TOP_TITLE = 0.75, 0.55, 0.80, 0.62, 0.30, 0.34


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


def _extent(lats, lons):
    return [lons.min() - 0.125, lons.max() + 0.125, lats.min() - 0.125, lats.max() + 0.125]


def map_panel(ax, field, lats, lons, norm, cmap, step, coast_scale='50m', lsm=None, box=None, ylabel=True):
    """One map in the Jones et al. style on a ready axes: plain-degree ticks, black coastlines and borders,
    thin black frame. Values below the colour bar (and cells with no strokes) get its lowest colour."""
    ext = _extent(lats, lons)
    f = np.where(np.isfinite(field), np.clip(field, norm.vmin, norm.vmax), np.nan)
    if PROJ is not None:
        im = ax.pcolormesh(lons, lats, f, cmap=cmap, norm=norm, shading='nearest', transform=PROJ, rasterized=True)
        ax.set_extent(ext, crs=PROJ)
        if _coast_ok():
            sc = coast_scale
            try:                                          # the finer coastlines are downloaded on first use
                next(iter(cfeature.COASTLINE.with_scale(sc).geometries()))
                next(iter(cfeature.BORDERS.with_scale(sc).geometries()))
            except Exception:
                sc = '50m'
            ax.add_feature(cfeature.COASTLINE.with_scale(sc), linewidth=LW, edgecolor='black')
            ax.add_feature(cfeature.BORDERS.with_scale(sc), linewidth=LW, edgecolor='black')
        elif lsm is not None:
            ax.contour(lons, lats, lsm, levels=[0.5], colors='black', linewidths=LW, transform=PROJ)
        tkw = {'crs': PROJ}
    else:
        im = ax.pcolormesh(lons, lats, f, cmap=cmap, norm=norm, shading='nearest', rasterized=True)
        if lsm is not None:
            ax.contour(lons, lats, lsm, levels=[0.5], colors='black', linewidths=LW)
        ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_aspect('equal')
        tkw = {}
    if box is not None:
        box_outline(ax, box, color='black', lw=1.0, ls='--')
    xt = np.arange(np.ceil(ext[0] / step) * step, ext[1] + 1e-9, step)
    yt = np.arange(np.ceil(ext[2] / step) * step, ext[3] + 1e-9, step)
    ax.set_xticks(xt, **tkw); ax.set_yticks(yt, **tkw)
    deg = mticker.FuncFormatter(lambda v, _: f'{v:g}°'.replace('-', '−'))
    ax.xaxis.set_major_formatter(deg); ax.yaxis.set_major_formatter(deg)
    ax.tick_params(direction='out', length=3.5, width=LW, labelsize=FS_TICK, colors='black')
    ax.set_xlabel('longitude', fontsize=FS_LAB)
    if ylabel:
        ax.set_ylabel('latitude', fontsize=FS_LAB)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(LW); sp.set_edgecolor('black')
    return im


def climatology_figure(panels, title, limits, cmap=F1_CMAP, width=F1_WIDTH, cbar_label=F1_CBAR_LABEL):
    """Maps side by side, all the same height, with panel letters (a), (b) … and one log colour bar of whole
    decades on the right, as tall as the maps, with minor ticks. panels: list of dicts with field, lats, lons,
    step, coast, lsm, box. The map height is set so that everything fills `width` inches."""
    aspects = [(e[1] - e[0]) / (e[3] - e[2]) for e in (_extent(p['lats'], p['lons']) for p in panels)]
    fixed = M_LEFT + M_GAP * (len(panels) - 1) + CBAR_GAP + CBAR_W + M_CBAR_LABELS
    h = (width - fixed) / sum(aspects)                       # map height (inches)
    top = M_TOP + (M_TOP_TITLE if title else 0)
    H = M_BOTTOM + h + top
    fig = plt.figure(figsize=(width, H))
    norm = mcolors.LogNorm(vmin=limits[0], vmax=limits[1], clip=True)
    cm = plt.get_cmap(cmap).copy()
    x, axs, im = M_LEFT, [], None
    for k, (p, a) in enumerate(zip(panels, aspects)):
        rect = [x / width, M_BOTTOM / H, a * h / width, h / H]
        ax = fig.add_axes(rect, projection=PROJ) if PROJ is not None else fig.add_axes(rect)
        im = map_panel(ax, p['field'], p['lats'], p['lons'], norm, cm, p['step'], p.get('coast', '50m'),
                       p.get('lsm'), p.get('box'), ylabel=(k == 0))
        ax.annotate(f'({chr(97 + k)})', xy=(0, 1), xycoords='axes fraction', xytext=(0, 4),
                    textcoords='offset points', fontsize=FS_LETTER, fontweight='bold', ha='left', va='bottom')
        axs.append(ax)
        x += a * h + M_GAP
    x += CBAR_GAP - M_GAP
    cax = fig.add_axes([x / width, M_BOTTOM / H, CBAR_W / width, h / H])
    cb = fig.colorbar(im, cax=cax)
    cb.ax.yaxis.set_major_locator(mticker.LogLocator(base=10))
    cb.ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=np.arange(2, 10)))
    cb.ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    cb.ax.tick_params(which='major', direction='out', length=3.5, width=LW, labelsize=FS_TICK)
    cb.ax.tick_params(which='minor', direction='out', length=2, width=0.6)
    cb.outline.set_linewidth(LW)
    cb.set_label(cbar_label, fontsize=FS_TICK, labelpad=5)
    if title:                                                # centred over the maps (without the colour bar)
        mid = (M_LEFT + (x - CBAR_GAP)) / 2 / width
        fig.text(mid, (M_BOTTOM + h + top - 0.06) / H, title, fontsize=FS_TITLE, ha='center', va='top')
    return fig, axs


def climatology_figure_stacked(panels, title, limits, cmap=F1_CMAP, width=F1_WIDTH, cbar_label=F1_CBAR_LABEL,
                               b_height=F1_B_HEIGHT):
    """(a) across the page with one log colour bar of whole decades on its right; (b) below it, larger than in the
    side-by-side layout and centred under (a), on the same colour scale. panels: two dicts as climatology_figure."""
    ea, eb = (_extent(p['lats'], p['lons']) for p in panels)
    asp_a, asp_b = (ea[1] - ea[0]) / (ea[3] - ea[2]), (eb[1] - eb[0]) / (eb[3] - eb[2])
    wa = width - M_LEFT - CBAR_GAP - CBAR_W - M_CBAR_LABELS
    ha, hb = wa / asp_a, b_height
    wb = hb * asp_b
    top = M_TOP + (M_TOP_TITLE if title else 0)
    H = top + ha + M_BOTTOM + M_TOP + hb + M_BOTTOM
    fig = plt.figure(figsize=(width, H))
    norm = mcolors.LogNorm(vmin=limits[0], vmax=limits[1], clip=True)
    cm = plt.get_cmap(cmap).copy()
    rects = [[M_LEFT / width, (H - top - ha) / H, wa / width, ha / H],
             [(M_LEFT + (wa - wb) / 2) / width, M_BOTTOM / H, wb / width, hb / H]]
    axs, ims = [], []
    for k, (p, rect) in enumerate(zip(panels, rects)):
        ax = fig.add_axes(rect, projection=PROJ) if PROJ is not None else fig.add_axes(rect)
        ims.append(map_panel(ax, p['field'], p['lats'], p['lons'], norm, cm, p['step'], p.get('coast', '50m'),
                             p.get('lsm'), p.get('box'), ylabel=True))
        ax.annotate(f'({chr(97 + k)})', xy=(0, 1), xycoords='axes fraction', xytext=(0, 4),
                    textcoords='offset points', fontsize=FS_LETTER, fontweight='bold', ha='left', va='bottom')
        axs.append(ax)
    cax = fig.add_axes([(M_LEFT + wa + CBAR_GAP) / width, (H - top - ha) / H, CBAR_W / width, ha / H])
    cb = fig.colorbar(ims[0], cax=cax)
    cb.ax.yaxis.set_major_locator(mticker.LogLocator(base=10))
    cb.ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=np.arange(2, 10)))
    cb.ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    cb.ax.tick_params(which='major', direction='out', length=3.5, width=LW, labelsize=FS_TICK)
    cb.ax.tick_params(which='minor', direction='out', length=2, width=0.6)
    cb.outline.set_linewidth(LW)
    cb.set_label(cbar_label, fontsize=FS_TICK, labelpad=5)
    if title:
        fig.text((M_LEFT + wa / 2) / width, (H - 0.06) / H, title, fontsize=FS_TITLE, ha='center', va='top')
    return fig, axs


def F1_study_area(D):
    c = D.core()
    clim, yrs, period = wwlln_climatology(c)
    lats, lons, lsm = c['lats'], c['lons'], c.get('lsm')
    b = F1_AREA_B
    bi = np.where((lats >= b[0] - 1e-6) & (lats <= b[1] + 1e-6))[0]
    bj = np.where((lons >= b[2] - 1e-6) & (lons <= b[3] + 1e-6))[0]
    panels = [
        dict(field=clim, lats=lats, lons=lons, step=F1_TICK_STEP[0], coast=F1_COAST[0], lsm=lsm,
             box=b if F1_BOX_ON_A else None),
        dict(field=clim[np.ix_(bi, bj)], lats=lats[bi], lons=lons[bj], step=F1_TICK_STEP[1], coast=F1_COAST[1],
             lsm=None if lsm is None else lsm[np.ix_(bi, bj)]),
    ]
    title = f"{F1_TITLE} ({period})" if F1_TITLE and F1_TITLE_YEARS else F1_TITLE
    fig, axs = (climatology_figure_stacked if F1_LAYOUT == 'stacked' else climatology_figure)(
        panels, title, decade_limits(clim))
    sub = clim[np.ix_(bi, bj)]
    NUMBERS['F1'] = {'years': [min(yrs), max(yrs)], 'domain_mean_density': float(np.mean(clim)),
                     'max_density': float(np.max(clim)), 'area_b': list(b),
                     'area_b_mean_density': float(np.mean(sub)), 'area_b_max_density': float(np.max(sub))}
    save(fig, 'F01_lightning_climatology',
         f"Mean WWLLN lightning stroke density (strokes km⁻² yr⁻¹) for {period}"
         + ('' if whole_year() else f" ({months_label(C.MONTHS)})") + " at 0.25° spatial resolution: "
         f"(a) the whole study domain; (b) the ILDN case-study area around Israel "
         f"({lats[bi].min():.2f}–{lats[bi].max():.2f}°N, {lons[bj].min():.2f}–{lons[bj].max():.2f}°E)"
         + (", marked by the dashed box in (a)" if F1_BOX_ON_A else "")
         + (", on the same colour scale as (a)." if F1_LAYOUT == 'stacked' else "."))


ITEM, make = 'F1', F1_study_area

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
