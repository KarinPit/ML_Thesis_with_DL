"""
Pieces for the hand-made Figure 2 (assembled in PowerPoint). Each piece is its own file with a transparent
background: PNG (600 dpi) and SVG (vector; PowerPoint keeps it sharp), plus PDF.

Run on EC2, from the repo folder (needs the predictions file and the data files of the run):
    python -m thesis_figures.p2_figure2_pieces --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc

Writes <output folder>/pieces_fig2/:
  p1_domain_map          the study domain with a 1° grid and one 0.25° cell marked        2.9 in wide
  p2_magnified_cell      3 × 3 cells of 0.25°, the centre one marked                     0.6 in
  p3_column              compact Figure 2b: the storm and the heights each input uses    4.1 in
  p4_input_stack.png     the inputs of one window as slanted, stacked maps (by dataset)  1.9 in
  p4_layers/NN_<input>   the same maps one by one, flat
  p5_unet_icon           the U-Net as blocks (no text)                                   1.1 in
  p6_lightning_map       U-Net lightning map of the same window, same style as p1        2.9 in
  p6_colorbar            its colour bar                                                  1.6 in
  p7_wwlln_map           WWLLN strokes in the same window (if you want the target too)   2.9 in
Figure2_assembly.pptx places them at 100 % on a slide 7.2 in wide (AGU full width); text is then 6–7 pt.
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/p2_figure2_pieces.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from thesis_figures.f02_pipeline import source_of, _run_inputs_file, F2_SRC_COL, F2_SRC_CMAP
import thesis_figures.f02b_input_levels as L

# ── settings ────────────────────────────────────────────────────────────────────────────────
CELL = (34.0, 28.5)                     # centre (lat, lon) of the marked 0.25° cell
CELL_COL = '#E69F00'                    # its colour (p1 and p2)
EXAMPLE = None                          # None = the test window with the most WWLLN strokes, or 'YYYY-MM-DD HH'
MAP_W = 2.6                             # width of the maps p1, p6, p7 (in), tick labels not counted
SEA, LAND, COASTLINE = '#eef4f9', '#e4e4e4', '0.3'
TICK_LON, TICK_LAT = 6, 3               # degrees between the map tick labels
FS = 7                                  # font size (pt)
STACK_W = 1.75                          # width of one input map before slanting (in)
STACK_ORDER = ['ERA5', 'IMERG', 'GPM_MERGIR']   # back → front
STACK_SHEAR, STACK_SQUEEZE = 0.32, 0.62  # slant (drop of the right edge / height) and width of a slanted layer
SHORT = {'total_column_cloud_ice_water': 'Column ice', 'total_column_cloud_liquid_water': 'Column liquid',
         'cape': 'CAPE', 'ciwc500': 'Ice 500 hPa', 'k_index': 'K index', 'total_totals_index': 'Total Totals',
         'rh_500_850': 'RH 850–500', 'mu_li': 'MU LI', 'mu_mixr': 'MU mix. ratio', 'precipitation': 'IMERG rain',
         'cp': 'Conv. rain', 'lsm': 'Land–sea', 'tb_mean': 'Cloud-top T$_b$'}
SHORT_GROUPS = {'col': 'Column', 'var': 'Depth\nvaries', 'fix': 'Levels / layers', 'sfc': 'Surface', 'top': 'Cloud\ntop'}
EXT = [9.875, 38.875, 30.125, 43.125]   # the study domain (cell edges)


def _save(fig, folder, name, svg=True):
    os.makedirs(folder, exist_ok=True)
    kw = dict(transparent=True, bbox_inches='tight', pad_inches=0.02)
    fig.savefig(os.path.join(folder, name + '.png'), dpi=600, **kw)
    if svg:
        fig.savefig(os.path.join(folder, name + '.svg'), **kw)
        fig.savefig(os.path.join(folder, name + '.pdf'), **kw)
    plt.close(fig)
    print(f"  saved {name}", flush=True)


def _map_axes(fig, rect, ticks=True):
    ax = fig.add_axes(rect, projection=PROJ)
    ax.set_extent(EXT, crs=PROJ)
    ax.add_feature(cfeature.OCEAN.with_scale('50m'), facecolor=SEA, edgecolor='none', zorder=0)
    ax.add_feature(cfeature.LAND.with_scale('50m'), facecolor=LAND, edgecolor='none', zorder=0)
    ax.spines['geo'].set_linewidth(0.6); ax.spines['geo'].set_edgecolor('0.3')
    if ticks:
        ax.set_xticks(range(12, 39, TICK_LON), crs=PROJ); ax.set_yticks(range(30, 44, TICK_LAT), crs=PROJ)
        ax.xaxis.set_major_formatter(LongitudeFormatter()); ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.tick_params(labelsize=FS - 0.5, length=2, width=0.5)
    return ax


def _map_fig(ticks=True):
    h = MAP_W / ((EXT[1] - EXT[0]) / (EXT[3] - EXT[2]))
    fig = plt.figure(figsize=(MAP_W, h))
    return fig, _map_axes(fig, [0, 0, 1, 1], ticks)


def _coast(ax, lw=0.45):
    ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=lw, edgecolor=COASTLINE, zorder=3)


# ── p1, p2: domain and magnified cell (no data needed) ──
def p1_domain(folder):
    fig, ax = _map_fig()
    for x in range(10, 39):
        ax.plot([x, x], EXT[2:], color='0.72', lw=0.25, transform=PROJ, zorder=2)
    for y in range(31, 44):
        ax.plot(EXT[:2], [y, y], color='0.72', lw=0.25, transform=PROJ, zorder=2)
    _coast(ax)
    lat, lon = CELL
    ax.add_patch(mpatches.Rectangle((lon - 0.125, lat - 0.125), 0.25, 0.25, fc=CELL_COL, ec='0.1', lw=0.8,
                                    transform=PROJ, zorder=5))
    _save(fig, folder, 'p1_domain_map')


def p2_cell(folder):
    fig = plt.figure(figsize=(0.6, 0.6))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-0.05, 3.05); ax.set_ylim(-0.05, 3.05); ax.set_aspect('equal')
    ax.axis('off')
    ax.add_patch(mpatches.Rectangle((0, 0), 3, 3, fc=SEA, ec='none'))
    for k in range(4):
        ax.plot([k, k], [0, 3], color='0.6', lw=0.6); ax.plot([0, 3], [k, k], color='0.6', lw=0.6)
    ax.add_patch(mpatches.Rectangle((1, 1), 1, 1, fc=CELL_COL, alpha=0.45, ec='none'))
    ax.add_patch(mpatches.Rectangle((1, 1), 1, 1, fc='none', ec='0.1', lw=0.9, ls=(0, (3, 2))))
    _save(fig, folder, 'p2_magnified_cell')


# ── p3: compact Figure 2b ──
def p3_column(folder, feats=None):
    lanes = [l for l in L.LANES if feats is None or any(v in feats for v in l[1])]
    groups = [g for g in L.GROUPS if any(l[0] == g for l in lanes)]
    xs = [float(i) for i in range(len(lanes))]
    W, H = 3.95, 2.1
    fig = plt.figure(figsize=(W, H))
    r_c = [0.10, 0.27, 0.22, 0.58]; r_l = [0.35, 0.27, 0.64, 0.58]
    ax_c, ax_l = fig.add_axes(r_c), fig.add_axes(r_l)
    ylim = (-0.9, 17.2)
    ax_c.set_xlim(0, (ylim[1] - ylim[0]) * (r_c[2] * W) / (r_c[3] * H)); ax_c.set_ylim(*ylim)
    L._storm(ax_c)
    for t in ax_c.texts:                                       # 'IR satellite' label: too small here
        t.set_visible(False)
    ticks = [1000, 850, 700, 500, 300, 200, 100]
    ax_c.set_yticks([L.z_of_p(p) for p in ticks]); ax_c.set_yticklabels([str(p) for p in ticks])
    ax_c.set_ylabel('hPa', fontsize=FS - 0.5, labelpad=2)
    ax_c.tick_params(axis='y', labelsize=FS - 1, length=2, width=0.5)
    ax_c.set_xticks([])
    for s in ('top', 'right', 'bottom'):
        ax_c.spines[s].set_visible(False)
    ax_l.set_xlim(xs[0] - 0.6, xs[-1] + 0.6); ax_l.set_ylim(*ylim)
    ax_l.set_yticks([])
    for s in ax_l.spines.values():
        s.set_visible(False)
    ax_l.set_xticks(xs)
    ax_l.set_xticklabels([SHORT.get(l[1][0], l[2]) for l in lanes], rotation=50, ha='right', rotation_mode='anchor',
                         fontsize=FS - 1)
    ax_l.tick_params(axis='x', length=0, pad=2)
    for ax in (ax_c, ax_l):
        for p in L.P_LINES:
            ax.axhline(L.z_of_p(p), color=L.REF, lw=0.5, ls=(0, (4, 3)), zorder=0.5)
        ax.axhline(0, color='0.35', lw=0.7, zorder=0.6)
    ax_l.axhspan(ylim[0], 0, color=L.GROUND, alpha=0.35, lw=0, zorder=0.4)
    for xl in xs:
        ax_l.plot([xl, xl], [0, L.Z_TOP], color='0.9', lw=0.5, zorder=0.7)
    z850, z700, z500 = L.z_of_p(850), L.z_of_p(700), L.z_of_p(500)
    z_mu = L.z_of_p(1013.25 - L.MU_DEPTH)
    lvl = lambda z: (z - L.THIN / 2, z + L.THIN / 2)
    seg = {'total_column_cloud_ice_water': [(0, ylim[1])], 'total_column_cloud_liquid_water': [(0, ylim[1])],
           'cape': [(L.Z_LFC, L.Z_EL)], 'ciwc500': [lvl(z500)], 'k_index': [lvl(z850), lvl(z700), lvl(z500)],
           'total_totals_index': [lvl(z850), lvl(z500)], 'rh_500_850': [(z850, z500)],
           'mu_li': [(0, z_mu), lvl(z500)], 'mu_mixr': [(0, z_mu)],
           'precipitation': [(0, L.THIN)], 'cp': [(0, L.THIN)], 'lsm': [(0, L.THIN)], 'tb_mean': [lvl(L.Z_CTOP)]}
    for (g, vs, lab), xl in zip(lanes, xs):
        for z0, z1 in seg[vs[0]]:
            ax_l.add_patch(mpatches.Rectangle((xl - 0.2, z0), 0.4, z1 - z0, fc=L.BAR_COL, lw=0, zorder=3))
    for g in groups:
        gx = [xl for (gg, *_), xl in zip(lanes, xs) if gg == g]
        ax_l.plot([gx[0] - 0.3, gx[-1] + 0.3], [ylim[1] + 0.5] * 2, color='0.35', lw=0.8, clip_on=False)
        one = len(gx) == 1 and g != groups[-1]               # a one-lane header runs to the right, over free space
        ax_l.text(gx[0] - 0.3 if one else (gx[0] + gx[-1]) / 2, ylim[1] + 0.9, SHORT_GROUPS[g],
                  ha='left' if one else 'center', va='bottom', fontsize=FS - 1,
                  fontweight='bold', color='0.15', clip_on=False, linespacing=1.05)
    _save(fig, folder, 'p3_column')


# ── p5: U-Net icon ──
def p5_unet(folder):
    fig = plt.figure(figsize=(1.1, 0.55))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1.1); ax.set_ylim(0, 0.55); ax.axis('off')
    hmax, x, gap = 0.5, 0.02, 0.1
    for k, (chn, div) in enumerate([(32, 1), (16, 2), (8, 4), (16, 2), (32, 1), (1, 1)]):
        w, h = max(chn * 0.11 / 32, 0.025), hmax / div
        last = k == 5
        ax.add_patch(mpatches.Rectangle((x, 0.275 - h / 2), w, h, fc=COL['U-Net'] if last else '#FBE3D6',
                                        ec=COL['U-Net'], lw=0.7))
        if not last:
            ax.annotate('', xy=(x + w + gap - 0.015, 0.275), xytext=(x + w + 0.015, 0.275),
                        arrowprops=dict(arrowstyle='-|>', color='0.3', lw=0.6, mutation_scale=4, shrinkA=0, shrinkB=0))
        x += w + gap
    _save(fig, folder, 'p5_unet_icon')


# ── data pieces: p4 (inputs), p6 / p7 (lightning) ──
def _layer_rgba(field, cmap, coast=True, w_in=2.0):
    """one input map as an RGBA array (600 dpi), domain extent, thin coastline and frame"""
    h_in = w_in / ((EXT[1] - EXT[0]) / (EXT[3] - EXT[2]))
    fig = plt.figure(figsize=(w_in, h_in), dpi=600)
    ax = fig.add_axes([0, 0, 1, 1], projection=PROJ); ax.set_extent(EXT, crs=PROJ)
    ax.imshow(field, extent=EXT, origin='upper', transform=PROJ, cmap=cmap, interpolation='nearest',
              vmin=0, vmax=1)
    if coast:
        ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.35, edgecolor='0.15', alpha=0.8)
    ax.spines['geo'].set_linewidth(1.2); ax.spines['geo'].set_edgecolor('0.25')
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return a


def _scaled(v, f, logf):
    f = np.asarray(f, dtype='float64')
    if v in logf:
        f = np.log1p(np.clip(f, 0, None))
    lo, hi = np.nanpercentile(f, [1, 99])
    s = np.clip((f - lo) / max(hi - lo, 1e-12), 0, 1)
    if v in ('tb_mean', 'tb_min', 'mu_li'):          # colder / more unstable = darker
        s = 1 - s
    return np.nan_to_num(0.12 + 0.8 * s, nan=0.12)


def p4_stack(folder, layers):
    """layers: [(name, source, field 0–1)], drawn back → front, slanted, as in a stack of maps"""
    from PIL import Image
    imgs = []
    for k, (v, src, f) in enumerate(layers):
        a = _layer_rgba(f, plt.get_cmap(F2_SRC_CMAP[src]), w_in=STACK_W)
        Image.fromarray(a).save(os.path.join(folder, 'p4_layers', f'{k + 1:02d}_{v}.png'), dpi=(600, 600))
        imgs.append(Image.fromarray(a))
    w, h = imgs[0].size
    wo = int(w * STACK_SQUEEZE); drop = int(h * STACK_SHEAR)
    n = len(imgs)
    dx, dy = int(wo * 0.055), int(h * 0.035)
    canvas = Image.new('RGBA', (wo + (n - 1) * dx, h + drop + (n - 1) * dy), (0, 0, 0, 0))
    for i, im in enumerate(imgs):                    # output (x, y) ← input (x / squeeze, y − drop·x/wo)
        sl = im.transform((wo, h + drop), Image.AFFINE, data=(1 / STACK_SQUEEZE, 0, 0, -drop / wo, 1, 0),
                          resample=Image.BICUBIC)
        canvas.alpha_composite(sl, (i * dx, i * dy))
    canvas.save(os.path.join(folder, 'p4_input_stack.png'), dpi=(600, 600))
    print(f"  saved p4_input_stack ({n} layers) and p4_layers/", flush=True)


def _lightning_map(folder, name, field, norm, ticks=True):
    fig, ax = _map_fig(ticks)
    lats = np.linspace(EXT[3] - 0.125, EXT[2] + 0.125, field.shape[0])
    lons = np.linspace(EXT[0] + 0.125, EXT[1] - 0.125, field.shape[1])
    cmap = CASE_CMAP.copy(); cmap.set_bad((0, 0, 0, 0)); cmap.set_under((0, 0, 0, 0))   # < 1 stroke: see-through
    im = ax.pcolormesh(lons, lats, np.where(field >= THR, field, np.nan), cmap=cmap, norm=norm,
                       shading='nearest', transform=PROJ, rasterized=True, zorder=2)
    _coast(ax)
    _save(fig, folder, name)
    return im


def p2_pieces(D):
    folder = os.path.join(C.OUT_DIR, 'pieces_fig2')
    os.makedirs(os.path.join(folder, 'p4_layers'), exist_ok=True)
    if not _coast_ok():
        raise Missing('cartopy coastlines (Natural Earth)')
    feats = None
    try:
        p = D.pred(); feats = list(D.A.get('features') or []) or None
    except Missing:
        p = None
    p1_domain(folder); p2_cell(folder); p3_column(folder, feats); p5_unet(folder)
    if p is None:
        print("  no predictions file: p4, p6 and p7 (data pieces) skipped", flush=True)
        return
    # example window
    obs = np.nan_to_num(p['obs_count'].values)
    tot = obs.sum((1, 2))
    t = int(np.argmin(np.abs(pd.DatetimeIndex(p.time.values) - pd.Timestamp(EXAMPLE)))) if EXAMPLE else int(np.argmax(tot))
    when = pd.Timestamp(p.time.values[t])
    print(f"  example window: {when:%d %b %Y %H} UTC ({tot[t]:,.0f} WWLLN strokes)", flush=True)
    # inputs of that window (Burq's and the cloud-top inputs come from the run's own data file)
    ds = D.prep()
    extra = None
    path = _run_inputs_file(D)
    if path:
        extra = xr.open_dataset(path)
    logf = list(D.A.get('log_features') or [])
    layers = []
    for src in STACK_ORDER:
        for v in [v for v in feats if source_of(v) == src]:
            if v in ds:
                f = ds[v].sel(time=when).values
            elif extra is not None and v in extra:
                f = extra[v].sel(time=when).sel(lat=p.lat.values, lon=p.lon.values, method='nearest').values
            else:
                print(f"  {v}: not found in the data files — left out of the stack", flush=True)
                continue
            layers.append((v, src, _scaled(v, f, logf)))
    p4_stack(folder, layers)
    # lightning maps (one colour scale for p6 and p7)
    pred = np.nan_to_num(p['pred_count'].values[t])
    vals = np.concatenate([obs[t].ravel(), pred.ravel()]); vals = vals[vals >= THR]
    norm = mcolors.LogNorm(vmin=THR, vmax=max(np.percentile(vals, 99) if vals.size else 10, THR * 10))
    im = _lightning_map(folder, 'p6_lightning_map', pred, norm)
    _lightning_map(folder, 'p7_wwlln_map', obs[t], norm)
    fig = plt.figure(figsize=(1.6, 0.45))
    cax = fig.add_axes([0.05, 0.62, 0.9, 0.2])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend='max')
    cb.set_label(f'strokes per cell per {D.agg} h', fontsize=FS - 0.5, labelpad=2)
    cb.ax.tick_params(labelsize=FS - 1, length=2, width=0.5); cb.outline.set_linewidth(0.5)
    _save(fig, folder, 'p6_colorbar')
    with open(os.path.join(folder, 'README.txt'), 'w') as fh:
        fh.write(f"Pieces for Figure 2. Example window: {when:%d %b %Y %H} UTC ({tot[t]:,.0f} WWLLN strokes).\n"
                 f"Marked cell: {CELL[0]}°N, {CELL[1]}°E. Stack (back to front): "
                 + ', '.join(v for v, *_ in layers) + ".\nInsert each piece at 100 % in a slide 7.2 in wide.\n")
    print(f"  → {folder}", flush=True)

ITEM, make = 'P2', p2_pieces

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
