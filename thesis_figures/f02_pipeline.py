"""
Figure 2: data and model pipeline (schematic)

Left to right: the three input datasets (ERA5, IMERG, GPM_MERGIR) → preprocessing → the U-Net
(encoder–decoder without skip connections) → Poisson rate λ → quantile mapping → lightning map.
WWLLN enters only during training, through the Poisson loss.
The small maps are real data from one test window (by default the one with the most WWLLN strokes).

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f02_pipeline [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys, textwrap
if __package__ in (None, ''):          # also works as: python thesis_figures/f02_pipeline.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR

# ── settings for this figure ────────────────────────────────────────────────────────────────
F2_WIDTH, F2_HEIGHT = W2, 3.85          # inches (AGU full width)
F2_EXAMPLE = None                       # None = test window with the most WWLLN strokes, or e.g. '2024-01-05 00'
F2_SRC_COL = {'ERA5': '#0072B2', 'IMERG': '#009E73', 'GPM_MERGIR': '#CC79A7'}   # Okabe–Ito, one per dataset
F2_SRC_CMAP = {'ERA5': 'Blues', 'IMERG': 'Greens', 'GPM_MERGIR': 'RdPu'}        # example maps, same hue as the card
F2_SHOW = {'ERA5': ['cape', 'k_index', 'total_totals_index'],                   # example map: first one available
           'IMERG': ['precipitation'],
           'GPM_MERGIR': ['cold_frac', 'tb_min', 'tb_mean']}
F2_SRC_INFO = {'ERA5': ('ERA5', 'ECMWF reanalysis', '0.25°, hourly'),
               'IMERG': ('IMERG', 'NASA GPM, rain', '0.1°, 30 min'),
               'GPM_MERGIR': ('GPM_MERGIR', 'NASA GPM, infrared', '4 km, hourly')}
F2_NET_COL = COL['U-Net']               # the network has the U-Net colour of all other figures
F2_NET_FILL = '#FBE3D6'
FS_S, FS_T, FS_H = 6.0, 6.5, 7.5        # small text, text, headings (pt)
LINE = 0.094                            # line height of 6-pt text (in)

# short names, grouped, for the dataset cards
SHORT = {'cape': ('Instability', 'CAPE'), 'k_index': ('Instability', 'K index'),
         'total_totals_index': ('Instability', 'Total Totals'), 'mu_li': ('Instability', 'MU lifted index'),
         'shear': ('Instability', 'wind shear'),
         'mu_mixr': ('Moisture', 'MU mixing ratio'), 'rh_500_850': ('Moisture', 'RH 850–500 hPa'),
         'rh': ('Moisture', 'relative humidity'), 'relative_humidity': ('Moisture', 'relative humidity'),
         'total_column_water_vapour': ('Moisture', 'column water vapour'),
         'total_column_cloud_ice_water': ('Cloud', 'column ice'), 'ciwc500': ('Cloud', 'ice at 500 hPa'),
         'total_column_cloud_liquid_water': ('Cloud', 'column liquid'), 'wcd': ('Cloud', 'warm cloud depth'),
         'cp': ('Rain', 'convective precipitation'), 'precipitation': ('Rain', 'precipitation rate'),
         'lsm': ('Surface', 'land–sea mask'), 't2m': ('Surface', '2-m temperature'),
         'tb_mean': ('Cloud top', 'mean T$_b$'), 'tb_min': ('Cloud top', 'coldest T$_b$'),
         'cold_frac': ('Cloud top', 'share of pixels < 235 K')}
SHOWN_NAME = {'precipitation': 'rain rate', 'cold_frac': 'share < 235 K', 'tb_min': 'coldest T$_b$',
              'tb_mean': 'mean T$_b$'}          # 'shown:' line of a card (else the short name above)
GROUP_ORDER = ['Instability', 'Moisture', 'Cloud', 'Rain', 'Cloud top', 'Surface', 'Other']


def source_of(v):
    s = SOURCE.get(v, ('ERA5',))[0]
    return 'IMERG' if s.startswith('IMERG') else 'GPM_MERGIR' if s.startswith('GPM_MERGIR') else 'ERA5'


def years_label(ys):
    ys = sorted(int(y) for y in (ys or []))
    if len(ys) > 1 and ys == list(range(ys[0], ys[-1] + 1)):
        return f'{ys[0]}–{ys[-1]}'
    return ', '.join(map(str, ys))


def simplecnn_params(n_in):
    """Trainable parameters of SimpleCNN in train_unet.py (weights + biases of every layer)."""
    conv = lambda i, o, k: i * o * k * k + o
    return (conv(n_in, 32, 3) + conv(32, 16, 3) + conv(16, 8, 3)          # encoder0, encoder1, center
            + conv(8, 16, 2) + conv(16, 16, 3) + conv(16, 32, 2) + conv(32, 32, 3)   # decoder1, decoder0
            + conv(32, 1, 1))                                               # outputs


def grouped(vs):
    g = {}
    for v in vs:
        grp, name = SHORT.get(v, ('Other', NICE.get(v, v)))
        g.setdefault(grp, []).append(name)
    return [(k, g[k]) for k in GROUP_ORDER if k in g]


def pipeline_figure(feats, logf, maps, lats, lons, agg, tr_years, va_years, te_years, n_params, lsm=None):
    """Draw the schematic. maps: {'ERA5'|'IMERG'|'GPM_MERGIR': (variable, 2-D field) or None,
    'target', 'lam', 'cal': 2-D fields in strokes per cell per window}."""
    W, H = F2_WIDTH, F2_HEIGHT
    ny, nx = len(lats), len(lons)
    ext = [lons.min() - 0.125, lons.max() + 0.125, lats.min() - 0.125, lats.max() + 0.125]
    asp = (ext[1] - ext[0]) / (ext[3] - ext[2])
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
    T = lambda x, y, s, **k: ax.text(x, y, s, **{'fontsize': FS_S, 'color': '0.15', **k})

    def arrow(x0, y0, x1, y1, col='0.25', lw=0.8, ls='-'):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='-|>', color=col, lw=lw, ls=ls, mutation_scale=6,
                                    shrinkA=0, shrinkB=0))

    def thumb(x, y, w, field, cmap, norm):
        """small map, lower-left corner (x, y) in inches; returns its height"""
        h = w / asp
        if PROJ is not None:
            a = fig.add_axes([x / W, y / H, w / W, h / H], projection=PROJ)
            a.pcolormesh(lons, lats, field, cmap=cmap, norm=norm, shading='nearest', transform=PROJ, rasterized=True)
            a.set_extent(ext, crs=PROJ)
            if _coast_ok():
                a.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=0.35, edgecolor='0.25')
            else:
                _lsm_coast(a, {'lsm': lsm, 'lats': lats, 'lons': lons}, lats, lons)
            a.spines['geo'].set_linewidth(0.5); a.spines['geo'].set_edgecolor('0.45')
        else:
            a = fig.add_axes([x / W, y / H, w / W, h / H])
            a.pcolormesh(lons, lats, field, cmap=cmap, norm=norm, shading='nearest', rasterized=True)
            _lsm_coast(a, {'lsm': lsm, 'lats': lats, 'lons': lons}, lats, lons)
            a.set_xlim(ext[:2]); a.set_ylim(ext[2:]); a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(True); s.set_linewidth(0.5); s.set_edgecolor('0.45')
        return h

    def placeholder(x, y, w, text='no data'):
        h = w / asp
        ax.add_patch(mpatches.Rectangle((x, y), w, h, fc='0.95', ec='0.6', lw=0.5))
        T(x + w / 2, y + h / 2, text, ha='center', va='center', color='0.45')
        return h

    def src_map(src, x, y, w):
        m = maps.get(src)
        if m is None or m[1] is None or not np.isfinite(m[1]).any():
            return placeholder(x, y, w)
        v, f = m
        f = np.asarray(f, dtype=float)
        cmap = plt.get_cmap(F2_SRC_CMAP[src] + ('_r' if v.startswith('tb') else '')).copy()
        cmap.set_bad('white')
        if v in logf or v == 'precipitation':        # skewed fields: log scale, ~0 left white
            lo = 0.05 if v == 'precipitation' else max(np.nanpercentile(f[f > 0], 5), 1e-6) if (f > 0).any() else 1e-6
            f = np.where(f >= lo, f, np.nan)
            norm = mcolors.LogNorm(lo, max(np.nanpercentile(f, 99.5) if np.isfinite(f).any() else 10 * lo, 10 * lo))
        elif v == 'cold_frac':
            f = np.where(f > 0.01, f, np.nan)
            norm = mcolors.Normalize(0, max(np.nanpercentile(f, 99.5) if np.isfinite(f).any() else 1, 0.05))
        else:
            norm = mcolors.Normalize(*np.nanpercentile(f, [0.5, 99.5]))
        return thumb(x, y, w, f, cmap, norm)

    # ── section labels ──
    y_lab = H - 0.09
    for x, s in [(0.06, 'INPUT DATA'), (2.33, 'PREPROCESSING'), (3.58, 'U-NET'), (5.92, 'OUTPUT')]:
        T(x, y_lab, s, fontsize=FS_S, fontweight='bold', color='0.45', va='center')

    # ── dataset cards ──
    srcs = [s for s in ['ERA5', 'IMERG', 'GPM_MERGIR'] if any(source_of(v) == s for v in feats)]
    x0, cw, tw = 0.05, 2.10, 0.84                    # card x, card width, example-map width
    th = tw / asp
    top = H - 0.20
    card_mid = {}
    for s in srcs:
        vs = [v for v in feats if source_of(v) == s]
        rows = []                                    # (group, text line) after wrapping
        for grp, names in grouped(vs):
            for k, line in enumerate(textwrap.wrap(', '.join(nm.replace(' ', '\u00a0') for nm in names), 28)):
                rows.append((grp if k == 0 else '', line))
        ch = 0.25 + th + 0.08 + len(rows) * LINE + 0.05
        y_bot = top - ch
        ax.add_patch(mpatches.FancyBboxPatch((x0, y_bot), cw, ch, boxstyle='round,pad=0,rounding_size=0.06',
                                             fc='white', ec='0.6', lw=0.6))
        ax.add_patch(mpatches.Rectangle((x0, y_bot + 0.03), 0.045, ch - 0.06, fc=F2_SRC_COL[s], ec='none'))
        name, who, res = F2_SRC_INFO[s]
        T(x0 + 0.12, top - 0.13, name, fontsize=FS_H, fontweight='bold', va='center')
        n_lab = f"{len(vs)} field" + ('s' if len(vs) > 1 else '')
        ax.add_patch(mpatches.FancyBboxPatch((x0 + cw - 0.52, top - 0.20), 0.43, 0.14,
                                             boxstyle='round,pad=0,rounding_size=0.07',
                                             fc='white', ec=F2_SRC_COL[s], lw=0.8))
        T(x0 + cw - 0.305, top - 0.13, n_lab, ha='center', va='center')
        y_map = top - 0.25 - th
        src_map(s, x0 + 0.12, y_map, tw)
        shown = maps.get(s)[0] if maps.get(s) else None
        sname = SHOWN_NAME.get(shown) or SHORT.get(shown, ('', NICE.get(shown, shown)))[1]
        info = [who, res] + ([f"shown: {sname}"] if shown else [])
        for k, line in enumerate(info):
            T(x0 + 0.12 + tw + 0.09, top - 0.31 - k * (LINE + 0.01), line, va='center',
              color='0.15' if k < 2 else '0.4', style='normal' if k < 2 else 'italic')
        y = y_map - 0.08 - LINE / 2
        for grp, line in rows:
            T(x0 + 0.12, y, grp, va='center', color='0.4')
            T(x0 + 0.66, y, line, va='center')
            y -= LINE
        card_mid[s] = y_bot + ch / 2
        top = y_bot - 0.07

    # ── preprocessing ──
    y_c = 2.42                                       # vertical centre of the main flow
    px, pw = 2.33, 1.08
    steps = ["0.25° ERA5 grid",
             f"{agg}-h means",
             f"log(1 + x) of {len(logf)} skewed fields" if logf else None,
             f"z-score with training-year mean and SD ({years_label(tr_years)})"]
    steps = [textwrap.wrap(s, 16) for s in steps if s]
    n_lines = sum(len(s) for s in steps)
    ph = 0.30 + n_lines * LINE + (len(steps) - 1) * 0.07 + 0.08
    py = y_c - ph / 2
    ax.add_patch(mpatches.FancyBboxPatch((px, py), pw, ph, boxstyle='round,pad=0,rounding_size=0.06',
                                         fc='0.965', ec='0.6', lw=0.6))
    T(px + 0.09, py + ph - 0.13, 'Preprocessing', fontsize=FS_T, fontweight='bold', va='center')
    y = py + ph - 0.30
    for i, lines in enumerate(steps, 1):
        ax.add_patch(mpatches.Circle((px + 0.14, y), 0.055, fc='white', ec='0.35', lw=0.6))
        T(px + 0.14, y - 0.003, str(i), ha='center', va='center', fontsize=5.5 if i < 10 else 5)
        for line in lines:
            T(px + 0.25, y, line, va='center')
            y -= LINE
        y -= 0.07
    # dataset → preprocessing arrows, one colour per dataset
    ends = np.linspace(y_c + 0.35, y_c - 0.35, len(srcs)) if len(srcs) > 1 else [y_c]
    for s, ye in zip(srcs, ends):
        arrow(x0 + cw + 0.02, card_mid[s], px - 0.02, ye, col=F2_SRC_COL[s], lw=1.0)

    # ── input tensor: one chip per channel, coloured by dataset ──
    hmax = 1.10                                      # height of a 52-row (full-grid) block
    ix, iw = 3.58, 0.14
    n = len(feats)
    chip = hmax / n
    for k, v in enumerate(feats):
        ax.add_patch(mpatches.Rectangle((ix, y_c + hmax / 2 - (k + 1) * chip), iw, chip * 0.82,
                                        fc=F2_SRC_COL[source_of(v)], ec='none'))
    T(ix + iw / 2, y_c + hmax / 2 + 0.06, str(n), ha='center', va='bottom')
    T(ix + iw / 2, y_c - hmax / 2 - 0.05, f"{ny} × {nx}", ha='center', va='top', color='0.4')
    arrow(px + pw + 0.02, y_c, ix - 0.03, y_c)

    # ── U-Net blocks: height ∝ grid size, width ∝ channels ──
    blocks = [(32, 1), (16, 2), (8, 4), (16, 2), (32, 1), (1, 1)]      # (channels, grid divided by)
    ops = ['', '÷2', '÷2', '×2', '×2', '1×1']
    gap, wch = 0.22, 0.20 / 32
    x = ix + iw
    prev_right = x
    for k, ((chn, div), op) in enumerate(zip(blocks, ops)):
        bx = prev_right + gap
        bw, bh = max(chn * wch, 0.035), hmax / div
        last = k == len(blocks) - 1
        ax.add_patch(mpatches.Rectangle((bx, y_c - bh / 2), bw, bh, fc=F2_NET_COL if last else F2_NET_FILL,
                                        ec=F2_NET_COL, lw=0.6))
        arrow(prev_right + 0.03, y_c, bx - 0.03, y_c)
        T((prev_right + bx) / 2, y_c + 0.05, op, ha='center', va='bottom', fontweight='bold')
        T(bx + bw / 2, y_c + bh / 2 + 0.06, str(chn), ha='center', va='bottom')
        if 0 < k < 3:                                # grid size of each lower level (the decoder mirrors it)
            T(bx + bw / 2, y_c - bh / 2 - 0.05, f"{-(-ny // div)} × {-(-nx // div)}", ha='center', va='top',
              color='0.4')
        prev_right = bx + bw
    net_right = prev_right
    # legend of the operations
    ly = y_c - hmax / 2 - 0.30
    ax.add_patch(mpatches.Rectangle((ix + 0.06, ly - 0.035), 0.07, 0.07, fc=F2_NET_FILL, ec=F2_NET_COL, lw=0.6))
    for k, (sym, txt) in enumerate([('', '3 × 3 convolution + ReLU (channels above)'), ('÷2', '2 × 2 max-pooling'),
                                    ('×2', '2 × 2 up-convolution (transposed)'),
                                    ('1×1', '1 × 1 convolution, output log λ')]):
        T(ix + 0.095, ly - k * LINE, sym, fontweight='bold', va='center', ha='center')
        T(ix + 0.24, ly - k * LINE, txt, va='center', color='0.3')
    T(ix, ly - 4 * LINE - 0.05, f"{n_params:,} trainable parameters · no skip connections", va='center', color='0.3')

    # ── outputs ──
    ox, ow = 5.92, 1.20
    oh = ow / asp
    obs = np.asarray(maps['target'], dtype=float)
    vals = np.concatenate([np.ravel(maps[k]) for k in ('target', 'lam', 'cal')])
    vals = vals[np.isfinite(vals) & (vals >= THR)]
    vmax = max(np.percentile(vals, 99) if vals.size else 10, THR * 10)
    lnorm = mcolors.LogNorm(vmin=THR, vmax=vmax)
    ltg = lambda f: np.where(np.asarray(f) >= THR, f, np.nan)
    # λ
    lam_y = y_c - oh / 2
    thumb(ox, lam_y, ow, ltg(maps['lam']), CASE_CMAP, lnorm)
    T(ox, lam_y + oh + 0.15, 'Poisson rate λ', fontsize=FS_T, fontweight='bold', va='center')
    T(ox, lam_y + oh + 0.055, 'expected strokes per cell', va='center', color='0.4')
    arrow(net_right + 0.03, y_c, ox - 0.03, y_c)
    # quantile mapping
    cal_top = lam_y - 0.48
    arrow(ox + 0.12, lam_y - 0.03, ox + 0.12, cal_top + 0.01)
    T(ox + 0.22, lam_y - 0.17, 'quantile mapping', va='center')
    T(ox + 0.22, lam_y - 0.17 - LINE, f"fitted on {years_label(va_years)}", va='center', color='0.4')
    T(ox, cal_top - 0.06, 'Lightning map', fontsize=FS_T, fontweight='bold', va='center')
    T(ox, cal_top - 0.15, f'strokes per cell per {agg} h', va='center', color='0.4')
    cal_y = cal_top - 0.21 - oh
    thumb(ox, cal_y, ow, ltg(maps['cal']), CASE_CMAP, lnorm)
    T(ox, cal_y - 0.09, "scored with the FSS against", va='center', color='0.4', style='italic')
    T(ox, cal_y - 0.09 - LINE, f"WWLLN (test {years_label(te_years)}) and ILDN", va='center', color='0.4',
      style='italic')

    # ── WWLLN target and the Poisson loss (training only) ──
    tx, tw2 = ix + 0.13, 1.20
    th2 = tw2 / asp
    ty = 0.16
    thumb(tx, ty, tw2, ltg(obs), CASE_CMAP, lnorm)
    T(tx, ty + th2 + 0.15, 'WWLLN strokes (target)', fontsize=FS_T, fontweight='bold', va='center')
    T(tx, ty + th2 + 0.055, f'training years {years_label(tr_years)}', va='center', color='0.4')
    xr_ = (net_right + ox) / 2
    yt = ty + th2 / 2
    ye = lam_y + 0.12
    kw = dict(color='0.25', lw=0.8, ls=(0, (3, 2)))
    ax.plot([tx + tw2 + 0.02, xr_], [yt, yt], **kw)
    ax.plot([xr_, xr_], [yt, ye], **kw)
    arrow(xr_, ye, ox - 0.03, ye, ls=(0, (3, 2)))
    T((tx + tw2 + xr_) / 2, yt + 0.05 + LINE, 'Poisson loss', ha='center', va='bottom', fontweight='bold')
    T((tx + tw2 + xr_) / 2, yt + 0.05, '(training only)', ha='center', va='bottom', color='0.4')
    return fig


def _run_inputs_file(D):
    """the aggregated file of this run's input set, e.g. jones_israel_12h_ALL_inoursburqir.nc. D.prep() reads
    the file of the default input set (INPUTS in train_unet.py), which lacks Burq's and the cloud-top inputs."""
    m = re.search(r'_(in(?:ours|burq|ir)+)(?=_)', os.path.basename(D.pred_path or ''))
    if not m or not D.prep_path:
        return None
    path = re.sub(r'(_in(?:ours|burq|ir)+)?\.nc$', f'_{m.group(1)}.nc', D.prep_path)
    return path if os.path.exists(path) else None


def F2_pipeline(D):
    D.pred(); A = D.A                               # also sets D.A and D.agg
    c = D.core(); ds = D.prep()
    feats = list(A.get('features') or [])
    logf = [v for v in (A.get('log_features') or []) if v in feats]
    # example window
    tot = c['obs'].sum((1, 2))
    if F2_EXAMPLE:
        t = int(np.argmin(np.abs(pd.DatetimeIndex(c['times']) - pd.Timestamp(F2_EXAMPLE))))
    else:
        t = int(np.argmax(tot))
    it = c['idx_te'][t]
    extra = {}
    def field(v):                                    # input v in the example window (None if not available)
        if v in ds:
            return ds[v].isel(time=it).values
        if 'ds' not in extra:
            path = _run_inputs_file(D)
            extra['ds'] = xr.open_dataset(path) if path else None
        e = extra['ds']
        if e is None or v not in e:
            return None
        return e[v].sel(time=ds.time.values[it]).sel(lat=c['lats'], lon=c['lons'], method='nearest').values
    maps = {}
    for s, cands in F2_SHOW.items():
        cands = cands + [v for v in feats if source_of(v) == s and v not in cands and v != 'lsm']
        got = next(((v, f) for v in cands if v in feats for f in [field(v)] if f is not None), None)
        maps[s] = got
        if got is None and any(source_of(v) == s for v in feats):
            print(f"  F2: no {s} input found for the example map (placeholder drawn)", flush=True)
    maps['target'] = c['obs'][t]
    maps['lam'] = c['M'].get('U-Net (raw)', c['M']['U-Net'])[t]
    maps['cal'] = c['M']['U-Net'][t]
    n_params = (A.get('model') or {}).get('n_params') or simplecnn_params(len(feats))
    fig = pipeline_figure(feats, logf, maps, c['lats'], c['lons'], D.agg, c['tr_years'], c['va_years'],
                          c['te_years'], n_params, lsm=c['lsm'])
    when = pd.Timestamp(c['times'][t]).strftime('%d %b %Y %H UTC')
    NUMBERS['F2'] = {'example_window': when, 'wwlln_strokes': float(tot[t]), 'n_params': int(n_params)}
    n_src = {s: sum(source_of(v) == s for v in feats) for s in F2_SRC_COL}
    lats, lons = c['lats'], c['lons']
    dom = (f"{round(lats.min() - 0.125):g}–{round(lats.max() + 0.125):g}°N, "
           f"{round(lons.min() - 0.125):g}–{round(lons.max() + 0.125):g}°E")
    save(fig, 'F02_pipeline',
         f"Schematic of the data and model pipeline. Left: the input datasets — ERA5 ({n_src['ERA5']} fields), "
         f"IMERG precipitation ({n_src['IMERG']}) and GPM_MERGIR cloud-top brightness temperature "
         f"({n_src['GPM_MERGIR']}) — each with one example field. All inputs are put on the 0.25° grid "
         f"({len(lats)} × {len(lons)} cells, {dom}), averaged over {D.agg}-h windows, log-transformed where "
         f"skewed ({len(logf)} fields) and standardised with training-year statistics. The {len(feats)} channels "
         f"(coloured by dataset) enter an encoder–decoder U-Net without skip connections (channels above each "
         f"block, grid size below; {n_params:,} parameters), whose output is the expected number of strokes per "
         f"cell, the Poisson rate λ. During training ({years_label(c['tr_years'])}) λ is compared with WWLLN "
         f"strokes through a Poisson loss; afterwards it is calibrated by quantile mapping fitted on the "
         f"validation years ({years_label(c['va_years'])}). The maps show the test window starting {when} "
         f"({tot[t]:,.0f} WWLLN strokes); the three lightning maps share one logarithmic colour scale "
         f"(white: < {THR:g} stroke).")

ITEM, make = 'F2', F2_pipeline

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
