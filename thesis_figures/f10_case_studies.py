"""
Figure 10: case studies — how the models act on a weak, a regular and an extreme lightning window

F10_SELECT = 'intensity' (default): the test windows with lightning are put in three classes by how much lightning
WWLLN observed in the whole domain (percentiles of the domain total, F10_CLASSES: weak, regular, extreme), and ONE
window is drawn at random from each class (fixed random seed, so the figure can be reproduced). The selection does
not look at any model score, so it cannot favour a model. The caption and the terminal give, for every class,
the mean FSS of both models over ALL its windows — the random case is an example, the class mean is the result.

The other two choices (older versions of this figure):

The cases are chosen by a fixed rule (stated in the caption), not by eye:
  1. only the most active test windows count (F10_ACTIVE_PCT % with the most observed strokes in the domain);
     in nearly empty windows the FSS jumps between 0 and 1 and says little;
  2. the score of each window is the DIFFERENCE between the FSS of the U-Net and the FSS of CAPE × P
     (F10_SELECT = 'gain'; 'fss' = the FSS of the U-Net alone). The windows closest to the 90th percentile (the
     U-Net well ahead: 1 in 10 windows has a larger lead), the MEDIAN (the typical difference) and the 10th
     percentile (the U-Net furthest behind or least ahead: 1 in 10 is lower) are shown. Percentiles, not the
     single best and worst windows, so each case stands for a known share of the windows;
  3. the three come from three different seasons (if a window of another season lies within F10_PCT_TOL
     percentile points), so they are not one storm.
Under the maps: the score of all candidate windows, with the three cases marked (and 0 = both models equal).
The terminal also prints how often CAPE × P scores higher, and for the top 10 %, the middle 20 % and the bottom
10 % of the windows their seasons and how much of their lightning is over land — for the Discussion.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f10_case_studies [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f10_case_studies.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from matplotlib import font_manager
from thesis_figures.f01_lightning_climatology import F1_CMAP

# ── settings for this figure ────────────────────────────────────────────────────────────────
F10_SELECT = 'intensity'                # 'intensity': random window per lightning class (see above);
                                        # 'gain': percentiles of FSS U-Net − FSS CAPE × P; 'fss': of FSS U-Net
# 'intensity': (key, row label, percentile range of the domain's observed strokes among windows with lightning)
F10_CLASSES = [('weak', 'Weak', (10, 33)), ('regular', 'Regular', (33, 67)), ('extreme', 'Extreme', (95, 100))]
F10_RANDOM_SEED = 0                     # which random window per class (change it to see other examples)
F10_ACTIVE_PCT = 25                     # only the most active 25 % of the test windows are candidates
F10_PCTS = {'high': 90, 'median': 50, 'low': 10}   # percentiles of the score that the three rows stand for
F10_ROWS = {'high': '90th percentile', 'median': 'Median', 'low': '10th percentile'}
F10_DIFF_SEASONS = True                 # the three cases from three different seasons …
F10_PCT_TOL = 5                         # … if one lies within this many percentile points of the target
F10_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']   # as Figures 5–7
F10_CMAP = F1_CMAP                      # colour map of Figure 1 (rainbow)
F10_DENSITY = True                      # True: strokes km⁻² yr⁻¹ as Figure 1; False: strokes per cell per window
F10_HIST = False                        # True: the score of all candidate windows under the maps, cases marked
F10_ZOOM = False                        # True: each row zoomed to the cells with ≥ 1 stroke in any of its
                                        # three maps (+ F10_ZOOM_PAD cells), so the maps are larger
F10_ZOOM_PAD = 3                        # cells of margin around the lightning
F10_ZOOM_ASPECT = 1.6                   # width / height of every map (degrees), when zoomed
F10_ZOOM_MIN_LAT = 6.0                  # the smallest latitude span shown (degrees)
F10_PARTS = True                        # True: one figure per case, (a) weak, (b) regular, (c) extreme,
                                        # each with its three maps of the whole domain in one row

_SEASON = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM', 6: 'JJA', 7: 'JJA', 8: 'JJA',
           9: 'SON', 10: 'SON', 11: 'SON'}


def _pick(score, cand, season):
    """the windows closest to the target percentiles of the score, the median first; another season if possible"""
    vals = score[cand]
    prank = 100.0 * np.argsort(np.argsort(vals)) / max(len(vals) - 1, 1)     # percentile rank of each candidate
    picks, used = {}, set()
    for kind in ['median', 'high', 'low']:
        target = F10_PCTS[kind]
        ranked = [i for i in sorted(range(len(cand)), key=lambda i: abs(prank[i] - target))
                  if cand[i] not in {t for t, _ in picks.values()}]
        i = next((i for i in ranked if abs(prank[i] - target) <= F10_PCT_TOL
                  and not (F10_DIFF_SEASONS and season[cand[i]] in used)), None)
        if i is None:
            print(f"  F10: no window of another season near the {target}th percentile — season rule relaxed", flush=True)
            i = ranked[0]
        picks[kind] = (cand[i], prank[i])
        used.add(season[cand[i]])
    return picks, prank


def _serif():
    return next((f for f in F10_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')


def _units_txt(D):
    return (f"as stroke density in strokes km⁻² yr⁻¹ (the window's count as a yearly rate, as in Figure 1; white: "
            f"fewer than {THR:g} stroke per cell). " if F10_DENSITY else
            f"in strokes per cell per {D.agg} h (white: < {THR:g}). ")


def _zoom_box(mask, lats, lons):
    """index ranges (rows, cols) around the True cells of mask, + F10_ZOOM_PAD cells, widened to F10_ZOOM_ASPECT
    (never narrowed, so no cell of mask is cut off) and kept inside the domain"""
    ny, nx = mask.shape
    d = abs(float(np.diff(lats).mean()))
    if not mask.any():
        return (0, ny - 1), (0, nx - 1)
    ii, jj = np.where(mask)
    i0, i1 = max(ii.min() - F10_ZOOM_PAD, 0), min(ii.max() + F10_ZOOM_PAD, ny - 1)
    j0, j1 = max(jj.min() - F10_ZOOM_PAD, 0), min(jj.max() + F10_ZOOM_PAD, nx - 1)

    def grow(a0, a1, n, size):                      # widen [a0, a1] to `size` cells, centred, inside 0 … n − 1
        size = min(max(size, a1 - a0 + 1), n)
        extra = size - (a1 - a0 + 1)
        a0 = max(a0 - extra // 2, 0); a1 = a0 + size - 1
        if a1 > n - 1:
            a1 = n - 1; a0 = a1 - size + 1
        return a0, a1
    for _ in range(2):                              # the latitude span, then the longitude span to match
        i0, i1 = grow(i0, i1, ny, max(int(round(F10_ZOOM_MIN_LAT / d)) + 1, int(np.ceil((j1 - j0 + 1) / F10_ZOOM_ASPECT))))
        j0, j1 = grow(j0, j1, nx, int(round((i1 - i0 + 1) * F10_ZOOM_ASPECT)))
    return (i0, i1), (j0, j1)


def _cases_figure_zoom(D, c, idx, name, caption, row_labels=None, cmap=None, density=True):
    """as common._cases_figure (rows = windows, columns = WWLLN, U-Net, CAPE × P; white below THR strokes per
    cell), but every row is zoomed to where any of its three maps has lightning, the maps are larger, and the
    colour bar is under the maps. The FSS in the titles is that of the whole domain."""
    cols = [('WWLLN', c['obs'])] + [(n, c['M'][n]) for n in ['U-Net', 'CAPE × P'] if n in c['M']]
    lats, lons = c['lats'], c['lons']
    cm = plt.get_cmap(cmap or F10_CMAP).copy(); cm.set_bad('white'); cm.set_under('white')
    conv = c['to_density'] if density else (lambda m: m)
    shown = lambda arr, t: np.where(arr[t] >= THR, conv(arr[t]), np.nan)
    vals = np.concatenate([shown(c['obs'], t).ravel() for t in idx]); vals = vals[np.isfinite(vals)]
    if density:
        lo = 10.0 ** np.floor(np.log10(vals.min())) if len(vals) else 1.0
        hi = 10.0 ** np.ceil(np.log10(np.percentile(vals, 99))) if len(vals) else 10.0
        norm = mcolors.LogNorm(vmin=lo, vmax=max(hi, lo * 10)); label = 'strokes km$^{-2}$ yr$^{-1}$'
    else:
        norm = mcolors.LogNorm(vmin=THR, vmax=max(np.percentile(vals, 99) if len(vals) else 10, THR * 2))
        label = f'strokes per cell per {D.agg} h'
    fss = {n: fss_series(c['obs'], m) for n, m in cols[1:]}
    L0, GX, TT, TK, R0 = 0.62, 0.08, 0.22, 0.26, 0.04
    mw = (W2 - L0 - (len(cols) - 1) * GX - R0) / len(cols)
    boxes = []
    for t in idx:                                   # the extent of every row first: the row heights follow them
        mask = np.any([arr[t] >= THR for _, arr in cols], axis=0)
        (i0, i1), (j0, j1) = _zoom_box(mask, lats, lons) if F10_ZOOM else ((0, len(lats) - 1), (0, len(lons) - 1))
        la, lo_ = lats[i0:i1 + 1], lons[j0:j1 + 1]
        boxes.append([lo_.min() - 0.125, lo_.max() + 0.125, la.min() - 0.125, la.max() + 0.125])
    mhs = [mw * (e[3] - e[2]) / (e[1] - e[0]) for e in boxes]
    CB = 0.70                                       # space for the colour bar under the maps
    W, H = W2, sum(TT + m + TK for m in mhs) + CB
    fig = plt.figure(figsize=(W, H))
    kw = {'projection': PROJ} if PROJ is not None else {}
    im, y = None, 0.0
    for r, (t, ext, mh) in enumerate(zip(idx, boxes, mhs)):
        y += TT
        for j, (n, arr) in enumerate(cols):
            ax = fig.add_axes([(L0 + j * (mw + GX)) / W, 1 - (y + mh) / H, mw / W, mh / H], **kw)
            im = draw_map(ax, c, shown(arr, t), cm, norm, extent=ext, ticks=(True, j == 0))
            ax.tick_params(labelsize=7.5, length=2.5)
            lab = pd.Timestamp(c['times'][t]).strftime('%d %b %Y %H UTC') if j == 0 else f"FSS {fmt(fss[n][t])}"
            ax.set_title(f"({'abcdefghijklmnop'[r * len(cols) + j]}) {n}: {lab}", fontsize=8.5, loc='left', pad=3)
            if j == 0 and row_labels:
                ax.text(-0.27, 0.5, row_labels[r], transform=ax.transAxes, rotation=90, ha='center', va='center',
                        fontweight='bold', fontsize=9.5)
        y += mh + TK
    cax = fig.add_axes([(L0 + 0.5 * mw + GX) / W, 0.34 / H, (2 * mw) / W, 0.11 / H])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', extend='max')
    if density:
        cb.set_ticks([10.0 ** k for k in range(int(np.log10(norm.vmin)), int(np.log10(norm.vmax)) + 1)])
    cb.set_label(label, fontsize=8.5); cb.ax.tick_params(labelsize=7.5)
    NUMBERS.setdefault('F10', {})['zoom_extents_lon_lat'] = [[round(float(v), 3) for v in e] for e in boxes]
    save(fig, name, caption)


def _cases_parts(D, c, idx, labels, name, caption, cmap=None, density=True):
    """one figure per case ((a), (b), (c) …): WWLLN, the U-Net and CAPE × P in one row, maps of the whole domain,
    the colour bar on the right; one colour scale for all the parts, as common._cases_figure"""
    cols = [('WWLLN (observed)', c['obs'])] + [(n, c['M'][n]) for n in ['U-Net', 'CAPE × P'] if n in c['M']]
    lats, lons = c['lats'], c['lons']
    ext = [lons.min() - 0.125, lons.max() + 0.125, lats.min() - 0.125, lats.max() + 0.125]
    cm = plt.get_cmap(cmap or F10_CMAP).copy(); cm.set_bad('white'); cm.set_under('white')
    conv = c['to_density'] if density else (lambda m: m)
    shown = lambda arr, t: np.where(arr[t] >= THR, conv(arr[t]), np.nan)
    vals = np.concatenate([shown(c['obs'], t).ravel() for t in idx]); vals = vals[np.isfinite(vals)]
    if density:
        lo = 10.0 ** np.floor(np.log10(vals.min())) if len(vals) else 1.0
        hi = 10.0 ** np.ceil(np.log10(np.percentile(vals, 99))) if len(vals) else 10.0
        norm = mcolors.LogNorm(vmin=lo, vmax=max(hi, lo * 10)); label = 'strokes km$^{-2}$ yr$^{-1}$'
    else:
        norm = mcolors.LogNorm(vmin=THR, vmax=max(np.percentile(vals, 99) if len(vals) else 10, THR * 2))
        label = f'Strokes per cell per {D.agg} h'
    fss = {n: fss_series(c['obs'], m) for n, m in cols[1:]}
    L0, GX, CG, CW, CL, TOP, TT, TK = 0.45, 0.08, 0.08, 0.12, 0.62, 0.22, 0.24, 0.26
    mw = (W2 - L0 - (len(cols) - 1) * GX - CG - CW - CL) / len(cols)      # the maps in one row, colour bar right
    mh = mw * (ext[3] - ext[2]) / (ext[1] - ext[0])
    W, H = W2, TOP + TT + mh + TK
    kw = {'projection': PROJ} if PROJ is not None else {}
    for r, t in enumerate(idx):
        fig = plt.figure(figsize=(W, H))
        when = pd.Timestamp(c['times'][t]).strftime('%d %B %Y, %H UTC')
        fig.text(L0 / W, 1 - 0.04 / H, f"({'abcdefgh'[r]}) {labels[r]} window: {when}", fontsize=10.5,
                 fontweight='bold', ha='left', va='top')
        im, y = None, TOP + TT
        for j, (n, arr) in enumerate(cols):
            x = L0 + j * (mw + GX)
            ax = fig.add_axes([x / W, 1 - (y + mh) / H, mw / W, mh / H], **kw)
            im = draw_map(ax, c, shown(arr, t), cm, norm, extent=ext, ticks=(True, j == 0))
            ax.xaxis.set_major_locator(mticker.MultipleLocator(10)) if PROJ is None else None
            if PROJ is not None:
                ax.set_xticks([10, 20, 30], crs=PROJ)
            ax.tick_params(labelsize=7, length=2.5)
            ax.set_title(n if j == 0 else f"{n}: FSS {fmt(fss[n][t])}", fontsize=8.5, loc='left', pad=3)
        # the colour bar, vertical, right of the maps and as tall as them
        cax = fig.add_axes([(L0 + len(cols) * mw + (len(cols) - 1) * GX + CG) / W, 1 - (y + mh) / H, CW / W, mh / H])
        cb = fig.colorbar(im, cax=cax, extend='max')
        if density:
            cb.set_ticks([10.0 ** k for k in range(int(np.log10(norm.vmin)), int(np.log10(norm.vmax)) + 1)])
        cb.set_label(label, fontsize=7.5); cb.ax.tick_params(labelsize=7)
        save(fig, f"{name}_{'abcdefgh'[r]}", caption if r == 0 else f"Figure {name}, continued: part ({'abcdefgh'[r]}).")


def _ord(n):
    n = int(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _by_intensity(D, c, tot, fss, fss_cp):
    """one random window from each class of observed lightning activity, and the class means of the FSS"""
    obs = c['obs']
    has = np.where((tot > 0) & np.isfinite(fss))[0]
    land = (c['lsm'] >= LAND_LSM) if c['lsm'] is not None else None
    rng = np.random.default_rng(F10_RANDOM_SEED)
    idx, labels, num, cap = [], [], {'random_seed': F10_RANDOM_SEED, 'windows_with_lightning': int(len(has))}, []
    print(f"\n  F10: {len(has)} test windows with lightning; one random window per class (seed {F10_RANDOM_SEED})")
    for key, lab, (p0, p1) in F10_CLASSES:
        lo, hi = np.percentile(tot[has], [p0, p1])
        members = has[(tot[has] >= lo) & ((tot[has] <= hi) if p1 >= 100 else (tot[has] < hi))]
        if not len(members):
            raise Missing(f'test windows in the {lab.lower()} class')
        t = int(rng.choice(members))
        u = mean_ci(fss[members], c['blocks'][members])
        cp = mean_ci(fss_cp[members], c['blocks'][members]) if fss_cp is not None else (np.nan,) * 3
        better = float(100 * np.mean(fss_cp[members] > fss[members])) if fss_cp is not None else np.nan
        num[key] = {'percentiles': [p0, p1], 'strokes_range': [float(lo), float(hi)], 'n': int(len(members)),
                    'fss_unet_mean': [float(x) for x in u], 'fss_cape_p_mean': [float(x) for x in cp],
                    'pct_cape_p_better': better,
                    'case': {'window': pd.Timestamp(c['times'][t]).strftime('%Y-%m-%d %H UTC'),
                             'obs_strokes': float(tot[t]),
                             'land_share': float(obs[t][land].sum() / obs[t].sum()) if land is not None else None,
                             'fss_unet': float(fss[t]),
                             'fss_cape_p': float(fss_cp[t]) if fss_cp is not None else None}}
        v = num[key]
        rng_txt = f"≥ {lo:,.0f}" if p1 >= 100 else f"{lo:,.0f}–{hi:,.0f}"
        print(f"    {lab:<8} {_ord(p0)}–{_ord(p1)} pct, {rng_txt} strokes, {len(members)} windows: mean FSS U-Net {u[0]:.2f} "
              f"[{u[1]:.2f}, {u[2]:.2f}], CAPE × P {cp[0]:.2f} [{cp[1]:.2f}, {cp[2]:.2f}]; CAPE × P higher in "
              f"{better:.0f} %", flush=True)
        print(f"             case {v['case']['window']}: {tot[t]:,.0f} strokes"
              + (f", {100 * v['case']['land_share']:.0f} % over land" if land is not None else '')
              + f", FSS U-Net {fss[t]:.2f}" + (f", CAPE × P {fss_cp[t]:.2f}" if fss_cp is not None else ''), flush=True)
        idx.append(t); labels.append(lab)
        cap.append(f"{lab.lower()} ({'top ' + str(100 - p0) + ' %' if p1 >= 100 else f'{_ord(p0)}–{_ord(p1)} percentile'}, "
                   f"{rng_txt} strokes, {len(members)} windows; mean FSS {u[0]:.2f} for the U-Net and {cp[0]:.2f} for "
                   "CAPE × P)")
    NUMBERS['F10'] = num
    with plt.rc_context({'font.family': _serif(), 'mathtext.fontset': 'stix'}):
        (lambda *a, **k: _cases_parts(*a[:3], labels, *a[3:], cmap=k.get('cmap'), density=k.get('density', True))
         if F10_PARTS else _cases_figure_zoom)(D, c, np.array(idx), 'F10_case_studies',
                      "Case studies: one window drawn at random (fixed random seed) from each of three classes of "
                      f"lightning activity in the test year, defined by the number of WWLLN strokes observed in the "
                      f"domain among the {len(has)} test windows with lightning: " + '; '.join(cap) + ". The "
                      "selection does not use any model score. "
                      + ("(a) weak, (b) regular, (c) extreme: in each, maps of the whole domain of " if F10_PARTS
                         else "Columns: ") + "WWLLN observations, the U-Net and CAPE × P "
                      "(both calibrated, as scored), " + _units_txt(D) + "FSS (3 × 3 cells) in each panel title."
                      + (f" Each row is zoomed to the cells with at least {THR:g} stroke in any of its three maps, plus "
                         f"{F10_ZOOM_PAD} cells around them." if F10_ZOOM else ""),
                      row_labels=labels, cmap=F10_CMAP, density=F10_DENSITY)


def F10_cases(D):
    c = D.core()
    obs = c['obs']
    tot = obs.sum((1, 2))
    fss = fss_series(obs, c['M']['U-Net'])
    fss_cp = fss_series(obs, c['M']['CAPE × P']) if 'CAPE × P' in c['M'] else None
    if F10_SELECT == 'intensity':
        return _by_intensity(D, c, tot, fss, fss_cp)
    gain = F10_SELECT == 'gain'
    if gain and fss_cp is None:
        raise Missing('CAPE × P (needed for F10_SELECT = "gain")')
    score = fss - fss_cp if gain else fss
    ok = np.isfinite(score) & (tot > 0)
    if ok.sum() < 10:
        raise Missing('ten test windows with lightning')
    thr = float(np.percentile(tot[ok], 100 - F10_ACTIVE_PCT))
    cand = np.where(ok & (tot >= thr))[0]
    season = {t: _SEASON[pd.Timestamp(c['times'][t]).month] for t in cand}
    picks, prank = _pick(score, cand, season)
    kinds = ['high', 'median', 'low']
    idx = np.array([picks[k][0] for k in kinds])
    land = (c['lsm'] >= LAND_LSM) if c['lsm'] is not None else None
    land_share = lambda t: float(obs[t][land].sum() / obs[t].sum()) if land is not None else np.nan
    pct = {k: float(np.percentile(score[cand], F10_PCTS[k])) for k in kinds}
    what = 'FSS U-Net − FSS CAPE × P' if gain else 'FSS of the U-Net'
    num = {'select': what, 'candidates': int(len(cand)), 'active_threshold_strokes': thr, 'score_percentiles': pct}
    if fss_cp is not None:
        d = fss[cand] - fss_cp[cand]
        num['pct_windows_cape_p_better'] = float(100 * np.mean(d < 0))
        num['pct_windows_unet_better'] = float(100 * np.mean(d > 0))
    for k in kinds:
        t, r = picks[k]
        num[k] = {'window': pd.Timestamp(c['times'][t]).strftime('%Y-%m-%d %H UTC'), 'season': season[t],
                  'percentile_rank': float(r), 'score': float(score[t]), 'obs_strokes': float(tot[t]),
                  'land_share': land_share(t), 'fss_unet': float(fss[t]),
                  'fss_cape_p': float(fss_cp[t]) if fss_cp is not None else None}
    # the groups each case stands for: their seasons and how much of their lightning is over land
    groups = {'top 10 %': prank >= 90, 'middle 20 %': (prank >= 40) & (prank <= 60), 'bottom 10 %': prank <= 10}
    num['groups'] = {}
    for g, m in groups.items():
        ts = cand[m]
        num['groups'][g] = {'n': int(len(ts)), 'score_mean': float(score[ts].mean()),
                            'fss_unet_mean': float(fss[ts].mean()),
                            'fss_cape_p_mean': float(fss_cp[ts].mean()) if fss_cp is not None else None,
                            'season_pct': {s: float(100 * np.mean([season[t] == s for t in ts]))
                                           for s in ['DJF', 'MAM', 'JJA', 'SON']},
                            'land_share_mean': float(np.nanmean([land_share(t) for t in ts]))}
    NUMBERS['F10'] = num
    print(f"\n  F10: {len(cand)} candidate windows (≥ {thr:,.0f} strokes); {what}: 10th / 50th / 90th percentile "
          f"{pct['low']:+.2f} / {pct['median']:+.2f} / {pct['high']:+.2f}")
    if fss_cp is not None:
        print(f"    CAPE × P scores higher in {num['pct_windows_cape_p_better']:.0f} % of these windows, the U-Net in "
              f"{num['pct_windows_unet_better']:.0f} %")
    for k in kinds:
        v = num[k]
        print(f"    {F10_ROWS[k]:<16} {v['window']}  ({v['season']}, percentile {v['percentile_rank']:.0f})  "
              f"{v['obs_strokes']:,.0f} strokes, {100 * v['land_share']:.0f} % over land  FSS U-Net {v['fss_unet']:.2f}"
              + (f", CAPE × P {v['fss_cape_p']:.2f}" if fss_cp is not None else ''), flush=True)
    print("    groups:                 n  score  FSS U-Net  FSS CAPE×P   DJF   MAM   JJA   SON   lightning over land")
    for g, v in num['groups'].items():
        sp = v['season_pct']
        print(f"    {g:<20}{v['n']:>5}  {v['score_mean']:+.2f}     {v['fss_unet_mean']:.2f}       "
              + (f"{v['fss_cape_p_mean']:.2f}" if v['fss_cape_p_mean'] is not None else '  – ') + "     "
              + '  '.join(f"{sp[s]:>3.0f}%" for s in sp) + f"   {100 * v['land_share_mean']:.0f} %", flush=True)
    serif = next((f for f in F10_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    hist = None
    if F10_HIST:
        v = score[cand]
        if gain:
            lo, hi = min(np.floor(v.min() * 10) / 10, -0.1), max(np.ceil(v.max() * 10) / 10, 0.1)
            hist = {'bins': np.arange(lo, hi + 1e-9, 0.05), 'xlim': (lo, hi), 'zero': True,
                    'xlabel': f'FSS of the U-Net − FSS of CAPE × P in the {len(cand)} most active test windows '
                              '(> 0: the U-Net scores higher)'}
        else:
            hist = {'xlabel': f'FSS of the U-Net (3 × 3 cells) in the {len(cand)} most active test windows'}
        hist.update(values=v, marks=[(score[picks[k][0]], F10_ROWS[k]) for k in ['low', 'median', 'high']])
    if gain:
        rule = (f"the windows closest to the 90th percentile (top), the median (middle) and the 10th percentile "
                f"(bottom) of the difference between the FSS of the U-Net and that of CAPE × P"
                + (", each from a different season" if F10_DIFF_SEASONS else "") + ": half of these windows have a "
                "larger difference than the middle case, one in ten a larger one than the top case and one in ten a "
                f"smaller one than the bottom case. CAPE × P scores higher in {num['pct_windows_cape_p_better']:.0f} % "
                "of these windows. ")
    else:
        rule = (f"the windows closest to the 90th percentile (top), the median (middle) and the 10th percentile "
                f"(bottom) of the FSS of the U-Net" + (", each from a different season" if F10_DIFF_SEASONS else "")
                + ". ")
    with plt.rc_context({'font.family': serif, 'mathtext.fontset': 'stix'}):
        _cases_figure(D, c, idx, 'F10_case_studies',
                      f"Case studies chosen by how often they occur. Among the {F10_ACTIVE_PCT} % most active test "
                      f"windows ({len(cand)} windows with ≥ {thr:,.0f} observed strokes in the domain), " + rule
                      + ("Bottom: this score for all candidate windows, with the three cases marked. " if F10_HIST
                         else "")
                      + "Columns: WWLLN observations, the U-Net and CAPE × P (both calibrated, as scored), "
                      + (f"as stroke density in strokes km⁻² yr⁻¹ (the window's count as a yearly rate, as in "
                         f"Figure 1; white: fewer than {THR:g} stroke per cell). " if F10_DENSITY else
                         f"in strokes per cell per {D.agg} h (white: < {THR:g}). ")
                      + "FSS (3 × 3 cells) in each panel title.",
                      row_labels=[F10_ROWS[k] for k in kinds], cmap=F10_CMAP, density=F10_DENSITY, hist=hist)

ITEM, make = 'F10', F10_cases

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
