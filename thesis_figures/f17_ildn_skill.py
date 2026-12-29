"""
Figure 17: skill against the Israeli network (ILDN) through the test period and by lightning intensity —
Figure 7 (Figure 2 in the thesis) again, with ILDN as the truth, in the box around Israel (ILDN_BOX)

(a) FSS (3 × 3 cells, ≥ 1 stroke) of every 12-h window, as a running mean.
(b) Modified FSS (MFSS) per intensity bin: an event is a cell whose stroke density falls inside the bin, in both
    ILDN and the model; bars are the mean over windows, error bars 95 % block-bootstrap intervals.
Models: climatology and persistence (both from ILDN), CAPE × P, the U-Net (learned WWLLN), the U-Net trained on ILDN
only (same settings, from scratch) and the U-Net fine-tuned on ILDN (each if its run exists: ILDN_EXTRA_RUNS in
common.py). Windows: the test windows every model covers.
Calibration (F17_CALIBRATE = 'ildn'): ILDN detects a different share of the strokes than WWLLN, so the WWLLN-scaled
estimates are quantile-mapped to ILDN on the ILDN validation windows (F17_FIT_YEARS), as train_unet.py does for the
ILDN runs (whose own calibrated predictions are used).

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f17_ildn_skill --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f17_ildn_skill.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from thesis_figures.f07_skill_by_intensity import F7_BINS, F7_REF, _serif
import matplotlib.dates as mdates

# ── settings for this figure ────────────────────────────────────────────────────────────────
FT, SCR = 'U-Net, fine-tuned on ILDN', 'U-Net, trained on ILDN'
F17_MODELS = [('Climatology', '#8C8C8C'), ('Persistence', '#EE8636'), ('CAPE × P', '#3B76B0'),
              ('U-Net', '#519F3E'), (SCR, '#5E2B7E'), (FT, '#1B4D2A')]   # (model, colour), in this order;
                                                                             # left out if absent
F17_REFERENCE = None                   # ('WWLLN', '#000000') adds WWLLN itself, as a reference
F17_CALIBRATE = 'ildn'                 # 'ildn' (see above) or 'none' (expected strokes, as the models give them)
F17_FIT_YEARS = [2022, 2023]           # older ILDN runs only (ILDN_SPLIT = None): where the U-Net, CAPE × P and the
                                       # climatology are calibrated. With ILDN_SPLIT they are calibrated in
                                       # train_unet.py on its validation year, exactly like the ILDN runs
F17_MIN_FIT = 100                      # fewer windows than this to fit on → no calibration, with a warning
F17_CLIM_YEARS = 'train'               # ILDN climatology: 'train' = the training years of the ILDN runs, or a list
F17_SMOOTH_DAYS = 15                   # running mean of panel (a), in days
F17_MIN_SCORED = 1                     # (a): windows with a score needed in the 15 days to draw the line (in the
                                       # small box many windows have no lightning in ILDN or the model: no FSS)
F17_BINS = F7_BINS                     # strokes km⁻² yr⁻¹, as Figure 7
F17_SIZE = (W2, 6.0)
F17_REF = F7_REF                       # the dashed reference line of Figure 7 (a score of 0.5; None = none)


def _ildn_windows(D, years, blat, blon):
    """ILDN strokes per window in the box, complete windows of these years only: (times, array)"""
    files = {int(re.search(r'_(\d{4})\.nc$', f).group(1)): f
             for f in sorted(glob.glob(os.path.join(D.data_dir, ILDN_GLOB)))}
    parts = []
    for y in years:
        if y not in files:
            continue
        with xr.open_dataset(files[y]) as f:
            cnt = f['lightning_count'].astype('float32').load()
            av = f['data_available'].astype('float32').load()
        rs = f'{D.agg}h'
        w = (cnt.resample(time=rs).sum().where(av.resample(time=rs).sum() == D.agg)
             .reindex(lat=blat, lon=blon, method='nearest', tolerance=0.01).transpose('time', 'lat', 'lon'))
        ok = np.isfinite(w.values).all(axis=(1, 2))
        if ok.any():
            parts.append(w.isel(time=np.where(ok)[0]))
    if not parts:
        return pd.DatetimeIndex([]), np.zeros((0, len(blat), len(blon)), 'float32')
    w = xr.concat(parts, dim='time')
    return pd.DatetimeIndex(w.time.values), w.values.astype('float32')


def _ildn_train_years(r):
    """training years of the ILDN runs (from their predictions files)"""
    for a in r.get('run_attrs', {}).values():
        try:
            return [int(y) for y in json.loads(a.get('train_years', '[]'))]
        except Exception:
            pass
    return [2017, 2018, 2019, 2020]                          # the older ILDN runs


def _ildn_climatology(D, blat, blon, years):
    """mean ILDN strokes per window in every cell of the box, per calendar month, over these years"""
    t, w = _ildn_windows(D, years, blat, blon)
    if not len(t):
        return None, []
    allm = w.mean(0)
    return {m: (w[t.month == m].mean(0) if (t.month == m).any() else allm) for m in range(1, 13)}, sorted(set(t.year))


def ildn_estimates(D):
    """ILDN (obs) and every model on the ILDN test windows, calibrated as F17_CALIBRATE says — shared by
    Figure 17 and Table 6"""
    if 'ildn_est' in D._cache:
        return D._cache['ildn_est']
    c, r = D.core(), _ildn(D)
    times, I, F = r['times'], r['I'], r['fields']
    te = np.isin(times.year, ildn_test_years(c))
    sel = te & r['common']                                   # test windows every model covers
    if sel.sum() < 3:
        raise Missing(f'test windows with ILDN data in {ildn_test_years(c)}')
    ildn_train = _ildn_train_years(r)
    clim, clim_years = _ildn_climatology(D, r['blat'], r['blon'],
                                         ildn_train if F17_CLIM_YEARS == 'train' else F17_CLIM_YEARS)
    if clim is None:
        print(f"  F17: no ILDN data for the climatology — left out", flush=True)
    clim_te = None if clim is None else np.stack([clim[m] for m in times[sel].month]).astype('float32')
    base = r.get('base_cal', {})
    same = bool(F17_CALIBRATE == 'ildn' and ILDN_SPLIT and 'U-Net' in base)
    est = {}
    if same:        # the U-Net and CAPE × P as calibrated in train_unet.py on the validation year, like the ILDN runs
        fit_years, cal = [ILDN_SPLIT[0]], True
        est.update({n: base[n][sel] for n in ('U-Net', 'CAPE × P') if n in base})
        if clim is not None:
            tv, iv = _ildn_windows(D, fit_years, r['blat'], r['blon'])
            if len(tv) >= F17_MIN_FIT:
                est['Climatology'] = calibrate(np.stack([clim[m] for m in tv.month]), iv, clim_te).astype('float32')
            else:
                print(f"  F17: only {len(tv)} ILDN windows in {fit_years} — climatology not calibrated", flush=True)
                est['Climatology'] = clim_te
    else:
        if ILDN_SPLIT and F17_CALIBRATE == 'ildn':
            print(f"  F17: the ILDN runs {ildn_split_tag()} (with the calibrated baselines) were not found — "
                  f"falling back to calibrating on {F17_FIT_YEARS}", flush=True)
        fit = np.isin(times.year, F17_FIT_YEARS) & ~te       # ILDN validation windows
        fit_years = sorted(set(times[fit].year))
        cal = F17_CALIBRATE == 'ildn' and fit.sum() >= F17_MIN_FIT
        if F17_CALIBRATE == 'ildn' and not cal:
            print(f"  F17: WARNING — only {int(fit.sum())} ILDN windows in {F17_FIT_YEARS} with predictions "
                  f"(needs {F17_MIN_FIT}): no calibration", flush=True)
        raw = {n: F[n] for n in ('U-Net', 'CAPE × P') if n in F}
        if clim is not None:
            raw['Climatology'] = np.stack([clim[m] for m in times.month]).astype('float32')
        est.update({n: (calibrate(v[fit], I[fit], v[sel]) if cal else v[sel]).astype('float32')
                    for n, v in raw.items()})
    if F17_REFERENCE:
        est[F17_REFERENCE[0]] = F[F17_REFERENCE[0]][sel]   # as detected
    for n in ILDN_EXTRA_RUNS:                                # the ILDN runs, calibrated in train_unet.py
        if n in F:
            est[n] = (r['fields_cal'].get(n, F[n]) if cal else F[n])[sel]
    # persistence: ILDN of the previous window
    row = {t: k for k, t in enumerate(times)}
    step = pd.Timedelta(hours=D.agg)
    prev = np.full((int(sel.sum()),) + I.shape[1:], np.nan, 'float32')
    for j, t in enumerate(times[sel]):
        k = row.get(t - step)
        if k is not None:
            prev[j] = I[k]
    valid = {'Persistence': np.isfinite(prev).all(axis=(1, 2))}
    est['Persistence'] = np.nan_to_num(prev)
    obs, t = I[sel], times[sel]
    blocks = block_ids(t)
    yrs = lambda ys: ', '.join(map(str, ys))
    cal_txt = (f"All models are calibrated to ILDN by quantile mapping on the validation year {yrs(fit_years)}, the "
               "U-Nets and CAPE × P in training, exactly as the ILDN runs. " if same else
               f"The U-Net trained on WWLLN, CAPE × P and the climatology are calibrated to ILDN by quantile mapping "
               f"on {yrs(fit_years)}; the ILDN runs in the same way on their validation years. " if cal else
               "All models as expected strokes, without calibration. ")
    D._cache['ildn_est'] = dict(c=c, r=r, times=times, cal=cal, same=same, fit_years=fit_years, clim=clim,
                                clim_years=clim_years, ildn_train=ildn_train, cal_txt=cal_txt,
                                sel=sel, est=est, valid=valid, obs=obs, t=t, blocks=blocks)
    return D._cache['ildn_est']


def F17_ildn_skill(D):
    E = ildn_estimates(D)
    c, r, times, cal, clim, clim_years, sel, est, valid, obs, t, blocks = (
        E[k] for k in ('c', 'r', 'times', 'cal', 'clim', 'clim_years', 'sel', 'est', 'valid', 'obs', 't', 'blocks'))
    colours = dict(F17_MODELS + ([F17_REFERENCE] if F17_REFERENCE else []))
    order = [n for n, _ in F17_MODELS if n in est] + ([F17_REFERENCE[0]] if F17_REFERENCE else [])
    ii = np.where(np.isin(c['lats'], r['blat']))[0]; jj = np.where(np.isin(c['lons'], r['blon']))[0]
    area = c['area'][np.ix_(ii, jj)]
    conv = lambda m: m * (365.25 * 24 / D.agg) / area          # strokes per window → strokes km⁻² yr⁻¹
    num = lambda v: f"{v:,.0f}" if float(v).is_integer() else f"{v:g}"
    labels = [f"{num(lo)}–{num(hi)}" if np.isfinite(hi) else f"≥ {num(lo)}" for lo, hi in F17_BINS]
    res, series = {}, {}
    serif = _serif()
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.titlesize': 10,
          'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5}
    with plt.rc_context(rc):
        fig, (ax, bx) = plt.subplots(2, 1, figsize=F17_SIZE, gridspec_kw={'height_ratios': [1, 1.1], 'hspace': 0.75})
        # (a) FSS through the test period, running mean on a regular 12-h time axis (gaps stay empty)
        full = pd.date_range(t.min(), t.max(), freq=f'{D.agg}h')
        win = max(int(round(F17_SMOOTH_DAYS * 24 / D.agg)), 1)
        for n in order:
            s = fss_series(obs, est[n], valid=valid.get(n))
            series[n] = s
            sm = (pd.Series(s, index=t).reindex(full)
                  .rolling(win, min_periods=F17_MIN_SCORED, center=True).mean())
            sm[~full.isin(t)] = np.nan
            ax.plot(full, sm, color=colours[n], lw=1.2 if n in ('Climatology', 'Persistence') else 1.6, label=n)
            res[(n, 'mean FSS')] = [float(x) for x in mean_ci(s, blocks)]
        if F17_REF is not None:
            ax.axhline(F17_REF, color='0.35', ls='--', lw=0.9, zorder=1)
        ax.set_ylim(0, 1); ax.set_xlim(t.min(), t.max())
        ax.set_ylabel('Fractions Skill Score (FSS)'); ax.set_xlabel('Date')
        ax.set_title(f'(a) FSS of each {D.agg}-h window against ILDN, 3 × 3 cells ({F17_SMOOTH_DAYS}-day running mean)')
        span = (t.max() - t.min()).days
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2 if span > 200 else 1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax.get_xticklabels(), rotation=40, ha='right', rotation_mode='anchor')
        # (b) MFSS per intensity bin
        width = 0.8 / len(order)
        labelled = set()
        for k, n in enumerate(order):
            for j, (lo, hi) in enumerate(F17_BINS):
                s = fss_series(conv(obs), conv(est[n]), thr=lo, hi=hi if np.isfinite(hi) else None, valid=valid.get(n))
                mu, l, h = mean_ci(s, blocks)
                res[(n, f'bin {lo:g}–{hi:g}')] = [float(mu), float(l), float(h)]
                if not np.isfinite(mu):
                    continue
                bx.bar(j + (k - (len(order) - 1) / 2) * width, mu, width, color=colours[n], zorder=2,
                       label=None if n in labelled else n,
                       yerr=[[mu - l], [h - mu]] if np.isfinite(l) else None,
                       error_kw={'lw': 1.4, 'capsize': 3, 'capthick': 1.4, 'ecolor': 'black', 'zorder': 3})
                labelled.add(n)
        if F17_REF is not None:
            bx.axhline(F17_REF, color='0.35', ls='--', lw=0.9, zorder=2.5, label=f'Score = {F17_REF:g}')
        bx.set_xticks(range(len(F17_BINS))); bx.set_xticklabels(labels)
        bx.set_ylim(0, 1); bx.set_xlim(-0.6, len(F17_BINS) - 0.4)
        bx.yaxis.grid(True, ls='--', color='0.75', lw=0.8, zorder=0); bx.set_axisbelow(True)
        bx.set_ylabel('Modified Fractions Skill Score (MFSS)')
        bx.set_xlabel(f'ILDN lightning stroke density in a cell in one {D.agg}-h window, as a yearly rate '
                      '(strokes km$^{-2}$ yr$^{-1}$)')
        bx.set_title(f'(b) MFSS per lightning intensity bin against ILDN ({D.agg}-h windows)')
        h_, l_ = bx.get_legend_handles_labels()
        ax.legend(h_, l_, loc='lower center', bbox_to_anchor=(0.5, 1.15), ncol=len(l_) if len(l_) <= 5 else 4,
                  frameon=False,
                  handlelength=1.6, columnspacing=1.4, borderaxespad=0)
    # printed summary (for the text)
    per = r['period_common'] if 'common' in r['scores'] else r['period']
    print(f"\n  Figure 17 — against ILDN, {per}, {int(sel.sum())} windows"
          + (f"; calibrated to ILDN on {E['fit_years']}" if cal else
             "; not calibrated") + (f"; ILDN climatology from {clim_years}" if clim is not None else ''), flush=True)
    for n in order:
        m_, lo_, hi_ = res[(n, 'mean FSS')]
        bins = '  '.join(f"{res[(n, f'bin {lo:g}–{hi:g}')][0]:.2f}" for lo, hi in F17_BINS)
        print(f"    {n:28s} FSS {m_:.2f} [{lo_:.2f}, {hi_:.2f}]   MFSS per bin: {bins}", flush=True)
    for a_, b_, lab in ((FT, 'U-Net', 'fine-tuned − U-Net'), (SCR, 'U-Net', 'trained on ILDN − U-Net'),
                        (FT, SCR, 'fine-tuned − trained on ILDN')):
        if a_ in series and b_ in series:
            d = paired_ci(series[a_], series[b_], blocks)
            res[(lab, 'FSS')] = [float(x) for x in d]
            print(f"    {lab}: FSS {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]", flush=True)
    NUMBERS['F17'] = {'period': per, 'windows': int(sel.sum()), 'calibrated': bool(cal),
                      **{f'{a} | {b}': v for (a, b), v in res.items()}}
    lat_mid = float(np.mean(r['blat']))
    dens = (365.25 * 24 / D.agg) / ((6371.0 * np.deg2rad(0.25)) ** 2 * np.cos(np.deg2rad(lat_mid)))
    yrs = lambda ys: ', '.join(map(str, ys))
    base = {'Climatology': (f"climatology (the ILDN mean of the same calendar month in every cell, "
                            f"{yrs(clim_years)})" if clim_years else 'climatology'),
            'Persistence': 'persistence (ILDN lightning of the previous window)'}
    save(fig, 'F17_ildn_skill',
         f"Skill against the Israeli Lightning Detection Network (ILDN) in the box {ILDN_BOX[0]:g}–{ILDN_BOX[1]:g}°N, "
         f"{ILDN_BOX[2]:g}–{ILDN_BOX[3]:g}°E, {per} ({int(sel.sum())} windows of {D.agg} h). "
         f"(a) Fractions skill score (FSS; 3 × 3 cells, event ≥ {THR:g} stroke) of every window, as a "
         f"{F17_SMOOTH_DAYS}-day running mean. (b) Modified FSS (MFSS) per lightning-intensity bin, as in Figure 7; "
         f"bars are the mean over the windows and error bars 95 % intervals from resampling {BLOCK_DAYS}-day blocks. "
         f"One ILDN stroke per cell per {D.agg} h is about {dens:.1f} strokes km$^{{-2}}$ yr$^{{-1}}$ at "
         f"{lat_mid:.0f}°N. The U-Net learned WWLLN (2013–2020)"
         + (f"; the U-Net trained on ILDN has the same inputs and settings but learned only ILDN "
            f"({yrs(E['ildn_train'])})" if SCR in order else '')
         + ("; the fine-tuned U-Net started from the WWLLN U-Net and was trained further on ILDN"
            if FT in order else '') + ". "
         + E['cal_txt']
         + "Baselines: " + ' and '.join(base[n] for n in ('Climatology', 'Persistence') if n in order) + '.'
         + (f" Dashed line: a score of {F17_REF:g}." if F17_REF is not None else ''))

ITEM, make = 'F17', F17_ildn_skill

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
