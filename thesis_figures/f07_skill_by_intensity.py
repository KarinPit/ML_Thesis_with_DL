"""
Figure 7: skill through the test year and for weak and strong lightning (in the manner of Jones et al., 2026, Fig. 5)

(a) FSS (3 × 3 cells, ≥ 1 stroke) of every test window, as a running mean through the year.
(b) Modified FSS (MFSS) per lightning-intensity bin: an event is a cell whose count falls inside the bin, in both
    the observations and the model; bars are the mean over windows, error bars 95 % block-bootstrap intervals.
Colours and font follow Jones et al.: CAPE × P (their R14 parameterization) blue, the U-Net green; Times New Roman.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f07_skill_by_intensity [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f07_skill_by_intensity.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from matplotlib import font_manager
import matplotlib.dates as mdates

# ── settings for this figure ────────────────────────────────────────────────────────────────
F7_MODELS = [('CAPE × P', '#3B76B0'), ('U-Net', '#519F3E')]   # (model, colour): Jones et al.'s blue and green
# more runs, shown in Jones et al.'s orange between the two, e.g. the U-Net with our first 8 inputs:
#   F7_EXTRA = {'U-Net, 8 inputs': 'unet_12h_poisson_ALL_predictions.nc'}   (file in the data folder)
F7_EXTRA = {}
F7_EXTRA_COLOURS = ['#8C613C', '#DC7EC0', '#B07AA1']
# baselines, in both panels, before the models; [] = none:
#   climatology = the training-year mean of the same calendar month in every cell (calibrated like the U-Net)
#   persistence = the observed lightning of the previous window
F7_BASELINES = [('Climatology', '#8C8C8C'), ('Persistence', '#EE8636')]
F7_SMOOTH_DAYS = 15                       # running mean of panel (a), in days
# intensity bins, one order of magnitude each as in Jones et al.:
#   'density': stroke density in strokes km⁻² yr⁻¹ (their units; 1 stroke per cell per 12 h ≈ 1.1–1.3)
#   'count':   strokes per cell per window
F7_UNITS = 'density'
F7_BINS = [(1, 10), (10, 100), (100, 1000), (1000, np.inf)]   # in F7_UNITS; bins without events are left empty
F7_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']   # first one found
F7_SIZE = (W2, 6.0)
F7_REF = 0.5                              # a dashed reference line at this score in both panels (None = none)


def _serif():
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in F7_FONTS if f in have), 'STIXGeneral')


def _extra_runs(D, c):
    """predictions of other runs on the same test windows (calibrated counts), for F7_EXTRA"""
    out_ = {}
    for name, fname in F7_EXTRA.items():
        path = D.path(fname)
        if not os.path.exists(path):
            print(f"  F7: {fname} not found — '{name}' left out", flush=True); continue
        f = xr.open_dataset(path)
        missing = np.setdiff1d(c['times'], f.time.values)
        if len(missing) or 'pred_count' not in f:
            print(f"  F7: {fname} does not cover the same test windows — '{name}' left out", flush=True); continue
        out_[name] = np.nan_to_num(f['pred_count'].sel(time=c['times']).values.astype('float32'))
    return out_


def F7_intensity(D):
    c = D.core()
    preds = {n: c['M'][n] for n, _ in F7_MODELS if n in c['M']}
    colours = dict(F7_MODELS)
    extra = _extra_runs(D, c)
    for k, (n, p) in enumerate(extra.items()):
        colours[n] = F7_EXTRA_COLOURS[k % len(F7_EXTRA_COLOURS)]
    order = [n for n, _ in F7_MODELS[:1] if n in preds] + list(extra) + [n for n, _ in F7_MODELS[1:] if n in preds]
    preds.update(extra)
    base = [n for n, _ in F7_BASELINES if n in c['M']]
    colours.update(dict(F7_BASELINES))
    preds.update({n: c['M'][n] for n in base})
    order_b = base + order                                  # baselines first, then the models
    t = pd.DatetimeIndex(c['times'])
    agg = D.agg
    num = lambda v: f"{v:,.0f}" if float(v).is_integer() else f"{v:g}"      # plain numbers: 1, 10, 100, 1,000
    labels = [f"{num(lo)}–{num(hi)}" if np.isfinite(hi) else f"≥ {num(lo)}" for lo, hi in F7_BINS]
    conv = c['to_density'] if F7_UNITS == 'density' else (lambda m: m)   # strokes per window → km⁻² yr⁻¹
    obs_b = conv(c['obs'])
    res = {}
    serif = _serif()
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.titlesize': 10,
          'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
          'axes.spines.top': True, 'axes.spines.right': True, 'legend.frameon': True}
    with plt.rc_context(rc):
        fig, (ax, bx) = plt.subplots(2, 1, figsize=F7_SIZE, gridspec_kw={'height_ratios': [1, 1.1], 'hspace': 0.75})
        # (a) FSS through the test year, running mean
        win = max(int(round(F7_SMOOTH_DAYS * 24 / agg)), 1)
        for n in order_b:
            s = pd.Series(fss_series(c['obs'], preds[n], valid=D.valid(n, c)), index=t)
            sm = s.rolling(win, min_periods=max(win // 2, 1), center=True).mean()
            ax.plot(t, sm, color=colours[n], lw=1.2 if n in base else 1.6, label=n)
            res[(n, 'mean FSS')] = float(np.nanmean(s))
        if F7_REF is not None:
            ax.axhline(F7_REF, color='0.35', ls='--', lw=0.9, zorder=1)
        ax.set_ylim(0, 1); ax.set_xlim(t.min(), t.max())
        ax.set_ylabel('Fractions Skill Score (FSS)'); ax.set_xlabel('Date')
        ax.set_title(f'(a) FSS of each {agg}-h window, 3 × 3 cells ({F7_SMOOTH_DAYS}-day running mean)')
        span = (t.max() - t.min()).days
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2 if span > 200 else 1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax.get_xticklabels(), rotation=40, ha='right', rotation_mode='anchor')
        # (b) MFSS per intensity bin
        width = 0.8 / len(order_b)
        labelled = set()                                    # one legend entry per model
        for k, n in enumerate(order_b):
            for j, (lo, hi) in enumerate(F7_BINS):
                s = fss_series(obs_b, conv(preds[n]), thr=lo, hi=hi if np.isfinite(hi) else None, valid=D.valid(n, c))
                mu, l, h = mean_ci(s, c['blocks'])
                res[(n, f'bin {lo:g}–{hi:g}')] = (mu, l, h)          # plain text in thesis_numbers.json
                if not np.isfinite(mu):
                    continue
                bx.bar(j + (k - (len(order_b) - 1) / 2) * width, mu, width, color=colours[n], zorder=2,
                       label=None if n in labelled else n,
                       yerr=[[mu - l], [h - mu]] if np.isfinite(l) else None,
                       error_kw={'lw': 1.4, 'capsize': 4, 'capthick': 1.4, 'ecolor': 'black', 'zorder': 3})
                labelled.add(n)
        bx.set_xticks(range(len(F7_BINS))); bx.set_xticklabels(labels)
        # (short labels: no need to tilt them)
        if F7_REF is not None:
            bx.axhline(F7_REF, color='0.35', ls='--', lw=0.9, zorder=2.5, label=f'Score = {F7_REF:g}')
        bx.set_ylim(0, 1); bx.set_xlim(-0.6, len(F7_BINS) - 0.4)
        bx.yaxis.grid(True, ls='--', color='0.75', lw=0.8, zorder=0); bx.set_axisbelow(True)
        bx.set_ylabel('Modified Fractions Skill Score (MFSS)')
        bx.set_xlabel(f'Lightning stroke density in a cell in one {agg}-h window, as a yearly rate '
                      '(strokes km$^{-2}$ yr$^{-1}$)' if F7_UNITS == 'density'
                      else f'Lightning intensity bin (strokes per cell per {agg} h)')
        bx.set_title(f'(b) MFSS per lightning intensity bin ({agg}-h windows)')
        h, l = bx.get_legend_handles_labels()                # one legend for both panels, above them
        ax.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, 1.15), ncol=len(l), frameon=False,
                  handlelength=1.6, columnspacing=1.8, borderaxespad=0)
    # strokes per cell per window → strokes km⁻² yr⁻¹ at the middle of the domain (for the caption)
    lat_mid = float(np.mean(c['lats']))
    cell_km2 = (6371.0 * np.deg2rad(0.25)) ** 2 * np.cos(np.deg2rad(lat_mid))
    dens = (365.25 * 24 / agg) / cell_km2
    NUMBERS['F7'] = {f'{a} | {b}': ([float(x) for x in v] if isinstance(v, tuple) else v) for (a, b), v in res.items()}
    te = c['te_years']
    save(fig, 'F07_skill_by_intensity',
         f"(a) Fractions skill score (FSS; 3 × 3 cells, event ≥ {THR:g} stroke) of every {agg}-h window of the test "
         f"year{'s' if len(te) > 1 else ''} {', '.join(map(str, te))}, as a {F7_SMOOTH_DAYS}-day running mean. "
         f"(b) Modified FSS (MFSS) per lightning-intensity bin: an event is a cell whose stroke count falls inside "
         f"the bin, in both the observations and the model (as in Jones et al., 2026); bins are one order of "
         f"magnitude wide{', in stroke density' if F7_UNITS == 'density' else ''}; bars are the mean over the "
         f"windows and error bars 95 % intervals from resampling {BLOCK_DAYS}-day blocks. One stroke per cell per "
         f"{agg} h is about {dens:.1f} strokes km$^{{-2}}$ yr$^{{-1}}$ at {lat_mid:.0f}°N. CAPE × P is the R14 "
         "parameterization of Romps et al. (2014), calibrated like the U-Net."
         + (f" Dashed line: a score of {F7_REF:g}." if F7_REF is not None else "")
         + (" Baselines: " + ' and '.join({'Climatology': "climatology (the training-year mean of the same "
            "calendar month in every cell, calibrated like the U-Net)", 'Persistence': "persistence (the observed "
            "lightning of the previous window)"}.get(n, n) for n in base) + "." if base else ""))

ITEM, make = 'F7', F7_intensity

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
