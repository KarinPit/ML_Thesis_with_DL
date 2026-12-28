"""
Figure 21: the U-Net alone, scored with neighbourhoods of 1 × 1, 3 × 3 and 5 × 5 cells (the layout of Figure 7)

(a) FSS (event ≥ 1 stroke) of every test window at the three window sizes, as a running mean through the year.
(b) Modified FSS (MFSS) per lightning-intensity bin at the three window sizes; bars are the mean over windows,
    error bars 95 % block-bootstrap intervals.
At 1 × 1 cells the FSS of a window is its F1 score (no tolerance for a storm one cell off); larger windows forgive
small displacements. Figure 22 is the same against ILDN.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f21_unet_scales --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f21_unet_scales.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from thesis_figures.f07_skill_by_intensity import F7_BINS, F7_SMOOTH_DAYS, F7_UNITS, F7_SIZE, F7_REF, _serif
import matplotlib.dates as mdates

# ── settings for this figure ────────────────────────────────────────────────────────────────
F21_MODEL = 'U-Net'                                       # the calibrated U-Net, as scored in Table 6
F21_SCALES = [(1, '#A9D18E'), (3, '#519F3E'), (5, '#1F5C14')]   # (window in cells, colour): light → dark green;
                                                          # 3 × 3 has the U-Net green of the other figures


def scale_label(s):
    return f'{s} × {s} cells ({s * 0.25:g}°)'


def bin_labels(bins):
    num = lambda v: f"{v:,.0f}" if float(v).is_integer() else f"{v:g}"
    return [f"{num(lo)}–{num(hi)}" if np.isfinite(hi) else f"≥ {num(lo)}" for lo, hi in bins]


def draw_scales(curves, bars, bins, titles, xlabel_b, size=F7_SIZE, ref=F7_REF):
    """the two panels of Figure 7 for one model at several window sizes.
    curves: window → (time, running-mean FSS); bars: window → [(mean, low, high)] per bin; titles: (a), (b)"""
    rc = {'font.family': _serif(), 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.titlesize': 10,
          'axes.labelsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8.5,
          'axes.spines.top': True, 'axes.spines.right': True, 'legend.frameon': True}
    with plt.rc_context(rc):
        fig, (ax, bx) = plt.subplots(2, 1, figsize=size, gridspec_kw={'height_ratios': [1, 1.1], 'hspace': 0.75})
        # (a) FSS through the year, running mean
        if ref is not None:
            ax.axhline(ref, color='0.35', ls='--', lw=0.9, zorder=1)
        for s, col in F21_SCALES:
            x, y = curves[s]
            ax.plot(x, y, color=col, lw=1.6, label=scale_label(s), zorder=2)
        x = curves[F21_SCALES[0][0]][0]
        ax.set_ylim(0, 1); ax.set_xlim(x.min(), x.max())
        ax.set_ylabel('Fractions Skill Score (FSS)'); ax.set_xlabel('Date')
        ax.set_title(titles[0])
        span = (x.max() - x.min()).days
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2 if span > 200 else 1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax.get_xticklabels(), rotation=40, ha='right', rotation_mode='anchor')
        # (b) MFSS per intensity bin
        width = 0.8 / len(F21_SCALES)
        for k, (s, col) in enumerate(F21_SCALES):
            first = True
            for j, (mu, l, h) in enumerate(bars[s]):
                if not np.isfinite(mu):
                    continue
                bx.bar(j + (k - (len(F21_SCALES) - 1) / 2) * width, mu, width, color=col, zorder=2,
                       label=scale_label(s) if first else None,
                       yerr=[[mu - l], [h - mu]] if np.isfinite(l) else None,
                       error_kw={'lw': 1.4, 'capsize': 4, 'capthick': 1.4, 'ecolor': 'black', 'zorder': 3})
                first = False
        if ref is not None:
            bx.axhline(ref, color='0.35', ls='--', lw=0.9, zorder=2.5, label=f'Score = {ref:g}')
        bx.set_xticks(range(len(bins))); bx.set_xticklabels(bin_labels(bins))
        bx.set_ylim(0, 1); bx.set_xlim(-0.6, len(bins) - 0.4)
        bx.yaxis.grid(True, ls='--', color='0.75', lw=0.8, zorder=0); bx.set_axisbelow(True)
        bx.set_ylabel('Modified Fractions Skill Score (MFSS)')
        bx.set_xlabel(xlabel_b)
        bx.set_title(titles[1])
        h, l = bx.get_legend_handles_labels()             # one legend for both panels, above them
        ax.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, 1.15), ncol=len(l), frameon=False,
                  handlelength=1.6, columnspacing=1.8, borderaxespad=0)
    return fig


def print_scales(head, res, bins):
    print(f"\n  {head}", flush=True)
    for s, _ in F21_SCALES:
        m, lo, hi = res[(s, 'mean FSS')]
        b = '  '.join(f"{res[(s, f'bin {a:g}–{z:g}')][0]:.2f}" for a, z in bins)
        print(f"    {s} × {s} cells   FSS {m:.2f} [{lo:.2f}, {hi:.2f}]   MFSS per bin: {b}", flush=True)


def F21_unet_scales(D):
    c = D.core()
    pred, valid = c['M'][F21_MODEL], D.valid(F21_MODEL, c)
    t = pd.DatetimeIndex(c['times'])
    win = max(int(round(F7_SMOOTH_DAYS * 24 / D.agg)), 1)
    conv = c['to_density'] if F7_UNITS == 'density' else (lambda m: m)
    curves, bars, res = {}, {}, {}
    for s, _ in F21_SCALES:
        ser = fss_series(c['obs'], pred, w=s, valid=valid)
        sm = pd.Series(ser, index=t).rolling(win, min_periods=max(win // 2, 1), center=True).mean()
        curves[s] = (t, sm.values)
        res[(s, 'mean FSS')] = [float(x) for x in mean_ci(ser, c['blocks'])]
        bars[s] = []
        for lo, hi in F7_BINS:
            v = mean_ci(fss_series(conv(c['obs']), conv(pred), thr=lo, hi=hi if np.isfinite(hi) else None, w=s,
                                   valid=valid), c['blocks'])
            bars[s].append(v)
            res[(s, f'bin {lo:g}–{hi:g}')] = [float(x) for x in v]
    te = c['te_years']
    yrs = ', '.join(map(str, te))
    fig = draw_scales(curves, bars, F7_BINS,
                      (f'(a) FSS of each {D.agg}-h window ({F7_SMOOTH_DAYS}-day running mean)',
                       f'(b) MFSS per lightning intensity bin ({D.agg}-h windows)'),
                      f'Lightning stroke density in a cell in one {D.agg}-h window, as a yearly rate '
                      '(strokes km$^{-2}$ yr$^{-1}$)')
    print_scales(f"Figure 21 — the U-Net against WWLLN, {yrs}, at three window sizes", res, F7_BINS)
    NUMBERS['F21'] = {f'{s}x{s} | {b}': v for (s, b), v in res.items()}
    save(fig, 'F21_unet_scales',
         f"Skill of the U-Net against WWLLN in the test year{'s' if len(te) > 1 else ''} {yrs} for neighbourhoods "
         "of 1 × 1, 3 × 3 and 5 × 5 cells (0.25°, 0.75° and 1.25°). (a) Fractions skill score (FSS; event ≥ "
         f"{THR:g} stroke) of every {D.agg}-h window, as a {F7_SMOOTH_DAYS}-day running mean. (b) Modified FSS "
         "(MFSS) per lightning-intensity bin; bars are the mean over the windows and error bars 95 % intervals from "
         f"resampling {BLOCK_DAYS}-day blocks."
         + (f" Dashed line: a score of {F7_REF:g}." if F7_REF is not None else "")
         + " At 1 × 1 cells the FSS of a window equals its F1 score.")

ITEM, make = 'F21', F21_unet_scales

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
