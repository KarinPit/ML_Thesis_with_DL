"""
Appendix A8: FSS by month of the test year

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.a8_fss_by_month [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/a8_fss_by_month.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def A8_fss_by_month(D):
    """FSS of the calibrated U-Net per month of each test year, at 1 × 1, 3 × 3 and 5 × 5 cells."""
    c = D.core()
    t = pd.DatetimeIndex(c['times'])
    scales = [1, 3, 5]
    shades = {1: '#F6B98E', 3: '#E07B39', 5: '#A0420F'}               # light → dark: small → large window
    series = {s: fss_series(c['obs'], c['M']['U-Net'], w=s) for s in scales}
    # the monthly gap between the U-Net and CAPE × P (FSS 3 × 3), printed for the text of Section 5.1
    if 'CAPE × P' in c['M']:
        fu = fss_series(c['obs'], c['M']['U-Net'], valid=D.valid('U-Net', c))
        fc = fss_series(c['obs'], c['M']['CAPE × P'], valid=D.valid('CAPE × P', c))
        print("\n  A8: mean FSS (3 × 3 cells) per month: U-Net, CAPE × P and U-Net − CAPE × P [95 % interval]",
              flush=True)
        for y in c['te_years']:
            for m in range(1, 13):
                sel = (t.year == y) & (t.month == m)
                if not sel.any():
                    continue
                d = mean_ci(fu[sel] - fc[sel], c['blocks'][sel])
                NUMBERS.setdefault('A8_gap', {})[f'{y}-{m:02d}'] = {
                    'unet': float(np.nanmean(fu[sel])), 'cape_p': float(np.nanmean(fc[sel])),
                    'difference': [float(v) for v in d]}
                print(f"    {y}-{m:02d}   U-Net {np.nanmean(fu[sel]):.2f}   CAPE × P {np.nanmean(fc[sel]):.2f}   "
                      f"difference {d[0]:.2f} [{d[1]:.2f}, {d[2]:.2f}]", flush=True)
    train = D.train_months
    mlab = [pd.Timestamp(2000, m, 1).strftime('%b') for m in range(1, 13)]
    width = 0.27
    for y in c['te_years']:
        fig, ax = plt.subplots(figsize=(W2, 2.9))
        if sorted(train) != list(range(1, 13)):                          # mark the months the model trained on
            for m in train:
                ax.axvspan(m - 1.5, m - 0.5, color='0.93', lw=0, zorder=0)
        for k, s in enumerate(scales):
            mu, lo, hi = np.full(12, np.nan), np.full(12, np.nan), np.full(12, np.nan)
            for m in range(1, 13):
                sel = (t.year == y) & (t.month == m)
                if sel.any():
                    mu[m - 1], lo[m - 1], hi[m - 1] = mean_ci(series[s][sel], c['blocks'][sel])
            ok = np.isfinite(mu)
            x = np.arange(12) + (k - 1) * width
            err = np.nan_to_num(np.array([mu - lo, hi - mu])[:, ok], nan=0.0)
            ax.bar(x[ok], mu[ok], width * 0.95, color=shades[s], zorder=2, yerr=err,
                   error_kw={'lw': 0.6, 'capsize': 1.2, 'zorder': 3},
                   label=f'{s} × {s} cells ({s * 0.25:g}°)')
            NUMBERS.setdefault('A8', {}).setdefault(str(y), {})[f'{s}x{s}'] = {
                mlab[i]: (round(float(mu[i]), 3) if ok[i] else None) for i in range(12)}
        ax.set_xticks(range(12)); ax.set_xticklabels(mlab)
        ax.set_xlim(-0.6, 11.6); ax.set_ylim(0, 1)
        ax.set_ylabel('FSS (≥ 1 stroke per 12 h)')
        ax.set_title(f"U-Net FSS by month, {'validation year ' if C.VAL_MODE else ''}{y}  "
                     f"(trained on {months_label(train)})", fontsize=9)
        ax.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.12))
        save(fig, f'A8_fss_by_month_{y}',
             f"Fractions Skill Score of the calibrated U-Net for ≥ 1 stroke per {D.agg} h, by month of the test year "
             f"{y}, for neighbourhoods of 1 × 1, 3 × 3 and 5 × 5 cells (0.25°, 0.75°, 1.25°). Mean of the per-window "
             f"FSS; error bars: 95 % block-bootstrap intervals ({BLOCK_DAYS}-day blocks)."
             + ('' if sorted(train) == list(range(1, 13)) else
                f" Grey: the months the model was trained on ({months_label(train)})."))

ITEM, make = 'A8', A8_fss_by_month

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
