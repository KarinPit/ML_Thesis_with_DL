"""
Figure 22: Figure 21 against the Israeli network (ILDN) — one U-Net in the box around Israel, scored with
neighbourhoods of 1 × 1, 3 × 3 and 5 × 5 cells (the layout of Figure 17)

(a) FSS (event ≥ 1 ILDN stroke) of every ILDN test window at the three window sizes, as a running mean.
(b) MFSS per ILDN intensity bin at the three window sizes; error bars 95 % block-bootstrap intervals.
The model is calibrated to ILDN as in Figure 17 and Table 6.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f22_ildn_unet_scales --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f22_ildn_unet_scales.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from thesis_figures.f17_ildn_skill import ildn_estimates, F17_BINS, F17_SMOOTH_DAYS, F17_MIN_SCORED, F17_SIZE
from thesis_figures.f21_unet_scales import draw_scales, print_scales, F21_SCALES

# ── settings for this figure ────────────────────────────────────────────────────────────────
F22_MODEL = 'U-Net'           # the U-Net trained on WWLLN; or 'U-Net, fine-tuned on ILDN', 'U-Net, trained on ILDN'
F22_NAMES = {'U-Net': 'the U-Net trained on WWLLN', 'U-Net, fine-tuned on ILDN': 'the U-Net fine-tuned on ILDN',
             'U-Net, trained on ILDN': 'the U-Net trained on ILDN'}


def F22_ildn_unet_scales(D):
    E = ildn_estimates(D)
    c, r, obs, t, est, valid, blocks = (E[k] for k in ('c', 'r', 'obs', 't', 'est', 'valid', 'blocks'))
    if F22_MODEL not in est:
        raise Missing(f'{F22_MODEL} against ILDN')
    pred, v = est[F22_MODEL], valid.get(F22_MODEL)
    ii = np.where(np.isin(c['lats'], r['blat']))[0]; jj = np.where(np.isin(c['lons'], r['blon']))[0]
    area = c['area'][np.ix_(ii, jj)]
    conv = lambda m: m * (365.25 * 24 / D.agg) / area          # strokes per window → strokes km⁻² yr⁻¹
    full = pd.date_range(t.min(), t.max(), freq=f'{D.agg}h')   # a regular time axis: gaps stay empty
    win = max(int(round(F17_SMOOTH_DAYS * 24 / D.agg)), 1)
    curves, bars, res = {}, {}, {}
    for s, _ in F21_SCALES:
        ser = fss_series(obs, pred, w=s, valid=v)
        sm = pd.Series(ser, index=t).reindex(full).rolling(win, min_periods=F17_MIN_SCORED, center=True).mean()
        sm[~full.isin(t)] = np.nan
        curves[s] = (full, sm.values)
        res[(s, 'mean FSS')] = [float(x) for x in mean_ci(ser, blocks)]
        bars[s] = []
        for lo, hi in F17_BINS:
            m = mean_ci(fss_series(conv(obs), conv(pred), thr=lo, hi=hi if np.isfinite(hi) else None, w=s,
                                   valid=v), blocks)
            bars[s].append(m)
            res[(s, f'bin {lo:g}–{hi:g}')] = [float(x) for x in m]
    per = r['period_common'] if 'common' in r['scores'] else r['period']
    per = '; '.join(p for p in per.split('; ') if int(p[-4:]) in ildn_test_years(c))
    fig = draw_scales(curves, bars, F17_BINS,
                      (f'(a) FSS of each {D.agg}-h window against ILDN ({F17_SMOOTH_DAYS}-day running mean)',
                       f'(b) MFSS per lightning intensity bin against ILDN ({D.agg}-h windows)'),
                      f'ILDN lightning stroke density in a cell in one {D.agg}-h window, as a yearly rate '
                      '(strokes km$^{-2}$ yr$^{-1}$)', size=F17_SIZE)
    name = F22_NAMES.get(F22_MODEL, F22_MODEL)
    print_scales(f"Figure 22 — {name} against ILDN, {per}, {len(t)} windows, at three window sizes", res, F17_BINS)
    NUMBERS['F22'] = {'model': F22_MODEL, **{f'{s}x{s} | {b}': x for (s, b), x in res.items()}}
    save(fig, 'F22_ildn_unet_scales',
         f"Skill of {name} against the Israeli Lightning Detection Network (ILDN) in the box {ILDN_BOX[0]:g}–"
         f"{ILDN_BOX[1]:g}°N, {ILDN_BOX[2]:g}–{ILDN_BOX[3]:g}°E, {per} ({len(t)} windows of {D.agg} h), for "
         "neighbourhoods of 1 × 1, 3 × 3 and 5 × 5 cells (0.25°, 0.75° and 1.25°). (a) Fractions skill score (FSS; "
         f"event ≥ {THR:g} stroke) of every window, as a {F17_SMOOTH_DAYS}-day running mean. (b) Modified FSS (MFSS) "
         "per lightning-intensity bin; bars are the mean over the windows and error bars 95 % intervals from "
         f"resampling {BLOCK_DAYS}-day blocks. Dashed line: a score of 0.5. The model is calibrated to ILDN as in "
         "Table 8.")

ITEM, make = 'F22', F22_ildn_unet_scales

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
