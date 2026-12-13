"""
Table 3: scores on the test year

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.t3_scores [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/t3_scores.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def T3_scores(D):
    c = D.core()
    rows = []
    names = [n for n in ['U-Net', 'U-Net (raw)', 'Per-cell model', 'CAPE × P', 'Climatology', 'Persistence'] if n in c['M']]
    s_unet = fss_series(c['obs'], c['M']['U-Net'])
    for n in names:
        v = D.valid(n, c)
        s3 = fss_series(c['obs'], c['M'][n], valid=v)
        m3, lo, hi = mean_ci(s3, c['blocks'])
        dif = '–' if n == 'U-Net' else fmt_ci(*paired_ci(s_unet, s3, c['blocks']), nd=3)
        cat = categorical(c['obs'], c['M'][n], valid=v)
        o = c['obs'] if v is None else c['obs'][v]
        pm = c['M'][n] if v is None else c['M'][n][v]
        rows.append([n, fmt(np.nanmean(fss_series(c['obs'], c['M'][n], w=1, valid=v))), fmt_ci(m3, lo, hi),
                     fmt(np.nanmean(fss_series(c['obs'], c['M'][n], w=5, valid=v))), dif, fmt(cat['CSI']),
                     fmt(cat['POD']), fmt(cat['SR']), fmt(cat['F1']), fmt(cat['freq_bias']), fmt(pm.mean() / max(o.mean(), 1e-12))])
        NUMBERS.setdefault('T3', {})[n] = {'fss3': [m3, lo, hi], **cat, 'mean_ratio': float(pm.mean() / max(o.mean(), 1e-12))}
    df = pd.DataFrame(rows, columns=['Model', 'FSS 1×1', 'FSS 3×3 [95% CI]', 'FSS 5×5', 'U-Net gain (FSS 3×3) [95% CI]',
                                     'CSI', 'POD', 'Success ratio', 'F1', 'Frequency bias', 'Mean ratio'])
    write_table('T3_scores', df,
                f"Scores on the test years {', '.join(map(str, c['te_years']))} for ≥ 1 stroke per {D.agg} h. "
                "Baselines are calibrated with the same quantile mapping as the U-Net; persistence uses the observed "
                f"lightning of the previous window. Event rate observed: {(c['obs'] >= THR).mean():.3f}. "
                "U-Net gain: FSS of the U-Net minus FSS of the model, computed window by window (paired), with its "
                "95 % block-bootstrap interval. Mean ratio: mean predicted / mean observed strokes.",
                col_format='l' + 'c' * 10)

ITEM, make = 'T3', T3_scores

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
