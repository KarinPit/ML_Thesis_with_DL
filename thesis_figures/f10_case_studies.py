"""
Figure 10: case studies of the most active test windows

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f10_case_studies [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f10_case_studies.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def F10_cases(D):
    c = D.core()
    tot = c['obs'].sum((1, 2))
    idx = np.argsort(tot)[::-1][:N_CASES]
    idx = idx[tot[idx] > 0]
    NUMBERS['F10'] = {pd.Timestamp(c['times'][t]).strftime('%Y-%m-%d %H'): {
        'obs_strokes': float(tot[t]), 'fss_unet': float(fss_series(c['obs'][t:t + 1], c['M']['U-Net'][t:t + 1])[0])}
        for t in idx}
    _cases_figure(D, c, idx, 'F10_case_studies',
                  f"Case studies: the {len(idx)} test windows with the most observed strokes. Columns: WWLLN, U-Net and "
                  f"calibrated CAPE × P, in strokes per cell per {D.agg} h (white: < {THR:g}). FSS (3 × 3 cells) in "
                  "each panel title.")

ITEM, make = 'F10', F10_cases

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
