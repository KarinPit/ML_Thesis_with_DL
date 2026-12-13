"""
Table 5: scores against ILDN

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.t5_ildn_scores [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/t5_ildn_scores.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def T5_ildn(D):
    r = _ildn(D)
    labels = {'spearman_box_total': 'Spearman r of box totals (when)',
              'auc_active_window': 'AUC, active window (≥ 1 ILDN stroke)',
              'fss_freq_matched': 'FSS 3×3, frequency-matched (where)', 'fss_ge1': 'FSS 3×3, ≥ 1 stroke in both',
              'map_spearman': 'Spearman r of mean maps', 'ratio_to_ildn': 'Total / ILDN total'}
    order = [k for k in ['U-Net', 'CAPE × P', 'Climatology', 'WWLLN'] if k in r['fields']]
    s = r['scores']['all']
    rows = [[lab] + [fmt(s[k][key]) for k in order] for key, lab in labels.items()]
    write_table('T5_ildn_scores', pd.DataFrame(rows, columns=['Score against ILDN'] + order),
                f"Scores against ILDN in the box {ILDN_BOX[0]}–{ILDN_BOX[1]}°N, {ILDN_BOX[2]}–{ILDN_BOX[3]}°E, "
                f"{r['period']} ({s['_ildn']['strokes_in_box']:,} ILDN strokes). WWLLN is "
                "the reference: the model was trained to reproduce it. U-Net: expected strokes (Poisson rate before "
                "calibration).", col_format='l' + 'c' * len(order))

ITEM, make = 'T5', T5_ildn

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
