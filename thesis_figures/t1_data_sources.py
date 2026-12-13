"""
Table 1: data sources

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.t1_data_sources [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/t1_data_sources.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def T1_data(D):
    D.pred()
    feats = D.A.get('features') or D.cfg.get('feature_name', [])
    logf = set(D.A.get('log_features') or [])
    rows = [[NICE.get(v, v), SOURCE.get(v, ('?', '?', '?'))[0], SOURCE.get(v, ('?', '?', '?'))[1],
             SOURCE.get(v, ('?', '?', '?'))[2], 'yes' if v in logf else 'no'] for v in feats]
    rows.append(['Lightning strokes (target)', 'WWLLN', f'strokes per cell per {D.agg} h', 'stroke locations', '–'])
    rows.append(['Lightning strokes (independent check)', 'ILDN (ground strokes)', 'strokes per cell per hour',
                 'stroke locations', '–'])
    df = pd.DataFrame(rows, columns=['Variable', 'Source', 'Units', 'Native resolution', 'Log-transformed'])
    write_table('T1_data_sources', df,
                f"Data used in this study. All inputs are averaged over {D.agg}-h windows on the 0.25° ERA5 grid; "
                "IMERG precipitation is regridded to that grid, and the 4-km infrared brightness temperatures are "
                "summarised per 0.25° cell (mean, coldest pixel, share of pixels colder than 235 K).")

ITEM, make = 'T1', T1_data

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
