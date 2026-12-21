"""
Table 1: data sources and inputs

Two outputs:
  tables/T1_data_sources.png / .pdf   the table as a picture in the style of the AGU journals (as Table 1 of
                                      Jones et al., 2026): pale panel, serif text, rules, note and footnotes
  tables/T1_data_sources.csv / .tex   the same content as data and as a LaTeX table

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.t1_data_sources [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/t1_data_sources.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR

# ── settings for this table ─────────────────────────────────────────────────────────────────
T1_TITLE = ('Table 1', 'Data Sources Used in This Study')   # None: no title (if the thesis adds the caption)
T1_WIDTH = W2                                                # inches
# data set → native spatial and temporal resolution
T1_DATASETS = {'ERA5': ('0.25° × 0.25°', '1 h'), 'IMERG': ('0.1° × 0.1°', '30 min'),
               'GPM_MERGIR': ('4 km', '30 min'), 'WWLLN': ('Stroke location', 'Instantaneous'),
               'ILDN': ('Stroke location', 'Instantaneous')}
# input → (data set, name, units); the order here is the order in the table
T1_INPUTS = {
    'cape': ('ERA5', 'CAPE', 'J kg$^{-1}$'),
    'k_index': ('ERA5', 'K Index', 'K'),
    'total_totals_index': ('ERA5', 'Total Totals Index', 'K'),
    'mu_li': ('ERA5', 'Most-Unstable Lifted Index', 'K'),
    'mu_mixr': ('ERA5', 'Most-Unstable Mixing Ratio', 'g kg$^{-1}$'),
    'rh_500_850': ('ERA5', 'Mean Relative Humidity, 850–500 hPa', '%'),
    'total_column_cloud_ice_water': ('ERA5', 'Total Column Cloud Ice Water', 'kg m$^{-2}$'),
    'ciwc500': ('ERA5', 'Specific Cloud Ice Water Content, 500 hPa', 'kg kg$^{-1}$'),
    'total_column_cloud_liquid_water': ('ERA5', 'Total Column Cloud Liquid Water', 'kg m$^{-2}$'),
    'cp': ('ERA5', 'Convective Precipitation', 'mm h$^{-1}$'),
    'lsm': ('ERA5', 'Land-Sea Mask (LSM)', '–'),
    'precipitation': ('IMERG', 'Precipitation', 'mm h$^{-1}$'),
    'tb_mean': ('GPM_MERGIR', 'Mean Cloud-Top Brightness Temperature', 'K'),
    'tb_min': ('GPM_MERGIR', 'Minimum Cloud-Top Brightness Temperature', 'K'),
    'cold_frac': ('GPM_MERGIR', 'Fraction of Pixels Colder Than 235 K', '–'),
}
DERIVED = {'mu_li', 'mu_mixr', 'rh_500_850'}     # computed from ERA5 profiles (footnote b)
A, B = '$^{\\mathrm{a}}$', '$^{\\mathrm{b}}$'


def T1_data(D):
    D.pred()
    feats = D.A.get('features') or D.cfg.get('feature_name', [])
    logf = set(D.A.get('log_features') or [])
    lats, lons = D.pred().lat.values, D.pred().lon.values
    order = [v for v in T1_INPUTS if v in feats] + [v for v in feats if v not in T1_INPUTS]
    rows, plain, prev = [], [], None
    for v in order:
        ds, name, units = T1_INPUTS.get(v, (SOURCE.get(v, ('?',))[0], NICE.get(v, v), SOURCE.get(v, ('', '?'))[1]))
        first = ds != prev
        sp, tm = T1_DATASETS.get(ds, ('', ''))
        mark = (B if v in DERIVED else '') + (A if v in logf else '')
        rows.append([ds if first else '', name + mark, units, sp if first else '', tm if first else ''])
        plain.append([ds, name, units.replace('$^{-1}$', '⁻¹').replace('$^{-2}$', '⁻²'), sp, tm,
                      'yes' if v in logf else 'no', 'yes' if v in DERIVED else 'no'])
        prev = ds
    for ds, name in [('WWLLN', 'Lightning Strokes (Training Target)'), ('ILDN', 'Lightning Ground Strokes (Evaluation)')]:
        sp, tm = T1_DATASETS[ds]
        rows.append([ds, name, 'strokes', sp, tm])
        plain.append([ds, name, 'strokes', sp, tm, 'no', 'no'])
    dom = (f"{round(lats.min() - 0.125):g}–{round(lats.max() + 0.125):g}°N, "
           f"{round(lons.min() - 0.125):g}–{round(lons.max() + 0.125):g}°E")
    note = (f"All inputs are averaged over {D.agg}-h windows on the 0.25° ERA5 grid ({len(lats)} × {len(lons)} "
            f"cells, {dom}). IMERG precipitation is regridded to that grid; the 4-km brightness temperatures are "
            "summarized per 0.25° cell (mean, coldest pixel, and fraction of pixels colder than 235 K) from the "
            f"image at each full hour. Lightning is counted as strokes per 0.25° cell per {D.agg}-h window: WWLLN "
            "is the training target, and ILDN ground strokes over Israel are used for independent evaluation.")
    foot = []
    if any(v in logf for v in order):
        foot.append(A + 'Log-transformed, log(1 + x), before standardization.')
    if any(v in DERIVED for v in order):
        foot.append(B + 'Computed from ERA5 temperature and specific humidity on 16 pressure levels '
                        '(1000–500 hPa), following Burq et al. (2026).')
    table_figure('T1_data_sources', ['Data set', 'Variable', 'Units', 'Native spatial\nresolution',
                                     'Native temporal\nresolution'],
                 rows, ['l', 'l', 'c', 'c', 'c'], title=T1_TITLE[0] if T1_TITLE else None,
                 subtitle=T1_TITLE[1] if T1_TITLE else None, note=note, footnotes=foot, width=T1_WIDTH)
    table_docx('T1_data_sources', ['Data set', 'Variable', 'Units', 'Native spatial\nresolution',
                                   'Native temporal\nresolution'],
               [[v.replace('0.25° × 0.25°', '0.25°\u00a0×\u00a00.25°').replace('0.1° × 0.1°', '0.1°\u00a0×\u00a00.1°')
                 for v in r] for r in rows], ['l', 'l', 'c', 'c', 'c'], [0.92, 2.71, 0.6, 1.01, 1.03],
               title=T1_TITLE[0] if T1_TITLE else None, subtitle=T1_TITLE[1] if T1_TITLE else None, note=note,
               footnotes=foot)
    df = pd.DataFrame(plain, columns=['Data set', 'Variable', 'Units', 'Native spatial resolution',
                                      'Native temporal resolution', 'Log-transformed', 'Derived from ERA5 profiles'])
    write_table('T1_data_sources', df, 'Data sources used in this study. ' + note)

ITEM, make = 'T1', T1_data

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
