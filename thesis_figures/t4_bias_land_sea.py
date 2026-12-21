"""
Table 4: mean bias over land and sea (in the manner of Jones et al., 2026, Table 3)

For each model of Figure 5 (CAPE × P and the U-Net, before and after calibration) and for all cells, land and sea:
the mean bias (model − observed) of the cells where the difference is significant, with the number and % of these
cells. Significant: the 95 % interval from resampling 7-day blocks of test windows excludes zero — the same test as
the grey dots of Figure 5 (same functions, same seed, so the same cells).

Outputs:
  tables/T4_bias_land_sea.png / .pdf   the table as a picture in the style of the AGU journals (like Tables 1–3)
  tables/T4_bias_land_sea.docx         the same as a Word table (needs: pip install python-docx)
  tables/T4_bias_land_sea.csv / .tex   the numbers as data and as a LaTeX table
  thesis_numbers.json → "T4"           every number with more digits (also the mean bias of all cells)

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.t4_bias_land_sea --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/t4_bias_land_sea.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from thesis_figures.f05_bias_maps import F5_MODELS, F5_LAND, _boot_ci_map, _domain_bias

T4_TITLE = ('Table 4', 'Mean Bias of Statistically Significant Differences Between Modelled and Observed Lightning '
            'Stroke Density (strokes km$^{-2}$ yr$^{-1}$)')                     # None: no title
T4_VALUE = 'significant'                # 'significant': mean over the cells with a significant difference (as
                                        # Jones et al.); 'all': mean over all cells of the domain
T4_DOMAINS = ['All cells', 'Land', 'Sea']
T4_WORD_WIDTHS = [1.35, 1.23, 1.23, 1.23, 1.23]   # inches, Word table (sum ≤ 6.27)


def _num(v):
    return f"{v:.2f}".replace('-', '−') if np.isfinite(v) else '–'


def T4_bias(D):
    c = D.core()
    if c['lsm'] is None:
        raise Missing('land–sea mask (lsm) in the aggregated data file')
    dens = c['to_density']                                       # strokes per window → strokes km⁻² yr⁻¹
    obs_d = dens(c['obs'].mean(0))
    res = {}
    for title, src, m in F5_MODELS:                              # as Figure 5
        pool = c['M'] if src == 'M' else c['RAW']
        if m not in pool:
            continue
        pred = pool[m]
        d = dens(pred.mean(0)) - obs_d
        lo, hi = _boot_ci_map(dens(pred - c['obs']), c['blocks'])
        res[title] = _domain_bias(d, ~((lo <= 0) & (hi >= 0)), c['lsm'])
    key = 'mean_bias_significant' if T4_VALUE == 'significant' else 'mean_bias'
    columns = ['Domain'] + [t.replace(' ', '\n', 1) for t in res]          # 'Uncalibrated\nCAPE × P' …
    rows = []
    for dom in T4_DOMAINS:
        n = next(iter(res.values()))[dom]['n_cells']
        rows.append([f"{dom} ({n:,})"] + [f"{_num(r[dom][key])} ({r[dom]['n_significant']:,}; "
                                          f"{r[dom]['pct_significant']:.1f} %)" for r in res.values()])
    NUMBERS['T4'] = res
    print('\n  Table 4 (' + ('mean bias of the significant cells' if T4_VALUE == 'significant' else 'mean bias')
          + '; number and % of significant cells):')
    for r in rows:
        print('    ' + ' | '.join(r))
    te = c['te_years']
    what = ('Mean of the model − observed differences in the cells where the difference is significant'
            if T4_VALUE == 'significant' else 'Mean of the model − observed differences over all cells of the domain')
    note = (f"{what}, test year{'s' if len(te) > 1 else ''} {', '.join(map(str, te))}; number and percentage of "
            "cells with a significant difference in parentheses, total number of cells after the domain. A "
            f"difference is significant when its 95 % interval, from resampling {BLOCK_DAYS}-day blocks of test "
            f"windows, excludes zero (the cells without grey dots in Figure 5). Land: land–sea mask ≥ {F5_LAND:g}. "
            "Uncalibrated: expected numbers of strokes (the U-Net's Poisson rate; CAPE × P with its constant "
            "fitted on the training years); calibrated: after quantile mapping.")
    title = dict(title=T4_TITLE[0], subtitle=T4_TITLE[1]) if T4_TITLE else {}
    align = ['l'] + ['c'] * (len(columns) - 1)
    table_figure('T4_bias_land_sea', columns, rows, align, note=note, **title)
    table_docx('T4_bias_land_sea', columns, rows, align, T4_WORD_WIDTHS[:len(columns)], note=note, **title)
    df = pd.DataFrame(rows, columns=[c_.replace('\n', ' ') for c_ in columns])
    write_table('T4_bias_land_sea', df, 'Mean bias over land and sea. ' + note, col_format='l' + 'c' * (len(columns) - 1))

ITEM, make = 'T4', T4_bias

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
