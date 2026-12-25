"""
Table 5: scores against the Israeli network (ILDN) — an independent check, and the model fine-tuned on ILDN

ILDN is a dense local network the WWLLN-trained U-Net never saw. In the box around Israel (ILDN_BOX) each model is
compared with ILDN ground strokes, window by window. WWLLN itself is the reference: the model learned WWLLN, so
WWLLN-vs-ILDN is about the best it can do. If the fine-tuned run (ILDN_EXTRA_RUNS in common.py) exists, all rows
use the windows every run covers (its test year), so the comparison is fair.
Scores (every model as expected strokes, before calibration):
  FSS ≥ 1      FSS (3 × 3 cells) of 'at least one stroke in the cell', mean over the windows (where)
  FSS, matched the same with each model's threshold set so that it has as many event cells as ILDN — fair between
               networks that detect different fractions of the strokes
  r of totals  Spearman correlation of the strokes in the box per window (when)
  AUC          how well the box total separates windows with and without ILDN lightning
  r of maps    Spearman correlation of the mean maps (the long-term pattern)
  ratio        total ÷ ILDN total
Outputs: tables/T5_ildn_scores.png / .pdf (AGU style), .docx (Word), .csv / .tex; thesis_numbers.json → "T5".

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.t5_ildn_scores --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/t5_ildn_scores.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR

T5_TITLE = ('Table 5', 'Scores Against the Israeli Lightning Detection Network (ILDN)')   # None: no title
T5_ORDER = ['U-Net', 'U-Net, trained on ILDN', 'U-Net, fine-tuned on ILDN', 'CAPE × P', 'Climatology', 'WWLLN']        # rows, if present
T5_NAMES = {'U-Net': 'U-Net (trained on WWLLN)', 'WWLLN': 'WWLLN (reference)'}
T5_WORD_WIDTHS = [1.62, 1.02, 0.74, 0.7, 0.64, 0.64, 0.62]        # inches, Word table (sum ≤ 6.27)


def T5_ildn(D):
    r = _ildn(D)
    g = 'common' if 'common' in r['scores'] else 'all'
    s = r['scores'][g]
    order = [k for k in T5_ORDER if k in s and s[k]]
    f2 = lambda x: f"{x:.2f}" if np.isfinite(x) else '–'
    rows = []
    for k in order:
        v = s[k]
        m, lo, hi = v['fss_ge1_ci']
        rows.append([T5_NAMES.get(k, k), f"{f2(m)} [{f2(lo)}, {f2(hi)}]", f2(v['fss_freq_matched']),
                     f2(v['spearman_box_total']), f2(v['auc_active_window']), f2(v['map_spearman']),
                     f2(v['ratio_to_ildn'])])
    columns = ['Model', 'FSS, ≥ 1 stroke\n[95% CI]', 'FSS,\nmatched', 'r of box\ntotals', 'AUC', 'r of\nmean maps',
               'Total ÷\nILDN total']
    il = s['_ildn']
    note = (f"Box {ILDN_BOX[0]:g}–{ILDN_BOX[1]:g}°N, {ILDN_BOX[2]:g}–{ILDN_BOX[3]:g}°E; "
            f"{r['period_common'] if g == 'common' else r['period']}: {il['windows']} windows of {D.agg} h covered by "
            f"ILDN ({il['strokes_in_box']:,} ILDN ground strokes). Every model as expected strokes before calibration. "
            "FSS: fractions skill score over 3 × 3 cells of 'at least one stroke in the cell', mean over the windows; "
            "matched: the same with each model's threshold set so that it has as many lightning cells as ILDN (fair "
            "between networks that detect different shares of the strokes). r of box totals: Spearman correlation "
            "of the strokes in the box per window; AUC: how well the box total separates windows with and without "
            "ILDN lightning; r of mean maps: Spearman correlation of the mean maps. WWLLN is the reference: the "
            "U-Net learned to reproduce WWLLN. Brackets: 95 % intervals from resampling "
            f"{BLOCK_DAYS}-day blocks.")
    NUMBERS['T5'] = {'group': g, 'period': r['period_common'] if g == 'common' else r['period'],
                     **{k: s[k] for k in order}, '_ildn': il}
    print(f"\n  Table 5 ({g} windows):")
    for row in rows:
        print('    ' + ' | '.join(row), flush=True)
    title = dict(title=T5_TITLE[0], subtitle=T5_TITLE[1]) if T5_TITLE else {}
    align = ['l'] + ['c'] * (len(columns) - 1)
    table_figure('T5_ildn_scores', columns, rows, align, note=note, **title)
    table_docx('T5_ildn_scores', columns, rows, align, T5_WORD_WIDTHS, note=note, **title)
    write_table('T5_ildn_scores', pd.DataFrame(rows, columns=[c_.replace('\n', ' ') for c_ in columns]),
                'Scores against ILDN. ' + note, col_format='l' + 'c' * (len(columns) - 1))

ITEM, make = 'T5', T5_ildn

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
