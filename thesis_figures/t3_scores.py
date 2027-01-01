"""
Table 3: scores of the U-Net and the baselines on the test year

Recalculated from the predictions file of the run you give with --pred (the final model:
unet_12h_poisson_inoursburqir_ALL_predictions.nc). The run is printed first, so you can check which model
the numbers belong to (inputs, seed, years, best epoch, when the file was written).

Outputs:
  tables/T3_scores.png / .pdf   the table as a picture in the style of the AGU journals (like Tables 1 and 2)
  tables/T3_scores.docx         the same as a Word table (needs: pip install python-docx)
  tables/T3_scores.csv / .tex   the numbers as data and as a LaTeX table
  thesis_numbers.json → "T3"    every number with more digits (also CSI and FSS at 1 × 1 and 5 × 5 cells)

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.t3_scores --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/t3_scores.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR

T3_TITLE = ('Table 3', 'Scores of the U-Net and the Baselines on the Test Year')   # None: no title
T3_MODELS = ['U-Net', 'U-Net (raw)', 'LightGBM (cell)', 'LightGBM (cell + neighbourhood)', 'Per-cell model',
             'CAPE × P', 'Persistence', 'Climatology']   # if present (LightGBM: train_lightgbm.py)
T3_NAMES = {'U-Net (raw)': 'U-Net, uncalibrated'}            # how a model is called in the table
T3_GAIN_OVER = ['LightGBM (cell)', 'LightGBM (cell + neighbourhood)', 'CAPE × P', 'Persistence']   # paired FSS
                                                             # gain of the U-Net, given in the note (if present)
T3_WORD_WIDTHS = [1.30, 1.04, 1.04, 0.48, 0.48, 0.48, 0.78, 0.67]   # inches, Word table (sum ≤ 6.27)


def T3_scores(D):
    c = D.core()
    print(run_info(D), flush=True)
    names = [n for n in T3_MODELS if n in c['M']]
    obs, blocks = c['obs'], c['blocks']
    s_unet = fss_series(obs, c['M']['U-Net'])
    f2 = lambda x: f"{x:.2f}"
    rows, plain, gains = [], [], {}
    for n in names:
        v = D.valid(n, c)
        if v is not None and not v.any():
            print(f"  {n}: no window can be scored — left out", flush=True)
            continue
        pred = c['M'][n]
        s3 = fss_series(obs, pred, valid=v)
        m3, lo, hi = mean_ci(s3, blocks)
        P = window_parts(obs, pred, v)
        pf, plo, phi = boot_stat(POOLED_FSS, [P['num'], P['den']], blocks)
        cat = categorical(obs, pred, valid=v)
        o, pm = (obs, pred) if v is None else (obs[v], pred[v])
        ratio = float(pm.mean() / max(o.mean(), 1e-12))
        rows.append([T3_NAMES.get(n, n), f"{f2(m3)} [{f2(lo)}, {f2(hi)}]", f"{f2(pf)} [{f2(plo)}, {f2(phi)}]",
                     f2(cat['POD']), f2(1 - cat['SR']), f2(cat['F1']), f2(cat['freq_bias']), f2(ratio)])
        NUMBERS.setdefault('T3', {})[n] = {
            'fss3': [m3, lo, hi], 'pooled_fss3': [pf, plo, phi],
            'fss1': float(np.nanmean(fss_series(obs, pred, w=1, valid=v))),
            'fss5': float(np.nanmean(fss_series(obs, pred, w=5, valid=v))), **cat, 'FAR': 1 - cat['SR'],
            'mean_ratio': ratio}
        if n in T3_GAIN_OVER:
            gains[n] = paired_ci(s_unet, s3, blocks)
    columns = ['Model', 'FSS\n[95% CI]', 'Pooled FSS\n[95% CI]', 'POD', 'FAR', 'F1', 'Frequency\nbias',
               'Mean\nratio']
    te = c['te_years']
    gain_txt = ' '.join(f"The FSS of the U-Net exceeds that of {n} by {g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}]."
                        for n, g in gains.items())
    note = (f"Test year{'s' if len(te) > 1 else ''} {', '.join(map(str, te))}: {len(obs)} windows of {D.agg} h; an "
            f"event is ≥ {THR:g} stroke per 0.25° cell. FSS: fractions skill score over 3 × 3 cells, averaged over "
            "the windows; pooled FSS: the same with all windows added together. POD (probability of detection) = "
            "hits / (hits + misses); FAR (false alarm ratio) = false alarms / (hits + false alarms), lower is better; "
            "F1 = 2 × hits / (2 × hits + "
            "misses + false alarms); frequency bias = predicted / observed number of event cells; mean ratio = mean "
            "predicted / mean observed strokes (1 = unbiased). The baselines are calibrated with the same quantile "
            f"mapping as the U-Net (fitted on {', '.join(map(str, c['va_years']))}); persistence is the observed "
            "lightning of the previous window. Brackets: 95 % intervals from resampling "
            f"{BLOCK_DAYS}-day blocks. " + gain_txt)
    title = dict(title=T3_TITLE[0], subtitle=T3_TITLE[1]) if T3_TITLE else {}
    align = ['l'] + ['c'] * 7
    table_figure('T3_scores', columns, rows, align, note=note, **title)
    table_docx('T3_scores', columns, rows, align, T3_WORD_WIDTHS, note=note, **title)
    df = pd.DataFrame(rows, columns=[c_.replace('\n', ' ') for c_ in columns])
    write_table('T3_scores', df, 'Scores of the U-Net and the baselines on the test year. ' + note,
                col_format='l' + 'c' * 7)

ITEM, make = 'T3', T3_scores

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
