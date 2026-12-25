"""
Table 6: the scores of Table 3, on the ILDN test — ILDN is the truth, in the box around Israel (ILDN_BOX), on the
test windows (Jan–Jun 2024; ILDN data end in June 2024) that every model covers.

Rows: the U-Net (learned WWLLN), the U-Net trained on ILDN only, the U-Net fine-tuned on ILDN, CAPE × P,
persistence and climatology (each if present). The models and baselines are exactly those of Figure 17
(ildn_estimates in f17_ildn_skill.py): calibrated to ILDN, ILDN climatology and persistence.
Outputs: tables/T6_ildn_table3.png / .pdf (AGU style), .docx (Word), .csv / .tex; thesis_numbers.json → "T6".

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.t6_ildn_table3 --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/t6_ildn_table3.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from thesis_figures.f17_ildn_skill import ildn_estimates, F17_CLIM_YEARS

T6_TITLE = ('Table 6', 'Scores Against the Israeli Lightning Detection Network (ILDN) on the Test Period')
T6_MODELS = ['U-Net', 'U-Net, trained on ILDN', 'U-Net, fine-tuned on ILDN', 'CAPE × P', 'Persistence',
             'Climatology']                                  # rows, if present
T6_NAMES = {'U-Net': 'U-Net, trained on WWLLN'}              # how a model is called in the table
T6_WORD_WIDTHS = [1.62, 0.98, 0.98, 0.44, 0.44, 0.44, 0.72, 0.62]   # inches, Word table (sum ≤ 6.27)


def T6_ildn(D):
    E = ildn_estimates(D)
    r, obs, est, valid, blocks, times = E['r'], E['obs'], E['est'], E['valid'], E['blocks'], E['times']
    f2 = lambda x: f"{x:.2f}"
    rows, series = [], {}
    for n in [m for m in T6_MODELS if m in est]:
        v = valid.get(n)
        pred = est[n]
        s3 = fss_series(obs, pred, valid=v)
        series[n] = s3
        m3, lo, hi = mean_ci(s3, blocks)
        P = window_parts(obs, pred, v)
        pf, plo, phi = boot_stat(POOLED_FSS, [P['num'], P['den']], blocks)
        cat = categorical(obs, pred, valid=v)
        o, pm = (obs, pred) if v is None else (obs[v], pred[v])
        ratio = float(pm.mean() / max(o.mean(), 1e-12))
        rows.append([T6_NAMES.get(n, n), f"{f2(m3)} [{f2(lo)}, {f2(hi)}]", f"{f2(pf)} [{f2(plo)}, {f2(phi)}]",
                     f2(cat['POD']), f2(1 - cat['SR']), f2(cat['F1']), f2(cat['freq_bias']), f2(ratio)])
        NUMBERS.setdefault('T6', {})[n] = {'fss3': [m3, lo, hi], 'pooled_fss3': [pf, plo, phi], **cat,
                                           'FAR': 1 - cat['SR'], 'mean_ratio': ratio}
    columns = ['Model', 'FSS\n[95% CI]', 'Pooled FSS\n[95% CI]', 'POD', 'FAR', 'F1', 'Frequency\nbias',
               'Mean\nratio']
    per = r['period_common'] if 'common' in r['scores'] else r['period']
    per = '; '.join(p for p in per.split('; ') if int(p[-4:]) in E['c']['te_years'])
    fit_years = sorted(set(times[E['fit']].year))
    note = (f"Truth: ILDN ground strokes in the box {ILDN_BOX[0]:g}–{ILDN_BOX[1]:g}°N, {ILDN_BOX[2]:g}–"
            f"{ILDN_BOX[3]:g}°E; test period {per}: {len(obs)} windows of {D.agg} h; an event is ≥ {THR:g} stroke "
            "per 0.25° cell. Scores as in Table 3. The U-Net trained on WWLLN learned WWLLN (2013–2020); the U-Net "
            "trained on ILDN has the same inputs and settings but learned only ILDN (2017–2020); the U-Net "
            "fine-tuned on ILDN started from the U-Net trained on WWLLN and was trained further on ILDN "
            "(2017–2020). "
            + (f"The U-Net trained on WWLLN, CAPE × P and climatology are calibrated to ILDN by quantile mapping "
               f"on {', '.join(map(str, fit_years))}, the two ILDN runs in the same way on 2022–2023. "
               if E['cal'] else "No calibration. ")
            + (f"Climatology: the ILDN mean of the same calendar month in every cell, "
               f"{min(E['clim_years'])}–{max(E['clim_years'])}; " if E['clim_years'] else '')
            + "persistence: ILDN lightning of the previous window. Brackets: 95 % intervals from resampling "
            f"{BLOCK_DAYS}-day blocks.")
    print(f"\n  Table 6 — against ILDN, {per}, {len(obs)} windows:", flush=True)
    for row in rows:
        print('    ' + ' | '.join(row), flush=True)
    title = dict(title=T6_TITLE[0], subtitle=T6_TITLE[1]) if T6_TITLE else {}
    align = ['l'] + ['c'] * 7
    table_figure('T6_ildn_table3', columns, rows, align, note=note, **title)
    table_docx('T6_ildn_table3', columns, rows, align, T6_WORD_WIDTHS, note=note, **title)
    write_table('T6_ildn_table3', pd.DataFrame(rows, columns=[c_.replace('\n', ' ') for c_ in columns]),
                'Scores against ILDN on the test period. ' + note, col_format='l' + 'c' * 7)

ITEM, make = 'T6', T6_ildn

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
