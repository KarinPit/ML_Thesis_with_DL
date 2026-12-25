"""
Table 7: which data each model used for training, validation and testing (WWLLN and ILDN experiments)

Built from the runs themselves: the years written in the predictions files (train_years / val_years / test_years)
and the 12-h windows that exist in the data (complete windows; for ILDN, only windows ILDN covers in its box), so
the table always matches the runs in the thesis.
Rows: the U-Net trained on WWLLN; the same U-Net scored against ILDN; the U-Net trained on ILDN only; the U-Net
fine-tuned on ILDN (the last three only if the ILDN runs exist, ILDN_SPLIT in common.py).
Outputs: tables/T7_data_splits.png / .pdf (AGU style), .docx (Word), .csv / .tex.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.t7_data_splits --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/t7_data_splits.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from thesis_figures.f17_ildn_skill import _ildn_windows

T7_TITLE = ('Table 7', 'Data Used for Training, Validation and Testing')   # None: no title
T7_WORD_WIDTHS = [1.62, 1.05, 1.58, 1.0, 1.0]                              # inches, Word table (sum ≤ 6.27)
T7_ILDN_COVER = 'July 2017–June 2020 and November 2022–June 2024'          # ILDN data (process_ildn.py)
T7_LINE = 24                                                               # characters per line in a cell


def _years(v):
    v = _load(v) if isinstance(v, str) else v
    return [int(y) for y in (v or [])]


def _period(times):
    """'2013–2020' for consecutive whole years, else 'Jul–Dec 2017' for part of a year"""
    t = pd.DatetimeIndex(times)
    parts, run = [], []
    def flush():
        if run:
            parts.append(f"{run[0]}–{run[-1]}" if len(run) > 1 else str(run[0]))
            run.clear()
    for y in sorted(set(t.year)):
        ms = sorted(set(t[t.year == y].month))
        if len(ms) == 12:
            if run and y != run[-1] + 1:
                flush()
            run.append(y)
        else:
            flush(); parts.append(f"{months_label(ms)} {y}")
    flush()
    lines, cur = [], ''
    for p in parts:                                  # a few periods per line, so the columns stay narrow
        trial = f"{cur}, {p}" if cur else p
        if cur and len(trial) > T7_LINE:
            lines.append(cur + ','); cur = p
        else:
            cur = trial
    return '\n'.join(lines + ([cur] if cur else []))


def _cell(times, extra=''):
    return f"{_period(times)}{extra}\n({len(times):,} windows)" if len(times) else '–'


def T7_splits(D):
    c = D.core()
    A = getattr(D, 'A', None) or {}
    ds_t = pd.DatetimeIndex(c['ds_times'])
    tr, va = ds_t[c['idx_tr']], ds_t[c['idx_va']]
    te = pd.DatetimeIndex(c['times'])
    rows = [['U-Net trained on WWLLN', 'WWLLN,\nwhole domain', _cell(tr), _cell(va), _cell(te)]]
    flat = lambda ts: _period(ts).replace('\n', ' ')
    num = {'wwlln': {'train': [flat(tr), len(tr)], 'val': [flat(va), len(va)], 'test': [flat(te), len(te)]}}
    try:
        r = _ildn(D)
    except Missing as e:
        r = None
        print(f"  T7: no ILDN rows ({e})", flush=True)
    attrs = (r or {}).get('run_attrs', {})
    a = attrs.get('U-Net, trained on ILDN') or attrs.get('U-Net, fine-tuned on ILDN')
    if r is not None and a:
        ytr, yva, yte = _years(a.get('train_years')), _years(a.get('val_years')), _years(a.get('test_years'))
        win = lambda ys: pd.DatetimeIndex(sorted(set(_ildn_windows(D, ys, r['blat'], r['blon'])[0]) & set(ds_t)))
        itr, iva, ite = win(ytr), win(yva), win(yte)
        box = 'ILDN,\nbox around Israel'
        rows.append(['U-Net trained on WWLLN,\nscored against ILDN', box, f"{_period(tr)} (WWLLN)",
                     _cell(iva, ',\ncalibration only'), _cell(ite)])
        if 'U-Net, trained on ILDN' in attrs:
            rows.append(['U-Net trained on ILDN', box, _cell(itr), _cell(iva), _cell(ite)])
        if 'U-Net, fine-tuned on ILDN' in attrs:
            rows.append(['U-Net fine-tuned on ILDN', box, f"{_period(tr)} (WWLLN),\nthen the ILDN\ntraining data",
                         _cell(iva), _cell(ite)])
        num['ildn'] = {'train': [flat(itr), len(itr)], 'val': [flat(iva), len(iva)], 'test': [flat(ite), len(ite)]}
    excl = sorted(set(_years(A.get('excluded_years'))) - set(te.year))
    note = ("Every sample is one complete 12-h window. Validation data were used to stop training and choose the "
            "inputs and settings, and to calibrate the models (quantile mapping); test data only for the final "
            f"scores. The inputs of every model are standardized with the mean and standard deviation of "
            f"{flat(tr)}. "
            + (f"{' and '.join(map(str, excl))} were not used for the WWLLN model" if excl else '')
            + (" (2023 was kept as an independent full year for the comparison with ILDN; 2025 lacks IMERG "
               "precipitation in October–December). " if excl == [2023, 2025] else '. ' if excl else '')
            + (f"ILDN data cover {T7_ILDN_COVER} in the box {ILDN_BOX[0]:g}–{ILDN_BOX[1]:g}°N, "
               f"{ILDN_BOX[2]:g}–{ILDN_BOX[3]:g}°E. The baselines (CAPE × P, climatology, persistence) use the same "
               "data as the model they are compared with." if len(rows) > 1 else ''))
    columns = ['Model', 'Truth', 'Training', 'Validation', 'Test']
    NUMBERS['T7'] = num
    print("\n  Table 7:", flush=True)
    for row in rows:
        print('    ' + ' | '.join(x.replace('\n', ' ') for x in row), flush=True)
    title = dict(title=T7_TITLE[0], subtitle=T7_TITLE[1]) if T7_TITLE else {}
    align = ['l'] * 5
    table_figure('T7_data_splits', columns, rows, align, note=note, head_align=align, **title)
    table_docx('T7_data_splits', columns, rows, align, T7_WORD_WIDTHS, note=note, head_align=align,
               keep_breaks=True, **title)
    write_table('T7_data_splits', pd.DataFrame([[x.replace('\n', ' ') for x in row] for row in rows], columns=columns),
                'Data used for training, validation and testing. ' + note, col_format='lllll')

ITEM, make = 'T7', T7_splits

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
