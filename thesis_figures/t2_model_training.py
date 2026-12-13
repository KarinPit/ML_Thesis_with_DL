"""
Table 2: model and training settings

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.t2_model_training [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/t2_model_training.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def T2_model(D):
    D.pred(); A = D.A
    hp = A.get('hyperparams') if isinstance(A.get('hyperparams'), dict) else {}
    md = A.get('model') if isinstance(A.get('model'), dict) else {}
    tr = A.get('training') if isinstance(A.get('training'), dict) else {}
    yrs = lambda v: (f"{min(v)}–{max(v)}" if isinstance(v, list) and len(v) > 2 and max(v) - min(v) == len(v) - 1
                     else ', '.join(map(str, v)) if isinstance(v, list) else str(v))
    rows = [
        ['Architecture', 'U-Net-style encoder–decoder without skip connections (Jones et al. 2026)'],
        ['Channels', 'encoder 32, 16; centre 8; decoder 16, 32; 1 × 1 output'],
        ['Parameters', f"{md.get('n_params', '?'):,}" if isinstance(md.get('n_params'), int) else '?'],
        ['Inputs', f"{len(A.get('features') or [])} fields, {D.agg}-h means, standardised "
                   + ("per calendar month" if A.get('norm', 'month') == 'month' else "over all months (one mean and std per input)")],
        ['Loss', A.get('loss_desc', A.get('loss', '?'))],
        ['Optimiser', f"Adam, learning rate {hp.get('lr', '?')}, gradient clipping {hp.get('grad_clip', '?')}"],
        ['Batch size / max. epochs', f"{hp.get('batch_size', '?')} / {hp.get('max_epochs', '?')}"],
        ['Early stopping', f"patience {hp.get('patience', '?')} epochs on validation loss"
                           + (f"; best epoch {tr.get('best_epoch')} of {tr.get('epochs_run')}" if tr else '')],
        ['Random seed', str(hp.get('seed', '?'))],
        ['Calibration', str(A.get('calibration', '?')).replace('[', '').replace(']', '')],
        ['Training / validation / test years', f"{yrs(A.get('train_years'))} / {yrs(A.get('val_years'))} / {yrs(A.get('test_years'))}"],
        ['Months', f"training and validation: {months_label(A.get('months') or [10, 11, 12])}; "
                   f"test: {months_label(A.get('test_months') or A.get('months') or [10, 11, 12])}"
                   + (f" (scored on {months_label(C.MONTHS)} only)" if D.eval_months else '')],
    ]
    write_table('T2_model_training', pd.DataFrame(rows, columns=['Setting', 'Value']),
                'Model and training settings.', col_format=r'lp{0.62\textwidth}')

ITEM, make = 'T2', T2_model

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
