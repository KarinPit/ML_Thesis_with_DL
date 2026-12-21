"""
Table 2: the U-Net architecture, stage by stage (as Table 2 of Jones et al., 2026)

Two outputs:
  tables/T2_model_training.png / .pdf   the table as a picture in the style of the AGU journals (like Table 1)
  tables/T2_model_training.csv / .tex   the same content as data and as a LaTeX table
The training settings (optimizer, batch size, early stopping …) go in the text, as in Jones et al.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.t2_model_training [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/t2_model_training.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR

T2_TITLE = ('Table 2', 'Summary of the U-Net-Style Architecture Used in This Study')   # None: no title
ENC = '3 × 3 convolution + ReLU activation → 2 × 2 max pooling'
DEC = '2 × 2 transposed convolution (upsampling) + ReLU →\n      3 × 3 convolution + ReLU'


def T2_model(D):
    p = D.pred(); A = D.A
    md = A.get('model') if isinstance(A.get('model'), dict) else {}
    n_in = len(A.get('features') or []) * int(A.get('n_lags', 1) or 1)
    ny, nx = p.sizes['lat'], p.sizes['lon']
    size = lambda d: f"{ny // d} × {nx // d}"                   # max pooling halves (rounding down)
    rows = [['Input', 'Predictor fields', str(n_in), size(1)],
            ['Encoder 1', ENC, '32', size(2)],
            ['Encoder 2', ENC, '16', size(4)],
            ['Bottleneck', '3 × 3 convolution + ReLU activation', '8', size(4)],
            ['Decoder 1', DEC, '16', size(2)],
            ['Decoder 2', DEC, '32', size(1)],
            ['Output', '1 × 1 convolution', '1', size(1)]]
    n_par = f"{md['n_params']:,}" if isinstance(md.get('n_params'), int) else None
    note = ("All convolutions use a padding of one cell, so the 3 × 3 convolutions keep the spatial size. "
            + (f"The network has {n_par} trainable parameters and no skip connections. " if n_par else
               "The network has no skip connections. ")
            + f"The output is log λ, the logarithm of the expected number of strokes per cell per {D.agg}-h window.")
    table_figure('T2_model_training', ['Stage', 'Operation', 'Channels', 'Spatial size'], rows, ['l', 'l', 'c', 'c'],
                 title=T2_TITLE[0] if T2_TITLE else None, subtitle=T2_TITLE[1] if T2_TITLE else None, note=note)
    table_docx('T2_model_training', ['Stage', 'Operation', 'Channels', 'Spatial size'],
               [[v.replace(' × ', '\u00a0×\u00a0') if j > 1 else v for j, v in enumerate(r)] for r in rows],
               ['l', 'l', 'c', 'c'], [0.9, 3.47, 0.76, 1.13], title=T2_TITLE[0] if T2_TITLE else None,
               subtitle=T2_TITLE[1] if T2_TITLE else None, note=note)
    plain = [[a, b.replace('\n      ', ' '), c, d] for a, b, c, d in rows]
    write_table('T2_model_training', pd.DataFrame(plain, columns=['Stage', 'Operation', 'Channels', 'Spatial size']),
                'Summary of the U-Net-style architecture used in this study. ' + note,
                col_format=r'lp{0.5\textwidth}cc')

ITEM, make = 'T2', T2_model

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
