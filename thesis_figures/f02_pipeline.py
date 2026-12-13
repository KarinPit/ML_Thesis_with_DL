"""
Figure 2: data and model pipeline

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f02_pipeline [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f02_pipeline.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def F2_pipeline(D):
    p = D.pred(); A = D.A
    feats = A.get('features') or []
    ny, nx = p.sizes['lat'], p.sizes['lon']
    agg = D.agg
    n_imerg = sum(SOURCE.get(v, ('',))[0].startswith('IMERG') for v in feats)
    n_ir = sum(SOURCE.get(v, ('',))[0].startswith('GPM_MERGIR') for v in feats)
    src = (f"ERA5 ({len(feats) - n_imerg - n_ir})" + (', IMERG rain' if n_imerg else '')
           + (f',\ncloud tops ({n_ir})' if n_ir else ''))
    fig, ax = plt.subplots(figsize=(W2, 2.0))
    ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis('off')
    boxes = [
        (1, 'Inputs', f"{len(feats)} fields, {agg}-h means\n{src}\n{ny} × {nx} cells, 0.25°", '#E8F1F8'),
        (21, 'U-Net', 'encoder–decoder\nchannels 32, 16, 8,\n16, 32', '#FBE9E1'),
        (41, 'Poisson rate', 'λ = expected strokes\nper cell per window\nP(≥1) = 1 − e$^{-λ}$', '#FBE9E1'),
        (61, 'Calibration', f"quantile mapping\nfitted on the\nvalidation years\n{', '.join(map(str, D.A.get('val_years') or []))}", '#EEEEEE'),
        (81, 'Lightning map', f"strokes per cell\nper {agg} h", '#E8F1F8'),
    ]
    for x, title, body, fc in boxes:
        ax.add_patch(mpatches.FancyBboxPatch((x, 14), 17, 20, boxstyle='round,pad=0.4,rounding_size=1.5',
                                             fc=fc, ec='0.35', lw=0.8))
        ax.text(x + 8.5, 30.5, title, ha='center', va='center', fontsize=8, fontweight='bold')
        ax.text(x + 8.5, 21.3, body, ha='center', va='center', fontsize=6.4, linespacing=1.2)
    for x in (18.5, 38.5, 58.5, 78.5):
        ax.annotate('', xy=(x + 2.2, 24), xytext=(x, 24), arrowprops=dict(arrowstyle='-|>', color='0.25', lw=1))
    ax.add_patch(mpatches.FancyBboxPatch((33, 1), 25, 7, boxstyle='round,pad=0.4,rounding_size=1.5',
                                         fc='white', ec='0.35', lw=0.8, ls='--'))
    ax.text(45.5, 4.5, 'WWLLN strokes (target)\n→ Poisson loss during training', ha='center', va='center', fontsize=6.6)
    ax.annotate('', xy=(49.5, 13.6), xytext=(49.5, 8.8), arrowprops=dict(arrowstyle='-|>', color='0.35', lw=0.9, ls='--'))
    save(fig, 'F02_pipeline',
         f"Data and model pipeline. {len(feats)} input fields averaged over {agg}-h windows enter a U-Net-style "
         f"encoder–decoder that outputs the expected number of strokes per cell (a Poisson rate λ). The network is "
         f"trained with a Poisson loss against WWLLN strokes; its output is then calibrated by quantile mapping "
         f"fitted on the validation year.")

ITEM, make = 'F2', F2_pipeline

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
