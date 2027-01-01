"""
compare_importance.py — which inputs matter most: the U-Net's SHAP values next to LightGBM's TreeSHAP values.

The two are measured on different scales, so only the ORDER and the SHARE of each input are compared:
  U-Net     mean |SHAP| of the domain-mean stroke density (expected gradients; thesis Figure 5.7, item F11)
  LightGBM  mean |TreeSHAP| of the log of the expected strokes per cell (train_lightgbm.py), the three columns of an
            input (cell, 3 × 3 and 7 × 7 means) added together before taking the absolute value

Inputs (in the repo folder, on EC2):
  figures/thesis_inoursburqir_ALL/thesis_numbers.json   → "F11" (python -m thesis_figures --only F11 --pred …)
  data/lgbm_12h_poisson_inoursburqir_{cell,neigh}_ALL_shap.json   (python train_lightgbm.py --features …)
Outputs: figures/paper/importance_unet_lightgbm.png / .pdf / .csv, and the ranks printed in the terminal.

    python compare_importance.py
    python compare_importance.py --inputs ours+burq+ir+aer          # the run with the aerosols
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from thesis_figures.common import NICE, read_train_config

ap = argparse.ArgumentParser()
ap.add_argument('--inputs', default='ours+burq+ir', help="input set, as train_unet.py --inputs (e.g. 'ours+burq+ir+aer')")
ap.add_argument('--numbers', help='thesis_numbers.json with the U-Net SHAP (default: that of the input set)')
ap.add_argument('--data-dir', help='data folder (default: DATA_DIR of train_unet.py)')
ap.add_argument('--out-dir', default=os.path.join(HERE, 'figures', 'paper'))
args = ap.parse_args()
TAG = {'ours': '', 'burq': '_inburq', 'ours+burq': '_inoursburq', 'ours+burq+ir': '_inoursburqir',
       'ours+burq+ir+aer': '_inoursburqiraer'}[args.inputs]
args.numbers = args.numbers or os.path.join(HERE, 'figures', f'thesis{TAG}_ALL', 'thesis_numbers.json')
args.run = f'lgbm_12h_poisson{TAG}_{{features}}_ALL_shap.json'
data_dir = args.data_dir or read_train_config(os.path.join(HERE, 'train_unet.py')).get('DATA_DIR', 'data')

COLS = [('U-Net', '#519F3E', '(a) U-Net\nSHAP, domain-mean density'),          # (model, colour, panel title)
        ('LightGBM, cell', '#8C613C', '(b) LightGBM, cell inputs only\nTreeSHAP, log rate per cell'),
        ('LightGBM, cell + neighbourhood', '#B07AA1',
         '(c) LightGBM, cell inputs + their\nmeans over 3 × 3 and 7 × 7 cells\nTreeSHAP, log rate per cell')]

imp = {}
if not os.path.exists(args.numbers):
    sys.exit(f"{args.numbers} not found (python -m thesis_figures --only F11 --pred …)")
f11 = json.load(open(args.numbers)).get('F11', {})
if 'mean_abs_shap' not in f11:
    sys.exit(f"no U-Net SHAP values ('F11' → 'mean_abs_shap') in {args.numbers}: run python -m thesis_figures --only F11")
imp['U-Net'] = {v: float(m[0] if isinstance(m, list) else m) for v, m in f11['mean_abs_shap'].items()}
for name, feat in (('LightGBM, cell', 'cell'), ('LightGBM, cell + neighbourhood', 'neigh')):
    p = os.path.join(data_dir, args.run.format(features=feat))
    if os.path.exists(p):
        imp[name] = json.load(open(p))['mean_abs_shap']
    else:
        print(f"  {os.path.basename(p)} not found — '{name}' left out (python train_lightgbm.py --features {feat})")
if len(imp) < 2:
    sys.exit('nothing to compare yet')

inputs = sorted(imp['U-Net'], key=lambda v: -imp['U-Net'][v])          # the U-Net's order, top first
share = {n: {v: 100 * d.get(v, 0) / sum(d.values()) for v in inputs} for n, d in imp.items()}
rank = {n: {v: r + 1 for r, v in enumerate(sorted(inputs, key=lambda v: -share[n][v]))} for n in imp}

rows = []
for v in inputs:
    rows.append({'input': NICE.get(v, v), **{f'{n}: rank': rank[n][v] for n in imp},
                 **{f'{n}: % of total': round(share[n][v], 1) for n in imp}})
df = pd.DataFrame(rows)
os.makedirs(args.out_dir, exist_ok=True)
df.to_csv(os.path.join(args.out_dir, f'importance_unet_lightgbm{TAG}.csv'), index=False)
print("\nRank (share of the total) of every input, in the U-Net's order:")
print(f"  {'input':<34}" + ''.join(f'{n:>35}' for n in imp))
for v in inputs:
    print(f"  {NICE.get(v, v):<34}" + ''.join(f"{rank[n][v]:>26d} ({share[n][v]:4.1f} %)" for n in imp))
for n in list(imp)[1:]:
    for k in (3, 5):
        top_u = set(inputs[:k]); top_l = {v for v in inputs if rank[n][v] <= k}
        print(f"  top {k}: {len(top_u & top_l)} of {k} inputs are the same in the U-Net and {n}")

# ── figure: one panel per model, inputs in the U-Net's order, bars = share of the total ────────────────
serif = next((f for f in ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']
              if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
cols = [c for c in COLS if c[0] in imp]
with plt.rc_context({'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.titlesize': 9,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False}):
    fig, axs = plt.subplots(1, len(cols), figsize=(7.2, 0.24 * len(inputs) + 1.2), sharey=True)
    y = np.arange(len(inputs))
    xmax = max(max(share[n].values()) for n in imp) * 1.18
    for k, (ax, (n, colour, what)) in enumerate(zip(np.atleast_1d(axs), cols)):
        vals = [share[n][v] for v in inputs]
        ax.barh(y, vals, color=colour, height=0.7)
        for yy, v, val in zip(y, inputs, vals):
            ax.text(val + xmax * 0.01, yy, f"{rank[n][v]}", va='center', fontsize=7, color='0.25')
        ax.set_xlim(0, xmax); ax.invert_yaxis() if k == 0 else None
        ax.set_title(what, loc='left', fontsize=8, linespacing=1.15)
        ax.set_xlabel('Share of the total (%)')
    np.atleast_1d(axs)[0].set_yticks(y)
    np.atleast_1d(axs)[0].set_yticklabels([NICE.get(v, v) for v in inputs])
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(args.out_dir, f'importance_unet_lightgbm{TAG}.{ext}'), dpi=300, bbox_inches='tight')
print(f"\nSaved → {os.path.join(args.out_dir, f'importance_unet_lightgbm{TAG}.png')} / .pdf / .csv"
      "\n(numbers next to the bars: the rank of the input in that model)")
