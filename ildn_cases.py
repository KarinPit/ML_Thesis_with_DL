"""
ildn_cases.py — WHEN and WHERE does a model trained with --target ildn match ILDN, and when does it not?

Reads the validation predictions that train_unet.py --target ildn saved (2022–2023, ILDN ground strokes in the
box, calibrated model output) and makes:
  1_timeline.png      every 12-h window: ILDN and model strokes in the box, and the window's FSS (3×3)
  2_cases_high.png    the 6 windows with the highest FSS (among windows with ≥ 100 ILDN strokes)
  3_cases_low.png     the 6 real storms (≥ 100 ILDN strokes) with the lowest FSS
  4_cases_small.png   6 small events (10–99 ILDN strokes), picked evenly from worst to best
  Each case row: ILDN map | model map | where the events (≥ 1 stroke in a cell) agree:
                 hit = both, miss = ILDN only, false alarm = model only.
It also prints the mean FSS (every window counts the same) and the pooled FSS (all windows added up before
dividing, so a window counts by how much lightning it has), overall and by storm size.

Usage (on EC2, from the repo folder) — choose the run the same way as in train_unet.py:
    python ildn_cases.py --inputs ours+burq+ir --finetune          # the fine-tuned model
    python ildn_cases.py --inputs ours+burq+ir --finetune-last 1   # = the WWLLN model (its best epoch was 0)
    python ildn_cases.py --inputs ours+burq+ir                     # trained on ILDN from scratch
    python ildn_cases.py --inputs ours+burq+ir --finetune --test   # the TEST year (final evaluation only)
Output: figures/ildn_cases<run tag>/  (…_test/ with --test)
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import uniform_filter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

from run_info import read_train_config, TRAIN_SCRIPT, HERE

ap = argparse.ArgumentParser(description='Cases where the ILDN-target model matches ILDN well or badly')
ap.add_argument('--inputs', choices=['ours', 'burq', 'ours+burq', 'ours+burq+ir'])
ap.add_argument('--seed', type=int)
ap.add_argument('--finetune', action='store_true')
ap.add_argument('--finetune-last', type=int, metavar='N')
ap.add_argument('--test', action='store_true',
                help='the TEST year instead of validation (only for the final evaluation, after --show-test)')
args = ap.parse_args()
over = {'TARGET': 'ildn', 'FINETUNE': bool(args.finetune or args.finetune_last)}
if args.inputs:
    over['INPUTS'] = args.inputs
if args.seed is not None:
    over['SEED'] = args.seed
if args.finetune_last:
    over['FT_LAST'] = args.finetune_last
cfg = read_train_config(TRAIN_SCRIPT, over)
VAL_PATH = os.path.join(cfg.get('DATA_DIR', ''), os.path.basename(cfg.get('OUT_PATH' if args.test else 'VAL_PRED_PATH', '')))
if not os.path.exists(VAL_PATH):
    sys.exit(f"{VAL_PATH} not found — run train_unet.py --target ildn with the same options first")
W, THR = int(cfg.get('FSS_WINDOW', 3)), float(cfg.get('FSS_THRESHOLD', 1.0))
TAG = cfg.get('RUN_TAG', '')
OUT = os.path.join(HERE, 'figures', f'ildn_cases{TAG}' + ('_test' if args.test else ''))
PERIOD = 'test windows' if args.test else 'validation windows'
os.makedirs(OUT, exist_ok=True)

ds = xr.open_dataset(VAL_PATH).load()
if ds.attrs.get('target') != 'ildn':
    sys.exit(f"{os.path.basename(VAL_PATH)} is not from a --target ildn run")
box = json.loads(ds.attrs['ildn_box'])
lat, lon = ds.lat.values, ds.lon.values
bi = np.where((lat >= box[0] - 1e-6) & (lat <= box[1] + 1e-6))[0]
bj = np.where((lon >= box[2] - 1e-6) & (lon <= box[3] + 1e-6))[0]
crop = lambda a: a[:, bi][:, :, bj]
O = np.nan_to_num(crop(ds['obs_count'].values))            # ILDN strokes per cell per window
P = crop(ds['pred_count'].values)                          # model (calibrated) strokes per cell per window
blat, blon = lat[bi], lon[bj]
times = pd.DatetimeIndex(ds.time.values)
_init = str(ds.attrs.get('init', ''))
label = {'scratch': 'trained on ILDN from scratch', 'finetune': 'fine-tuned from the WWLLN model'}.get(
    _init, f"fine-tuned, last {_init[len('finetune_last'):]} block(s) only" if _init.startswith('finetune_last') else _init)
print(f"Run: {os.path.basename(VAL_PATH)} ({label}) — {len(times)} {PERIOD}, box {box}", flush=True)

# coastline from the inputs cache (land-sea mask), if it is there
lsm = None
for name in sorted(os.listdir(cfg['DATA_DIR'])) if os.path.isdir(cfg['DATA_DIR']) else []:
    if name.startswith(f"jones_israel_{cfg.get('AGG_HOURS', 12)}h_ALL") and name.endswith('.nc'):
        with xr.open_dataset(os.path.join(cfg['DATA_DIR'], name)) as c:
            if 'lsm' in c:
                l = c['lsm'].sel(lat=blat, lon=blon, method='nearest')
                lsm = (l.isel(time=0) if 'time' in l.dims else l).values
                break

# ── FSS per window, mean and pooled ─────────────────────────────────────────────
ob, pb = (O >= THR).astype(float), (P >= THR).astype(float)
of = uniform_filter(ob, size=(1, W, W), mode='constant')
pf = uniform_filter(pb, size=(1, W, W), mode='constant')
num = ((pf - of) ** 2).sum((1, 2))                         # error of each window
den = (pf ** 2 + of ** 2).sum((1, 2))                      # the most error the window could have
fss = np.where(den > 0, 1 - num / np.where(den > 0, den, 1), np.nan)
tot = O.sum((1, 2))
bins = [(1, 10, '1–9'), (10, 100, '10–99'), (100, 1000, '100–999'), (1000, np.inf, '≥1000')]

def pooled(sel):
    return 1 - num[sel].sum() / den[sel].sum() if den[sel].sum() > 0 else np.nan

active = tot >= 1
print(f"\nFSS {W}×{W}, event = ≥ {THR:g} stroke in a cell (windows where ILDN or the model has an event)")
print(f"  {'ILDN strokes':>13s} {'windows':>8s} {'% of strokes':>13s} {'mean FSS':>9s} {'pooled FSS':>11s}")
for a, b, lab in [(0, 1, '0 (model only)')] + bins + [(0, np.inf, 'all')]:
    sel = (tot >= a) & (tot < b) & np.isfinite(fss)
    print(f"  {lab:>13s} {int(sel.sum()):8d} {100 * tot[sel].sum() / max(tot.sum(), 1):12.1f}% "
          f"{np.nanmean(fss[sel]) if sel.any() else np.nan:9.3f} {pooled(sel):11.3f}")
print("  'all' mean FSS = the 'both' 3×3 number that train_unet.py prints.\n"
      "  mean FSS: every window counts the same.  pooled FSS: errors of all windows added up, then divided once\n"
      "  — a window counts by how much lightning area it has.", flush=True)

# ── 1. timeline ────────────────────────────────────────────────────────────────
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
C_ILDN, C_MODEL = INK, '#eb6834'
SIZE_COL = ['#cde2fb', '#86b6ef', '#3987e5', '#184f95']
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, constrained_layout=True,
                             gridspec_kw={'height_ratios': [1.1, 1]})
a1.plot(times, tot + 1, color=C_ILDN, lw=1.3, label='ILDN')
a1.plot(times, P.sum((1, 2)) + 1, color=C_MODEL, lw=1.3, label=f'model ({label})')
a1.set_yscale('log'); a1.set_ylabel('strokes in the box\nper 12 h (+1)', color=INK2)
a1.legend(loc='upper left', frameon=False, fontsize=9, ncol=2)
for (a, b, lab), col in zip(bins, SIZE_COL):
    sel = (tot >= a) & (tot < b) & np.isfinite(fss)
    a2.scatter(times[sel], fss[sel], s=18 + 10 * bins.index((a, b, lab)), color=col, edgecolor=INK2, lw=0.4,
               label=f'{lab} ILDN strokes', zorder=3)
fa = np.isfinite(fss) & ~active
a2.scatter(times[fa], fss[fa], s=12, marker='x', color='#9b9b9b', label='no ILDN stroke (false alarm only)', zorder=2)
a2.set_ylim(-0.03, 1.03); a2.set_ylabel(f'FSS {W}×{W} of the window', color=INK2)
a2.legend(loc='upper left', frameon=False, fontsize=8, ncol=5)
for ax in (a1, a2):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(GRID)
fig.suptitle(f'When does the model match ILDN? {PERIOD.capitalize()} — {label}', color=INK)
fig.savefig(os.path.join(OUT, '1_timeline.png'), dpi=150); plt.close(fig)

# ── 2–4. case maps ───────────────────────────────────────────────────────────────
SEQ = mcolors.LinearSegmentedColormap.from_list('seq', ['#ffffff', '#cde2fb', '#86b6ef', '#3987e5', '#184f95', '#0d366b'])
OVL = mcolors.ListedColormap(['#ffffff', '#2a78d6', '#eb6834', '#b9b6ae'])   # none, hit, miss, false alarm
ext = [blon.min() - 0.125, blon.max() + 0.125, blat.min() - 0.125, blat.max() + 0.125]

def draw_cases(idx, path, title):
    idx = list(idx)
    if not idx:
        print(f"  no windows for {os.path.basename(path)}", flush=True)
        return
    fig, axs = plt.subplots(len(idx), 3, figsize=(10.5, 3.1 * len(idx)), squeeze=False, constrained_layout=True)
    for r, k in enumerate(idx):
        vmax = max(O[k].max(), P[k].max(), 2)
        norm = mcolors.LogNorm(vmin=1, vmax=vmax)
        ovl = np.zeros(O[k].shape)
        ovl[(ob[k] == 1) & (pb[k] == 1)] = 1
        ovl[(ob[k] == 1) & (pb[k] == 0)] = 2
        ovl[(ob[k] == 0) & (pb[k] == 1)] = 3
        panels = [(np.ma.masked_less(O[k], 1), SEQ, norm, f"ILDN — {int(tot[k]):,} strokes"),
                  (np.ma.masked_less(P[k], 1), SEQ, norm, f"model — {P[k].sum():,.0f} strokes"),
                  (ovl, OVL, mcolors.BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5], 4), f"FSS {W}×{W} = {fss[k]:.2f}")]
        for c, (arr, cmap, nrm, t) in enumerate(panels):
            ax = axs[r, c]
            im = ax.pcolormesh(blon, blat, arr, cmap=cmap, norm=nrm, shading='nearest')
            if lsm is not None:
                ax.contour(blon, blat, lsm, levels=[0.5], colors=INK2, linewidths=0.8)
            ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:]); ax.set_aspect('equal')
            ax.set_title((f"{times[k]:%Y-%m-%d %H}–{(times[k] + pd.Timedelta(hours=12)):%H} UTC\n" if c == 0 else '\n')
                         + t, fontsize=9, color=INK, loc='left')
            ax.tick_params(labelsize=7, colors=INK2)
            if c == 1:
                cb = fig.colorbar(im, ax=axs[r, :2], shrink=0.8, pad=0.01)
                cb.set_label('strokes per cell', fontsize=7, color=INK2); cb.ax.tick_params(labelsize=7)
    fig.legend(handles=[Patch(color='#2a78d6', label='hit (both)'), Patch(color='#eb6834', label='miss (ILDN only)'),
                        Patch(color='#b9b6ae', label='false alarm (model only)')],
               loc='lower center', ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f'{title} — {label}\n(event = ≥ {THR:g} stroke in a 0.25° cell in 12 h)', color=INK, fontsize=11)
    fig.savefig(path, dpi=130, bbox_inches='tight'); plt.close(fig)

ok = np.isfinite(fss)
big = np.where(ok & (tot >= 100))[0]
small = np.where(ok & (tot >= 10) & (tot < 100))[0]
draw_cases(big[np.argsort(fss[big])[::-1][:6]], os.path.join(OUT, '2_cases_high.png'),
           'Highest FSS (windows with ≥ 100 ILDN strokes)')
draw_cases(big[np.argsort(fss[big])[:6]], os.path.join(OUT, '3_cases_low.png'),
           'Lowest FSS among real storms (≥ 100 ILDN strokes)')
if len(small):
    pick = small[np.argsort(fss[small])][np.linspace(0, len(small) - 1, min(6, len(small))).astype(int)]
    draw_cases(pick, os.path.join(OUT, '4_cases_small.png'), 'Small events (10–99 ILDN strokes), worst → best')
print(f"\nFigures → {OUT}", flush=True)
