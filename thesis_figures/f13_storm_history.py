"""
Figure 13: what do inputs from the past add — and how good is the model with ONLY old inputs (a forecast)?

Two experiments, each a set of extra training runs of the final model's settings (the model never sees lightning):
  forecast  (train_unet.py --lead K):  the model sees ONLY the inputs of K windows earlier (K × 12 h before),
            nothing from the window whose lightning it predicts — how fast does the skill fall with older inputs?
  history   (train_unet.py --lags N):  the current window's inputs + those of the N − 1 windows before it —
            do earlier inputs add anything to the current ones?
One panel: FSS (3 × 3 cells) on the test year against how old the inputs are (F13_SHOW = ['forecast']; add
'history' for a second line). 0 h = the final model (inputs of the predicted window). The change from the final
model, window by window, is printed and given in the caption. Error bars: 95 % block-bootstrap intervals.
Several seeds of one setting are averaged window by window.

Train the runs first (on EC2, from the repo folder, one after the other; the final model is not touched):
    python train_unet.py --inputs ours+burq+ir --lead 1      # only inputs from 12 h before
    python train_unet.py --inputs ours+burq+ir --lead 2      # 24 h before
    python train_unet.py --inputs ours+burq+ir --lead 3      # 36 h before
  (history, optional: --lags 2 / 3 / 4)
Each writes unet_12h_poisson_inoursburqir_lead<K>_ALL_predictions.nc (…_lags<N>_… for history) next to the
main predictions file; this figure finds them by name.

Run just this item:
    python -m thesis_figures.f13_storm_history --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys, re, glob
if __package__ in (None, ''):          # also works as: python thesis_figures/f13_storm_history.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from matplotlib import font_manager

# ── settings for this figure ────────────────────────────────────────────────────────────────
F13_SCALE = 3                           # FSS neighbourhood (cells)
F13_SHOW = ['forecast']                 # which experiments to draw, if their runs exist; also 'history'
F13_LABELS = {'forecast': 'Only inputs from that long before', 'history': 'Current inputs + that much past'}
F13_COLOURS = {'forecast': '#C45A2A', 'history': '#519F3E'}
F13_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']


def _runs(D):
    """{(experiment, k): [prediction files]}: ('final', 0), ('forecast', K) for --lead K, ('history', N) for
    --lags N, ('control', N) for --lags N --lag-control; extra seeds of a setting are added to its list"""
    m = re.match(r'(.+)_(OND|ALL|M\d+)_predictions\.nc$', os.path.basename(D.pred_path))
    if not m:
        raise Missing(f'a predictions file named like unet_…_ALL_predictions.nc (got {os.path.basename(D.pred_path)})')
    base, season = m.groups()
    folder = os.path.dirname(D.pred_path)
    runs = {('final', 0): [D.pred_path] + sorted(glob.glob(os.path.join(folder, f'{base}_seed*_{season}_predictions.nc')))}
    pat = re.compile(rf'{re.escape(base)}(?:_lags(\d+)(ctrl)?)?(?:_lead(\d+))?(?:_seed\d+)?_{season}_predictions\.nc$')
    for f in sorted(glob.glob(os.path.join(folder, f'{base}_l*_{season}_predictions.nc'))):
        mm = pat.match(os.path.basename(f))
        if not mm or not (mm.group(1) or mm.group(3)):
            continue
        lags, ctrl, lead = int(mm.group(1) or 1), bool(mm.group(2)), int(mm.group(3) or 0)
        if lead and lags == 1:
            key = ('forecast', lead)
        elif lags > 1 and not lead:
            key = ('control' if ctrl else 'history', lags)
        else:
            continue                                         # combinations are not drawn
        runs.setdefault(key, []).append(f)
    return runs


def F13_storm_history(D):
    c = D.core()
    runs = {k: v for k, v in _runs(D).items() if k[0] == 'final' or k[0] in F13_SHOW}   # only what is drawn
    if len(runs) < 2:
        raise Missing('runs with older inputs (train them first: python train_unet.py --inputs ours+burq+ir --lead 1, '
                      'then --lead 2 and --lead 3)')
    preds = {k: [xr.open_dataset(f)['pred_count'].reindex(time=c['times']).values for f in fs] for k, fs in runs.items()}
    common = np.ones(len(c['times']), bool)                  # windows every run has (older inputs need earlier windows)
    for ps in preds.values():
        for p in ps:
            common &= np.isfinite(p).all(axis=(1, 2))
    obs, blocks = c['obs'], c['blocks']
    s = {k: np.nanmean([fss_series(obs, np.nan_to_num(p), w=F13_SCALE, valid=common) for p in ps], axis=0)
         for k, ps in preds.items()}
    base = s[('final', 0)]
    hours = lambda k: 0 if k[0] == 'final' else (k[1] if k[0] == 'forecast' else k[1] - 1) * D.agg
    res = {}
    print(f"\n  F13: FSS ({F13_SCALE} × {F13_SCALE}) on {int(common.sum())} test windows that every run has")
    for k in sorted(s, key=lambda k: (k[0], k[1])):
        v = s[k]
        res[k] = {'hours': hours(k), 'fss': mean_ci(v, blocks),
                  'change': paired_ci(v, base, blocks) if k != ('final', 0) else (0.0, 0.0, 0.0), 'seeds': len(preds[k])}
        f, g = res[k]['fss'], res[k]['change']
        what = {'final': 'final model (current inputs)', 'forecast': f'only inputs from {hours(k)} h before',
                'history': f'current + {hours(k)} h of past inputs', 'control': f'current + {hours(k)} h of RANDOM inputs'}
        print(f"    {what[k[0]]:<36} ({len(preds[k])} seed{'s' if len(preds[k]) > 1 else ''}):  FSS {f[0]:.3f} "
              f"[{f[1]:.3f}, {f[2]:.3f}]" + (f"   change {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]" if k[0] != 'final' else ''),
              flush=True)
    NUMBERS['F13'] = {f"{k[0]} {res[k]['hours']} h": {'fss': [float(x) for x in res[k]['fss']],
                                                     'change': [float(x) for x in res[k]['change']],
                                                     'seeds': res[k]['seeds']} for k in res}
    keys = [('final', 0)] + sorted((k for k in res if k[0] in F13_SHOW), key=lambda k: (k[0], k[1]))
    if len(keys) < 2:
        raise Missing(f"runs of the experiments {F13_SHOW} (train_unet.py --lead 1, 2, 3)")
    serif = next((f for f in F13_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9,
          'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(W1, 2.9))
        xt = {0}
        for exp in F13_SHOW:
            ek = [('final', 0)] + sorted((k for k in res if k[0] == exp), key=lambda k: k[1])
            if len(ek) < 2:
                continue
            x = np.array([res[k]['hours'] for k in ek]); xt |= set(x.tolist())
            f = np.array([res[k]['fss'] for k in ek])
            ax.errorbar(x, f[:, 0], yerr=[f[:, 0] - f[:, 1], f[:, 2] - f[:, 0]], fmt='o-', color=F13_COLOURS[exp],
                        ms=4.5, lw=1.3, ecolor='black', elinewidth=0.9, capsize=3, zorder=3, label=F13_LABELS[exp])
        xt = sorted(xt)
        ax.set_xticks(xt); ax.set_xlim(xt[0] - 4, xt[-1] + 4)
        ax.set_xlabel('Age of the inputs (hours before the predicted window)' if F13_SHOW == ['forecast'] else 'Hours')
        ax.set_ylabel(f'FSS ({F13_SCALE} × {F13_SCALE} cells)')
        ax.yaxis.grid(True, ls='--', color='0.85', lw=0.6, zorder=0); ax.set_axisbelow(True)
        if len(F13_SHOW) > 1:                            # one line needs no legend
            ax.legend(loc='best', framealpha=0.9)
    te = c['te_years']
    line = lambda exp: '; '.join(f"{res[k]['hours']} h: {res[k]['fss'][0]:.2f}, change {res[k]['change'][0]:+.3f} "
                                 f"[{res[k]['change'][1]:+.3f}, {res[k]['change'][2]:+.3f}]"
                                 for k in sorted((k for k in res if k[0] == exp), key=lambda k: k[1]))
    exps = [e for e in F13_SHOW if any(k[0] == e for k in res)]
    save(fig, 'F13_storm_history',
         "How fast does the skill fall when the model only sees older inputs? FSS "
         f"({F13_SCALE} × {F13_SCALE} cells) of the U-Net retrained with the final model's settings but with the inputs "
         f"of an earlier {D.agg}-h window only (a forecast: nothing from the window whose lightning is predicted; the "
         f"model never sees lightning), on the {int(common.sum())} windows of the test year{'s' if len(te) > 1 else ''} "
         f"{', '.join(map(str, te))} that every run covers. 0 h is the final model, which sees the inputs of the "
         f"predicted window ({res[('final', 0)]['fss'][0]:.2f}). "
         + ('. '.join(f"{F13_LABELS[e]}: {line(e)}" for e in exps) if len(exps) > 1 else line(exps[0]))
         + f" (change from the final model, window by window, with its 95 % interval). Error bars: 95 % intervals "
         f"from resampling {BLOCK_DAYS}-day blocks.")

ITEM, make = 'F13', F13_storm_history

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
