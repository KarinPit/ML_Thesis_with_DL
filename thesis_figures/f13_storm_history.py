"""
Figure 13: does looking into the past help, and how far back?

The U-Net is trained again with the inputs of the previous windows stacked next to those of the current one
(train_unet.py --lags N: the current window + the N − 1 windows before it, i.e. (N − 1) × 12 h of history). The
model still never sees lightning: the "past" is the weather inputs (ERA5, IMERG, cloud tops) of earlier windows.
A control run (--lag-control) has the same number of inputs, but the earlier slots hold inputs of RANDOM other
windows: if the real history beats the control, the gain comes from the history and not from a bigger model.

(a) FSS (3 × 3 cells) on the test year against the hours of history the model sees (0 h = the final model).
(b) The gain in FSS over the final model, window by window (paired); an interval that crosses zero = no
    significant gain. Several seeds of one setting are averaged window by window.

Train the runs first (on EC2, from the repo folder, one after the other; the final model is not touched):
    python train_unet.py --inputs ours+burq+ir --lags 2                  # 12 h of history
    python train_unet.py --inputs ours+burq+ir --lags 3                  # 24 h
    python train_unet.py --inputs ours+burq+ir --lags 4                  # 36 h
    python train_unet.py --inputs ours+burq+ir --lags 3 --lag-control    # control: 24 h of random "history"
Each writes unet_12h_poisson_inoursburqir_lags<N>[ctrl]_ALL_predictions.nc next to the main predictions file;
this figure finds them by name (also extra seeds: …_lags3_seed14_…, and the final model's seeds of Figure 15).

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
F13_COLOURS = {'history': '#519F3E', 'control': '#8C8C8C'}   # the U-Net's green; control grey
F13_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']


def _runs(D):
    """{(n_windows, control): [prediction files]} — the final model (and its seeds) is (1, False)"""
    m = re.match(r'(.+)_(OND|ALL|M\d+)_predictions\.nc$', os.path.basename(D.pred_path))
    if not m:
        raise Missing(f'a predictions file named like unet_…_ALL_predictions.nc (got {os.path.basename(D.pred_path)})')
    base, season = m.groups()
    folder = os.path.dirname(D.pred_path)
    runs = {(1, False): [D.pred_path] + sorted(glob.glob(os.path.join(folder, f'{base}_seed*_{season}_predictions.nc')))}
    for f in sorted(glob.glob(os.path.join(folder, f'{base}_lags*_{season}_predictions.nc'))):
        mm = re.match(rf'{re.escape(base)}_lags(\d+)(ctrl)?(?:_seed\d+)?_{season}_predictions\.nc$', os.path.basename(f))
        if mm:
            runs.setdefault((int(mm.group(1)), bool(mm.group(2))), []).append(f)
    return dict(sorted(runs.items()))


def F13_storm_history(D):
    c = D.core()
    runs = _runs(D)
    if len(runs) < 2:
        raise Missing('runs with storm history (train them first: python train_unet.py --inputs ours+burq+ir '
                      '--lags 2, then --lags 3, --lags 4 and --lags 3 --lag-control)')
    preds = {k: [xr.open_dataset(f)['pred_count'].reindex(time=c['times']).values for f in fs] for k, fs in runs.items()}
    common = np.ones(len(c['times']), bool)                  # windows every run has (history needs earlier windows)
    for ps in preds.values():
        for p in ps:
            common &= np.isfinite(p).all(axis=(1, 2))
    obs, blocks = c['obs'], c['blocks']
    s = {k: np.nanmean([fss_series(obs, np.nan_to_num(p), w=F13_SCALE, valid=common) for p in ps], axis=0)
         for k, ps in preds.items()}
    base = s[(1, False)]
    hours = lambda n: (n - 1) * D.agg
    res = {}
    print(f"\n  F13: FSS ({F13_SCALE} × {F13_SCALE}) on {int(common.sum())} test windows that every run has")
    for k, v in s.items():
        n, ctrl = k
        res[k] = {'fss': mean_ci(v, blocks), 'gain': paired_ci(v, base, blocks) if k != (1, False) else (0.0, 0.0, 0.0),
                  'seeds': len(preds[k]), 'files': [os.path.basename(f) for f in runs[k]]}
        f, g = res[k]['fss'], res[k]['gain']
        print(f"    {hours(n):>3} h of {'random (control)' if ctrl else 'real'} history ({n} window{'s' if n > 1 else ''}, "
              f"{len(preds[k])} seed{'s' if len(preds[k]) > 1 else ''}):  FSS {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}]"
              + (f"   gain {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]" if k != (1, False) else "   (final model)"), flush=True)
    NUMBERS['F13'] = {f"{hours(n)} h {'control' if ct else 'history'}": {a: ([float(x) for x in b] if isinstance(b, tuple)
                      else b) for a, b in v.items()} for (n, ct), v in res.items()}
    serif = next((f for f in F13_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9,
          'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8, 'axes.titlesize': 9.5}
    hist = sorted(k for k in res if not k[1])
    ctrl = sorted(k for k in res if k[1])
    xt = sorted({hours(n) for n, _ in res})
    dx = 0.012 * max(xt[-1], 12)                              # small offset so control and history do not overlap
    with plt.rc_context(rc):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(W2, 2.9), gridspec_kw={'wspace': 0.32})
        for keys, col, mk, lab, off in [(hist, F13_COLOURS['history'], 'o', 'U-Net with past inputs', 0),
                                        (ctrl, F13_COLOURS['control'], 's', 'Control: random past inputs', dx)]:
            if not keys:
                continue
            x = np.array([hours(n) for n, _ in keys]) + off
            f = np.array([res[k]['fss'] for k in keys])
            ax.errorbar(x, f[:, 0], yerr=[f[:, 0] - f[:, 1], f[:, 2] - f[:, 0]], fmt=mk + ('-' if keys is hist else ''),
                        color=col, ms=5, lw=1.3, ecolor='black', elinewidth=0.9, capsize=3, label=lab, zorder=3)
            gk = [k for k in keys if k != (1, False)]
            if gk:
                xg = np.array([hours(n) for n, _ in gk]) + off
                g = np.array([res[k]['gain'] for k in gk])
                bx.errorbar(xg, g[:, 0], yerr=[g[:, 0] - g[:, 1], g[:, 2] - g[:, 0]], fmt=mk, color=col, ms=5,
                            ecolor='black', elinewidth=0.9, capsize=3, zorder=3)
        bx.axhline(0, color='0.3', lw=0.9)
        for a in (ax, bx):
            a.set_xticks(xt); a.set_xlabel('Hours of past inputs the model sees')
            a.set_xlim(xt[0] - 0.08 * max(xt[-1], 12), xt[-1] + 0.08 * max(xt[-1], 12))
            a.yaxis.grid(True, ls='--', color='0.85', lw=0.6, zorder=0); a.set_axisbelow(True)
        ax.set_ylabel(f'FSS ({F13_SCALE} × {F13_SCALE} cells)')
        bx.set_ylabel('FSS gain over the final model')
        ax.set_title('(a) FSS', pad=4); bx.set_title('(b) Gain from the past inputs', pad=4)
        ax.legend(loc='best', framealpha=0.9)
    te = c['te_years']
    save(fig, 'F13_storm_history',
         f"Does looking into the past help? The U-Net trained with the inputs of the previous {D.agg}-h windows stacked "
         f"next to those of the current window (0 h: the final model, which sees only the current window). The model "
         "never sees lightning; the past is the weather inputs of earlier windows. Squares: control runs with the same "
         "number of inputs, filled with inputs of random other windows. (a) FSS "
         f"({F13_SCALE} × {F13_SCALE} cells) on the {int(common.sum())} windows of the test year"
         f"{'s' if len(te) > 1 else ''} {', '.join(map(str, te))} that every run covers; (b) its gain over the final "
         f"model, window by window. Error bars: 95 % intervals from resampling {BLOCK_DAYS}-day blocks; an interval "
         "that crosses zero in (b) means no significant gain. Runs with several random seeds are averaged window by "
         "window.")

ITEM, make = 'F13', F13_storm_history

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
