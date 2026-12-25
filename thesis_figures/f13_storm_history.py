"""
Figure 13: does looking into the past help, and how far back?

The U-Net is trained again with the inputs of the previous windows stacked next to those of the current one
(train_unet.py --lags N: the current window + the N − 1 windows before it, i.e. (N − 1) × 12 h of history). The
model still never sees lightning: the "past" is the weather inputs (ERA5, IMERG, cloud tops) of earlier windows.
A control run (--lag-control) has the same number of inputs, but the earlier slots hold inputs of RANDOM other
windows: if the real history beats the control, the gain comes from the history and not from a bigger model.

One panel: FSS (3 × 3 cells) on the test year against the hours of history the model sees (0 h = the final
model). The gain over the final model, compared window by window (paired), is printed and given in the caption:
an interval that crosses zero = no significant gain. Several seeds of one setting are averaged window by window.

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
from thesis_figures.f10_case_studies import F10_CLASSES, _SEASON   # lightning classes and seasons as Figure 10

# ── settings for this figure ────────────────────────────────────────────────────────────────
F13_SCALE = 3                           # FSS neighbourhood (cells)
F13_COLOURS = {'history': '#519F3E', 'control': '#8C8C8C'}   # the U-Net's green; control grey
F13_SHOW_CONTROL = False                # True: also the control run (random past inputs) as a grey square
# baselines as horizontal lines (they see no past weather; persistence IS the past: the previous window's lightning)
F13_BASELINES = []                      # none; e.g. [('CAPE × P', '#3B76B0', '--'), ('Persistence', '#EE8636', '-.')]
F13_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']
F13_SPLIT_WINDOWS = 2                   # (b): the run split by season and lightning class (2 windows = 12 h of past
                                        #      inputs); None = the run with the largest gain in (a)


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
    hist = sorted(k for k in res if not k[1] and k != (1, False))
    ctrl = sorted(k for k in res if k[1]) if F13_SHOW_CONTROL else []
    if not hist:
        raise Missing('runs with real storm history (train_unet.py --lags 2, 3, 4)')
    # (b) one run split by season and by lightning class (classes: as Figure 10, over the test windows with lightning)
    ks = (F13_SPLIT_WINDOWS, False) if (F13_SPLIT_WINDOWS, False) in res else max(hist, key=lambda k: res[k]['gain'][0])
    tot = obs.sum((1, 2))
    f_u = fss_series(obs, c['M']['U-Net'])
    has = (tot > 0) & np.isfinite(f_u)
    mon = pd.DatetimeIndex(c['times']).month
    cats = [(sn, np.array([_SEASON[m] == sn for m in mon])) for sn in ['DJF', 'MAM', 'JJA', 'SON']]
    for key, lab, (p0, p1) in F10_CLASSES:
        lo, hi = np.percentile(tot[has], [p0, p1])
        cats.append((lab, has & (tot >= lo) & ((tot <= hi) if p1 >= 100 else (tot < hi))))
    split = {}
    print(f"    gain with {hours(ks[0])} h of past inputs, by season and lightning class:")
    for lab, sel in cats:
        m = sel & np.isfinite(s[ks]) & np.isfinite(base)
        split[lab] = {'gain': paired_ci(s[ks][m], base[m], blocks[m]), 'n': int(m.sum()),
                      'fss_final': float(np.mean(base[m])) if m.any() else np.nan}
        g = split[lab]['gain']
        print(f"      {lab:<9} {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]   ({m.sum()} windows, FSS of the final model "
              f"{split[lab]['fss_final']:.2f})", flush=True)
    NUMBERS['F13']['split_hours'] = hours(ks[0])
    NUMBERS['F13']['split'] = {k: {'gain': [float(x) for x in v['gain']], 'n': v['n'], 'fss_final': v['fss_final']}
                               for k, v in split.items()}
    serif = next((f for f in F13_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9,
          'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8, 'axes.titlesize': 9.5}
    col = F13_COLOURS['history']
    ebar = dict(ecolor='black', elinewidth=0.9, capsize=3, zorder=3)
    with plt.rc_context(rc):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(W2, 3.0), gridspec_kw={'width_ratios': [1, 1.9], 'wspace': 0.3})
        # (a) gain against hours of past inputs
        x = np.array([hours(n) for n, _ in hist])
        g = np.array([res[k]['gain'] for k in hist])
        ax.errorbar(x, g[:, 0], yerr=[g[:, 0] - g[:, 1], g[:, 2] - g[:, 0]], fmt='o-', color=col, ms=5, lw=1.3, **ebar)
        if ctrl:
            xc = np.array([hours(n) for n, _ in ctrl]) + 1.0
            gc = np.array([res[k]['gain'] for k in ctrl])
            ax.errorbar(xc, gc[:, 0], yerr=[gc[:, 0] - gc[:, 1], gc[:, 2] - gc[:, 0]], fmt='s',
                        color=F13_COLOURS['control'], ms=5, label='Control: random past inputs', **ebar)
            ax.legend(loc='best', framealpha=0.9)
        ax.axhline(0, color='0.3', lw=0.9, zorder=1)
        ax.set_xticks(x); ax.set_xlim(x.min() - 6, x.max() + 6)
        ax.set_xlabel('Hours of past inputs the model sees')
        ax.set_ylabel('FSS gain over the final model')
        ax.set_title('(a) Gain by hours of past inputs', pad=4)
        # (b) the same gain for one run, by season and by lightning class
        labs = [lab for lab, _ in cats]
        xb = np.array(list(range(4)) + [5 + 1.3 * i for i in range(len(labs) - 4)])   # room for the class names
        gb = np.array([split[lab]['gain'] for lab in labs])
        bx.errorbar(xb, gb[:, 0], yerr=[gb[:, 0] - gb[:, 1], gb[:, 2] - gb[:, 0]], fmt='o', color=col, ms=5, **ebar)
        bx.axhline(0, color='0.3', lw=0.9, zorder=1)
        bx.axvline(4, color='0.75', lw=0.8, ls=':')
        bx.set_xticks(xb); bx.set_xticklabels(labs)
        bx.set_xlim(-0.6, xb[-1] + 0.6)
        for x0, x1, txt in [(0, 3, 'Season'), (5, xb[-1], 'Lightning activity')]:
            bx.text((x0 + x1) / 2, -0.17, txt, transform=bx.get_xaxis_transform(), ha='center', va='top', fontsize=9)
        bx.set_ylabel('FSS gain over the final model')
        bx.set_title(f'(b) Gain with {hours(ks[0])} h of past inputs', pad=4)
        for a_ in (ax, bx):
            a_.yaxis.grid(True, ls='--', color='0.85', lw=0.6, zorder=0); a_.set_axisbelow(True)
    te = c['te_years']
    fss_txt = '; '.join(f"{hours(n)} h: {res[(n, False)]['fss'][0]:.2f}" for n, ct in res if not ct)
    split_txt = '; '.join(f"{lab} {split[lab]['gain'][0]:+.3f} [{split[lab]['gain'][1]:+.3f}, {split[lab]['gain'][2]:+.3f}]"
                          for lab in labs)
    save(fig, 'F13_storm_history',
         f"Does looking into the past help? The U-Net trained with the inputs of the previous {D.agg}-h windows stacked "
         "next to those of the current window, compared with the final model (which sees only the current window), "
         f"window by window on the {int(common.sum())} windows of the test year{'s' if len(te) > 1 else ''} "
         f"{', '.join(map(str, te))} that every run covers. The model never sees lightning; the past is the weather "
         f"inputs of earlier windows. (a) Gain in FSS ({F13_SCALE} × {F13_SCALE} cells) over the final model; FSS: "
         f"{fss_txt}. (b) The gain with {hours(ks[0])} h of past inputs by season and by lightning activity (the "
         "classes of Figure 10: weak, regular and extreme by the number of strokes observed in the domain): "
         f"{split_txt}. "
         + ("Squares: a control run with the same number of inputs, filled with inputs of random other windows. "
            if ctrl else "")
         + f"Error bars: 95 % intervals from resampling {BLOCK_DAYS}-day blocks; an interval that crosses zero means "
         "no significant gain. Runs with several random seeds are averaged window by window.")

ITEM, make = 'F13', F13_storm_history

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
