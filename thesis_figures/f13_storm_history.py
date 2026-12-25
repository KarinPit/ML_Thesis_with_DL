"""
Figure 13: what do inputs from the past add — and how good is the model with ONLY old inputs (a forecast)?

Two experiments, each a set of extra training runs of the final model's settings (the model never sees lightning):
  forecast  (train_unet.py --lead K):  the model sees ONLY the inputs of K windows earlier (K × 12 h before),
            nothing from the window whose lightning it predicts — how fast does the skill fall with older inputs?
  history   (train_unet.py --lags N):  the current window's inputs + those of the N − 1 windows before it —
            do earlier inputs add anything to the current ones?
(a) FSS (3 × 3 cells) on the test year against hours: for the forecast, how old the inputs are; for the history,
    how far back the extra inputs go. 0 h = the final model (current inputs only), common to both lines.
(b) The change in FSS from the final model, window by window (paired), for one run (F13_SPLIT, default: inputs
    12 h old only), by season and by lightning activity (the classes of Figure 10).
Error bars: 95 % block-bootstrap intervals. Several seeds of one setting are averaged window by window.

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
from thesis_figures.f10_case_studies import F10_CLASSES, _SEASON   # lightning classes and seasons as Figure 10

# ── settings for this figure ────────────────────────────────────────────────────────────────
F13_SCALE = 3                           # FSS neighbourhood (cells)
F13_SHOW = ['forecast', 'history']      # which experiments to draw in (a), if their runs exist
F13_LABELS = {'forecast': 'Only inputs from that long before', 'history': 'Current inputs + that much past'}
F13_COLOURS = {'forecast': '#C45A2A', 'history': '#519F3E'}
F13_SPLIT = ('forecast', 1)             # (b): ('forecast', K) = --lead K, or ('history', N) = --lags N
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
    runs = _runs(D)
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
    # (b) one run split by season and by lightning class (classes: as Figure 10, over the test windows with lightning)
    ks = F13_SPLIT if F13_SPLIT in res else next((k for k in [('forecast', 1), ('history', 2)] if k in res),
                                                  next(k for k in res if k != ('final', 0)))
    tot = obs.sum((1, 2))
    f_u = fss_series(obs, c['M']['U-Net'])
    has = (tot > 0) & np.isfinite(f_u)
    mon = pd.DatetimeIndex(c['times']).month
    cats = [(sn, np.array([_SEASON[m] == sn for m in mon])) for sn in ['DJF', 'MAM', 'JJA', 'SON']]
    for key, lab, (p0, p1) in F10_CLASSES:
        lo, hi = np.percentile(tot[has], [p0, p1])
        cats.append((lab, has & (tot >= lo) & ((tot <= hi) if p1 >= 100 else (tot < hi))))
    split = {}
    what_b = (f'only inputs from {hours(ks)} h before' if ks[0] == 'forecast' else
              f'current + {hours(ks)} h of past inputs')
    print(f"    change from the final model with {what_b}, by season and lightning class:")
    for lab, sel in cats:
        m = sel & np.isfinite(s[ks]) & np.isfinite(base)
        split[lab] = {'change': paired_ci(s[ks][m], base[m], blocks[m]), 'n': int(m.sum()),
                      'fss_final': float(np.mean(base[m])) if m.any() else np.nan,
                      'fss_run': float(np.mean(s[ks][m])) if m.any() else np.nan}
        g = split[lab]['change']
        print(f"      {lab:<9} {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]   ({m.sum()} windows; FSS {split[lab]['fss_final']:.2f}"
              f" → {split[lab]['fss_run']:.2f})", flush=True)
    NUMBERS['F13']['split_run'] = what_b
    NUMBERS['F13']['split'] = {k: {'change': [float(x) for x in v['change']], 'n': v['n'], 'fss_final': v['fss_final'],
                                   'fss_run': v['fss_run']} for k, v in split.items()}
    serif = next((f for f in F13_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9,
          'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8, 'axes.titlesize': 9.5}
    ebar = dict(ecolor='black', elinewidth=0.9, capsize=3, zorder=3)
    with plt.rc_context(rc):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(W2, 3.0), gridspec_kw={'width_ratios': [1, 1.9], 'wspace': 0.3})
        # (a) FSS against hours, one line per experiment, all starting at the final model (0 h)
        xt = {0}
        for exp in F13_SHOW:
            keys = sorted((k for k in res if k[0] == exp), key=lambda k: k[1])
            if not keys:
                continue
            keys = [('final', 0)] + keys
            x = np.array([res[k]['hours'] for k in keys]); xt |= set(x.tolist())
            f = np.array([res[k]['fss'] for k in keys])
            off = 0.6 if exp == 'history' else -0.6                      # side by side where they share an hour
            ax.errorbar(x + off, f[:, 0], yerr=[f[:, 0] - f[:, 1], f[:, 2] - f[:, 0]], fmt='o-',
                        color=F13_COLOURS[exp], ms=4.5, lw=1.3, label=F13_LABELS[exp], **ebar)
        xt = sorted(xt)
        ax.set_xticks(xt); ax.set_xlim(xt[0] - 4, xt[-1] + 4)
        ax.set_xlabel('Hours'); ax.set_ylabel(f'FSS ({F13_SCALE} × {F13_SCALE} cells)')
        ax.set_title('(a) FSS', pad=4)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.1), ncol=1, frameon=False, borderaxespad=0)
        # (b) change from the final model for one run, by season and by lightning class
        labs = [lab for lab, _ in cats]
        xb = np.array(list(range(4)) + [5 + 1.3 * i for i in range(len(labs) - 4)])   # room for the class names
        gb = np.array([split[lab]['change'] for lab in labs])
        bx.errorbar(xb, gb[:, 0], yerr=[gb[:, 0] - gb[:, 1], gb[:, 2] - gb[:, 0]], fmt='o',
                    color=F13_COLOURS['forecast' if ks[0] == 'forecast' else 'history'], ms=5, **ebar)
        bx.axhline(0, color='0.3', lw=0.9, zorder=1)
        bx.axvline(4, color='0.75', lw=0.8, ls=':')
        bx.set_xticks(xb); bx.set_xticklabels(labs)
        bx.set_xlim(-0.6, xb[-1] + 0.6)
        for x0, x1, txt in [(0, 3, 'Season'), (5, xb[-1], 'Lightning activity')]:
            bx.text((x0 + x1) / 2, -0.17, txt, transform=bx.get_xaxis_transform(), ha='center', va='top', fontsize=9)
        bx.set_ylabel('FSS change from the final model')
        bx.set_title(f"(b) {what_b[0].upper() + what_b[1:]}", pad=4)
        for a_ in (ax, bx):
            a_.yaxis.grid(True, ls='--', color='0.85', lw=0.6, zorder=0); a_.set_axisbelow(True)
    te = c['te_years']
    line = lambda exp: '; '.join(f"{res[k]['hours']} h: {res[k]['fss'][0]:.2f} (change {res[k]['change'][0]:+.3f} "
                                 f"[{res[k]['change'][1]:+.3f}, {res[k]['change'][2]:+.3f}])"
                                 for k in sorted((k for k in res if k[0] == exp), key=lambda k: k[1]))
    exps = [e for e in F13_SHOW if any(k[0] == e for k in res)]
    split_txt = '; '.join(f"{lab} {split[lab]['change'][0]:+.3f} [{split[lab]['change'][1]:+.3f}, "
                          f"{split[lab]['change'][2]:+.3f}]" for lab in labs)
    save(fig, 'F13_storm_history',
         "What do inputs from the past add? The U-Net retrained with the final model's settings, but with inputs "
         + (f"only from an earlier {D.agg}-h window (a forecast: nothing from the window whose lightning is predicted)"
            if 'forecast' in exps else "") + (" or " if len(exps) > 1 else "")
         + (f"with the inputs of the previous {D.agg}-h windows added to the current ones" if 'history' in exps else "")
         + "; the model never sees lightning. "
         f"(a) FSS ({F13_SCALE} × {F13_SCALE} cells) on the {int(common.sum())} windows of the test year"
         f"{'s' if len(te) > 1 else ''} {', '.join(map(str, te))} that every run covers; 0 h is the final model "
         f"({res[('final', 0)]['fss'][0]:.2f}). "
         + ('. '.join(f"{F13_LABELS[e]}: {line(e)}" for e in exps)) + ". "
         f"(b) The change in FSS from the final model, window by window, with {what_b}, by season and by lightning "
         f"activity (the classes of Figure 10): {split_txt}. Error bars: 95 % intervals from resampling "
         f"{BLOCK_DAYS}-day blocks; an interval that crosses zero in (b) means no significant change.")

ITEM, make = 'F13', F13_storm_history

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
