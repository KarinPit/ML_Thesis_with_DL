"""
Figure 13: storm history (previous windows as inputs)

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f13_storm_history [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f13_storm_history.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def _lag_group(D, patterns, c):
    files = []
    for pat in patterns:
        files += sorted(glob.glob(D.path(pat))) if pat != '{main}' else [D.pred_path]
    files = [f for f in dict.fromkeys(files) if os.path.exists(f)]
    out_ = []
    for f in files:
        x = xr.open_dataset(f)
        out_.append(x.reindex(time=c['times'])['pred_count'].values)
    return files, out_


def F13_storm_history(D):
    c = D.core()
    groups = {}
    for name, pats in LAG_RUNS.items():
        files, preds = _lag_group(D, pats, c)
        print(f"    {name}: {len(files)} file(s) " + ', '.join(os.path.basename(f) for f in files), flush=True)
        if preds:
            groups[name] = preds
    if '3 windows' not in groups:
        raise Missing("predictions of the 3-window model (LAG_RUNS['3 windows'])")
    common = np.ones(len(c['times']), bool)
    for preds in groups.values():
        for pr in preds:
            common &= np.isfinite(pr).all(axis=(1, 2))
    fig = plt.figure(figsize=(W2, 2.7))
    has_c = os.path.exists(D.path(LAG_CKPT)) and os.path.exists(D.path(LAG_CKPT) + '.json')
    gs = fig.add_gridspec(1, 3 if has_c else 2, width_ratios=[1.3, 1, 1] if has_c else [1.3, 1], wspace=0.6)
    ax, bx = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    stats = {}
    for name, preds in groups.items():
        mm, lo, hi = [], [], []
        for s in SCALES:
            per_seed = np.array([fss_series(c['obs'], np.nan_to_num(pr), w=s, valid=common) for pr in preds])
            v = np.nanmean(per_seed, axis=0)
            m, l, h = mean_ci(v, c['blocks'])
            mm.append(m); lo.append(l); hi.append(h)
        ax.plot(SCALES, mm, '-o', ms=2.5, lw=1.2, color=COL[name], label=f'{name} ({len(preds)} seed{"s" if len(preds) > 1 else ""})')
        ax.fill_between(SCALES, lo, hi, color=COL[name], alpha=0.18, lw=0)
        stats[name] = {'fss_by_scale': dict(zip(map(str, SCALES), np.round(mm, 4).tolist())), 'n_seeds': len(preds)}
    ax.set_xticks(SCALES); ax.set_ylim(0, 1); ax.set_xlabel('neighbourhood size (cells)'); ax.set_ylabel('FSS (≥ 1 stroke)')
    ax.legend(loc='lower right'); letter(ax, 'a')
    one = np.nanmean([fss_series(c['obs'], np.nan_to_num(p), valid=common) for p in groups['1 window']], axis=0)
    three = np.nanmean([fss_series(c['obs'], np.nan_to_num(p), valid=common) for p in groups['3 windows']], axis=0)
    diff = three - one
    pg = period_groups(c['months'])
    labs = [g[0] for g in pg] + ['all']
    for j, sel in enumerate([g[1] for g in pg] + [np.ones(len(diff), bool)]):
        mu, l, h = mean_ci(diff[sel], c['blocks'][sel])
        bx.errorbar(j, mu, yerr=[[mu - l], [h - mu]] if np.isfinite(l) else None, fmt='o', color=COL['3 windows'],
                    ms=4, capsize=2, lw=1)
        stats[f'gain_{labs[j]}'] = [float(mu), float(l), float(h)]
    bx.axhline(0, color='0.3', lw=0.7)
    bx.set_xticks(range(len(labs))); bx.set_xticklabels(labs)
    bx.set_ylabel('FSS gain: 3 windows − 1 window'); letter(bx, 'b')
    if has_c:
        cx = fig.add_subplot(gs[2])
        meta = json.load(open(D.path(LAG_CKPT) + '.json'))
        n_l = int(meta.get('n_lags', 3))
        mc = ModelCtx(D, ckpt_path=D.path(LAG_CKPT), n_lags=n_l)
        iv, Xv = mc.inputs(c['idx_va']); it, Xt = mc.inputs(c['idx_te'])
        ltg = c['ltg_all']; pv = mc.rate(Xv)
        base = np.nanmean(fss_series(ltg[it], calibrate(pv, ltg[iv], mc.rate(Xt))))
        nf = len(mc.feats)
        rng = np.random.default_rng(11)
        slot_names = [f'−{D.agg * (n_l - 1 - s)} h' if s < n_l - 1 else '0 h' for s in range(n_l)]
        drops = []
        for s in range(n_l):
            d = []
            for _ in range(N_PERM):
                Xp = Xt.copy()
                Xp[:, s * nf:(s + 1) * nf] = Xt[rng.permutation(len(Xt)), s * nf:(s + 1) * nf]
                d.append(base - np.nanmean(fss_series(ltg[it], calibrate(pv, ltg[iv], mc.rate(Xp)))))
            drops.append((np.mean(d), np.std(d)))
        cx.bar(range(n_l), [d[0] for d in drops], yerr=[d[1] for d in drops], color=COL['3 windows'],
               error_kw={'lw': 0.7, 'capsize': 1.5})
        cx.set_xticks(range(n_l)); cx.set_xticklabels(slot_names); cx.set_xlabel('input window (0 h = the predicted one)')
        cx.set_ylabel('drop in FSS when shuffled'); letter(cx, 'c')
        stats['slot_importance'] = dict(zip(slot_names, [list(map(float, d)) for d in drops]))
    NUMBERS['F13'] = stats
    g = stats.get('gain_all', [np.nan] * 3)
    save(fig, 'F13_storm_history',
         f"Does storm history help? (a) FSS against neighbourhood size for the model that sees only the current "
         f"window and for the model that also sees the two previous {D.agg}-h windows (mean over random seeds; "
         f"shading: 95 % block-bootstrap interval). (b) FSS gain (3 × 3 cells) of the three-window model by "
         f"{'season' if len(set(c['months'])) > 4 else 'month'}; "
         f"all windows: {fmt_ci(*g, nd=3)}. An interval that crosses zero means no significant gain."
         + (" Control: the three-window model with the two earlier slots filled with inputs from random other "
            "days (same number of inputs, no storm history)." if 'Control' in groups else '')
         + (" (c) Drop in FSS when the inputs of one time slot are shuffled." if has_c else ''))

ITEM, make = 'F13', F13_storm_history

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
