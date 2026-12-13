"""
Figure 8: reliability of the lightning probability

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f08_reliability [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f08_reliability.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def _prob_models(D, c):
    p = D.pred()
    P = {}
    if 'pred_prob' in p:
        P['U-Net'] = np.nan_to_num(p['pred_prob'].values)
    elif 'pred_count_raw' in p:
        P['U-Net'] = 1 - np.exp(-np.nan_to_num(p['pred_count_raw'].values))
    else:
        raise Missing('pred_prob / pred_count_raw in the predictions file')
    if 'r14_rate' in c:
        P['CAPE × P'] = 1 - np.exp(-c['r14_rate'])
    ltg, mon, tr = c['ltg_all'], c['mon_all'], c['idx_tr']
    freq = {m: (ltg[tr][mon[tr] == m] >= THR).mean(0) if (mon[tr] == m).any() else (ltg[tr] >= THR).mean(0)
            for m in sorted(set(mon))}
    P['Climatology'] = np.stack([freq[m] for m in c['months']])
    return P


def _val_rate(D, c):
    """U-Net Poisson rate on the validation windows (rebuilt from the checkpoint)."""
    if 'val_rate' not in D._cache:
        mc = ModelCtx(D)
        iv, Xv = mc.inputs(c['idx_va'])
        D._cache['val_rate'] = (iv, mc.rate(Xv))
    return D._cache['val_rate']


def _calibrate_probs(D, c, P):
    """Isotonic regression of the observed event on the forecast probability, fitted on the validation year."""
    from sklearn.isotonic import IsotonicRegression
    out_, notes = {}, []
    val = {}
    try:
        iv, rv = _val_rate(D, c)
        val['U-Net'] = (1 - np.exp(-rv), c['ltg_all'][iv] >= THR)
    except Missing as e:
        notes.append(f'U-Net probabilities not calibrated (needs {e})')
    if 'r14_rate_val' in c:
        val['CAPE × P'] = (1 - np.exp(-c['r14_rate_val']), c['obs_val'] >= THR)
    for name, (pv, ov) in val.items():
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(pv.ravel(), ov.ravel().astype(float))
        out_[name] = iso.predict(P[name].ravel()).reshape(P[name].shape)
    return out_, notes


def F8_reliability(D):
    c = D.core()
    P_raw = _prob_models(D, c)
    P_cal, notes = _calibrate_probs(D, c, P_raw)
    for n in notes:
        print('   ', n, flush=True)
    P = {**P_raw, **P_cal}                       # calibrated where possible
    o = (c['obs'] >= THR).ravel()
    edges = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(W2, 3.2))
    clim_bs = None
    stats = {}
    for name in ['Climatology', 'CAPE × P', 'U-Net']:
        if name not in P:
            continue
        f = P[name].ravel()
        bs = np.mean((f - o) ** 2)
        if name == 'Climatology':
            clim_bs = bs
        idx = np.digitize(f, edges) - 1
        mf = np.array([f[idx == i].mean() if np.any(idx == i) else np.nan for i in range(len(edges) - 1)])
        of = np.array([o[idx == i].mean() if np.any(idx == i) else np.nan for i in range(len(edges) - 1)])
        n = np.array([np.sum(idx == i) for i in range(len(edges) - 1)])
        ok = n >= 30
        bss = 1 - bs / clim_bs if clim_bs else np.nan
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score
            rng = np.random.default_rng(0)
            sub = rng.choice(f.size, size=min(f.size, 3_000_000), replace=False)
            auc, ap = roc_auc_score(o[sub], f[sub]), average_precision_score(o[sub], f[sub])
        except Exception:
            auc = ap = np.nan
        stats[name] = {'brier': float(bs), 'bss_vs_clim': float(bss), 'roc_auc': float(auc), 'pr_auc': float(ap),
                       'calibrated': name in P_cal}
        ax.plot(mf[ok], of[ok], '-o', ms=2.5, lw=1.2, color=COL[name],
                label=f"{name} (BSS {fmt(bss)})" if name != 'Climatology' else name)
        if name in P_cal:                        # before calibration: thin dashed line
            fr = P_raw[name].ravel()
            ir = np.digitize(fr, edges) - 1
            mr = np.array([fr[ir == i].mean() if np.sum(ir == i) >= 30 else np.nan for i in range(len(edges) - 1)])
            orr = np.array([o[ir == i].mean() if np.sum(ir == i) >= 30 else np.nan for i in range(len(edges) - 1)])
            stats[name]['bss_before_calibration'] = float(1 - np.mean((fr - o) ** 2) / clim_bs) if clim_bs else np.nan
            ax.plot(mr, orr, '--', lw=0.8, color=COL[name], alpha=0.7)
        thr = np.linspace(0.02, 0.98, 49)
        pod, sr = [], []
        for t in thr:
            pb = f >= t
            h = np.sum(pb & o); m_ = np.sum(~pb & o); fa = np.sum(pb & ~o)
            pod.append(h / max(h + m_, 1)); sr.append(h / max(h + fa, 1) if h + fa else np.nan)
        bx.plot(sr, pod, '-', lw=1.2, color=COL[name], label=f'{name} (AUC {fmt(auc)})')
    ax.plot([0, 1], [0, 1], 'k:', lw=0.7)
    ax.set_xlabel('forecast probability of ≥ 1 stroke'); ax.set_ylabel('observed frequency')
    if P_cal:
        ax.plot([], [], '--', lw=0.8, color='0.4', label='before calibration')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal'); ax.legend(loc='upper left'); letter(ax, 'a')
    ins = ax.inset_axes([0.6, 0.08, 0.36, 0.25])
    ins.hist(P['U-Net'].ravel(), bins=edges, color=COL['U-Net'], log=True)
    ins.set_xticks([0, 0.5, 1]); ins.tick_params(labelsize=5); ins.set_title('U-Net forecasts', fontsize=5.5)
    ins.yaxis.set_major_locator(mticker.LogLocator(numticks=3)); ins.yaxis.set_minor_formatter(mticker.NullFormatter())
    # performance diagram background: CSI contours and frequency-bias lines
    srg, podg = np.meshgrid(np.linspace(0.01, 1, 200), np.linspace(0.01, 1, 200))
    csi = 1 / (1 / srg + 1 / podg - 1)
    cs = bx.contour(srg, podg, csi, levels=np.arange(0.1, 1, 0.1), colors='0.75', linewidths=0.5)
    bx.clabel(cs, fmt='%.1f', fontsize=5)
    for b in (0.5, 1, 2):                         # frequency bias = POD / SR
        xs = np.linspace(0, min(1, 1 / b), 50)
        bx.plot(xs, b * xs, ls='--', lw=0.5, color='0.6')
        bx.text(xs[-1], b * xs[-1], f' bias {b:g}', fontsize=5, color='0.5', va='bottom' if b <= 1 else 'top',
                ha='left' if b < 1 else 'center')
    cat = categorical(c['obs'], c['M']['U-Net'])
    bx.plot(cat['SR'], cat['POD'], '*', color=COL['U-Net'], ms=8, mec='k', mew=0.4, label='U-Net map (≥ 1 stroke)')
    bx.set_xlim(0, 1); bx.set_ylim(0, 1); bx.set_aspect('equal')
    bx.set_xlabel('success ratio (1 − false alarm ratio)'); bx.set_ylabel('probability of detection')
    bx.legend(loc='lower left', fontsize=6); letter(bx, 'b')
    fig.tight_layout()
    NUMBERS['F8'] = stats
    u = stats.get('U-Net', {})
    save(fig, 'F08_reliability',
         "(a) Reliability diagram for the probability of at least one stroke per cell and window. For the U-Net and "
         "CAPE × P the probability starts as 1 − e^(−λ), with λ the predicted Poisson rate. Because lightning is "
         "clustered (overdispersed) and the predicted rate is spread over a wider area than the strokes, this "
         "Poisson probability is far too confident (dashed lines"
         + (f"; U-Net BSS {fmt(u.get('bss_before_calibration'))}" if 'bss_before_calibration' in u else '') +
         "). Solid lines: after calibrating it on the validation year (isotonic regression). For climatology it is "
         "the training-year frequency per cell and month. BSS: Brier skill score relative to climatology. Inset: "
         "number of calibrated U-Net forecasts per probability bin (log scale). (b) Performance diagram: probability of detection against "
         "success ratio for probability thresholds 0.02–0.98; grey curves are CSI, dashed lines frequency bias. "
         f"U-Net: BSS {fmt(u.get('bss_vs_clim'))}, ROC AUC {fmt(u.get('roc_auc'))}, PR AUC {fmt(u.get('pr_auc'))}.")

ITEM, make = 'F8', F8_reliability

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
