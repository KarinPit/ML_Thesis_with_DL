"""
Figure 11: which inputs matter (in the manner of Jones et al., 2026, Fig. 6: domain-mean SHAP)

F11_METHOD = 'shap' (default): SHAP values of the U-Net's domain-mean stroke density (its Poisson rate before
calibration, in strokes km⁻² yr⁻¹), estimated with expected gradients — the method of shap's GradientExplainer,
written out here so no extra package is needed. For every test window and input, the attributions of all grid
cells of that input are added up; the bars are the mean absolute value over the test windows (error bars: 95 %
block-bootstrap intervals). The reference is a random sample of training windows. The terminal prints a check:
for every window, the SHAP values of all inputs should add up to (prediction − mean reference prediction).
The land–sea mask is the same in every window, so its SHAP value is (nearly) zero by construction.

F11_METHOD = 'permutation': the drop in FSS when one input is shuffled across the test windows (the older figure).

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f11_importance [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f11_importance.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from matplotlib import font_manager

# ── settings for this figure ────────────────────────────────────────────────────────────────
F11_METHOD = 'shap'                     # 'shap' (as Jones et al., Fig. 6) or 'permutation' (FSS drop)
F11_SHAP_BACKGROUND = 200               # random training windows: the reference the attributions are measured from
F11_SHAP_SAMPLES = 200                  # expected-gradients samples per test window (more: less noise, slower)
F11_SHAP_BATCH = 32                     # test windows per batch
F11_COLOUR = '#519F3E'                  # the U-Net's green, as in Figures 7 and 15
F11_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']


def _domain_mean_density(rate, fac):
    """domain-mean stroke density (strokes km⁻² yr⁻¹) of rates in strokes per cell per window"""
    return (rate * fac).mean(axis=(-2, -1))


def _expected_gradients(mc, X, B, fac, n_samples, bs, seed=0):
    """SHAP values (expected gradients) of the domain-mean density for every window in X and every input,
    summed over the grid cells: array (windows, inputs). B: reference windows."""
    torch = mc.torch
    rng = np.random.default_rng(seed)
    f_t = torch.from_numpy(fac.astype('float32'))
    mc.model.eval()
    out = np.zeros(X.shape[:2])
    for s0 in range(0, len(X), bs):
        x = X[s0:s0 + bs]
        acc = np.zeros(x.shape[:2])
        for _ in range(n_samples):
            ref = B[rng.integers(0, len(B), len(x))]
            a = rng.random(len(x)).astype('float32')[:, None, None, None]
            xi = torch.from_numpy((ref + a * (x - ref)).astype('float32')).requires_grad_(True)
            y = (torch.exp(mc.model(xi)[:, 0].clamp(-20, 12)) * f_t).mean(dim=(1, 2))
            g, = torch.autograd.grad(y.sum(), xi)
            acc += (g.numpy() * (x - ref)).sum(axis=(2, 3))
        out[s0:s0 + bs] = acc / n_samples
        print(f"    SHAP: {min(s0 + bs, len(X))} of {len(X)} test windows", flush=True)
    return out


def _shap(D):
    c = D.core()
    mc = ModelCtx(D)
    it, Xt = mc.inputs(c['idx_te'])
    rng = np.random.default_rng(0)
    tr = np.sort(rng.choice(c['idx_tr'], size=min(F11_SHAP_BACKGROUND, len(c['idx_tr'])), replace=False))
    _, B = mc.inputs(tr)
    fac = ((365.25 * 24 / D.agg) / c['area']).astype('float32')
    # the checkpoint must be the model of the predictions file
    raw_saved = c['RAW']['U-Net']
    r_t = mc.rate(Xt)
    print(f"    mean expected strokes per cell: checkpoint {r_t.mean():.4f}, predictions file {raw_saved.mean():.4f}",
          flush=True)
    if abs(r_t.mean() - raw_saved.mean()) > 0.05 * raw_saved.mean():
        print("    WARNING: the checkpoint does not reproduce the predictions file closely — is it the same run?", flush=True)
    print(f"    SHAP (expected gradients): {len(Xt)} test windows, {len(B)} reference windows, "
          f"{F11_SHAP_SAMPLES} samples each", flush=True)
    sv = _expected_gradients(mc, Xt, B, fac, F11_SHAP_SAMPLES, F11_SHAP_BATCH)
    # check: the SHAP values of a window add up to its prediction minus the mean reference prediction
    gap = _domain_mean_density(r_t, fac) - _domain_mean_density(mc.rate(B), fac).mean()
    err = float(np.mean(np.abs(sv.sum(1) - gap)) / max(np.mean(np.abs(gap)), 1e-12))
    print(f"    check: SHAP values add up to the prediction gap within {100 * err:.0f} % on average "
          "(a few % to ~20 % is normal sampling noise; more samples make it smaller)", flush=True)
    blocks = block_ids(c['ds_times'][it])
    imp = {v: mean_ci(np.abs(sv[:, k]), blocks) for k, v in enumerate(mc.feats)}
    order = sorted(imp, key=lambda v: -imp[v][0])
    tot = sum(imp[v][0] for v in order)
    print("    mean |SHAP| (strokes km⁻² yr⁻¹, domain mean):")
    for v in order:
        m, lo, hi = imp[v]
        print(f"      {NICE.get(v, v):<34} {m:.3g}  [{lo:.3g}, {hi:.3g}]  ({100 * m / tot:.0f} % of the total)", flush=True)
    NUMBERS['F11'] = {'method': 'SHAP, expected gradients', 'completeness_error': err,
                      'mean_abs_shap': {v: [float(x) for x in imp[v]] for v in order},
                      'mean_domain_density_unet': float(_domain_mean_density(r_t, fac).mean())}
    serif = next((f for f in F11_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9,
          'xtick.labelsize': 8, 'ytick.labelsize': 8}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(W2, 3.1))
        vals = np.array([imp[v] for v in order])
        ax.bar(range(len(order)), vals[:, 0], width=0.7, color=F11_COLOUR, zorder=2,
               yerr=[vals[:, 0] - vals[:, 1], vals[:, 2] - vals[:, 0]],
               error_kw={'lw': 0.9, 'capsize': 2.5, 'capthick': 0.9, 'ecolor': 'black', 'zorder': 3})
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([NICE.get(v, v) for v in order], rotation=40, ha='right', rotation_mode='anchor')
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_ylabel('Mean |SHAP| (strokes km$^{-2}$ yr$^{-1}$)')
        ax.yaxis.grid(True, ls='--', color='0.85', lw=0.6, zorder=0); ax.set_axisbelow(True)
    te = c['te_years']
    save(fig, 'F11_input_importance',
         f"Importance of each input: mean absolute SHAP value of the domain-mean stroke density predicted by the U-Net "
         f"(expected strokes, before calibration; in the manner of Jones et al., 2026), over the {len(Xt)} windows of "
         f"the test year{'s' if len(te) > 1 else ''} {', '.join(map(str, te))}. SHAP values were estimated with "
         f"expected gradients against {len(B)} random training windows ({F11_SHAP_SAMPLES} samples per window) and "
         "added up over all grid cells of each input. Error bars: 95 % intervals from resampling "
         f"{BLOCK_DAYS}-day blocks of test windows. The land–sea mask is the same in every window, so its SHAP value "
         "is close to zero by construction.")


def F11_importance(D):
    if F11_METHOD == 'shap':
        return _shap(D)
    return _permutation(D)


def _permutation(D):
    c = D.core()
    mc = ModelCtx(D)
    iv, Xv = mc.inputs(c['idx_va']); it, Xt = mc.inputs(c['idx_te'])
    ltg = c['ltg_all']
    pv = mc.rate(Xv)
    obs_t, obs_v = ltg[it], ltg[iv]
    base_pred = calibrate(pv, obs_v, mc.rate(Xt))
    blocks = block_ids(c['ds_times'][it])
    base = np.nanmean(fss_series(obs_t, base_pred))
    saved = np.nanmean(fss_series(c['obs'], c['M']['U-Net']))
    print(f"    re-computed FSS {base:.3f} (predictions file: {saved:.3f})", flush=True)
    if abs(base - saved) > 0.02:
        print("    WARNING: the checkpoint does not reproduce the predictions file closely — is it the same run?", flush=True)
    rng = np.random.default_rng(7)
    drops = {}
    for k, v in enumerate(mc.feats):
        d = []
        for r in range(N_PERM):
            Xp = Xt.copy()
            if np.allclose(Xt[:, k].std(axis=0), 0):        # time-constant input (lsm): shuffle cells instead
                flat = Xp[:, k].reshape(len(Xp), -1)
                Xp[:, k] = flat[:, rng.permutation(flat.shape[1])].reshape(Xp[:, k].shape)
            else:
                Xp[:, k] = Xt[rng.permutation(len(Xt)), k]
            d.append(base - np.nanmean(fss_series(obs_t, calibrate(pv, obs_v, mc.rate(Xp)))))
        drops[v] = (np.mean(d), np.std(d))
    order = sorted(drops, key=lambda v: drops[v][0])
    fig, ax = plt.subplots(figsize=(W1 + 0.4, 2.6))
    ax.barh(range(len(order)), [drops[v][0] for v in order], xerr=[drops[v][1] for v in order],
            color=COL['U-Net'], height=0.6, error_kw={'lw': 0.7, 'capsize': 1.5})
    ax.set_yticks(range(len(order))); ax.set_yticklabels([NICE.get(v, v) for v in order])
    ax.set_xlabel('drop in FSS when the input is shuffled'); ax.axvline(0, color='0.3', lw=0.6)
    NUMBERS['F11'] = {'base_fss': float(base), 'drops': {v: [float(a), float(b)] for v, (a, b) in drops.items()}}
    top = order[-1]
    save(fig, 'F11_input_importance',
         f"Permutation importance: the drop in mean FSS (3 × 3 cells, ≥ 1 stroke; {fmt(base)} without shuffling) when "
         f"one input is shuffled across the test windows (land–sea mask: shuffled across cells), mean ± s.d. of "
         f"{N_PERM} repeats. The most important input is {NICE.get(top, top)}.")

ITEM, make = 'F11', F11_importance

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
