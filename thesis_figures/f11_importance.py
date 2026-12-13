"""
Figure 11: input importance (permutation)

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f11_importance [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f11_importance.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def F11_importance(D):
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
