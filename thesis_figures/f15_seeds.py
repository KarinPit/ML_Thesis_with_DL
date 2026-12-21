"""
Figure 15: does the result depend on the random seed?

The U-Net trained again with exactly the same data and settings, only another random seed (other initial weights
and another order of the training batches). For every run: the FSS (3 × 3 cells) on the test year with its 95 %
block-bootstrap interval. CAPE × P (no training, so no seed) is the reference: dashed line with its interval.

First train the extra seeds (on EC2, from the repo folder, one after the other; the same settings as the final
model, which is seed 13):
    python train_unet.py --inputs ours+burq+ir --seed 14
    python train_unet.py --inputs ours+burq+ir --seed 15
    python train_unet.py --inputs ours+burq+ir --seed 16
    python train_unet.py --inputs ours+burq+ir --seed 17
Each writes unet_12h_poisson_inoursburqir_seed<N>_ALL_predictions.nc next to the main predictions file; this
figure finds them by that name (other seeds' checkpoints have their own names, the final model is not touched).

Run just this item:
    python -m thesis_figures.f15_seeds --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys, re, glob
if __package__ in (None, ''):          # also works as: python thesis_figures/f15_seeds.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from matplotlib import font_manager

# ── settings for this figure ────────────────────────────────────────────────────────────────
F15_COLOURS = {'U-Net': '#519F3E', 'CAPE × P': '#3B76B0'}     # as Figure 7 (Jones et al.'s green and blue)
F15_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']
F15_SIZE = (W1, 2.8)                                         # one column (AGU)


def _seed_runs(D, c):
    """{seed: calibrated test predictions} — the main run (seed of its file) and every *_seed<N>_ file beside it"""
    main = os.path.basename(D.pred_path)
    m = re.match(r'(.+)_(OND|ALL|M\d+)_predictions\.nc$', main)
    if not m:
        raise Missing(f'a predictions file named like unet_…_ALL_predictions.nc (got {main})')
    hp = (D.A or {}).get('hyperparams') if isinstance((D.A or {}).get('hyperparams'), dict) else {}
    runs = {int(hp.get('seed') or 13): c['M']['U-Net']}
    for path in sorted(glob.glob(os.path.join(os.path.dirname(D.pred_path), f'{m.group(1)}_seed*_{m.group(2)}_predictions.nc'))):
        s = re.search(r'_seed(\d+)_', os.path.basename(path))
        f = xr.open_dataset(path)
        if 'pred_count' not in f or len(np.setdiff1d(c['times'], f.time.values)):
            print(f"  F15: {os.path.basename(path)} does not cover the same test windows — left out", flush=True)
            continue
        runs[int(s.group(1))] = np.nan_to_num(f['pred_count'].sel(time=c['times']).values.astype('float32'))
    return dict(sorted(runs.items()))


def F15_seeds(D):
    c = D.core()
    runs = _seed_runs(D, c)
    if len(runs) < 2:
        raise Missing('predictions of other seeds (train them first: python train_unet.py --inputs ours+burq+ir '
                      '--seed 14, then 15, 16, 17)')
    obs, blocks = c['obs'], c['blocks']
    s_cp = fss_series(obs, c['M']['CAPE × P'])
    cp, cp_lo, cp_hi = mean_ci(s_cp, blocks)
    res = {}
    for seed, pred in runs.items():
        s = fss_series(obs, pred)
        res[seed] = {'fss': mean_ci(s, blocks), 'gain_over_cape_p': paired_ci(s, s_cp, blocks)}
    means = np.array([v['fss'][0] for v in res.values()])
    print(f"\n  F15: FSS (3 × 3) on the test year, {len(res)} seeds   (CAPE × P {cp:.3f} [{cp_lo:.3f}, {cp_hi:.3f}])")
    for seed, v in res.items():
        f, g = v['fss'], v['gain_over_cape_p']
        print(f"    seed {seed}:  FSS {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}]   gain over CAPE × P {g[0]:+.3f} "
              f"[{g[1]:+.3f}, {g[2]:+.3f}]", flush=True)
    print(f"    mean ± std over seeds: {means.mean():.3f} ± {means.std(ddof=1):.3f} (range {means.min():.3f}–"
          f"{means.max():.3f})", flush=True)
    NUMBERS['F15'] = {'cape_p': [cp, cp_lo, cp_hi], 'mean': float(means.mean()), 'std': float(means.std(ddof=1)),
                      **{f'seed {k}': {a: [float(x) for x in b] for a, b in v.items()} for k, v in res.items()}}
    serif = next((f for f in F15_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.labelsize': 8.5,
          'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=F15_SIZE)
        x = np.arange(len(res))
        ax.axhspan(cp_lo, cp_hi, color=F15_COLOURS['CAPE × P'], alpha=0.15, lw=0, zorder=1)
        ax.axhline(cp, color=F15_COLOURS['CAPE × P'], ls='--', lw=1.2, zorder=2, label='CAPE × P')
        f = np.array([v['fss'] for v in res.values()])
        ax.errorbar(x, f[:, 0], yerr=[f[:, 0] - f[:, 1], f[:, 2] - f[:, 0]], fmt='o', ms=5,
                    color=F15_COLOURS['U-Net'], ecolor='black', elinewidth=1.1, capsize=3.5, capthick=1.1, zorder=3,
                    label='U-Net')
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}\n(final)" if i == 0 else str(s) for i, s in enumerate(res)])
        ax.set_xlabel('Random seed'); ax.set_ylabel('FSS (3 × 3 cells)')
        lo = np.floor((min(cp_lo, f[:, 1].min()) - 0.03) * 20) / 20
        hi = np.ceil((max(cp_hi, f[:, 2].max()) + 0.03) * 20) / 20
        ax.set_ylim(max(lo, 0), min(hi, 1)); ax.set_xlim(-0.6, len(res) - 0.4)
        ax.yaxis.grid(True, ls='--', color='0.8', lw=0.6, zorder=0); ax.set_axisbelow(True)
        ax.legend(loc='lower right', framealpha=0.9)
    te = c['te_years']
    save(fig, 'F15_seeds',
         f"FSS (3 × 3 cells, event ≥ {THR:g} stroke) of the U-Net on the test year{'s' if len(te) > 1 else ''} "
         f"{', '.join(map(str, te))}, trained {len(res)} times with the same data and settings and a different "
         f"random seed (seed {next(iter(res))} is the final model). Error bars and the shaded band: 95 % intervals "
         f"from resampling {BLOCK_DAYS}-day blocks of test windows. Dashed: calibrated CAPE × P. Mean ± standard "
         f"deviation over the seeds: {means.mean():.2f} ± {means.std(ddof=1):.2f}.")

ITEM, make = 'F15', F15_seeds

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
