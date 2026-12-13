"""
Optional O3: receptive field

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.o3_receptive_field [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/o3_receptive_field.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def O3_receptive_field(D):
    c = D.core()
    mc = ModelCtx(D)
    torch = mc.torch
    it, Xt = mc.inputs(c['idx_te'])
    obs = c['ltg_all'][it]
    tot = obs.sum((1, 2))
    top = np.argsort(tot)[::-1][:20]
    rng = np.random.default_rng(3)
    lats, lons = c['lats'], c['lons']
    dy = 111.2 * abs(lats[1] - lats[0])
    prof_bins = np.arange(0, 1050, 25.0)
    profs = []
    for t in top:
        cand = np.argwhere(obs[t] >= THR)
        if not len(cand):
            continue
        for (i, j) in cand[rng.choice(len(cand), size=min(5, len(cand)), replace=False)]:
            x = torch.from_numpy(Xt[t:t + 1]).requires_grad_(True)
            mc.model(x)[0, 0, i, j].backward()
            g = x.grad.abs().sum(1)[0].numpy()
            yy, xx = np.meshgrid(np.arange(len(lats)), np.arange(len(lons)), indexing='ij')
            dist = np.sqrt(((yy - i) * dy) ** 2 + ((xx - j) * dy * np.cos(np.deg2rad(lats[i]))) ** 2)
            k = np.digitize(dist.ravel(), prof_bins) - 1
            s = np.bincount(k, g.ravel(), minlength=len(prof_bins))[:len(prof_bins) - 1]
            n = np.bincount(k, minlength=len(prof_bins))[:len(prof_bins) - 1]
            profs.append(np.where(n > 0, s / np.maximum(n, 1), np.nan))
    if not profs:
        raise Missing('active cells in the test windows')
    P = np.nanmean(profs, axis=0); P = P / np.nanmax(P)
    centres = (prof_bins[:-1] + prof_bins[1:]) / 2
    r10 = centres[np.argmax(P < 0.1)] if np.any(P < 0.1) else np.nan
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    ax.plot(centres, P, color=COL['U-Net'], lw=1.3)
    ax.axhline(0.1, color='0.5', ls=':', lw=0.8)
    if np.isfinite(r10):
        ax.axvline(r10, color='0.5', ls='--', lw=0.8)
        ax.text(r10, 0.9, f' {r10:.0f} km', fontsize=6.5)
    ax.set_xlabel('distance from the predicted cell (km)'); ax.set_ylabel('mean |gradient| (normalised)')
    NUMBERS['O3'] = {'radius_10pct_km': float(r10), 'n_targets': len(profs)}
    save(fig, 'O3_receptive_field', f"How far the U-Net looks: mean absolute gradient of the predicted rate at a "
                                    f"lightning cell with respect to the inputs, against distance ({len(profs)} cells "
                                    f"in the 20 most active test windows). It falls below 10 % of its peak at "
                                    f"about {fmt(r10, 0)} km.")

ITEM, make = 'O3', O3_receptive_field

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
