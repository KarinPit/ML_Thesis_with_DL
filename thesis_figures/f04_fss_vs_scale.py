"""
Figure 4: FSS against neighbourhood size, difference to baselines, by season

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f04_fss_vs_scale [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f04_fss_vs_scale.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def F4_fss_vs_scale(D):
    c = D.core()
    models = _models_for_skill(c)
    f0 = (c['obs'] >= THR).mean()
    fig, (ax, dx, bx) = plt.subplots(1, 3, figsize=(W2, 2.6), gridspec_kw={'width_ratios': [1.25, 1, 1]})
    res, per_w = {}, {}
    for name in models:
        mm, lo, hi = [], [], []
        per_w[name] = [fss_series(c['obs'], c['M'][name], w=s, valid=D.valid(name, c)) for s in SCALES]
        for sr in per_w[name]:
            m, l, h = mean_ci(sr, c['blocks'])
            mm.append(m); lo.append(l); hi.append(h)
        res[name] = (np.array(mm), np.array(lo), np.array(hi))
        ax.plot(SCALES, mm, '-o', color=COL[name], ms=2.5, lw=1.2, label=name)
        ax.fill_between(SCALES, lo, hi, color=COL[name], alpha=0.18, lw=0)
    diffs = {}                                         # (b) U-Net − model, paired on the same windows
    for name in [n for n in models if n not in ('U-Net', 'Climatology')]:
        d = np.array([paired_ci(per_w['U-Net'][k], per_w[name][k], c['blocks']) for k in range(len(SCALES))])
        diffs[name] = d
        dx.plot(SCALES, d[:, 0], '-o', color=COL[name], ms=2.5, lw=1.2)
        dx.fill_between(SCALES, d[:, 1], d[:, 2], color=COL[name], alpha=0.2, lw=0)
    dx.axhline(0, color='0.3', lw=0.7)
    dx.set_xticks(SCALES); dx.set_xticklabels([str(s) if s in (1, 3, 5, 9, 17, 25) else '' for s in SCALES])
    dx.set_xlabel('neighbourhood size (cells)'); dx.set_ylabel('FSS of U-Net − FSS of model')
    letter(dx, 'b')
    ax.axhline(0.5 + f0 / 2, color='0.4', ls=':', lw=0.8)
    ax.text(SCALES[-1], 0.5 + f0 / 2 + 0.01, 'useful skill', fontsize=6, ha='right', va='bottom', color='0.4')
    ax.set_xlabel('neighbourhood size (cells; 1 cell = 0.25°)'); ax.set_ylabel('FSS (≥ 1 stroke)')
    ax.set_xticks(SCALES); ax.set_ylim(0, 1); ax.legend(loc='lower right')
    letter(ax, 'a')
    # (c) by month (or by season for the whole year) at 3 × 3
    groups = period_groups(c['months'])
    width = 0.8 / len(models)
    for k, name in enumerate(models):
        s = fss_series(c['obs'], c['M'][name], valid=D.valid(name, c))
        for j, (_, sel) in enumerate(groups):
            mu, lo, hi = mean_ci(s[sel], c['blocks'][sel])
            bx.bar(j + (k - (len(models) - 1) / 2) * width, mu, width * 0.92, color=COL[name],
                   yerr=[[mu - lo], [hi - mu]] if np.isfinite(lo) else None, error_kw={'lw': 0.7, 'capsize': 1.5})
    bx.set_xticks(range(len(groups))); bx.set_xticklabels([g[0] for g in groups])
    bx.set_ylabel('FSS (3 × 3 cells)'); bx.set_ylim(0, 1)
    letter(bx, 'c')
    fig.tight_layout()
    i3 = SCALES.index(3) if 3 in SCALES else 1
    NUMBERS['F4'] = {n: {'fss_by_scale': dict(zip(map(str, SCALES), np.round(v[0], 4).tolist())),
                         'fss_3x3_ci': [float(v[1][i3]), float(v[2][i3])],
                         'unet_minus_model_3x3': diffs[n][i3].tolist() if n in diffs else None} for n, v in res.items()}
    u, b = res['U-Net'], res.get('CAPE × P')
    dr = diffs.get('CAPE × P')
    save(fig, 'F04_fss_vs_scale',
         f"(a) Fractions Skill Score for ≥ 1 stroke per {D.agg} h as a function of neighbourhood size, test years "
         f"{', '.join(map(str, c['te_years']))}. Shading: 95 % block-bootstrap confidence intervals. Dotted line: "
         f"useful-skill level 0.5 + f₀/2 (f₀ = {f0:.3f}). At 3 × 3 cells the U-Net reaches "
         f"{fmt_ci(u[0][i3], u[1][i3], u[2][i3])}"
         + (f" against {fmt_ci(b[0][i3], b[1][i3], b[2][i3])} for calibrated CAPE × P" if b else '') +
         ". The bands overlap because some days are harder than others for every model. (b) The difference that "
         "matters: FSS of the U-Net minus FSS of each baseline, computed window by window, with its 95 % "
         "block-bootstrap interval; above zero = U-Net better"
         + (f" (CAPE × P at 3 × 3 cells: {fmt_ci(*dr[i3], nd=3)})" if dr is not None else '') +
         ". Climatology is left out of (b) because its difference is off the scale. (c) FSS at 3 × 3 cells by "
         + ("season (DJF = Dec–Feb …)." if len(set(c['months'])) > 4 else "month."))

ITEM, make = 'F4', F4_fss_vs_scale

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
