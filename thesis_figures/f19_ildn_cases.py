"""
Figure 19: case studies against the Israeli network (ILDN) — Figure 10 again, in the box around Israel, on the
ILDN test year (ILDN_SPLIT in common.py), with ILDN as the truth

The test windows with ILDN lightning are put in three classes by how many ILDN strokes fell in the box
(percentiles, F19_CLASSES as F10_CLASSES: weak, regular, extreme), and ONE window is drawn at random from each class
(fixed random seed). The selection does not look at any model score. Columns: ILDN, then the models of Figure 17 and
Table 6 (calibrated to ILDN, as scored there). The caption and the terminal give, per class, the mean FSS of every
model over ALL its windows: the random case is an example, the class mean is the result.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f19_ildn_cases --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f19_ildn_cases.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from thesis_figures.f10_case_studies import F10_CLASSES, F10_RANDOM_SEED, F10_CMAP, _serif, _ord
from thesis_figures.f17_ildn_skill import ildn_estimates

# ── settings for this figure ────────────────────────────────────────────────────────────────
F19_CLASSES = F10_CLASSES               # (key, row label, percentile range of the ILDN strokes in the box)
F19_RANDOM_SEED = F10_RANDOM_SEED       # which random window per class (change it to see other examples)
F19_COLUMNS = ['U-Net', 'U-Net, trained on ILDN', 'U-Net, fine-tuned on ILDN', 'CAPE × P']   # after ILDN, if present
F19_TITLES = {'U-Net': 'U-Net (WWLLN)', 'U-Net, trained on ILDN': 'U-Net (ILDN)',
              'U-Net, fine-tuned on ILDN': 'Fine-tuned', 'CAPE × P': 'CAPE × P'}   # short panel titles
F19_CMAP = F10_CMAP                     # as Figures 1 and 10


def F19_ildn_cases(D):
    E = ildn_estimates(D)
    c, r, obs, est, blocks, t_all = E['c'], E['r'], E['obs'], E['est'], E['blocks'], E['t']
    cols = [n for n in F19_COLUMNS if n in est]
    tot = obs.sum((1, 2))
    has = np.where(tot >= THR)[0]
    if len(has) < 10:
        raise Missing('ten ILDN test windows with lightning')
    fss = {n: fss_series(obs, est[n]) for n in cols}
    rng = np.random.default_rng(F19_RANDOM_SEED)
    idx, labels, cap, num = [], [], [], {'random_seed': F19_RANDOM_SEED, 'windows_with_lightning': int(len(has))}
    print(f"\n  F19: {len(has)} ILDN test windows with lightning; one random window per class (seed {F19_RANDOM_SEED})")
    for key, lab, (p0, p1) in F19_CLASSES:
        lo, hi = np.percentile(tot[has], [p0, p1])
        members = has[(tot[has] >= lo) & ((tot[has] <= hi) if p1 >= 100 else (tot[has] < hi))]
        if not len(members):
            raise Missing(f'ILDN test windows in the {lab.lower()} class')
        t = int(rng.choice(members))
        means = {n: mean_ci(fss[n][members], blocks[members]) for n in cols}
        rng_txt = f"≥ {lo:,.0f}" if p1 >= 100 else f"{lo:,.0f}–{hi:,.0f}"
        num[key] = {'percentiles': [p0, p1], 'strokes_range': [float(lo), float(hi)], 'n': int(len(members)),
                    'fss_mean': {n: [float(x) for x in m] for n, m in means.items()},
                    'case': {'window': pd.Timestamp(t_all[t]).strftime('%Y-%m-%d %H UTC'), 'ildn_strokes': float(tot[t]),
                             'fss': {n: float(fss[n][t]) for n in cols}}}
        print(f"    {lab:<8} {_ord(p0)}–{_ord(p1)} pct, {rng_txt} strokes, {len(members)} windows: mean FSS "
              + ', '.join(f"{F19_TITLES.get(n, n)} {m[0]:.2f} [{m[1]:.2f}, {m[2]:.2f}]" for n, m in means.items()),
              flush=True)
        print(f"             case {num[key]['case']['window']}: {tot[t]:,.0f} strokes; FSS "
              + ', '.join(f"{F19_TITLES.get(n, n)} {fss[n][t]:.2f}" for n in cols), flush=True)
        idx.append(t); labels.append(lab)
        cap.append(f"{lab.lower()} ({'top ' + str(100 - p0) + ' %' if p1 >= 100 else f'{_ord(p0)}–{_ord(p1)} percentile'}, "
                   f"{rng_txt} strokes, {len(members)} windows; mean FSS "
                   + ', '.join(f"{F19_TITLES.get(n, n)} {m[0]:.2f}" for n, m in means.items()) + ')')
    NUMBERS['F19'] = num
    # maps
    blat, blon = r['blat'], r['blon']
    ii = np.where(np.isin(c['lats'], blat))[0]; jj = np.where(np.isin(c['lons'], blon))[0]
    area = c['area'][np.ix_(ii, jj)]
    conv = lambda m: m * (365.25 * 24 / D.agg) / area           # strokes per window → strokes km⁻² yr⁻¹
    shown = lambda a: np.where(a >= THR, conv(a), np.nan)       # below the event threshold: white
    vals = np.concatenate([shown(obs[t]).ravel() for t in idx]); vals = vals[np.isfinite(vals)]
    lo_ = 10.0 ** np.floor(np.log10(vals.min())) if len(vals) else 1.0
    hi_ = 10.0 ** np.ceil(np.log10(np.percentile(vals, 99))) if len(vals) else 10.0
    norm = mcolors.LogNorm(vmin=lo_, vmax=max(hi_, lo_ * 10))
    cm = plt.get_cmap(F19_CMAP).copy(); cm.set_bad('white'); cm.set_under('white')
    ext = [blon.min() - 0.125, blon.max() + 0.125, blat.min() - 0.125, blat.max() + 0.125]
    panels = [('ILDN', obs)] + [(n, est[n]) for n in cols]
    with plt.rc_context({'font.family': _serif(), 'mathtext.fontset': 'stix'}):
        hs, ws = 0.38, 0.16                                  # space between rows / columns (two-line titles)
        fig, axs = map_axes(len(idx), len(panels), W2, hspace=hs, wspace=ws, extent=ext)
        mw = W2 * 0.775 / (len(panels) + (len(panels) - 1) * ws)      # map width (default subplot margins)
        mh = mw * (ext[3] - ext[2]) / (ext[1] - ext[0])
        fig.set_size_inches(W2, mh * (len(idx) + (len(idx) - 1) * hs) / 0.77)   # no empty space between rows
        for row, t in enumerate(idx):
            for j, (n, arr) in enumerate(panels):
                ax = axs[row, j]
                im = draw_map(ax, c, shown(arr[t]), cm, norm, extent=ext, lats=blat, lons=blon,
                              ticks=(row == len(idx) - 1, j == 0))
                title = (f"ILDN\n{pd.Timestamp(t_all[t]).strftime('%d %b %Y %H UTC')}" if j == 0
                         else f"{F19_TITLES.get(n, n)}\nFSS {fmt(fss[n][t])}")      # two lines: narrow maps
                ax.set_title(title, fontsize=6.8, loc='left', pad=2)
            axs[row, 0].text(-0.42, 0.5, labels[row], transform=axs[row, 0].transAxes, rotation=90,
                             ha='center', va='center', fontweight='bold', fontsize=8)
        cb = colorbar(fig, im, axs, 'strokes km$^{-2}$ yr$^{-1}$', extend='max', shrink=0.7)
        cb.set_ticks([10.0 ** k for k in range(int(np.log10(norm.vmin)), int(np.log10(norm.vmax)) + 1)])
    per = r['period_common'] if 'common' in r['scores'] else r['period']
    per = '; '.join(p for p in per.split('; ') if int(p[-4:]) in ildn_test_years(c))
    save(fig, 'F19_ildn_cases',
         f"Case studies against the Israeli Lightning Detection Network (ILDN) in the box {ILDN_BOX[0]:g}–"
         f"{ILDN_BOX[1]:g}°N, {ILDN_BOX[2]:g}–{ILDN_BOX[3]:g}°E: one window drawn at random (fixed random seed) from "
         f"each of three classes of lightning activity in the test period {per}, defined by the number of ILDN "
         f"strokes in the box among the {len(has)} test windows with ILDN lightning: " + '; '.join(cap) + ". The "
         "selection does not use any model score. Columns: ILDN, then "
         + ', '.join(F19_TITLES.get(n, n) for n in cols) + " (calibrated to ILDN, as in Table 6), as stroke density "
         f"in strokes km⁻² yr⁻¹ (the window's count as a yearly rate; white: fewer than {THR:g} stroke per cell). "
         "FSS (3 × 3 cells) in each panel title. U-Net (WWLLN): trained on WWLLN; U-Net (ILDN): trained on ILDN "
         "only; Fine-tuned: the U-Net trained on WWLLN, trained further on ILDN.")

ITEM, make = 'F19', F19_ildn_cases

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
