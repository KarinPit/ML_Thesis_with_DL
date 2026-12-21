"""
Figure 10: case studies chosen by how often they happen — where the U-Net beats CAPE × P, and where it does not

The cases are chosen by a fixed rule (stated in the caption), not by eye:
  1. only the most active test windows count (F10_ACTIVE_PCT % with the most observed strokes in the domain);
     in nearly empty windows the FSS jumps between 0 and 1 and says little;
  2. the score of each window is the DIFFERENCE between the FSS of the U-Net and the FSS of CAPE × P
     (F10_SELECT = 'gain'; 'fss' = the FSS of the U-Net alone). The windows closest to the 90th percentile (the
     U-Net well ahead: 1 in 10 windows has a larger lead), the MEDIAN (the typical difference) and the 10th
     percentile (the U-Net furthest behind or least ahead: 1 in 10 is lower) are shown. Percentiles, not the
     single best and worst windows, so each case stands for a known share of the windows;
  3. the three come from three different seasons (if a window of another season lies within F10_PCT_TOL
     percentile points), so they are not one storm.
Under the maps: the score of all candidate windows, with the three cases marked (and 0 = both models equal).
The terminal also prints how often CAPE × P scores higher, and for the top 10 %, the middle 20 % and the bottom
10 % of the windows their seasons and how much of their lightning is over land — for the Discussion.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f10_case_studies [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f10_case_studies.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from matplotlib import font_manager
from thesis_figures.f01_lightning_climatology import F1_CMAP

# ── settings for this figure ────────────────────────────────────────────────────────────────
F10_SELECT = 'gain'                     # 'gain': FSS of the U-Net − FSS of CAPE × P; 'fss': FSS of the U-Net
F10_ACTIVE_PCT = 25                     # only the most active 25 % of the test windows are candidates
F10_PCTS = {'high': 90, 'median': 50, 'low': 10}   # percentiles of the score that the three rows stand for
F10_ROWS = {'high': '90th percentile', 'median': 'Median', 'low': '10th percentile'}
F10_DIFF_SEASONS = True                 # the three cases from three different seasons …
F10_PCT_TOL = 5                         # … if one lies within this many percentile points of the target
F10_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']   # as Figures 5–7
F10_CMAP = F1_CMAP                      # colour map of Figure 1 (rainbow)
F10_DENSITY = True                      # True: strokes km⁻² yr⁻¹ as Figure 1; False: strokes per cell per window
F10_HIST = False                        # True: the score of all candidate windows under the maps, cases marked

_SEASON = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM', 6: 'JJA', 7: 'JJA', 8: 'JJA',
           9: 'SON', 10: 'SON', 11: 'SON'}


def _pick(score, cand, season):
    """the windows closest to the target percentiles of the score, the median first; another season if possible"""
    vals = score[cand]
    prank = 100.0 * np.argsort(np.argsort(vals)) / max(len(vals) - 1, 1)     # percentile rank of each candidate
    picks, used = {}, set()
    for kind in ['median', 'high', 'low']:
        target = F10_PCTS[kind]
        ranked = [i for i in sorted(range(len(cand)), key=lambda i: abs(prank[i] - target))
                  if cand[i] not in {t for t, _ in picks.values()}]
        i = next((i for i in ranked if abs(prank[i] - target) <= F10_PCT_TOL
                  and not (F10_DIFF_SEASONS and season[cand[i]] in used)), None)
        if i is None:
            print(f"  F10: no window of another season near the {target}th percentile — season rule relaxed", flush=True)
            i = ranked[0]
        picks[kind] = (cand[i], prank[i])
        used.add(season[cand[i]])
    return picks, prank


def F10_cases(D):
    c = D.core()
    obs = c['obs']
    tot = obs.sum((1, 2))
    fss = fss_series(obs, c['M']['U-Net'])
    fss_cp = fss_series(obs, c['M']['CAPE × P']) if 'CAPE × P' in c['M'] else None
    gain = F10_SELECT == 'gain'
    if gain and fss_cp is None:
        raise Missing('CAPE × P (needed for F10_SELECT = "gain")')
    score = fss - fss_cp if gain else fss
    ok = np.isfinite(score) & (tot > 0)
    if ok.sum() < 10:
        raise Missing('ten test windows with lightning')
    thr = float(np.percentile(tot[ok], 100 - F10_ACTIVE_PCT))
    cand = np.where(ok & (tot >= thr))[0]
    season = {t: _SEASON[pd.Timestamp(c['times'][t]).month] for t in cand}
    picks, prank = _pick(score, cand, season)
    kinds = ['high', 'median', 'low']
    idx = np.array([picks[k][0] for k in kinds])
    land = (c['lsm'] >= LAND_LSM) if c['lsm'] is not None else None
    land_share = lambda t: float(obs[t][land].sum() / obs[t].sum()) if land is not None else np.nan
    pct = {k: float(np.percentile(score[cand], F10_PCTS[k])) for k in kinds}
    what = 'FSS U-Net − FSS CAPE × P' if gain else 'FSS of the U-Net'
    num = {'select': what, 'candidates': int(len(cand)), 'active_threshold_strokes': thr, 'score_percentiles': pct}
    if fss_cp is not None:
        d = fss[cand] - fss_cp[cand]
        num['pct_windows_cape_p_better'] = float(100 * np.mean(d < 0))
        num['pct_windows_unet_better'] = float(100 * np.mean(d > 0))
    for k in kinds:
        t, r = picks[k]
        num[k] = {'window': pd.Timestamp(c['times'][t]).strftime('%Y-%m-%d %H UTC'), 'season': season[t],
                  'percentile_rank': float(r), 'score': float(score[t]), 'obs_strokes': float(tot[t]),
                  'land_share': land_share(t), 'fss_unet': float(fss[t]),
                  'fss_cape_p': float(fss_cp[t]) if fss_cp is not None else None}
    # the groups each case stands for: their seasons and how much of their lightning is over land
    groups = {'top 10 %': prank >= 90, 'middle 20 %': (prank >= 40) & (prank <= 60), 'bottom 10 %': prank <= 10}
    num['groups'] = {}
    for g, m in groups.items():
        ts = cand[m]
        num['groups'][g] = {'n': int(len(ts)), 'score_mean': float(score[ts].mean()),
                            'fss_unet_mean': float(fss[ts].mean()),
                            'fss_cape_p_mean': float(fss_cp[ts].mean()) if fss_cp is not None else None,
                            'season_pct': {s: float(100 * np.mean([season[t] == s for t in ts]))
                                           for s in ['DJF', 'MAM', 'JJA', 'SON']},
                            'land_share_mean': float(np.nanmean([land_share(t) for t in ts]))}
    NUMBERS['F10'] = num
    print(f"\n  F10: {len(cand)} candidate windows (≥ {thr:,.0f} strokes); {what}: 10th / 50th / 90th percentile "
          f"{pct['low']:+.2f} / {pct['median']:+.2f} / {pct['high']:+.2f}")
    if fss_cp is not None:
        print(f"    CAPE × P scores higher in {num['pct_windows_cape_p_better']:.0f} % of these windows, the U-Net in "
              f"{num['pct_windows_unet_better']:.0f} %")
    for k in kinds:
        v = num[k]
        print(f"    {F10_ROWS[k]:<16} {v['window']}  ({v['season']}, percentile {v['percentile_rank']:.0f})  "
              f"{v['obs_strokes']:,.0f} strokes, {100 * v['land_share']:.0f} % over land  FSS U-Net {v['fss_unet']:.2f}"
              + (f", CAPE × P {v['fss_cape_p']:.2f}" if fss_cp is not None else ''), flush=True)
    print("    groups:                 n  score  FSS U-Net  FSS CAPE×P   DJF   MAM   JJA   SON   lightning over land")
    for g, v in num['groups'].items():
        sp = v['season_pct']
        print(f"    {g:<20}{v['n']:>5}  {v['score_mean']:+.2f}     {v['fss_unet_mean']:.2f}       "
              + (f"{v['fss_cape_p_mean']:.2f}" if v['fss_cape_p_mean'] is not None else '  – ') + "     "
              + '  '.join(f"{sp[s]:>3.0f}%" for s in sp) + f"   {100 * v['land_share_mean']:.0f} %", flush=True)
    serif = next((f for f in F10_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    hist = None
    if F10_HIST:
        v = score[cand]
        if gain:
            lo, hi = min(np.floor(v.min() * 10) / 10, -0.1), max(np.ceil(v.max() * 10) / 10, 0.1)
            hist = {'bins': np.arange(lo, hi + 1e-9, 0.05), 'xlim': (lo, hi), 'zero': True,
                    'xlabel': f'FSS of the U-Net − FSS of CAPE × P in the {len(cand)} most active test windows '
                              '(> 0: the U-Net scores higher)'}
        else:
            hist = {'xlabel': f'FSS of the U-Net (3 × 3 cells) in the {len(cand)} most active test windows'}
        hist.update(values=v, marks=[(score[picks[k][0]], F10_ROWS[k]) for k in ['low', 'median', 'high']])
    if gain:
        rule = (f"the windows closest to the 90th percentile (top), the median (middle) and the 10th percentile "
                f"(bottom) of the difference between the FSS of the U-Net and that of CAPE × P"
                + (", each from a different season" if F10_DIFF_SEASONS else "") + ": half of these windows have a "
                "larger difference than the middle case, one in ten a larger one than the top case and one in ten a "
                f"smaller one than the bottom case. CAPE × P scores higher in {num['pct_windows_cape_p_better']:.0f} % "
                "of these windows. ")
    else:
        rule = (f"the windows closest to the 90th percentile (top), the median (middle) and the 10th percentile "
                f"(bottom) of the FSS of the U-Net" + (", each from a different season" if F10_DIFF_SEASONS else "")
                + ". ")
    with plt.rc_context({'font.family': serif, 'mathtext.fontset': 'stix'}):
        _cases_figure(D, c, idx, 'F10_case_studies',
                      f"Case studies chosen by how often they occur. Among the {F10_ACTIVE_PCT} % most active test "
                      f"windows ({len(cand)} windows with ≥ {thr:,.0f} observed strokes in the domain), " + rule
                      + ("Bottom: this score for all candidate windows, with the three cases marked. " if F10_HIST
                         else "")
                      + "Columns: WWLLN observations, the U-Net and CAPE × P (both calibrated, as scored), "
                      + (f"as stroke density in strokes km⁻² yr⁻¹ (the window's count as a yearly rate, as in "
                         f"Figure 1; white: fewer than {THR:g} stroke per cell). " if F10_DENSITY else
                         f"in strokes per cell per {D.agg} h (white: < {THR:g}). ")
                      + "FSS (3 × 3 cells) in each panel title.",
                      row_labels=[F10_ROWS[k] for k in kinds], cmap=F10_CMAP, density=F10_DENSITY, hist=hist)

ITEM, make = 'F10', F10_cases

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
