"""
Figure 10: case studies — a window where the U-Net scores high, a typical one and one where it scores low

The cases are chosen by a fixed rule (stated in the caption), not by eye:
  1. only the most active test windows count (F10_ACTIVE_PCT % with the most observed strokes in the domain);
     in nearly empty windows the FSS jumps between 0 and 1 and says little;
  2. among them: the window with the highest FSS of the U-Net, the one closest to the median FSS (typical) and
     the one with the lowest FSS;
  3. the three come from three different seasons (DJF, MAM, JJA, SON), so they are not one storm.
Rows: high, typical, low. Columns: WWLLN, the U-Net and CAPE × P (both calibrated, as scored); FSS in each title.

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
F10_ACTIVE_PCT = 25                     # only the most active 25 % of the test windows are candidates
F10_DIFF_SEASONS = True                 # the three cases from three different seasons
F10_MODEL = 'U-Net'                     # whose FSS (3 × 3 cells, calibrated, as scored) picks the cases
F10_ROWS = {'high': 'High FSS', 'typical': 'Typical FSS', 'low': 'Low FSS'}
F10_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']   # as Figures 5–7
F10_CMAP = F1_CMAP                      # colour map of Figure 1 (rainbow)
F10_DENSITY = True                      # True: strokes km⁻² yr⁻¹ as Figure 1; False: strokes per cell per window

_SEASON = {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM', 6: 'JJA', 7: 'JJA', 8: 'JJA',
           9: 'SON', 10: 'SON', 11: 'SON'}


def _pick(fss, cand, season):
    """high, typical (closest to the median), low — each from a season not used yet (if possible)"""
    med = float(np.median(fss[cand]))
    rule = {'high': lambda p: max(p, key=lambda t: fss[t]), 'low': lambda p: min(p, key=lambda t: fss[t]),
            'typical': lambda p: min(p, key=lambda t: abs(fss[t] - med))}
    picks, used = {}, set()
    for kind in ['high', 'low', 'typical']:              # the two extremes first, then the typical one
        pool = [t for t in cand if t not in picks.values() and not (F10_DIFF_SEASONS and season[t] in used)]
        if not pool:
            print(f"  F10: no candidate left in another season for '{kind}' — season rule relaxed", flush=True)
            pool = [t for t in cand if t not in picks.values()]
        picks[kind] = rule[kind](pool)
        used.add(season[picks[kind]])
    return picks, med


def F10_cases(D):
    c = D.core()
    tot = c['obs'].sum((1, 2))
    fss = fss_series(c['obs'], c['M'][F10_MODEL])
    ok = np.isfinite(fss) & (tot > 0)
    if ok.sum() < 3:
        raise Missing('three test windows with lightning')
    thr = float(np.percentile(tot[ok], 100 - F10_ACTIVE_PCT))
    cand = np.where(ok & (tot >= thr))[0]
    season = {t: _SEASON[pd.Timestamp(c['times'][t]).month] for t in cand}
    picks, med = _pick(fss, cand, season)
    kinds = ['high', 'typical', 'low']
    idx = np.array([picks[k] for k in kinds])
    fss_cp = fss_series(c['obs'], c['M']['CAPE × P']) if 'CAPE × P' in c['M'] else None
    NUMBERS['F10'] = {'candidates': int(len(cand)), 'active_threshold_strokes': thr, 'median_fss': med,
                      **{k: {'window': pd.Timestamp(c['times'][picks[k]]).strftime('%Y-%m-%d %H UTC'),
                             'season': season[picks[k]], 'obs_strokes': float(tot[picks[k]]),
                             'fss_unet': float(fss[picks[k]]),
                             'fss_cape_p': float(fss_cp[picks[k]]) if fss_cp is not None else None} for k in kinds}}
    for k in kinds:
        v = NUMBERS['F10'][k]
        print(f"  F10 {k:<8} {v['window']}  ({v['season']})  {v['obs_strokes']:,.0f} strokes  FSS U-Net "
              f"{v['fss_unet']:.2f}" + (f", CAPE × P {v['fss_cape_p']:.2f}" if fss_cp is not None else ''), flush=True)
    serif = next((f for f in F10_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    with plt.rc_context({'font.family': serif, 'mathtext.fontset': 'stix'}):
        _cases_figure(D, c, idx, 'F10_case_studies',
                      f"Case studies chosen by a fixed rule: among the {F10_ACTIVE_PCT} % most active test windows "
                      f"({len(cand)} windows with ≥ {thr:,.0f} observed strokes in the domain), the window with the "
                      f"highest FSS of the {F10_MODEL} (top), the one closest to the median FSS ({med:.2f}; middle) "
                      f"and the one with the lowest FSS (bottom)"
                      + (", each from a different season" if F10_DIFF_SEASONS else "") + ". Columns: WWLLN "
                      f"observations, the U-Net and CAPE × P (both calibrated, as scored), "
                      + (f"as stroke density in strokes km⁻² yr⁻¹ (the window's count as a yearly rate, as in "
                         f"Figure 1; white: fewer than {THR:g} stroke per cell). " if F10_DENSITY else
                         f"in strokes per cell per {D.agg} h (white: < {THR:g}). ")
                      + "FSS (3 × 3 cells) in each panel title.",
                      row_labels=[F10_ROWS[k] for k in kinds], cmap=F10_CMAP, density=F10_DENSITY)

ITEM, make = 'F10', F10_cases

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
