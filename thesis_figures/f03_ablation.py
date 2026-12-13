"""
Figure 3: ablation (what each change added)

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f03_ablation [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f03_ablation.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def F3_ablation(D):
    c = D.core()
    rows, series_of = [], []
    for label, fname, var, old in ABLATION:
        path = D.path(fname)
        series = _pred_file_fss(D, path, var, c) if fname else fss_series(c['obs'], c['M']['U-Net'] if var == 'pred_count'
                                                                         else c['M']['U-Net (raw)'])
        series_of.append(series)
        if series is not None:
            m, lo, hi = mean_ci(series, c['blocks'])
            rows.append((label, m, lo, hi, 'file'))
            continue
        if D.season != 'OND' or D.eval_months:     # the earlier runs were Oct–Dec runs scored on Oct–Dec
            rows.append((label, np.nan, np.nan, np.nan, 'missing'))
            continue
        js = os.path.join(OLD_FIG_DIR, old, 'run_summary.json')
        if not os.path.exists(js):
            js = os.path.join(HERE, 'figures', old, 'run_summary.json')
        if os.path.exists(js):
            m = json.load(open(js)).get('metrics', {}).get('fss_3x3')
            rows.append((label, m if m is not None else np.nan, np.nan, np.nan, 'earlier run'))
        else:
            rows.append((label, np.nan, np.nan, np.nan, 'missing'))
    if sum(r[4] != 'missing' for r in rows) < 2:
        raise Missing('at least two ablation steps (ABLATION files or figures/_old/<run>/run_summary.json)')
    r14 = mean_ci(fss_series(c['obs'], c['M']['CAPE × P']), c['blocks']) if 'CAPE × P' in c['M'] else None
    fig, ax = plt.subplots(figsize=(W1 + 0.6, 2.6))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, m, lo, hi, kind) in zip(y, rows):
        if not np.isfinite(m):
            continue
        filled = kind == 'file'
        if filled:
            ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt='o', color=COL['U-Net'], ms=4, capsize=2, lw=1)
        else:
            ax.plot(m, yi, 'o', mfc='white', mec=COL['U-Net'], ms=4)
        ax.text(m + 0.012, yi + 0.12, f'{m:.2f}', fontsize=6.5, va='bottom')
    gains = {}
    for i in range(1, len(rows)):                   # gain over the previous step, paired on the same windows
        if series_of[i] is not None and series_of[i - 1] is not None:
            g = paired_ci(series_of[i], series_of[i - 1], c['blocks'])
            gains[rows[i][0]] = g
            ax.text(1.02, (y[i] + y[i - 1]) / 2, f"{g[0]:+.3f}\n[{g[1]:+.3f}, {g[2]:+.3f}]", transform=ax.get_yaxis_transform(),
                    fontsize=5.8, va='center', color='0.3')
    if gains:
        ax.text(1.02, y.max() + 0.6, 'gain over the\nstep above [95 % CI]', transform=ax.get_yaxis_transform(),
                fontsize=5.8, va='center', color='0.3', fontweight='bold')
    if r14:
        ax.axvline(r14[0], color=COL['CAPE × P'], ls='--', lw=0.9)
        ax.text(r14[0], y.max() + 0.6, 'CAPE × P\n(calibrated)', color=COL['CAPE × P'], fontsize=6.3, ha='center')
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel('FSS (3 × 3 cells, ≥ 1 stroke)')
    vals = [r[1] for r in rows if np.isfinite(r[1])] + ([r14[0]] if r14 else [])
    ax.set_xlim(max(0, min(vals) - 0.08), min(1, max(vals) + 0.1)); ax.set_ylim(-0.6, len(rows) - 0.2 + 0.8)
    if any(r[4] == 'earlier run' for r in rows):
        ax.plot([], [], 'o', mfc='white', mec=COL['U-Net'], ms=4, label='earlier run (no CI yet)')
        ax.errorbar([], [], xerr=[], fmt='o', color=COL['U-Net'], ms=4, label='this run, 95 % CI')
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.3)
    NUMBERS['F3'] = {r[0]: {'fss': r[1], 'ci': [r[2], r[3]], 'source': r[4],
                            'gain_vs_previous': list(gains[r[0]]) if r[0] in gains else None} for r in rows}
    gain = rows[-1][1] - rows[0][1] if np.isfinite(rows[-1][1]) and np.isfinite(rows[0][1]) else np.nan
    vs_r14 = (paired_ci(fss_series(c['obs'], c['M']['U-Net']), fss_series(c['obs'], c['M']['CAPE × P']), c['blocks'])
              if 'CAPE × P' in c['M'] else None)
    NUMBERS['F3']['final_minus_cape_p'] = list(vs_r14) if vs_r14 else None
    save(fig, 'F03_ablation',
         f"Ablation from the set-up of Jones et al. (2026) to the final model. Each row adds one change; points show "
         f"the mean FSS (3 × 3 cells, ≥ 1 stroke per window) on the test years with 95 % block-bootstrap confidence "
         f"intervals. These intervals are wide because some days are harder than others for every model; whether a "
         f"step helps is tested on the per-window difference between consecutive steps (numbers on the right, "
         f"paired 95 % CI), where both have predictions. Total gain: {fmt(gain)}. The dashed line is the calibrated "
         f"CAPE × P baseline" + (f"; final model minus CAPE × P: {fmt_ci(*vs_r14, nd=3)} (paired)." if vs_r14 else '.')
         + (" Open circles: earlier runs, shown without intervals until their predictions are regenerated."
            if any(r[4] == 'earlier run' for r in rows) else ''))

ITEM, make = 'F3', F3_ablation

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
