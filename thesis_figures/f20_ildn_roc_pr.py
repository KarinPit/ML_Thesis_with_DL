"""
Figure 20: ROC and precision–recall curves against the Israeli network (ILDN) — Figure 16 again, in the box around
Israel, on the ILDN test year (ILDN_SPLIT in common.py), with ILDN as the truth

Every cell of every test window is one case; an event is ≥ THR ILDN stroke in the cell in that window. Each model's
score is its expected number of strokes before calibration (the calibration does not change which cell ranks above
which). Models: the U-Net trained on WWLLN, the U-Net trained on ILDN, the U-Net fine-tuned on ILDN, CAPE × P and the
ILDN climatology (each if present), as in Figure 17 and Table 6.
(a) ROC: hit rate (POD) against false-alarm rate; ROC-AUC in the legend.
(b) Precision (1 − FAR) against recall (POD); PR-AUC in the legend; dotted: the event rate (a random guess).

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f20_ildn_roc_pr --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f20_ildn_roc_pr.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from matplotlib import font_manager
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from thesis_figures.f16_roc_pr import _thin, F16_FONTS, F16_POINTS
from thesis_figures.f17_ildn_skill import ildn_estimates

# ── settings for this figure ────────────────────────────────────────────────────────────────
F20_MODELS = [('U-Net', '#519F3E'), ('U-Net, trained on ILDN', '#5E2B7E'), ('U-Net, fine-tuned on ILDN', '#1B4D2A'),
              ('CAPE × P', '#3B76B0'), ('Climatology', '#8C8C8C')]       # (model, colour) as Figure 17; if present
F20_NAMES = {'U-Net': 'U-Net trained on WWLLN', 'U-Net, trained on ILDN': 'U-Net trained on ILDN',
             'U-Net, fine-tuned on ILDN': 'U-Net fine-tuned on ILDN'}     # names in the legend, as in the text


def F20_ildn_roc_pr(D):
    E = ildn_estimates(D)
    r, obs, t, sel = E['r'], E['obs'], E['t'], E['sel']
    raw = {n: r['fields'][n][sel] for n in ('U-Net', 'CAPE × P', 'U-Net, trained on ILDN',
                                            'U-Net, fine-tuned on ILDN') if n in r['fields']}
    if E['clim'] is not None:
        raw['Climatology'] = np.stack([E['clim'][m] for m in t.month]).astype('float32')
    y = (obs >= THR).ravel()
    rate = float(y.mean())
    res, curves = {}, {}
    print(f"\n  F20: {len(obs)} ILDN test windows × {obs.shape[1] * obs.shape[2]} cells; event rate {rate:.4f}", flush=True)
    for name, col in F20_MODELS:
        if name not in raw:
            continue
        p = np.clip(np.nan_to_num(raw[name]).astype('float64'), 0, None).ravel()   # expected strokes (no ties at 1)
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        res[name] = {'roc_auc': float(roc_auc_score(y, p)), 'pr_auc': float(average_precision_score(y, p))}
        curves[name] = (fpr, tpr, rec, prec, col)
        print(f"    {F20_NAMES.get(name, name):<14} ROC-AUC {res[name]['roc_auc']:.3f}   PR-AUC {res[name]['pr_auc']:.3f}",
              flush=True)
    NUMBERS['F20'] = {'event_rate': rate, **res}
    serif = next((f for f in F16_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9,
          'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8, 'axes.titlesize': 9.5}
    with plt.rc_context(rc):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(W2, 4.1), gridspec_kw={'wspace': 0.3})
        fig.subplots_adjust(bottom=0.27)
        ax.plot([0, 1], [0, 1], color='0.6', ls='--', lw=0.8, zorder=1, label='No skill (a)')
        for name, (fpr, tpr, rec, prec, col) in curves.items():
            short = F20_NAMES.get(name, name)
            ax.plot(*_thin(fpr, tpr, F16_POINTS), color=col, lw=1.5, zorder=2,
                    label=f"{short}: ROC-AUC {res[name]['roc_auc']:.2f}, PR-AUC {res[name]['pr_auc']:.2f}")
            bx.plot(*_thin(rec, prec, F16_POINTS), color=col, lw=1.5, zorder=2)
        rnd = bx.axhline(rate, color='0.6', ls=':', lw=1.0, zorder=1)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.0); bx.set_xlim(0, 1); bx.set_ylim(0, 1.0)
        ax.set_xlabel('False-alarm rate'); ax.set_ylabel('Hit rate (POD)')
        bx.set_xlabel('Recall (POD)'); bx.set_ylabel('Precision (1 − FAR)')
        ax.set_title('(a) ROC curve against ILDN', pad=4); bx.set_title('(b) Precision–recall curve against ILDN', pad=4)
        # one legend for both panels, under them, so that no curve is hidden
        h, l = ax.get_legend_handles_labels()
        h = h[1:] + [h[0], rnd]; l = l[1:] + [l[0], f'Random guess, the event rate (b): {rate:.2f}']
        fig.legend(h, l, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=8,
                   handlelength=2.2, columnspacing=2.0)
        for a_ in (ax, bx):
            a_.set_aspect('equal')
            a_.grid(True, ls='--', color='0.88', lw=0.6, zorder=0); a_.set_axisbelow(True)
    per = r['period_common'] if 'common' in r['scores'] else r['period']
    per = '; '.join(p for p in per.split('; ') if int(p[-4:]) in ildn_test_years(E['c']))
    save(fig, 'F20_ildn_roc_pr',
         f"Ranking of lightning cells against the Israeli Lightning Detection Network (ILDN), cell by cell in the box "
         f"{ILDN_BOX[0]:g}–{ILDN_BOX[1]:g}°N, {ILDN_BOX[2]:g}–{ILDN_BOX[3]:g}°E, in every {D.agg}-h window of {per} "
         f"({len(obs)} windows; an event is ≥ {THR:g} ILDN stroke in a cell, {100 * rate:.1f} % of all cells). Score: "
         "each model's expected number of strokes before calibration (quantile mapping does not change the ranking). "
         "(a) ROC curve: hit rate against false-alarm rate (false alarms divided by all cells without lightning); "
         "dashed: no skill. (b) Precision–recall curve; dotted: the event rate, the precision of a random guess. "
         "Areas under the curves in the legend. The fine-tuned U-Net is the U-Net trained on WWLLN, trained further "
         "on ILDN; climatology: the ILDN mean of the same calendar month. Areas under the curves: " + '; '.join(f"{F20_NAMES.get(n, n)} ROC-AUC {v['roc_auc']:.3f}, PR-AUC {v['pr_auc']:.3f}"
                                 for n, v in res.items()) + ".")

ITEM, make = 'F20', F20_ildn_roc_pr

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
