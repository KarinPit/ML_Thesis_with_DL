"""
Figure 16: ROC and precision–recall curves (does the model rank lightning cells above the others?)

Every grid cell of every test window is one case; an event is ≥ THR stroke in the cell in that window (as POD, FAR
and F1 in Table 3). Each model gives a score per cell: the probability of at least one stroke, 1 − exp(−λ), from
its expected number of strokes λ before calibration (the U-Net's Poisson rate; CAPE × P with its fitted constant;
climatology: the training-year mean of the month). The calibration does not change which cell ranks above which,
so the calibrated U-Net has the same curves. Persistence (lightning in the previous window: yes or no) has no
ranking, so it is one point.
(a) ROC: hit rate (POD) against false-alarm rate (false alarms / all cells without lightning); ROC-AUC in the legend.
(b) Precision (1 − FAR) against recall (POD); average precision (PR-AUC) in the legend. Dotted: the event rate,
    the precision of a random guess.
Cell by cell, without the 3 × 3 tolerance of the FSS: a storm one cell off counts as a miss.

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f16_roc_pr --pred unet_12h_poisson_inoursburqir_ALL_predictions.nc
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f16_roc_pr.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from matplotlib import font_manager
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

# ── settings for this figure ────────────────────────────────────────────────────────────────
F16_MODELS = [('U-Net', '#519F3E'), ('CAPE × P', '#3B76B0'), ('Climatology', '#8C8C8C')]   # curves (RAW rates)
F16_PERSISTENCE = None                  # colour of a persistence point, e.g. '#EE8636' (None: leave it out)
F16_POINTS = 2000                       # points per drawn curve (the scores use every cell)
F16_FONTS = ['Times New Roman', 'Times', 'Liberation Serif', 'Nimbus Roman', 'STIXGeneral']
F16_LEGEND_GAP = 0.70                   # inches from the bottom of the plots to the top of the legend
                                        # (the tick labels and the axis titles take about 0.42)


def _thin(x, y, n):
    """at most n points of a curve, for drawing"""
    if len(x) <= n:
        return x, y
    i = np.unique(np.linspace(0, len(x) - 1, n).astype(int))
    return x[i], y[i]


def draw_roc_pr(curves, res, rate, titles, names=None, pers=None, pers_colour=None):
    """the ROC (a) and precision–recall (b) panels with one legend under both, as every ROC figure of the thesis.
    curves: name → (fpr, tpr, recall, precision, colour); res: name → {'roc_auc', 'pr_auc'}; rate: the event rate;
    titles: the two panel titles; names: names for the legend; pers: a persistence point (optional)"""
    names = names or {}
    serif = next((f for f in F16_FONTS if f in {x.name for x in font_manager.fontManager.ttflist}), 'STIXGeneral')
    rc = {'font.family': serif, 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9,
          'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 8, 'axes.titlesize': 9.5}
    with plt.rc_context(rc):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(W2, 4.6), gridspec_kw={'wspace': 0.3})
        fig.subplots_adjust(top=0.95, bottom=0.30)
        ax.plot([0, 1], [0, 1], color='0.6', ls='--', lw=0.8, zorder=1, label='No skill (a)')
        for name, (fpr, tpr, rec, prec, col) in curves.items():
            ax.plot(*_thin(fpr, tpr, F16_POINTS), color=col, lw=1.5, zorder=2,
                    label=f"{names.get(name, name)}: ROC-AUC {res[name]['roc_auc']:.2f}, "
                          f"PR-AUC {res[name]['pr_auc']:.2f}")
            bx.plot(*_thin(rec, prec, F16_POINTS), color=col, lw=1.5, zorder=2)
        if pers:
            ax.plot(pers['pofd'], pers['pod'], 'o', color=pers_colour, ms=6, mec='black', mew=0.6, zorder=3,
                    label='Persistence (one point)')
            bx.plot(pers['pod'], pers['precision'], 'o', color=pers_colour, ms=6, mec='black', mew=0.6, zorder=3)
        rnd = bx.axhline(rate, color='0.6', ls=':', lw=1.0, zorder=1)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.0); bx.set_xlim(0, 1); bx.set_ylim(0, 1.0)
        ax.set_xlabel('False-alarm rate'); ax.set_ylabel('Hit rate (POD)')
        bx.set_xlabel('Recall (POD)'); bx.set_ylabel('Precision (1 − FAR)')
        ax.set_title(titles[0], pad=4); bx.set_title(titles[1], pad=4)
        for a_ in (ax, bx):
            a_.set_aspect('equal')
            a_.grid(True, ls='--', color='0.88', lw=0.6, zorder=0); a_.set_axisbelow(True)
        # one legend for both panels, under them, so that no curve is hidden: the models, then the reference lines
        h, l = ax.get_legend_handles_labels()
        k = [i for i, x in enumerate(l) if x != 'No skill (a)'] + [l.index('No skill (a)')]
        h = [h[i] for i in k] + [rnd]
        l = [l[i] for i in k] + [f'Random guess, the event rate (b): {rate:.2f}']
        fig.canvas.draw()                               # the plot positions are final (equal aspect) after drawing
        y0 = min(ax.get_position().y0, bx.get_position().y0)
        fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, y0 - F16_LEGEND_GAP / fig.get_size_inches()[1]),
                   ncol=2, frameon=False, fontsize=8, handlelength=2.2, columnspacing=2.0)
    return fig


def F16_roc_pr(D):
    c = D.core()
    obs = c['obs']
    v = c.get('valid_pers')                              # windows with a previous window (persistence)
    use_pers = v is not None and np.asarray(v, bool).sum() > 0.5 * len(obs)
    keep = np.asarray(v, bool) if use_pers else np.ones(len(obs), bool)   # the same windows for every model
    y = (obs[keep] >= THR).ravel()
    rate = y.mean()
    res = {}
    print(f"\n  F16: {keep.sum()} test windows × {obs.shape[1] * obs.shape[2]} cells; event rate {rate:.4f}", flush=True)
    curves = {}
    for name, col in F16_MODELS:
        if name not in c['RAW']:
            print(f"    {name}: no expected strokes — left out", flush=True)
            continue
        # the expected strokes λ themselves as the score: the same ranking as P(≥ 1 stroke) = 1 − exp(−λ), but
        # 1 − exp(−λ) rounds to exactly 1 for large λ, which would tie the strongest cells and bend the curves
        p = np.clip(c['RAW'][name][keep].astype('float64'), 0, None).ravel()
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        res[name] = {'roc_auc': float(roc_auc_score(y, p)), 'pr_auc': float(average_precision_score(y, p))}
        curves[name] = (fpr, tpr, rec, prec, col)
        print(f"    {name:<12} ROC-AUC {res[name]['roc_auc']:.3f}   PR-AUC {res[name]['pr_auc']:.3f}", flush=True)
    pers = None
    if F16_PERSISTENCE and use_pers and 'Persistence' in c['M']:
        pp = (c['M']['Persistence'][keep] >= THR).ravel()
        hit, fa = np.sum(pp & y), np.sum(pp & ~y)
        pers = {'pod': float(hit / max(y.sum(), 1)), 'pofd': float(fa / max((~y).sum(), 1)),
                'precision': float(hit / max(pp.sum(), 1))}
        res['Persistence'] = pers
        print(f"    Persistence  one point: POD {pers['pod']:.3f}, false-alarm rate {pers['pofd']:.4f}, "
              f"precision {pers['precision']:.3f}", flush=True)
    NUMBERS['F16'] = {'event_rate': float(rate), **res}
    fig = draw_roc_pr(curves, res, rate, ('(a) ROC curve', '(b) Precision–recall curve'), pers=pers,
                      pers_colour=F16_PERSISTENCE)
    te = c['te_years']
    save(fig, 'F16_roc_pr',
         f"Ranking of lightning cells, cell by cell in every {D.agg}-h window of the test year"
         f"{'s' if len(te) > 1 else ''} {', '.join(map(str, te))} ({keep.sum()} windows; an event is ≥ {THR:g} stroke in "
         f"a cell, {100 * rate:.1f} % of all cells). Score: each model's expected number of strokes before calibration, "
         "which ranks the cells as the probability of at least one stroke does (quantile mapping does not change the "
         "ranking either). "
         "(a) ROC curve: hit rate against false-alarm rate (false alarms divided by all cells without lightning); "
         "dashed: no skill. (b) Precision–recall curve; dotted: the event rate, the precision of a random guess. "
         "Areas under the curves in the legend: "
         + '; '.join(f"{n} ROC-AUC {r['roc_auc']:.3f}, PR-AUC {r['pr_auc']:.3f}" for n, r in res.items()
                     if 'roc_auc' in r)
         + (". Persistence (lightning in the previous window: yes or no) is one point." if pers else "."))

ITEM, make = 'F16', F16_roc_pr

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
