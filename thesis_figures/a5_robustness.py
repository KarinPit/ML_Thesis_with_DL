"""
Appendix A5: robustness checks (audit.py)

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.a5_robustness [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/a5_robustness.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def A5_robustness(D):
    if not D.args.audit_log or not os.path.exists(D.args.audit_log):
        raise Missing('--audit-log (save it with: python audit.py | tee audit_log.txt)')
    txt = open(D.args.audit_log).read()
    seeds = [float(x) for x in re.findall(r'real model, seed \d+: calibrated FSS ([0-9.]+)', txt)]
    sh = re.search(r'with inputs ([0-9.]+) days earlier FSS drops ([0-9.]+) → ([0-9.]+)', txt)
    shuf = re.search(r'shuffled-target model FSS ([0-9.]+)', txt)
    if not seeds:
        raise Missing(f'seed results in {D.args.audit_log} (run audit.py without --quick)')
    labels, vals, errs = [f'real model\n({len(seeds)} seeds)'], [np.mean(seeds)], [np.std(seeds)]
    if sh:
        labels.append(f'inputs from\n{float(sh.group(1)):g} days earlier'); vals.append(float(sh.group(3))); errs.append(0)
    if shuf:
        labels.append('shuffled\ntargets'); vals.append(float(shuf.group(1))); errs.append(0)
    fig, ax = plt.subplots(figsize=(W1, 2.3))
    ax.bar(range(len(vals)), vals, color=[COL['U-Net']] + ['0.6'] * (len(vals) - 1), width=0.6)
    ax.errorbar(0, vals[0], yerr=errs[0], color='k', lw=0.8, capsize=2)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f'{v:.2f}', ha='center', fontsize=6.5)
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels); ax.set_ylim(0, 1); ax.set_ylabel('FSS (3 × 3 cells)')
    NUMBERS['A5'] = {'seed_fss': seeds}
    save(fig, 'A5_robustness', f"Robustness: FSS of the real model over {len(seeds)} random seeds "
                               f"({np.mean(seeds):.3f} ± {np.std(seeds):.3f}) and of control models that cannot have "
                               "skill: inputs taken from other days, and shuffled targets.")

ITEM, make = 'A5', A5_robustness

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
