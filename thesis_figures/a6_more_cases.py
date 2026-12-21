"""
Appendix A6: further case studies

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.a6_more_cases [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/a6_more_cases.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def A6_more_cases(D):
    c = D.core()
    tot = c['obs'].sum((1, 2))
    idx = np.argsort(tot)[::-1][:N_MORE_CASES]
    idx = idx[tot[idx] > 0]
    if not len(idx):
        raise Missing('further active windows')
    from thesis_figures.f10_case_studies import F10_CMAP, F10_DENSITY      # the same colours and units as Fig. 10
    _cases_figure(D, c, idx, 'A6_more_cases', "Further case studies: the most active test windows, in the layout of "
                  "Fig. 10.", cmap=F10_CMAP, density=F10_DENSITY)

ITEM, make = 'A6', A6_more_cases

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
