"""
Figure 1b: the Figure 1 map (mean WWLLN stroke density, Jones et al. 2026 style) over the ILDN case-study area

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.f01b_climatology_ildn_area [--pred FILE] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/f01b_climatology_ildn_area.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR
from thesis_figures.f01_lightning_climatology import (climatology_map, decade_limits, wwlln_climatology,
                                                       F1_TITLE, F1_TITLE_YEARS)

# Everything else (colours, years, title, fonts) comes from Figure 1's settings in f01_lightning_climatology.py
F1B_BOX        = ILDN_BOX     # lat_min, lat_max, lon_min, lon_max: the ILDN case-study area (common.py)
F1B_SAME_SCALE = True         # the colour bar of Figure 1 (whole domain), so the two maps can be compared;
                              # False = whole decades around the values in this area only
F1B_TICK_STEP  = 1            # degrees between latitude / longitude ticks
F1B_SIZE       = (5.0, 4.6)   # figure width, height (inches)
F1B_COAST      = '10m'        # Natural Earth detail for coastlines and borders (finer than Figure 1's '50m')


def F1B_ildn_area(D):
    c = D.core()
    clim, yrs, period = wwlln_climatology(c)
    lats, lons = c['lats'], c['lons']
    bi = np.where((lats >= F1B_BOX[0] - 1e-6) & (lats <= F1B_BOX[1] + 1e-6))[0]
    bj = np.where((lons >= F1B_BOX[2] - 1e-6) & (lons <= F1B_BOX[3] + 1e-6))[0]
    field = clim[np.ix_(bi, bj)]
    lsm = c.get('lsm')
    title = f"{F1_TITLE} ({period})" if F1_TITLE and F1_TITLE_YEARS else F1_TITLE
    fig, ax = climatology_map(field, lats[bi], lons[bj], title=title, step=F1B_TICK_STEP,
                              lsm=None if lsm is None else lsm[np.ix_(bi, bj)],
                              limits=decade_limits(clim) if F1B_SAME_SCALE else None,
                              figsize=F1B_SIZE, coast_scale=F1B_COAST)
    NUMBERS['F1B'] = {'years': [min(yrs), max(yrs)], 'box': list(F1B_BOX),
                      'area_mean_density': float(np.mean(field)), 'max_density': float(np.max(field))}
    save(fig, 'F01b_lightning_climatology_ildn_area',
         f"Mean WWLLN lightning stroke density (strokes km⁻² yr⁻¹) for {period}"
         + ('' if whole_year() else f" ({months_label(C.MONTHS)})")
         + f" at 0.25° spatial resolution over the ILDN case-study area ({lats[bi].min():.2f}–{lats[bi].max():.2f}°N, "
         f"{lons[bj].min():.2f}–{lons[bj].max():.2f}°E)"
         + (", on the colour scale of Figure 1." if F1B_SAME_SCALE else "."))


ITEM, make = 'F1B', F1B_ildn_area

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
