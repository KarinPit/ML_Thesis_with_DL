"""
Table 4: mean bias over land and sea

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.t4_bias_land_sea [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/t4_bias_land_sea.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def T4_bias(D):
    c = D.core()
    if c['lsm'] is None:
        raise Missing('land–sea mask')
    obs = c['to_density'](c['obs'].mean(0))
    regions = {'Whole domain': np.ones_like(obs, bool), 'Land': c['lsm'] >= LAND_LSM, 'Sea': c['lsm'] < LAND_LSM}
    models = {'U-Net (Poisson rate)': c['RAW']['U-Net'], 'U-Net (calibrated)': c['M']['U-Net']}
    models.update({k + ' (fitted constant)' if k == 'CAPE × P' else k: v for k, v in c['RAW'].items() if k != 'U-Net'})
    rows = []
    for rname, rm in regions.items():
        o = obs[rm].mean()
        row = [rname, f'{o:.3g}']
        for n, m in models.items():
            if m is None:
                continue
            d = c['to_density'](m.mean(0))[rm].mean() - o
            row.append(f'{d:+.3g} ({100 * d / max(o, 1e-12):+.0f}%)')
        rows.append(row)
    cols = ['Region', 'Observed'] + [n for n, m in models.items() if m is not None]
    write_table('T4_bias_land_sea', pd.DataFrame(rows, columns=cols),
                f"Mean bias (model − observed) in strokes km⁻² yr⁻¹{rate_note()} on the test years, with the relative "
                f"bias in brackets. Land: lsm ≥ {LAND_LSM}. The Poisson rate (expected strokes) is the U-Net output "
                "for amounts; the calibrated output sets most weak values to zero and is meant for event scores.")

ITEM, make = 'T4', T4_bias

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
