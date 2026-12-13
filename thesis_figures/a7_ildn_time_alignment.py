"""
Appendix A7: time alignment of ILDN and WWLLN

Run just this item (on EC2, from the repo folder):
    python -m thesis_figures.a7_ildn_time_alignment [--pred FILE] [--val] …   (same options as python -m thesis_figures)
"""
import os, sys
if __package__ in (None, ''):          # also works as: python thesis_figures/a7_ildn_time_alignment.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from thesis_figures.common import *    # noqa: F401,F403  settings, data loading, helpers
import thesis_figures.common as C      # run-time settings: C.MONTHS, C.VAL_MODE, C.OUT_DIR


def A7_ildn_time(D):
    r = _ildn(D)
    if not D.hourly_path or not os.path.exists(D.hourly_path):
        raise Missing(f'hourly data file {D.hourly_path}')
    h = xr.open_dataset(D.hourly_path)['ltg']
    hb = h.isel(lat=np.where((h.lat >= ILDN_BOX[0] - 1e-6) & (h.lat <= ILDN_BOX[1] + 1e-6))[0],
                lon=np.where((h.lon >= ILDN_BOX[2] - 1e-6) & (h.lon <= ILDN_BOX[3] + 1e-6))[0])
    hb = hb.sel(time=hb.time.dt.year.isin(r['years']) & hb.time.dt.month.isin(C.MONTHS))
    w = hb.sum(['lat', 'lon'], min_count=1).to_series()
    i_h = r['il_hourly'].reindex(w.index)                     # ILDN strokes per hour in the box (NaN = no data)
    lags = np.arange(-6, 7)
    cors = []
    for L in lags:
        a, b = w.values, i_h.shift(-L).values
        ok = np.isfinite(a) & np.isfinite(b)
        cors.append(pearsonr(np.log1p(a[ok]), np.log1p(b[ok]))[0] if ok.sum() > 10 else np.nan)
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    ax.plot(lags, cors, '-o', color='0.2', ms=3)
    ax.axvline(0, color='0.5', ls=':', lw=0.8)
    ax.set_xlabel('lag L (h): WWLLN(t) vs ILDN(t + L)'); ax.set_ylabel('r (hourly box totals, log)')
    best = int(lags[np.nanargmax(cors)])
    save(fig, 'A7_ildn_time_alignment', f"Time alignment check: correlation of hourly WWLLN and ILDN stroke counts "
                                        f"in the ILDN box at different lags; best lag {best:+d} h.")

ITEM, make = 'A7', A7_ildn_time

if __name__ == '__main__':
    from thesis_figures.__main__ import main
    main(only=[ITEM])
