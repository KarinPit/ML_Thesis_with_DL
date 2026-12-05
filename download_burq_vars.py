"""
download_burq_vars.py — the ERA5 lightning predictors of Burq et al. (2026), for the Israel/E. Med domain,
from the public ARCO-ERA5 copy on Google Cloud (the same source as download_jones_era5.py).

Burq et al. (2026, EGUsphere preprint egusphere-2026-4363) trained a U-Net for lightning over Europe on five
ERA5 predictors, taken from the lightning model of Battaglioli et al. (2023, NHESS 23, 3651):
  cp          convective precipitation [mm h-1]        ERA5 'convective_precipitation' (accumulated over the hour)
  mu_li       most-unstable lifted index [K]           at 500 hPa; negative = unstable
  mu_mixr     most-unstable mixing ratio [g kg-1]      water-vapour mixing ratio of the most-unstable parcel
  rh_500_850  mean relative humidity 850–500 hPa [%]   (over liquid water)
  (the fifth, the land-sea mask, is already in the data)
They are written to one file per year, data/burq_vars_{year}.nc (hourly, ERA5 0.25° grid, same area as the
other ERA5 files). build_jones_netcdf.py adds them to the model's data files.

How they are computed — the definitions of the thundeR package (Czernecki et al. 2025) that Burq et al. used:
  - Most-unstable parcel: the highest equivalent potential temperature (Bolton 1980, eq. 43) between the
    surface and 3 km above it. Burq et al. computed it on ERA5's 137 model levels; here the candidates are the
    2-m values and the pressure levels between 1000 and 500 hPa that are above the ground, and "3 km above
    the surface" is taken as 300 hPa above the surface pressure.
  - Lifted index: the parcel rises dry-adiabatically to its condensation level (Bolton 1980, eq. 15) and
    moist- (pseudo-) adiabatically from there to 500 hPa; LI = virtual temperature of the air at 500 hPa minus
    the virtual temperature of the parcel there.
  - Relative humidity: pressure-weighted mean over the levels from 850 to 500 hPa that are above the ground.

Download cost: ARCO stores each pressure-level variable one hour at a time with all 37 levels of the whole
globe in one piece, so reading 16 levels costs the same as reading 2. Temperature and specific humidity are
read once per hour; only the four 2-D results are kept (nothing 3-D is stored).

Usage (run it in the terminal; it prints what it is doing as it goes):
    python download_burq_vars.py                                   # 2013–2024, all months
    python download_burq_vars.py --years 2013 2014 --months 1 2 3

Like download_jones_era5.py: month by month, months already in the yearly file are skipped, Ctrl+C stops it
safely (finished months are kept, data/tmp_burq_*), and running the same command again continues where it
stopped. Only one copy can run at a time.
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr
import dask

import download_jones_era5 as E          # same area, ARCO access, yearly-file merge and progress helpers

LEVELS = [1000, 975, 950, 925, 900, 875, 850, 825, 800, 775, 750, 700, 650, 600, 550, 500]   # hPa
SINGLE = ['convective_precipitation', 'surface_pressure', '2m_temperature', '2m_dewpoint_temperature']
PROFILE = ['temperature', 'specific_humidity']
OUT_VARS = {
    'cp':         ('mm h-1', 'Convective precipitation (ERA5), accumulated over the hour'),
    'mu_li':      ('K',      'Most-unstable lifted index at 500 hPa (virtual temperature; negative = unstable)'),
    'mu_mixr':    ('g kg-1', 'Water-vapour mixing ratio of the most-unstable parcel'),
    'rh_500_850': ('%',      'Mean relative humidity (over water) between 850 and 500 hPa, pressure-weighted'),
}

# constants (as in MetPy)
RD, CPD, LV, EPS = 287.04749, 1004.6662, 2.50084e6, 0.6219569
KAPPA = RD / CPD
MU_DEPTH_HPA = 300.0          # "3 km above the surface"
N_STEPS = 30                  # integration steps along the moist adiabat (in log-pressure)


# ── thermodynamics (all vectorised; pressure in hPa, temperature in K, mixing ratio in kg/kg) ─────────
def sat_vapor_pressure(T):
    """Bolton (1980) eq. 10, over water, hPa."""
    return 6.112 * np.exp(17.67 * (T - 273.15) / (T - 29.65))


def dewpoint_from_e(e):
    lg = np.log(np.maximum(e, 1e-6) / 6.112)
    return 243.5 * lg / (17.67 - lg) + 273.15


def mixing_ratio_from_e(e, p):
    return EPS * e / (p - e)


def vapor_pressure_from_q(q, p):
    r = q / (1 - q)
    return r * p / (EPS + r)


def lcl_temperature(T, Td):
    """Bolton (1980) eq. 15."""
    return 1.0 / (1.0 / (Td - 56.0) + np.log(T / Td) / 800.0) + 56.0


def theta_e(T, p, r, Td):
    """Equivalent potential temperature, Bolton (1980) eq. 43."""
    rg = r * 1000.0
    TL = lcl_temperature(T, Td)
    th = T * (1000.0 / p) ** (0.2854 * (1 - 0.00028 * rg))
    return th * np.exp((3.376 / TL - 0.00254) * rg * (1 + 0.00081 * rg))


def virtual_temperature(T, r):
    return T * (r + EPS) / (EPS * (1 + r))


def moist_lapse_dlnp(T, p):
    """dT/d(ln p) along a pseudo-adiabat (the formula MetPy uses)."""
    rs = mixing_ratio_from_e(sat_vapor_pressure(T), p)
    return (RD * T + LV * rs) / (CPD + LV * LV * rs * EPS / (RD * T * T))


def moist_ascent(T0, p0, p1, n=N_STEPS):
    """Temperature after rising pseudo-adiabatically from (T0, p0) to p1 (arrays), RK4 in ln p."""
    x0, x1 = np.log(p0), np.log(p1)
    h = (x1 - x0) / n
    T, x = T0.copy(), x0.copy()
    for _ in range(n):
        k1 = moist_lapse_dlnp(T, np.exp(x))
        k2 = moist_lapse_dlnp(T + 0.5 * h * k1, np.exp(x + 0.5 * h))
        k3 = moist_lapse_dlnp(T + 0.5 * h * k2, np.exp(x + 0.5 * h))
        k4 = moist_lapse_dlnp(T + h * k3, np.exp(x + h))
        T = T + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        x = x + h
    return T


def burq_fields(T, q, ps, t2m, d2m, levels=LEVELS):
    """T, q: (time, level, lat, lon) on `levels` (hPa, 1000 → 500); ps [Pa], t2m, d2m [K]: (time, lat, lon).
    Returns mu_li [K], mu_mixr [g/kg], rh_500_850 [%] as (time, lat, lon) float32 arrays."""
    T = T.astype('float64'); q = np.clip(q.astype('float64'), 1e-8, None)
    lev = np.asarray(levels, dtype='float64')
    p = lev[None, :, None, None] * np.ones_like(T)
    psfc = ps.astype('float64') / 100.0
    above = p <= psfc[:, None]                                      # level above the ground
    e = vapor_pressure_from_q(q, p)
    r = mixing_ratio_from_e(e, p)
    Td = np.minimum(dewpoint_from_e(e), T)
    # candidates: the 2-m values plus the levels within 300 hPa above the surface
    e_s = sat_vapor_pressure(np.minimum(d2m, t2m).astype('float64'))
    Tc = np.concatenate([t2m[:, None].astype('float64'), T], axis=1)
    pc = np.concatenate([psfc[:, None], p], axis=1)
    rc = np.concatenate([mixing_ratio_from_e(e_s, psfc)[:, None], r], axis=1)
    Tdc = np.concatenate([np.minimum(d2m, t2m)[:, None].astype('float64'), Td], axis=1)
    ok = np.concatenate([np.ones_like(psfc, dtype=bool)[:, None], above & (p >= psfc[:, None] - MU_DEPTH_HPA)], axis=1)
    the = np.where(ok, theta_e(Tc, pc, rc, Tdc), -np.inf)
    k = np.argmax(the, axis=1)[:, None]
    T0, p0, r0, Td0 = (np.take_along_axis(a, k, axis=1)[:, 0] for a in (Tc, pc, rc, Tdc))
    mu_mixr = r0 * 1000.0

    # lift to 500 hPa
    TL = lcl_temperature(T0, Td0)
    pL = p0 * (TL / T0) ** (1.0 / KAPPA)
    p500 = np.full_like(T0, 500.0)
    dry = pL <= 500.0                                               # condensation level above 500 hPa
    Tp = np.empty_like(T0)
    Tp[dry] = T0[dry] * (500.0 / p0[dry]) ** KAPPA
    wet = ~dry
    Tp[wet] = moist_ascent(TL[wet], np.minimum(pL[wet], p0[wet]), p500[wet])
    rp = np.where(dry, r0, mixing_ratio_from_e(sat_vapor_pressure(Tp), 500.0))
    i500 = list(levels).index(500)
    Tv_env = virtual_temperature(T[:, i500], r[:, i500])
    mu_li = Tv_env - virtual_temperature(Tp, rp)

    # mean relative humidity 850–500 hPa, pressure-weighted, only levels above the ground
    sel = [i for i, l in enumerate(levels) if 500 <= l <= 850]
    pl = lev[sel]
    w = np.empty(len(pl))                                           # half the distance to the neighbours
    for j in range(len(pl)):
        lo = pl[j - 1] if j > 0 else pl[j]
        hi = pl[j + 1] if j < len(pl) - 1 else pl[j]
        w[j] = (lo - hi) / 2.0
    rh = np.clip(100.0 * e[:, sel] / sat_vapor_pressure(T[:, sel]), 0, 100)
    wt = w[None, :, None, None] * above[:, sel]
    with np.errstate(invalid='ignore', divide='ignore'):
        rh_mid = (rh * wt).sum(1) / wt.sum(1)
    return mu_li.astype('float32'), mu_mixr.astype('float32'), rh_mid.astype('float32')


# ── download ───────────────────────────────────────────────────────────────────────────────────
def compute_month(ds, year, month, label):
    """Read one month from ARCO day by day and return the four 2-D fields as an xr.Dataset."""
    spatial = dict(latitude=slice(E.LAT_MAX, E.LAT_MIN), longitude=slice(E.LON_MIN, E.LON_MAX))
    start = pd.Timestamp(year, month, 1)
    days = pd.date_range(start, start + pd.offsets.MonthEnd(1), freq='D')
    parts = []
    for d, day in enumerate(days, start=1):
        sl = slice(day.isoformat(), (day + pd.Timedelta(hours=23)).isoformat())
        print(f"\r  {label}: day {d}/{len(days)}", end='', flush=True)
        with dask.config.set(scheduler='threads', num_workers=8):      # reading from the cloud: several at once
            s = ds[SINGLE].sel(time=sl, **spatial).load()
            pr = ds[PROFILE].sel(time=sl, **spatial).sel(level=LEVELS).load()
        pr = pr.transpose('time', 'level', 'latitude', 'longitude')
        if list(pr.level.values) != LEVELS:
            pr = pr.sel(level=LEVELS)
        li, mixr, rh = burq_fields(pr['temperature'].values, pr['specific_humidity'].values,
                                   s['surface_pressure'].values, s['2m_temperature'].values,
                                   s['2m_dewpoint_temperature'].values)
        cp = (s['convective_precipitation'].values * 1000.0).clip(min=0).astype('float32')   # m → mm per hour
        dims = ('time', 'latitude', 'longitude')
        parts.append(xr.Dataset({'cp': (dims, cp), 'mu_li': (dims, li), 'mu_mixr': (dims, mixr),
                                 'rh_500_850': (dims, rh)},
                                coords={'time': s.time.values, 'latitude': s.latitude.values,
                                        'longitude': s.longitude.values}))
    out = xr.concat(parts, dim='time')
    for v, (units, name) in OUT_VARS.items():
        out[v].attrs = {'units': units, 'long_name': name}
    return out


def run_year(year, months, out_dir, ds, clock):
    path = f'{out_dir}/burq_vars_{year}.nc'
    have = E.months_in_file(path)
    todo = [m for m in months if m not in have]
    print(f"\n── {year} " + '─' * 60, flush=True)
    if not todo:
        print(f"  months {months} are already in {os.path.basename(path)} — nothing to do.", flush=True)
        return
    print(f"  to compute: months {todo}" + (f"   (already there: {sorted(set(months) & have)})"
                                             if set(months) & have else ''), flush=True)
    t_year, monthly = time.time(), []
    for m in todo:
        tmp = f'{out_dir}/tmp_burq_{year}_{m:02d}.nc'
        label = f'{pd.Timestamp(year, m, 1):%b %Y}'
        if os.path.exists(tmp):
            print(f"  {label}: computed in an earlier run, kept", flush=True)
            clock.total -= 1
        else:
            t0 = time.time()
            month = compute_month(ds, year, m, label)
            E.PARTS[:] = [tmp + '.part']
            month.to_netcdf(tmp + '.part', format='NETCDF4', encoding={'time': E.TIME_ENCODING})
            os.replace(tmp + '.part', tmp)                    # a month counts only when complete
            E.PARTS[:] = []
            sec = time.time() - t0
            print(f"\r  {label}: done in {E._dur(sec)}  —  {clock.month_done(sec)}" + ' ' * 20, flush=True)
        monthly.append(tmp)
    print(f"  merging {len(todo)} month(s) into {os.path.basename(path)} ...", flush=True)
    new = xr.open_mfdataset(monthly, combine='by_coords', chunks={'time': 168})
    E.merge_into_yearly(new, path)
    new.close()
    for f in monthly:
        os.remove(f)
    print(f"  {year} done in {E._dur(time.time() - t_year)}", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Compute the Burq et al. (2026) ERA5 lightning predictors.')
    ap.add_argument('--years', type=int, nargs='+', default=list(range(2013, 2025)), help='years (default 2013–2024)')
    ap.add_argument('--months', type=int, nargs='+', default=list(range(1, 13)), help='months (default all)')
    ap.add_argument('--out-dir', default='data')
    args = ap.parse_args()
    months = sorted(set(args.months))

    lock = os.path.join(args.out_dir, '.download_burq.lock')
    if os.path.exists(lock):
        pid = int(open(lock).read().strip() or 0)
        if pid and os.path.exists(f'/proc/{pid}') and 'download_burq_vars' in open(f'/proc/{pid}/cmdline').read():
            sys.exit(f"Another copy is already running (process {pid}). Stop it first with:  kill {pid}")
    open(lock, 'w').write(str(os.getpid()))

    plan = {y: [m for m in months if m not in E.months_in_file(f'{args.out_dir}/burq_vars_{y}.nc')]
            for y in args.years}
    n = sum(len(v) for v in plan.values())
    print(f"Burq et al. (2026) predictors from ERA5 (ARCO): cp, mu_li, mu_mixr, rh_500_850"
          f"\n  years {args.years[0]}–{args.years[-1]}, months {months}: {n} month(s) to compute"
          f"\n  reads temperature and specific humidity on {len(LEVELS)} levels ({LEVELS[0]}–{LEVELS[-1]} hPa) "
          f"and 4 surface fields, keeps only the 4 results"
          f"\n  into {args.out_dir}/burq_vars_<year>.nc"
          "\n  Ctrl+C stops it safely; run the same command again to continue.", flush=True)
    t_all = time.time()
    try:
        arco = E.open_arco() if n else None
        clock = E.Clock(n)
        for year in args.years:
            run_year(year, months, args.out_dir, arco, clock)
        print(f"\nAll done in {E._dur(time.time() - t_all)}.", flush=True)
    except KeyboardInterrupt:
        for f in E.PARTS:
            if os.path.exists(f):
                os.remove(f)
        print("\n\nStopped (Ctrl+C). Months that finished are kept; run the same command again to continue.",
              flush=True)
        sys.exit(130)
    finally:
        if os.path.exists(lock):
            os.remove(lock)


if __name__ == '__main__':
    main()
