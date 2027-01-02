"""
download_merra2_aer.py — aerosol optical depth for the Israel/E. Med domain from NASA's MERRA-2 reanalysis
(M2T1NXAER, "tavg1_2d_aer_Nx", doi:10.5067/KLICLTZ8EM9D), on the ERA5 0.25° grid.

ERA5 has no aerosol fields (it uses a fixed aerosol climatology). MERRA-2 assimilates satellite aerosol optical
depth and gives it every hour, globally, on a 0.5° × 0.625° grid (about 55 km), from 1980 on. It is in the same
NASA archive (GES DISC) as IMERG and GPM_MERGIR, so the same Earthdata login (~/.netrc) works, and the same
OPeNDAP servers and connection fixes as download_mergir.py are used.

Variables (one file per year: data/merra2_aer_{year}.nc, hourly, the 0.25° cells of the whole merged file,
28–43.25°N, 0–39.25°E; build_jones_netcdf.py adds them to the model's data files):
  aod_total    total aerosol optical depth at 550 nm           (MERRA-2 TOTEXTTAU)
  aod_dust     dust aerosol optical depth at 550 nm            (DUEXTTAU)
  aod_seasalt  sea-salt aerosol optical depth at 550 nm        (SSEXTTAU)
  aod_sulfate  sulfate aerosol optical depth at 550 nm         (SUEXTTAU)
  aod_oc       organic-carbon aerosol optical depth at 550 nm  (OCEXTTAU)
  aod_bc       black-carbon aerosol optical depth at 550 nm    (BCEXTTAU)
MERRA-2 stamps each hour at its middle (00:30 = the mean over 00:00–01:00); here it is stored at the start of the
hour (00:00), like the WWLLN and IMERG hours. The 0.5° × 0.625° values are interpolated linearly to the 0.25° cells.
An hour whose file does not exist is NaN.

Only the domain is downloaded (~1 MB per day instead of the ~400 MB global file). MERRA-2 file names carry a
"stream" number: MERRA2_400 from 2011 on, but a few reprocessed months are MERRA2_401; the script tries 400 and
then 401, so it does not need to know which months those are.

Two OPeNDAP servers have the data (--server), as for download_mergir.py:
  cloud (default)  NASA's "OPeNDAP in the Cloud", opendap.earthdata.nasa.gov
  old              the GES DISC server goldsmr4.gesdisc.eosdis.nasa.gov

Usage (run it in the terminal; it prints what it is doing as it goes):
    python download_merra2_aer.py --test                  # one day only: checks the login and the data, writes nothing
    python download_merra2_aer.py                         # 2013–2024, all months
    python download_merra2_aer.py --years 2021 2022 --months 3 4 5

Day by day (data/tmp_merra2/), merged into the yearly file when a year's months are done. Months already in the
yearly file are skipped. Ctrl+C stops it safely, and if the server answers with an error the script stops with a
message; in both cases running the same command again continues from the last finished day.
Only one copy can run at a time. Afterwards: python build_jones_netcdf.py --years $(seq 2013 2024) --overwrite
"""
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
import xarray as xr

import download_mergir as M              # NASA OPeNDAP: Earthdata session (IPv4, https), fetch(), constraint()
import download_jones_era5 as E          # yearly-file merge, month check and progress helpers

COLLECTION = 'M2T1NXAER.5.12.4'
SERVERS = {
    'old':   'https://goldsmr4.gesdisc.eosdis.nasa.gov/opendap/MERRA2/M2T1NXAER.5.12.4',
    'cloud': 'https://opendap.earthdata.nasa.gov/collections/C1276812830-GES_DISC/granules',
}
STREAMS = ['400', '401']                 # MERRA2_400 (2011 on); some reprocessed months are MERRA2_401
VARS = {                                 # MERRA-2 name → (name here, long name)
    'TOTEXTTAU': ('aod_total',   'Total aerosol optical depth at 550 nm (MERRA-2)'),
    'DUEXTTAU':  ('aod_dust',    'Dust aerosol optical depth at 550 nm (MERRA-2)'),
    'SSEXTTAU':  ('aod_seasalt', 'Sea-salt aerosol optical depth at 550 nm (MERRA-2)'),
    'SUEXTTAU':  ('aod_sulfate', 'Sulfate aerosol optical depth at 550 nm (MERRA-2)'),
    'OCEXTTAU':  ('aod_oc',      'Organic-carbon aerosol optical depth at 550 nm (MERRA-2)'),
    'BCEXTTAU':  ('aod_bc',      'Black-carbon aerosol optical depth at 550 nm (MERRA-2)'),
}
# the 0.25° cell centres of the whole merged file (jones_israel_all_years.nc): 28–43.25°N, 0–39.25°E
TLATS = np.round(np.arange(28.0, 43.25 + 0.001, 0.25), 2)
TLONS = np.round(np.arange(0.0, 39.25 + 0.001, 0.25), 2)
WORKERS = 6                              # days requested at the same time
_stream_of_month = {}                    # (year, month) → the stream number that worked


def granule_url(day, stream):
    name = f'MERRA2_{stream}.tavg1_2d_aer_Nx.{day:%Y%m%d}.nc4'
    if M.SERVER == 'old':
        return f"{SERVERS['old']}/{day:%Y}/{day:%m}/{name}"
    return f"{SERVERS['cloud']}/{COLLECTION}%3A{name}"


def fetch_any_stream(day, constraint):
    """the OPeNDAP subset of the day's file, trying the stream numbers; (dataset, stream) or (None, None)"""
    key = (day.year, day.month)
    for s in dict.fromkeys([_stream_of_month.get(key)] + STREAMS):
        if s is None:
            continue
        ds = M.fetch(granule_url(day, s), constraint)
        if ds is not None:
            _stream_of_month[key] = s
            return ds, s
    return None, None


def subset_indices(day):
    """Rows/columns of the MERRA-2 grid that cover the domain, with one MERRA-2 cell to spare (for interpolation)."""
    ds, _ = fetch_any_stream(day, M.constraint([('lat', []), ('lon', [])]))
    if ds is None:
        raise M.ServerError(f"no MERRA-2 file for {day:%Y-%m-%d} to read the grid from")
    lat, lon = ds['lat'].values, ds['lon'].values
    iy = np.where((lat >= TLATS.min() - 0.5) & (lat <= TLATS.max() + 0.5))[0]
    ix = np.where((lon >= TLONS.min() - 0.625) & (lon <= TLONS.max() + 0.625))[0]
    return (int(iy.min()), int(iy.max())), (int(ix.min()), int(ix.max()))


def one_day(day, rows, cols):
    """The 24 hours of one day on the 0.25° cells: (dataset, hours missing, stream)"""
    (y0, y1), (x0, x1) = rows, cols
    c = M.constraint([(v, [(0, 23), (y0, y1), (x0, x1)]) for v in VARS]
                     + [('lat', [(y0, y1)]), ('lon', [(x0, x1)]), ('time', [(0, 23)])])
    src, stream = fetch_any_stream(day, c)
    hours = pd.date_range(day, periods=24, freq='h')
    dims = ('time', 'latitude', 'longitude')
    if src is None:
        nan = np.full((24, len(TLATS), len(TLONS)), np.nan, dtype='float32')
        data = {name: (dims, nan) for name, _ in VARS.values()}
        missing = 24
    else:
        t = pd.DatetimeIndex(src['time'].values).floor('h')      # 00:30 → 00:00: the hour the mean belongs to
        if not (len(t) == 24 and (t == hours).all()):
            raise M.ServerError(f"unexpected times in the MERRA-2 file of {day:%Y-%m-%d}: {list(t[:3])} …")
        data = {}
        for v, (name, _) in VARS.items():
            a = src[v].transpose('time', 'lat', 'lon').interp(lat=TLATS, lon=TLONS, method='linear')
            data[name] = (dims, a.values.astype('float32'))
        missing = 0
    ds = xr.Dataset(data, coords={'time': hours, 'latitude': TLATS, 'longitude': TLONS})
    for name, long in VARS.values():
        ds[name].attrs = {'units': '1', 'long_name': long}
    ds.attrs['missing_hours'] = missing
    ds.attrs['merra2_stream'] = stream or 'none'
    return ds, missing, stream


def run_year(year, months, out_dir, grid, clock, pool):
    path = f'{out_dir}/merra2_aer_{year}.nc'
    tmp_dir = f'{out_dir}/tmp_merra2'
    os.makedirs(tmp_dir, exist_ok=True)
    have = E.months_in_file(path)
    todo = [m for m in months if m not in have]
    print(f"\n── {year} " + '─' * 60, flush=True)
    if not todo:
        print(f"  months {months} are already in {os.path.basename(path)} — nothing to do.", flush=True)
        return
    print(f"  to download: months {todo}", flush=True)
    t_year, all_days = time.time(), []
    for m in todo:
        start = pd.Timestamp(year, m, 1)
        days = pd.date_range(start, start + pd.offsets.MonthEnd(1), freq='D')
        label = f'{start:%b %Y}'
        files = {day: f'{tmp_dir}/merra2_aer_{day:%Y%m%d}.nc' for day in days}
        new = [day for day, f in files.items() if not os.path.exists(f)]
        t0 = time.time()
        futures = {pool.submit(one_day, day, *grid): day for day in new}
        for k, fut in enumerate(as_completed(futures), start=1):
            day = futures[fut]
            ds, _, _ = fut.result()
            f = files[day]
            E.PARTS[:] = [f + '.part']
            ds.to_netcdf(f + '.part', encoding={'time': E.TIME_ENCODING})
            os.replace(f + '.part', f)                # a day counts only when complete
            E.PARTS[:] = []
            print(f"\r  {label}: day {k}/{len(new)}", end='', flush=True)
        sec = time.time() - t0
        missing, streams = 0, set()
        for f in files.values():                      # days without a file, also from earlier runs
            with xr.open_dataset(f) as dd:
                missing += int(dd.attrs.get('missing_hours', 0))
                streams.add(dd.attrs.get('merra2_stream', '?'))
        info = (f", {missing // 24} day(s) without a file (NaN)" if missing else '') + \
               f", file stream {'/'.join(sorted(streams))}"
        if new:
            print(f"\r  {label}: done in {E._dur(sec)}{info}  —  {clock.month_done(sec)}" + ' ' * 20, flush=True)
        else:
            print(f"  {label}: downloaded in an earlier run, kept{info}", flush=True)
            clock.total -= 1
        all_days += list(files.values())
    print(f"  merging {len(todo)} month(s) into {os.path.basename(path)} ...", flush=True)
    merged = xr.open_mfdataset(all_days, combine='by_coords', chunks={'time': 168})
    E.merge_into_yearly(merged, path)
    merged.close()
    for f in all_days:
        os.remove(f)
    print(f"  {year} done in {E._dur(time.time() - t_year)}", flush=True)


def test(grid):
    day = pd.Timestamp('2020-01-15')
    (y0, y1), (x0, x1) = grid
    print(f"\nTest day {day:%Y-%m-%d}: rows {y0}–{y1}, columns {x0}–{x1} of the MERRA-2 grid "
          f"({y1 - y0 + 1} × {x1 - x0 + 1} cells of 0.5° × 0.625°)", flush=True)
    t0 = time.time()
    ds, missing, stream = one_day(day, *grid)
    if missing:
        sys.exit("  the file for this day does not exist (HTTP 404 for every stream) — check SERVERS in this script")
    print(f"  file {granule_url(day, stream)}\n  answered in {time.time() - t0:.1f} s; "
          f"hours {pd.Timestamp(ds.time.values[0]):%H:%M}–{pd.Timestamp(ds.time.values[-1]):%H:%M}", flush=True)
    for name, long in VARS.values():
        a = ds[name].values
        print(f"  {name:12s} {np.isfinite(a).mean():6.1%} of cells with data, range {np.nanmin(a):.3f} … "
              f"{np.nanmax(a):.3f}, mean {np.nanmean(a):.3f}", flush=True)
    print("\nLooks right if: 100 % of cells have data; total AOD mostly between ~0.05 and ~1 (higher in dust "
          "storms), the parts smaller than the total; hours 00:00–23:00.\nThen run it without --test.", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Download MERRA-2 aerosol optical depth (M2T1NXAER).')
    ap.add_argument('--years', type=int, nargs='+', default=list(range(2013, 2025)), help='years (default 2013–2024)')
    ap.add_argument('--months', type=int, nargs='+', default=list(range(1, 13)), help='months (default all)')
    ap.add_argument('--out-dir', default='data')
    ap.add_argument('--test', action='store_true', help='download one day and print what it got; write nothing')
    ap.add_argument('--server', choices=['cloud', 'old'], default='cloud',
                    help="OPeNDAP server: 'cloud' (opendap.earthdata.nasa.gov, default) or 'old' (goldsmr4.gesdisc)")
    args = ap.parse_args()
    months = sorted(set(args.months))
    warnings.filterwarnings('ignore', message='The specified chunks separate the stored chunks')
    M.SERVER = args.server
    print(f"MERRA-2 aerosol optical depth (NASA OPeNDAP, {args.server} server: {SERVERS[args.server].split('/')[2]})",
          flush=True)
    try:
        grid = subset_indices(pd.Timestamp(args.years[0], months[0], 1))
    except (M.ServerError, requests.RequestException) as e:
        sys.exit(f"\nCould not read the grid from the server:\n{e}")
    if args.test:
        try:
            test(grid)
        except (M.ServerError, requests.RequestException) as e:
            sys.exit(f"\nThe test day failed:\n{e}")
        return

    lock = os.path.join(args.out_dir, '.download_merra2_aer.lock')
    if os.path.exists(lock):
        pid = int(open(lock).read().strip() or 0)
        if pid and os.path.exists(f'/proc/{pid}') and 'download_merra2' in open(f'/proc/{pid}/cmdline').read():
            sys.exit(f"Another copy is already running (process {pid}). Stop it first with:  kill {pid}")
    open(lock, 'w').write(str(os.getpid()))

    plan = {y: [m for m in months if m not in E.months_in_file(f'{args.out_dir}/merra2_aer_{y}.nc')]
            for y in args.years}
    n = sum(len(v) for v in plan.values())
    print(f"  years {args.years[0]}–{args.years[-1]}, months {months}: {n} month(s) to download"
          f"\n  domain {TLATS.min()}–{TLATS.max()}°N, {TLONS.min()}–{TLONS.max()}°E → "
          f"{', '.join(n_ for n_, _ in VARS.values())} on 0.25° cells"
          f"\n  into {args.out_dir}/merra2_aer_<year>.nc"
          "\n  Ctrl+C stops it safely; run the same command again to continue.", flush=True)
    t_all = time.time()
    pool = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        clock = E.Clock(n)
        for year in args.years:
            run_year(year, months, args.out_dir, grid, clock, pool)
        print(f"\nAll done in {E._dur(time.time() - t_all)}.\nNext: python build_jones_netcdf.py --years "
              f"{' '.join(map(str, args.years))} --overwrite", flush=True)
    except (M.ServerError, requests.RequestException) as e:
        for f in E.PARTS:
            if os.path.exists(f):
                os.remove(f)
        print(f"\n\nStopped: the server answered with an error.\n{e}\n\nDays that finished are kept; run the same "
              "command again (now or later) to continue.", flush=True)
        sys.exit(1)
    except KeyboardInterrupt:
        for f in E.PARTS:
            if os.path.exists(f):
                os.remove(f)
        print("\n\nStopped (Ctrl+C). Days that finished are kept; run the same command again to continue.",
              flush=True)
        sys.exit(130)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        if os.path.exists(lock):
            os.remove(lock)


if __name__ == '__main__':
    main()
