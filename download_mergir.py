"""
download_mergir.py — cloud-top (infrared) brightness temperature for the Israel/E. Med domain, from NASA's
GPM_MERGIR product, aggregated to the ERA5 0.25° grid.

GPM_MERGIR (doi:10.5067/P4HZB9N27EKU) merges the infrared images of the European, Japanese and US
geostationary satellites into one global (60°S–60°N) map every half hour at 4 km. It is the infrared input of
IMERG and comes from the same NASA archive (GES DISC), so the same Earthdata login (~/.netrc) works.
A cold cloud top means a deep cloud that reaches the cold upper troposphere — the ice-topped clouds that make
lightning. Brightness temperatures below about 235 K (−38 °C) are the usual sign of deep convection.

Variables (one file per year: data/mergir_{year}.nc, hourly, 0.25° cells of the ERA5 grid over 29.75–43.25°N,
9.75–39.25°E; build_jones_netcdf.py adds them to the model's data files):
  tb_mean    mean brightness temperature of the 4-km pixels in the cell [K]
  tb_min     coldest pixel in the cell [K] (the coldest cloud top)
  cold_frac  fraction of the cell's pixels colder than 235 K [0–1]
A cell with data in less than half of its pixels is NaN; an hour whose file does not exist is NaN.

Only the domain is downloaded: the full files are ~40 MB each (one per hour, 4.3 TB for 2013–2024), so the
script asks NASA's OPeNDAP server for the domain only (~1.2 MB per hour). One image per hour is used (the
one at the full hour; the file also has one at half past).

Two OPeNDAP servers have the data (--server):
  cloud (default)  NASA's "OPeNDAP in the Cloud", opendap.earthdata.nasa.gov — where NASA is moving its
                   OPeNDAP service (DAP4 requests, answers in netCDF-4)
  old              the GES DISC server disc2.gesdisc.eosdis.nasa.gov, which NASA is retiring; from EC2 it
                   often did not answer (December 2026)

Usage (run it in the terminal; it prints what it is doing as it goes):
    python download_mergir.py --test                  # one hour only: checks the login and the data, writes nothing
    python download_mergir.py                         # 2013–2024, all months
    python download_mergir.py --years 2021 2022 --months 3 4 5

Day by day (data/tmp_mergir/), merged into the yearly file when a year's months are done. Months already in
the yearly file are skipped. Ctrl+C stops it safely, and if the server answers with an error the script stops
with a message; in both cases running the same command again continues from the last finished day.
Only one copy can run at a time.
"""
import io
import os
import socket
import sys
import time
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import urllib3.util.connection as _urllib3_conn
import xarray as xr

import download_jones_era5 as E          # yearly-file merge, month check and progress helpers

SERVERS = {
    'old':   'https://disc2.gesdisc.eosdis.nasa.gov/opendap/MERGED_IR/GPM_MERGIR.1',
    'cloud': 'https://opendap.earthdata.nasa.gov/collections/C1432254058-GES_DISC/granules',
}
SERVER = 'cloud'                         # --server
COLD = 235.0                             # K: deep-convection threshold
LAT_LO, LAT_HI = 29.75, 43.25            # cell centres (0.25°, the ERA5 grid)
LON_LO, LON_HI = 9.75, 39.25
TLATS = np.round(np.arange(LAT_LO, LAT_HI + 0.001, 0.25), 2)
TLONS = np.round(np.arange(LON_LO, LON_HI + 0.001, 0.25), 2)
WORKERS = 8                              # requests at the same time
OUT_VARS = {
    'tb_mean':   ('K', 'Mean infrared brightness temperature of the cell (GPM_MERGIR)'),
    'tb_min':    ('K', 'Coldest infrared brightness temperature in the cell (GPM_MERGIR)'),
    'cold_frac': ('1', f'Fraction of the cell colder than {COLD:g} K (GPM_MERGIR)'),
}


class ServerError(RuntimeError):
    pass


# Two fixes for the connection to NASA (both found with the check on EC2, December 2026):
#  - IPv4 only: disc2.gesdisc.eosdis.nasa.gov also has an IPv6 address, which this machine cannot reach
#    ("Network is unreachable").
#  - https only: after the Earthdata login, urs.earthdata.nasa.gov sends the request back to
#    http://disc2.../data-redirect (plain http, port 80), which the server then moves to https anyway.
#    Port 80 sometimes did not answer ("Read timed out ... port=80"), so redirects to http:// on a nasa.gov
#    server are followed as https:// directly.
_urllib3_conn.allowed_gai_family = lambda: socket.AF_INET


class _Session(requests.Session):
    def get_redirect_target(self, resp):
        loc = super().get_redirect_target(resp)
        if loc and loc.startswith('http://') and loc[7:].split('/', 1)[0].endswith('.nasa.gov'):
            loc = 'https://' + loc[7:]
        return loc


def granule_url(t):
    t = pd.Timestamp(t)
    if SERVER == 'old':
        return f"{SERVERS['old']}/{t:%Y}/{t.dayofyear:03d}/merg_{t:%Y%m%d%H}_4km-pixel.nc4"
    return f"{SERVERS['cloud']}/GPM_MERGIR.1%3Amerg_{t:%Y%m%d%H}_4km-pixel.nc4"


def constraint(variables):
    """OPeNDAP request for some variables: [(name, [(start, stop), ...]), ...] (stop included).
    old server: DAP2 (Tb[0:0][1:5],lat[1:5]); cloud server: DAP4 (/Tb[0:1:0][1:1:5];/lat[1:1:5])."""
    if SERVER == 'old':
        return ','.join(n + ''.join(f'[{a}:{b}]' for a, b in r) for n, r in variables)
    return ';'.join('/' + n + ''.join(f'[{a}:1:{b}]' for a, b in r) for n, r in variables)


_local = threading.local()
_NC4_LOCK = threading.Lock()


def _session():
    """One requests session per thread. The Earthdata login comes from ~/.netrc (as for IMERG): the server
    sends the request to urs.earthdata.nasa.gov, which reads the user name and password from ~/.netrc."""
    if not hasattr(_local, 's'):
        _local.s = _Session()
    return _local.s


def _open_bytes(content):
    if content[:3] == b'CDF':                          # netCDF-3 (old server)
        return xr.open_dataset(io.BytesIO(content), engine='scipy')
    if content[:4] == b'\x89HDF':                      # netCDF-4 (cloud server): via a temporary file
        import tempfile
        fd, path = tempfile.mkstemp(suffix='.nc4')
        try:
            with os.fdopen(fd, 'wb') as fh:
                fh.write(content)
            with _NC4_LOCK:                              # the netCDF/HDF5 library is not thread-safe: one at a time
                with xr.open_dataset(path, engine='netcdf4') as d:
                    return d.load()
        finally:
            os.remove(path)
    raise ServerError('the answer is not a netCDF file (first bytes: %r)' % content[:60])


def fetch(url, constraint):
    """GET one OPeNDAP subset as netCDF. Returns an xr.Dataset, or None if the file does not exist (404)."""
    full = f"{url}.nc?{constraint}" if SERVER == 'old' else f"{url}.dap.nc4?dap4.ce={constraint}"
    r = _session().get(full, timeout=120)
    if r.status_code == 404:
        return None
    login = (f"Check ~/.netrc (machine urs.earthdata.nasa.gov) and that 'NASA GESDISC DATA ARCHIVE' is approved "
             f"in your Earthdata profile — the same as for IMERG.")
    if r.status_code in (401, 403):
        raise ServerError(f"login refused (HTTP {r.status_code}) for {full}\n{login}")
    if r.status_code >= 500:
        raise ServerError(f"the server had an internal error (HTTP {r.status_code}) for {full}\n"
                          f"This is on NASA's side and usually passes (the cloud OPeNDAP server sometimes fails "
                          f"under load); the login is fine.\n{_text(r)}")
    if r.status_code != 200:
        raise ServerError(f"HTTP {r.status_code} for {full}\n{_text(r)}")
    if 'text/html' in r.headers.get('Content-Type', ''):     # 200 but a web page: the Earthdata login page
        raise ServerError(f"got a web page instead of data (the login page?) for {full}\n{login}")
    return _open_bytes(r.content)


def _text(r):
    """The first lines of an error answer, without HTML tags."""
    import re
    t = re.sub(r'<[^>]+>', ' ', r.text or '')
    return ' '.join(t.split())[:300]


def subset_indices(sample_time):
    """Rows/columns of the 4-km grid that cover the domain (+ half a 0.25° cell), from the server's lat/lon."""
    ds = fetch(granule_url(sample_time), constraint([('lat', []), ('lon', [])]))
    if ds is None:
        raise ServerError(f"no file for {sample_time} to read the grid from")
    lat, lon = ds['lat'].values, ds['lon'].values
    iy = np.where((lat >= LAT_LO - 0.125) & (lat <= LAT_HI + 0.125))[0]
    ix = np.where((lon >= LON_LO - 0.125) & (lon <= LON_HI + 0.125))[0]
    return (int(iy.min()), int(iy.max())), (int(ix.min()), int(ix.max()))


def _cell_of(centres, targets):
    """Index of the 0.25° cell (centres `targets`, ascending) that contains each pixel centre; -1 if none."""
    edges = np.concatenate([targets - 0.125, [targets[-1] + 0.125]])
    i = np.searchsorted(edges, centres, side='right') - 1
    i[(i < 0) | (i >= len(targets))] = -1
    return i


def to_cells(tb, lat, lon):
    """4-km brightness temperatures (lat × lon, K, NaN = missing) → tb_mean, tb_min, cold_frac on the 0.25° cells."""
    iy, ix = _cell_of(lat, TLATS), _cell_of(lon, TLONS)
    ky, kx = iy >= 0, ix >= 0
    tb, iy, ix = tb[np.ix_(ky, kx)], iy[ky], ix[kx]
    ny, nx = len(TLATS), len(TLONS)
    cell = (iy[:, None] * nx + ix[None, :]).ravel()
    v = tb.ravel().astype('float64')
    ok = np.isfinite(v)
    n_all = np.bincount(cell, minlength=ny * nx)
    n = np.bincount(cell[ok], minlength=ny * nx)
    s = np.bincount(cell[ok], weights=v[ok], minlength=ny * nx)
    c = np.bincount(cell[ok], weights=(v[ok] < COLD).astype('float64'), minlength=ny * nx)
    mn = np.full(ny * nx, np.inf)
    np.minimum.at(mn, cell[ok], v[ok])
    good = (n_all > 0) & (n >= 0.5 * n_all)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = {'tb_mean': np.where(good, s / n, np.nan), 'tb_min': np.where(good, mn, np.nan),
               'cold_frac': np.where(good, c / n, np.nan)}
    return {k: a.reshape(ny, nx).astype('float32') for k, a in out.items()}


def one_hour(t, rows, cols):
    """Fields of one hour, or None if the file does not exist."""
    (y0, y1), (x0, x1) = rows, cols
    ds = fetch(granule_url(t), constraint([('Tb', [(0, 0), (y0, y1), (x0, x1)]), ('lat', [(y0, y1)]),
                                           ('lon', [(x0, x1)])]))
    if ds is None:
        return None
    tb = ds['Tb'].values[0].astype('float64')          # xarray applies _FillValue / scale_factor
    tb[(tb < 150) | (tb > 340)] = np.nan               # outside physical range = missing
    lat, lon = ds['lat'].values, ds['lon'].values
    if lat[0] > lat[-1]:
        lat, tb = lat[::-1], tb[::-1]
    return to_cells(tb, lat, lon)


def one_day(day, rows, cols, pool):
    hours = pd.date_range(day, periods=24, freq='h')
    res = list(pool.map(lambda t: one_hour(t, rows, cols), hours))
    missing = sum(r is None for r in res)
    nanf = np.full((len(TLATS), len(TLONS)), np.nan, dtype='float32')
    data = {v: np.stack([(r[v] if r is not None else nanf) for r in res]) for v in OUT_VARS}
    dims = ('time', 'latitude', 'longitude')
    ds = xr.Dataset({v: (dims, a) for v, a in data.items()},
                    coords={'time': hours, 'latitude': TLATS, 'longitude': TLONS})
    for v, (units, name) in OUT_VARS.items():
        ds[v].attrs = {'units': units, 'long_name': name}
    ds.attrs['missing_hours'] = missing
    return ds, missing


def run_year(year, months, out_dir, grid, clock, pool):
    path = f'{out_dir}/mergir_{year}.nc'
    tmp_dir = f'{out_dir}/tmp_mergir'
    os.makedirs(tmp_dir, exist_ok=True)
    have = E.months_in_file(path)
    todo = [m for m in months if m not in have]
    print(f"\n── {year} " + '─' * 60, flush=True)
    if not todo:
        print(f"  months {months} are already in {os.path.basename(path)} — nothing to do.", flush=True)
        return
    print(f"  to download: months {todo}", flush=True)
    t_year, monthly = time.time(), []
    for m in todo:
        start = pd.Timestamp(year, m, 1)
        days = pd.date_range(start, start + pd.offsets.MonthEnd(1), freq='D')
        label = f'{start:%b %Y}'
        t0, fresh = time.time(), 0
        daily = []
        for d, day in enumerate(days, start=1):
            f = f'{tmp_dir}/mergir_{day:%Y%m%d}.nc'
            if not os.path.exists(f):
                print(f"\r  {label}: day {d}/{len(days)}", end='', flush=True)
                ds, _ = one_day(day, *grid, pool)
                E.PARTS[:] = [f + '.part']
                ds.to_netcdf(f + '.part', encoding={'time': E.TIME_ENCODING})
                os.replace(f + '.part', f)            # a day counts only when complete
                E.PARTS[:] = []
                fresh += 1
            daily.append(f)
        sec = time.time() - t0
        missing = 0
        for f in daily:                                   # hours without a file, also from earlier runs
            with xr.open_dataset(f) as dd:
                missing += int(dd.attrs.get('missing_hours', 0))
        if fresh:
            print(f"\r  {label}: done in {E._dur(sec)}"
                  + (f", {missing} hour(s) without a file (NaN)" if missing else '')
                  + f"  —  {clock.month_done(sec)}" + ' ' * 20, flush=True)
        else:
            print(f"  {label}: downloaded in an earlier run, kept"
                  + (f" ({missing} hour(s) without a file, NaN)" if missing else ''), flush=True)
            clock.total -= 1
        monthly.append(daily)
    print(f"  merging {len(todo)} month(s) into {os.path.basename(path)} ...", flush=True)
    new = xr.open_mfdataset([f for daily in monthly for f in daily], combine='by_coords', chunks={'time': 168})
    E.merge_into_yearly(new, path)
    new.close()
    for daily in monthly:
        for f in daily:
            os.remove(f)
    print(f"  {year} done in {E._dur(time.time() - t_year)}", flush=True)


def test(grid):
    t = pd.Timestamp('2020-01-15 12:00')
    (y0, y1), (x0, x1) = grid
    print(f"\nTest hour {t}: {granule_url(t)}\n  rows {y0}–{y1}, columns {x0}–{x1} "
          f"({y1 - y0 + 1} × {x1 - x0 + 1} pixels of 4 km)", flush=True)
    t0 = time.time()
    r = one_hour(t, *grid)
    if r is None:
        sys.exit("  the file for this hour does not exist (HTTP 404) — check SERVERS in this script")
    print(f"  answered in {time.time() - t0:.1f} s", flush=True)
    for v, a in r.items():
        print(f"  {v:10s} {np.isfinite(a).mean():6.1%} of cells with data, "
              f"range {np.nanmin(a):.2f} … {np.nanmax(a):.2f} {OUT_VARS[v][0].replace('1', '')}", flush=True)
    print("\nLooks right if: about 100 % of cells have data, tb_mean between ~200 and ~300 K, tb_min a bit lower, "
          "cold_frac between 0 and 1.\nThen run it without --test.", flush=True)


def main():
    import argparse
    ap = argparse.ArgumentParser(description='Download GPM_MERGIR cloud-top brightness temperature.')
    ap.add_argument('--years', type=int, nargs='+', default=list(range(2013, 2025)), help='years (default 2013–2024)')
    ap.add_argument('--months', type=int, nargs='+', default=list(range(1, 13)), help='months (default all)')
    ap.add_argument('--out-dir', default='data')
    ap.add_argument('--test', action='store_true', help='download one hour and print what it got; write nothing')
    ap.add_argument('--server', choices=['cloud', 'old'], default='cloud',
                    help="OPeNDAP server: 'cloud' (opendap.earthdata.nasa.gov, default) or 'old' (disc2.gesdisc)")
    args = ap.parse_args()
    months = sorted(set(args.months))
    warnings.filterwarnings('ignore', message='The specified chunks separate the stored chunks')

    global SERVER
    SERVER = args.server
    print(f"GPM_MERGIR cloud-top brightness temperature (NASA OPeNDAP, {SERVER} server: "
          f"{SERVERS[SERVER].split('/')[2]})", flush=True)
    try:
        grid = subset_indices(pd.Timestamp(args.years[0], months[0], 1))
    except (ServerError, requests.RequestException) as e:
        sys.exit(f"\nCould not read the grid from the server:\n{e}")
    if args.test:
        try:
            test(grid)
        except (ServerError, requests.RequestException) as e:
            sys.exit(f"\nThe test hour failed:\n{e}")
        return

    lock = os.path.join(args.out_dir, '.download_mergir.lock')
    if os.path.exists(lock):
        pid = int(open(lock).read().strip() or 0)
        if pid and os.path.exists(f'/proc/{pid}') and 'download_mergir' in open(f'/proc/{pid}/cmdline').read():
            sys.exit(f"Another copy is already running (process {pid}). Stop it first with:  kill {pid}")
    open(lock, 'w').write(str(os.getpid()))

    plan = {y: [m for m in months if m not in E.months_in_file(f'{args.out_dir}/mergir_{y}.nc')] for y in args.years}
    n = sum(len(v) for v in plan.values())
    print(f"  years {args.years[0]}–{args.years[-1]}, months {months}: {n} month(s) to download"
          f"\n  domain {LAT_LO}–{LAT_HI}°N, {LON_LO}–{LON_HI}°E → tb_mean, tb_min, cold_frac on 0.25° cells"
          f"\n  into {args.out_dir}/mergir_<year>.nc"
          "\n  Ctrl+C stops it safely; run the same command again to continue.", flush=True)
    t_all = time.time()
    pool = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        clock = E.Clock(n)
        for year in args.years:
            run_year(year, months, args.out_dir, grid, clock, pool)
        print(f"\nAll done in {E._dur(time.time() - t_all)}.", flush=True)
    except (ServerError, requests.RequestException) as e:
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
