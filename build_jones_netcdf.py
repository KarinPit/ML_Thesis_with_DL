"""
build_jones_netcdf.py
---------------------
Builds one jones_israel_{year}.nc per year DIRECTLY from downloaded NetCDF files,
skipping the parquet intermediate step entirely.

Usage:
    python build_jones_netcdf.py                           # build missing years, then combine
    python build_jones_netcdf.py --years 2025 --overwrite  # rebuild a year (e.g. after re-downloading IMERG)
    python build_jones_netcdf.py --allow-gaps              # keep years with missing IMERG hours (as NaN)

Works on any set of months: whatever the downloaded files cover (Sep–Dec, or the whole year after
download_jones_era5.py / download_imerg.py --months ...). Files are read lazily, month-sized pieces at a
time, so a whole year fits in a few GB of memory; output files are compressed (zlib level 1).

Missing data stays NaN; it is never filled with 0 (a missing hour of rain or lightning is not
"no rain" / "no lightning"). A year whose IMERG file does not cover every hour is skipped with
an error, unless --allow-gaps is given.

Input files (per year, all in data/):
  jones_single_level_{year}.nc    → CAPE, LSM, T2M, WCD (+ k_index, etc.)
  jones_pressure_level_{year}.nc  → RH avg, wind shear (pre-derived),
                                    vertical_velocity at levels 500+1000 hPa
  imerg_hourly_{year}.nc          → precipitation
  wwln_on_era5_grid_{year}.nc     → lightning_count (optional — NaN if absent)
  burq_vars_{year}.nc             → cp, mu_li, mu_mixr, rh_500_850 (optional — NaN if absent;
                                    made by download_burq_vars.py, the predictors of Burq et al. 2026)
  mergir_{year}.nc                → tb_mean, tb_min, cold_frac (optional — NaN if absent; cloud-top
                                    brightness temperature from GPM_MERGIR, made by download_mergir.py)
  merra2_aer_{year}.nc            → aod_total, aod_dust, aod_seasalt, aod_sulfate, aod_oc, aod_bc (optional —
                                    NaN if absent; aerosol optical depth from MERRA-2, made by download_merra2_aer.py)

Output (one file per year):
  data/jones_israel_{year}.nc
  Dims:  time × lat × lon
  Vars:  cape, precipitation, lsm, rh, shear, t2m, wcd,
         vertical_velocity_500hPa, ltg

To load all years lazily during training:
  ds = xr.open_mfdataset('data/jones_israel_*.nc', chunks={'time': 24})
"""

import os
import argparse
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import dask
import dask.array as darr
from dask.diagnostics import ProgressBar

# one piece at a time, no threads: reading and writing netCDF from several threads can hang on some
# netCDF/HDF5 builds, and it keeps memory low. The progress bars show that a long write is moving.
dask.config.set(scheduler='synchronous')

CHUNK = 24 * 7                        # hours per piece read/written at a time (one week)
warnings.filterwarnings('ignore', message='The specified chunks separate the stored chunks')   # only slower, not wrong
COMPRESS = {'zlib': True, 'complevel': 1}


def encoding_for(ds):
    """zlib level 1 for every variable, stored in day-long chunks (fast to read a few days or a month)."""
    enc = {}
    for v in ds.data_vars:
        shape = ds[v].shape
        chunks = tuple(min(24, n) if d == 'time' else n for d, n in zip(ds[v].dims, shape))
        enc[v] = dict(COMPRESS, chunksizes=chunks) if all(chunks) else dict(COMPRESS)
    return enc

# ── Config ─────────────────────────────────────────────────────────────────────
DATA_DIR = 'data'

ALL_YEARS = list(range(2013, 2026))   # 2013–2025 inclusive


def build_year(year: int, allow_gaps: bool = False) -> xr.Dataset:
    """Read all source NetCDFs for one year and return a combined xr.Dataset."""

    # ── Paths ──────────────────────────────────────────────────────────────────
    jones_single_path   = os.path.join(DATA_DIR, f'jones_single_level_{year}.nc')
    jones_pressure_path = os.path.join(DATA_DIR, f'jones_pressure_level_{year}.nc')
    imerg_path          = os.path.join(DATA_DIR, f'imerg_hourly_{year}.nc')
    lightning_path      = os.path.join(DATA_DIR, f'wwln_on_era5_grid_{year}.nc')
    burq_path           = os.path.join(DATA_DIR, f'burq_vars_{year}.nc')
    mergir_path         = os.path.join(DATA_DIR, f'mergir_{year}.nc')
    merra2_path         = os.path.join(DATA_DIR, f'merra2_aer_{year}.nc')

    # ── Check required files (lightning is optional) ───────────────────────────
    required = [jones_single_path, jones_pressure_path, imerg_path]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        print(f"  SKIP {year} — missing required files:")
        for p in missing:
            print(f"    {p}")
        return None

    lightning_available = os.path.exists(lightning_path)
    if not lightning_available:
        print(f"  WARNING {year}: {os.path.basename(lightning_path)} not found — ltg will be NaN (missing)")

    print(f"\n{'='*50}")
    print(f"  Processing year {year}")
    print(f"{'='*50}")

    # ── Load datasets ──────────────────────────────────────────────────────────
    # lazily: nothing is read until the year file is written (a whole year does not fit in memory at once)
    ds_jones_s = xr.open_dataset(jones_single_path, chunks={'time': CHUNK})
    ds_jones_p = xr.open_dataset(jones_pressure_path, chunks={'time': CHUNK})
    ds_imerg   = xr.open_dataset(imerg_path, chunks={'time': CHUNK})
    ds_light   = xr.open_dataset(lightning_path, chunks={'time': CHUNK}) if lightning_available else None
    ds_burq    = xr.open_dataset(burq_path, chunks={'time': CHUNK}) if os.path.exists(burq_path) else None
    if ds_burq is None:
        print(f"  NOTE {year}: {os.path.basename(burq_path)} not found — cp, mu_li, mu_mixr, rh_500_850 will be NaN "
              f"(python download_burq_vars.py --years {year})")
    ds_mergir  = xr.open_dataset(mergir_path, chunks={'time': CHUNK}) if os.path.exists(mergir_path) else None
    if ds_mergir is None:
        print(f"  NOTE {year}: {os.path.basename(mergir_path)} not found — tb_mean, tb_min, cold_frac will be NaN "
              f"(python download_mergir.py --years {year})")
    ds_merra   = xr.open_dataset(merra2_path, chunks={'time': CHUNK}) if os.path.exists(merra2_path) else None
    if ds_merra is None:
        print(f"  NOTE {year}: {os.path.basename(merra2_path)} not found — the aerosol optical depths will be NaN "
              f"(python download_merra2_aer.py --years {year})")
    sources = [d for d in (ds_jones_s, ds_jones_p, ds_imerg, ds_light, ds_burq, ds_mergir, ds_merra) if d is not None]

    # ── Use Jones single-level grid as reference (ERA5 0.25°) ─────────────────
    times = ds_jones_s.time.values
    lats  = ds_jones_s.latitude.values  if 'latitude'  in ds_jones_s.coords else ds_jones_s.lat.values
    lons  = ds_jones_s.longitude.values if 'longitude' in ds_jones_s.coords else ds_jones_s.lon.values

    months = sorted(set(pd.DatetimeIndex(times).month))
    print(f"  Grid: {len(times)} timesteps × {len(lats)} lat × {len(lons)} lon (months {months})")

    def nan_field():
        return darr.full((len(times), len(lats), len(lons)), np.nan, dtype='float32',
                         chunks=(CHUNK, len(lats), len(lons)))

    def align(ds):
        """Reindex dataset to the reference time/lat/lon grid. Anything without a match stays
        NaN (= missing); it is never filled with 0."""
        lat_name = 'latitude'  if 'latitude'  in ds.coords else 'lat'
        lon_name = 'longitude' if 'longitude' in ds.coords else 'lon'
        rename = {}
        if lat_name != 'lat':
            rename[lat_name] = 'lat'
        if lon_name != 'lon':
            rename[lon_name] = 'lon'
        if rename:
            ds = ds.rename(rename)
        # separate tolerances: 1 s for time, 0.01° for lat/lon (a shifted grid → NaN, not a silent match)
        ds = ds.reindex(time=times, method='nearest', tolerance=np.timedelta64(1, 's'))
        ds = ds.reindex(lat=lats, lon=lons, method='nearest', tolerance=0.01)
        return ds

    ds_jones_s = align(ds_jones_s)
    ds_jones_p = align(ds_jones_p)
    ds_imerg   = align(ds_imerg)
    if ds_light is not None:
        ds_light = align(ds_light)
    if ds_burq is not None:
        ds_burq = align(ds_burq)                 # months not computed yet stay NaN
    if ds_mergir is not None:
        ds_mergir = align(ds_mergir)             # only covers 29.75–43.25°N, 9.75–39.25°E; NaN elsewhere
    if ds_merra is not None:
        ds_merra = align(ds_merra)               # the same cells as GPM_MERGIR; NaN elsewhere

    # ── Helper: safely extract a variable (returns NaN array if missing) ─────────
    def get_sl(name, alt=None):
        """Get single-level variable by name or alt name."""
        for n in ([name] + ([alt] if alt else [])):
            if n in ds_jones_s:
                return ds_jones_s[n].astype('float32').data
        print(f"    WARNING: {name} not found in single-level file — filling NaN")
        return nan_field()

    def get_pl(name, level):
        """Get pressure-level variable at a specific hPa level."""
        level_dim = 'level' if 'level' in ds_jones_p.dims else 'pressure_level'
        if name in ds_jones_p:
            return ds_jones_p[name].sel({level_dim: level}).astype('float32').data
        print(f"    WARNING: {name}@{level}hPa not found — filling NaN")
        return nan_field()

    level_dim = 'level' if 'level' in ds_jones_p.dims else 'pressure_level'

    # ── Extract variables ──────────────────────────────────────────────────────

    # ── Single-level ──────────────────────────────────────────────────────────
    cape   = get_sl('convective_available_potential_energy')
    lsm    = get_sl('land_sea_mask', 'lsm')
    t2m    = get_sl('2m_temperature', 't2m')
    wcd    = get_sl('wcd')                        # derived in download script
    ki     = get_sl('k_index')
    tti    = get_sl('total_totals_index')
    tciw   = get_sl('total_column_cloud_ice_water')
    tclw   = get_sl('total_column_cloud_liquid_water')
    sp     = get_sl('surface_pressure')
    cbh    = get_sl('cloud_base_height')
    zdl    = get_sl('zero_degree_level')

    # ── Derived (pre-computed in download script) ──────────────────────────────
    rh_var    = 'rh_avg'    if 'rh_avg'    in ds_jones_p else 'rh'
    shear_var = 'wind_shear' if 'wind_shear' in ds_jones_p else 'shear'
    rh    = ds_jones_p[rh_var].astype('float32').data    if rh_var    in ds_jones_p else nan_field()
    shear = ds_jones_p[shear_var].astype('float32').data if shear_var in ds_jones_p else nan_field()

    # ── Pressure-level @ 500 & 1000 hPa ──────────────────────────────────────
    vv500   = get_pl('vertical_velocity',              500)
    vv1000  = get_pl('vertical_velocity',              1000)
    t500    = get_pl('temperature',                    500)
    t1000   = get_pl('temperature',                    1000)
    q500    = get_pl('specific_humidity',              500)
    q1000   = get_pl('specific_humidity',              1000)
    z500    = get_pl('geopotential',                   500)
    z1000   = get_pl('geopotential',                   1000)
    ciwc500 = get_pl('specific_cloud_ice_water_content',    500)
    ciwc1000= get_pl('specific_cloud_ice_water_content',    1000)
    clwc500 = get_pl('specific_cloud_liquid_water_content', 500)
    clwc1000= get_pl('specific_cloud_liquid_water_content', 1000)
    u500    = get_pl('u_component_of_wind',            500)
    u1000   = get_pl('u_component_of_wind',            1000)
    v500    = get_pl('v_component_of_wind',            500)
    v1000   = get_pl('v_component_of_wind',            1000)

    # ── Burq et al. (2026) predictors (download_burq_vars.py) ────────────────
    def get_burq(name):
        return ds_burq[name].astype('float32').data if ds_burq is not None and name in ds_burq else nan_field()
    cp       = get_burq('cp')
    mu_li    = get_burq('mu_li')
    mu_mixr  = get_burq('mu_mixr')
    rh_mid   = get_burq('rh_500_850')

    # ── Cloud-top brightness temperature (download_mergir.py) ────────────────
    def get_mergir(name):
        return ds_mergir[name].astype('float32').data if ds_mergir is not None and name in ds_mergir else nan_field()
    tb_mean   = get_mergir('tb_mean')
    tb_min    = get_mergir('tb_min')
    cold_frac = get_mergir('cold_frac')

    # ── Aerosol optical depth at 550 nm (download_merra2_aer.py, MERRA-2) ─────
    AOD = {'aod_total': 'Total', 'aod_dust': 'Dust', 'aod_seasalt': 'Sea-salt', 'aod_sulfate': 'Sulfate',
           'aod_oc': 'Organic-carbon', 'aod_bc': 'Black-carbon'}
    aod = {v: (ds_merra[v].astype('float32').data if ds_merra is not None and v in ds_merra else nan_field())
           for v in AOD}

    # ── Precipitation (IMERG) ─────────────────────────────────────────────────
    precip_var = 'precipitation' if 'precipitation' in ds_imerg else list(ds_imerg.data_vars)[0]
    precip = ds_imerg[precip_var].astype('float32').data

    # IMERG coverage check: every hour must be present. (Missing hours used to be filled with
    # 0 mm/h — that is how Oct–Dec 2025 ended up as "no rain".)
    hour_missing = darr.isnan(precip).all(axis=(1, 2)).compute()
    if hour_missing.any():
        by_month = pd.DatetimeIndex(times[hour_missing]).to_period('M').value_counts().sort_index()
        print(f"  WARNING {year}: IMERG is missing for {int(hour_missing.sum())} of {len(times)} hours:")
        for month, n in by_month.items():
            print(f"    {month}: {n} hours missing")
        if not allow_gaps:
            gap_months = sorted({p.month for p in by_month.index})
            print(f"  SKIP {year} — download the missing IMERG months first: "
                  f"python download_imerg.py --years {year} --months {' '.join(map(str, gap_months))} --overwrite "
                  f"(or rerun with --allow-gaps to keep the gaps as NaN)")
            for d in sources:
                d.close()
            return None

    # ── Target — lightning count ──────────────────────────────────────────────
    if ds_light is not None:
        ltg_var = 'lightning_count' if 'lightning_count' in ds_light else list(ds_light.data_vars)[0]
        ltg = ds_light[ltg_var].astype('float32')
        if 'data_available' in ds_light:
            has_data = ds_light['data_available'] == 1             # False also for NaN (hour not in file)
            ltg = ltg.where(has_data).transpose('time', 'lat', 'lon')
            n_no = int((~has_data).sum()) if has_data.ndim == 1 else int((~has_data).all(['lat', 'lon']).sum())
            if n_no:
                print(f"  NOTE {year}: no WWLN data for {n_no} hours — ltg set to NaN there")
        else:
            print(f"  NOTE {year}: WWLN file has no 'data_available' flag, so days without a .loc file "
                  f"look like 'no lightning'. Re-run: python process_wwln.py --year {year}")
        ltg = ltg.data
    else:
        ltg = nan_field()

    # ── Build output dataset ───────────────────────────────────────────────────
    coords = {'time': times, 'lat': lats, 'lon': lons}
    D = ['time', 'lat', 'lon']

    def da(arr, units, long_name):
        return xr.DataArray(arr, dims=D, attrs={'units': units, 'long_name': long_name})

    data_vars = {
        # ── Jones CPLRSTW features ──────────────────────────────────────────
        'cape':                      da(cape,    'J kg-1',  'CAPE'),
        'precipitation':             da(precip,  'mm hr-1', 'IMERG precipitation'),
        'lsm':                       da(lsm,     '0-1',     'Land-sea mask'),
        't2m':                       da(t2m,     'K',       '2m temperature'),
        'wcd':                       da(wcd,     'm',       'Warm cloud depth (ZDL-CBH)'),
        'rh':                        da(rh,      '%',       'RH avg 500-1000 hPa'),
        'shear':                     da(shear,   'm s-1',   'Wind shear 500-1000 hPa'),
        'vertical_velocity_500hPa':  da(vv500,   'Pa s-1',  'Vertical velocity 500 hPa'),
        # ── Additional single-level ─────────────────────────────────────────
        'k_index':                   da(ki,      'K',       'K-index'),
        'total_totals_index':        da(tti,     'K',       'Total Totals Index'),
        'total_column_cloud_ice_water':    da(tciw, 'kg m-2', 'Total column cloud ice water'),
        'total_column_cloud_liquid_water': da(tclw, 'kg m-2', 'Total column cloud liquid water'),
        'surface_pressure':          da(sp,      'Pa',      'Surface pressure'),
        'cloud_base_height':         da(cbh,     'm',       'Cloud base height'),
        'zero_degree_level':         da(zdl,     'm',       'Zero degree level'),
        # ── Additional pressure-level ───────────────────────────────────────
        'vertical_velocity_1000hPa': da(vv1000,   'Pa s-1',  'Vertical velocity 1000 hPa'),
        't500':                      da(t500,    'K',       'Temperature 500 hPa'),
        't1000':                     da(t1000,   'K',       'Temperature 1000 hPa'),
        'q500':                      da(q500,    'kg kg-1', 'Specific humidity 500 hPa'),
        'q1000':                     da(q1000,   'kg kg-1', 'Specific humidity 1000 hPa'),
        'z500':                      da(z500,    'm2 s-2',  'Geopotential 500 hPa'),
        'z1000':                     da(z1000,   'm2 s-2',  'Geopotential 1000 hPa'),
        'ciwc500':                   da(ciwc500, 'kg kg-1', 'Cloud ice water content 500 hPa'),
        'ciwc1000':                  da(ciwc1000,'kg kg-1', 'Cloud ice water content 1000 hPa'),
        'clwc500':                   da(clwc500, 'kg kg-1', 'Cloud liquid water content 500 hPa'),
        'clwc1000':                  da(clwc1000,'kg kg-1', 'Cloud liquid water content 1000 hPa'),
        'u500':                      da(u500,    'm s-1',   'U wind 500 hPa'),
        'u1000':                     da(u1000,   'm s-1',   'U wind 1000 hPa'),
        'v500':                      da(v500,    'm s-1',   'V wind 500 hPa'),
        'v1000':                     da(v1000,   'm s-1',   'V wind 1000 hPa'),
        # ── Burq et al. (2026) predictors ───────────────────────────────────
        'cp':                        da(cp,      'mm hr-1', 'Convective precipitation (ERA5)'),
        'mu_li':                     da(mu_li,   'K',       'Most-unstable lifted index (500 hPa)'),
        'mu_mixr':                   da(mu_mixr, 'g kg-1',  'Mixing ratio of the most-unstable parcel'),
        'rh_500_850':                da(rh_mid,  '%',       'Mean relative humidity 850-500 hPa'),
        # ── Cloud-top brightness temperature (GPM_MERGIR) ───────────────────
        'tb_mean':                   da(tb_mean,   'K',     'Mean IR brightness temperature (GPM_MERGIR)'),
        'tb_min':                    da(tb_min,    'K',     'Coldest IR brightness temperature in the cell'),
        'cold_frac':                 da(cold_frac, '1',     'Fraction of the cell colder than 235 K'),
        # ── Aerosol optical depth at 550 nm (MERRA-2) ───────────────────────
        **{v: da(a, '1', f'{AOD[v]} aerosol optical depth at 550 nm (MERRA-2)') for v, a in aod.items()},
        # ── Target ──────────────────────────────────────────────────────────
        'ltg':                       da(ltg,     'count',   'Lightning count (WWLN)'),
    }

    ds_year = xr.Dataset(data_vars, coords=coords)
    ds_year.set_close(lambda: [d.close() for d in sources])     # ds_year.close() closes the source files
    print(f"  Variables: {list(ds_year.data_vars)}")
    return ds_year


# ── Main ───────────────────────────────────────────────────────────────────────
# One file per year — avoids OOM from concatenating all years in memory.
# Re-running is safe: existing files are skipped automatically.

parser = argparse.ArgumentParser(description='Build jones_israel_{year}.nc files and combine them.')
parser.add_argument('--years', type=int, nargs='+', default=None,
                    help='years to build/rebuild (default: all years whose file does not exist yet)')
parser.add_argument('--overwrite', action='store_true',
                    help='rebuild year files that already exist (only the years given with --years)')
parser.add_argument('--allow-gaps', action='store_true',
                    help='keep years with missing IMERG hours (gaps stay NaN) instead of skipping them')
args = parser.parse_args()
build_years = args.years or ALL_YEARS
if args.overwrite and not args.years:
    parser.error('--overwrite needs --years (so existing years are not rebuilt by accident)')

saved = []

for year in ALL_YEARS:
    out_path = os.path.join(DATA_DIR, f'jones_israel_{year}.nc')

    if os.path.exists(out_path) and not (args.overwrite and year in build_years):
        with xr.open_dataset(out_path) as old:
            built_by_old_version = 'missing_data' not in old.attrs
        print(f"  SKIP {year} — already exists ({out_path})"
              + ("\n         built by an older version that filled missing data with 0; "
                 f"rebuild with: --years {year} --overwrite" if built_by_old_version else ""))
        saved.append(out_path)
        continue
    if year not in build_years:
        continue

    ds = build_year(year, allow_gaps=args.allow_gaps)
    if ds is None:
        if os.path.exists(out_path):
            print(f"  NOTE: the old {out_path} was NOT replaced and is left out of the combined file.")
        continue

    ds.attrs['description']  = 'Jones et al. CPLRSTW features + lightning target, Israel/E. Med domain'
    ds.attrs['created_by']   = 'Karin Pitlik'
    ds.attrs['source_files'] = 'ERA5 (Jones download), IMERG, WWLN'
    ds.attrs['year']         = str(year)
    ds.attrs['missing_data'] = 'kept as NaN (never filled with 0)'

    ds.attrs['months']       = ' '.join(str(m) for m in sorted(set(ds.time.dt.month.values)))

    print(f"  Saving → {out_path} (compressed) ...")
    tmp = out_path + '.tmp'
    with ProgressBar(dt=5):
        ds.to_netcdf(tmp, encoding=encoding_for(ds))   # written to a temporary file first: an interrupted run
    ds.close()                                     # never leaves a half-written year file behind
    os.replace(tmp, out_path)
    saved.append(out_path)
    print(f"  Done {year}.")

if not saved:
    raise RuntimeError("No data found! Check that your NetCDF files are in data/")

print(f"\nAll done! {len(saved)} year file(s) written.")
print(f"\nTo load all years lazily during training:")
print(f"  import xarray as xr")
print(f"  ds = xr.open_mfdataset('data/jones_israel_*.nc', chunks={{'time': 24}})")

# ── Combine all per-year files into one jones_israel_all_years.nc ─────────────
ALL_YEARS_PATH = os.path.join(DATA_DIR, 'jones_israel_all_years.nc')
print(f"\nCombining {len(saved)} yearly files → {ALL_YEARS_PATH} ...")

# Each year file is opened lazily and the years are put one after another in time. A year file made before
# some variables existed (e.g. 2025 without the Burq variables) gets those variables as NaN (lazily, chunk by
# chunk). xr.open_mfdataset(combine='by_coords') would instead merge the two groups of years and compare their
# values everywhere, which needs memory for all years at once (the process was "Killed").
parts = [xr.open_dataset(p, chunks={'time': CHUNK}) for p in sorted(saved)]
all_vars = list(dict.fromkeys(v for d in parts for v in d.data_vars))
for path, d in zip(sorted(saved), parts):
    if not (np.array_equal(d['lat'].values, parts[0]['lat'].values)
            and np.array_equal(d['lon'].values, parts[0]['lon'].values)):
        raise RuntimeError(f"{path} is on a different lat/lon grid than {sorted(saved)[0]} — rebuild it")
    missing = [v for v in all_vars if v not in d]
    for v in missing:
        tmpl = next(q[v] for q in parts if v in q)
        d[v] = xr.DataArray(darr.full((d.sizes['time'], d.sizes['lat'], d.sizes['lon']), np.nan, dtype='float32',
                                      chunks=(CHUNK, d.sizes['lat'], d.sizes['lon'])),
                            dims=('time', 'lat', 'lon'), attrs=tmpl.attrs)
    if missing:
        print(f"  {os.path.basename(path)}: no {', '.join(missing)} in this year's file — NaN there "
              f"(rebuild the year with --years ... --overwrite to add them)")
ds_all = xr.concat([d[all_vars] for d in parts], dim='time', data_vars='all', coords='minimal',
                   compat='override', join='override')
ds_all.attrs['description'] = 'Jones et al. CPLRSTW features + lightning target, all years combined'
ds_all.attrs['years']       = f"{ALL_YEARS[0]}–{ALL_YEARS[-1]}"
for y in sorted(set(ds_all.time.dt.year.values)):
    m = sorted(set(ds_all.time.sel(time=str(y)).dt.month.values))
    print(f"  {y}: months {m[0]}–{m[-1]} ({len(m)} months)" if m == list(range(m[0], m[-1] + 1))
          else f"  {y}: months {m}")

# Written compressed to a temporary file, then renamed (whole years: allow up to an hour or two)
tmp = ALL_YEARS_PATH + '.tmp'
with ProgressBar(dt=5):
    ds_all.to_netcdf(tmp, encoding=encoding_for(ds_all))
ds_all.close()
for d in parts:
    d.close()
os.replace(tmp, ALL_YEARS_PATH)
print(f"Saved: {ALL_YEARS_PATH}")