"""
check_merra2_aer.py — checks the MERRA-2 aerosol files made by download_merra2_aer.py (data/merra2_aer_{year}.nc)
and, with --merged, the aerosol variables in the merged file of build_jones_netcdf.py.

Per year file:
  time       every hour once, on the hour, no gaps (8760 or 8784 hours for a whole year)
  grid       the 0.25° cells 29.75–43.25°N, 9.75–39.25°E
  NaN        per variable (there should be none)
  values     negative values (impossible), min / mean / 99.9th percentile / max, hours above 5 (very rare; real
             dust storms over the region can reach 3–5)
  total      aod_total against the sum of the 5 species (dust + sea salt + sulfate + organic + black carbon):
             MERRA-2's total is that sum, so they should agree closely
  frozen     hours whose aod_total field is exactly the same as the hour before (a repeated or filled hour)
  months     mean total and dust AOD per month (dust should peak in spring)

Run on EC2, from the repo folder (foreground, prints its progress):
    python check_merra2_aer.py                    # all years found in data/
    python check_merra2_aer.py --years 2017 2018
    python check_merra2_aer.py --merged           # + the aerosols in data/jones_israel_all_years.nc
"""
import argparse, glob, os, re, sys, time
import numpy as np
import pandas as pd
import xarray as xr

VARS = ['aod_total', 'aod_dust', 'aod_seasalt', 'aod_sulfate', 'aod_oc', 'aod_bc']
SPECIES = VARS[1:]
TLATS = np.round(np.arange(29.75, 43.25 + 0.001, 0.25), 2)
TLONS = np.round(np.arange(9.75, 39.25 + 0.001, 0.25), 2)
HIGH = 5.0                     # AOD above this is reported (not necessarily wrong)
TOL_TOTAL = 0.05               # |total − sum of species| / total above this is reported
MODEL_BOX = (30.25, 43.0, 10.0, 38.75)          # the U-Net's grid: lat lo, lat hi, lon lo, lon hi

ap = argparse.ArgumentParser()
ap.add_argument('--data-dir', default='data')
ap.add_argument('--years', type=int, nargs='+', help='years to check (default: every merra2_aer_*.nc found)')
ap.add_argument('--merged', action='store_true', help='also check the aerosols in jones_israel_all_years.nc')
args = ap.parse_args()

files = {int(re.search(r'(\d{4})\.nc$', f).group(1)): f
         for f in glob.glob(os.path.join(args.data_dir, 'merra2_aer_*.nc')) if re.search(r'_(\d{4})\.nc$', f)}
years = args.years or sorted(files)
if not years:
    sys.exit(f"no merra2_aer_<year>.nc in {args.data_dir}")
problems, monthly, t0 = [], [], time.time()


def problem(msg):
    problems.append(msg)
    print(f"    PROBLEM: {msg}", flush=True)


for year in years:
    print(f"\n── {year} " + '─' * 60, flush=True)
    if year not in files:
        problem(f"{year}: file merra2_aer_{year}.nc not found")
        continue
    ds = xr.open_dataset(files[year])
    print(f"  {os.path.basename(files[year])}: {os.path.getsize(files[year]) / 1e9:.2f} GB, "
          f"attrs missing_hours={ds.attrs.get('missing_hours', '?')}, stream={ds.attrs.get('merra2_stream', '?')}",
          flush=True)

    # ── time ──────────────────────────────────────────────────────────────────────────────────────
    t = pd.DatetimeIndex(ds.time.values)
    months = sorted(set(t.month))
    expected = sum(pd.Period(f'{year}-{m:02d}').days_in_month * 24 for m in months)
    n_dup = int(t.duplicated().sum())
    steps = np.diff(t.values).astype('timedelta64[m]').astype(int)
    n_gap = int((steps != 60).sum())
    off_hour = int(((t.minute != 0) | (t.second != 0)).sum())
    print(f"  time: {len(t)} hours ({t.min():%Y-%m-%d %H:%M} – {t.max():%Y-%m-%d %H:%M}), months {months}; "
          f"expected {expected}", flush=True)
    if len(t) != expected:
        problem(f"{year}: {len(t)} hours, expected {expected} for months {months}")
    if n_dup:
        problem(f"{year}: {n_dup} duplicated hours")
    if n_gap:
        problem(f"{year}: {n_gap} steps that are not 1 hour (gaps or disorder)")
    if off_hour:
        problem(f"{year}: {off_hour} times not on the hour")
    if len(months) < 12:
        print(f"    note: only months {months} (download not finished?)", flush=True)

    # ── grid ──────────────────────────────────────────────────────────────────────────────────────
    lat, lon = ds.latitude.values, ds.longitude.values
    if len(lat) != len(TLATS) or not np.allclose(lat, TLATS) or len(lon) != len(TLONS) or not np.allclose(lon, TLONS):
        problem(f"{year}: grid {lat.min()}–{lat.max()}°N ({len(lat)}), {lon.min()}–{lon.max()}°E ({len(lon)}) "
                f"is not the expected 29.75–43.25°N (55), 9.75–39.25°E (119)")
    missing_vars = [v for v in VARS if v not in ds]
    if missing_vars:
        problem(f"{year}: variables missing: {missing_vars}")

    # ── values, month by month (keeps memory low) ─────────────────────────────────────────────────
    st = {v: {'nan': 0, 'neg': 0, 'high_hours': 0, 'min': np.inf, 'max': -np.inf, 'sum': 0.0, 'n': 0, 'p999': []}
          for v in VARS if v in ds}
    tot_bad, tot_rel_max, tot_rel = 0, 0.0, []
    frozen, prev = 0, None
    for m in months:
        sub = ds.sel(time=t.month == m).load()
        for v in st:
            a = sub[v].values
            fin = np.isfinite(a)
            s = st[v]
            s['nan'] += int((~fin).sum())
            s['neg'] += int((a[fin] < 0).sum())
            s['high_hours'] += int((np.nanmax(np.where(fin, a, -1), axis=(1, 2)) > HIGH).sum())
            if fin.any():
                s['min'] = min(s['min'], float(a[fin].min())); s['max'] = max(s['max'], float(a[fin].max()))
                s['sum'] += float(a[fin].sum()); s['n'] += int(fin.sum())
                s['p999'].append(float(np.percentile(a[fin], 99.9)))
        if all(v in sub for v in VARS):
            tot = sub['aod_total'].values
            spc = sum(sub[v].values for v in SPECIES)
            ok = np.isfinite(tot) & np.isfinite(spc) & (tot > 0.01)
            rel = np.abs(tot[ok] - spc[ok]) / tot[ok]
            tot_bad += int((rel > TOL_TOTAL).sum())
            tot_rel_max = max(tot_rel_max, float(rel.max()) if rel.size else 0.0)
            tot_rel.append(float(np.median(rel)) if rel.size else np.nan)
        a = sub['aod_total'].values
        same = np.array([np.array_equal(a[i], a[i - 1]) for i in range(1, len(a))])
        frozen += int(same.sum()) + (int(np.array_equal(a[0], prev)) if prev is not None else 0)
        prev = a[-1]
        monthly.append({'year': year, 'month': m, 'hours': len(sub.time),
                        'mean_total': float(np.nanmean(a)), 'mean_dust': float(np.nanmean(sub['aod_dust'].values)),
                        'max_total': float(np.nanmax(a)) if np.isfinite(a).any() else np.nan,
                        'nan_total': int(np.isnan(a).sum())})
        print(f"\r  checked {pd.Timestamp(year, m, 1):%b} …", end='', flush=True)
    print()
    print(f"  {'variable':<13}{'NaN':>8}{'negative':>10}{'min':>9}{'mean':>9}{'p99.9':>9}{'max':>9}{'hours > ' + str(HIGH):>13}")
    for v, s in st.items():
        mean = s['sum'] / s['n'] if s['n'] else np.nan
        print(f"  {v:<13}{s['nan']:>8}{s['neg']:>10}{s['min']:>9.3f}{mean:>9.3f}{max(s['p999'] or [np.nan]):>9.3f}"
              f"{s['max']:>9.3f}{s['high_hours']:>13}", flush=True)
        if s['nan']:
            problem(f"{year}: {v} has {s['nan']:,} NaN values")
        if s['neg']:
            problem(f"{year}: {v} has {s['neg']:,} negative values")
        if s['max'] > 10:
            problem(f"{year}: {v} reaches {s['max']:.2f} (AOD above 10 is not realistic)")
    if tot_rel:
        print(f"  total vs sum of the 5 species: median difference {100 * np.nanmedian(tot_rel):.2f} %, "
              f"largest {100 * tot_rel_max:.1f} %, values more than {100 * TOL_TOTAL:.0f} % apart: {tot_bad:,}", flush=True)
        if tot_bad:
            problem(f"{year}: {tot_bad:,} values where aod_total and the sum of the species differ by > {100 * TOL_TOTAL:.0f} %")
    print(f"  frozen hours (aod_total identical to the hour before): {frozen}", flush=True)
    if frozen:
        problem(f"{year}: {frozen} hours with exactly the same aod_total field as the hour before")
    ds.close()

# ── mean per month (plausibility: dust peaks in spring) ─────────────────────────────────────────────
mt = pd.DataFrame(monthly)
if len(mt):
    print("\nMean AOD over the domain per month (rows: years; columns: months)")
    for col, label in (('mean_total', 'total'), ('mean_dust', 'dust')):
        tab = mt.pivot(index='year', columns='month', values=col)
        print(f"\n  {label}:")
        print('  year ' + ''.join(f"{m:>6}" for m in tab.columns))
        for y, row in tab.iterrows():
            print(f"  {y} " + ''.join(f"{x:6.2f}" if np.isfinite(x) else '     –' for x in row.values))
    out = os.path.join(args.data_dir, 'merra2_aer_check_monthly.csv')
    mt.to_csv(out, index=False)
    print(f"\n  saved → {out}")

# ── the merged file (after build_jones_netcdf.py) ───────────────────────────────────────────────────
if args.merged:
    path = os.path.join(args.data_dir, 'jones_israel_all_years.nc')
    print(f"\n── merged file {os.path.basename(path)} " + '─' * 40, flush=True)
    if not os.path.exists(path):
        problem(f"{path} not found")
    else:
        with xr.open_dataset(path) as mg:
            have = [v for v in VARS if v in mg]
            if not have:
                problem("no aerosol variables in the merged file — run python build_jones_netcdf.py "
                        "--years $(seq 2013 2024) --overwrite")
            la, lo = ('latitude', 'longitude') if 'latitude' in mg.coords else ('lat', 'lon')
            lat_lo, lat_hi, lon_lo, lon_hi = MODEL_BOX
            box = mg.sel({la: mg[la][(mg[la] >= lat_lo) & (mg[la] <= lat_hi)],
                          lo: mg[lo][(mg[lo] >= lon_lo) & (mg[lo] <= lon_hi)]})
            yrs = pd.DatetimeIndex(mg.time.values).year
            print(f"  NaN inside the U-Net's grid ({lat_lo}–{lat_hi}°N, {lon_lo}–{lon_hi}°E), per year:")
            print(f"  {'year':<6}" + ''.join(f"{v:>14}" for v in have))
            for y in sorted(set(yrs)):
                sel = box.isel(time=np.where(yrs == y)[0])
                cnt = [int(sel[v].isnull().sum()) for v in have]
                print(f"  {y:<6}" + ''.join(f"{c:>14,}" for c in cnt), flush=True)
                for v, c in zip(have, cnt):
                    if c:
                        problem(f"merged file, {y}: {v} has {c:,} NaN inside the U-Net's grid")

print('\n' + '═' * 70)
if problems:
    print(f"{len(problems)} problem(s):")
    for p in problems:
        print(f"  - {p}")
else:
    print("No problems found.")
print(f"Done in {time.time() - t0:.0f} s")
