"""
process_ildn.py — ILDN (Israel Lightning Detection Network) strokes → hourly counts on the ERA5 0.25° grid,
so that train_unet.py can learn ILDN lightning instead of WWLLN:  python train_unet.py --target ildn

Input:  data/ILDN/   the files as they come from the FTP server, any mix of
          *.xlsx  IDC_2017_second_half, IDC_2018, IDC_2019_first_half, 07-2019--06-2020_IDC_data,
                  ILDN July 2017- June 2020, 2022-2023 season, 2023-2024 season. The header row is found
                  by the column names (DATE/Date/date, TIME/UTC TIME, LAT…, LON…, type), so new files with
                  the same kind of header work too. Unit rows under the header are skipped.
          *.csv   IDC_2009.csv, IDC_2010.csv — no header, tab-separated:
                  date (dd/mm/yyyy), time (hh:mm:ss), fraction of a second, lat, lon, peak current
        Only date, time, latitude, longitude and stroke type are used (not current, rise time, …).
Output: data/ildn_on_era5_grid_{year}.nc   lightning_count (time, lat, lon): ILDN strokes per cell per hour
                                             data_available  (time): 1 = hour inside an ILDN file's period
        data/ildn_inventory.csv              strokes per month (whole grid and training box), file used

Rules
  * Times are UTC (the files say 'UTC TIME' / 'UTC'). Checked against WWLLN at the end: hourly lightning
    near Israel in the two networks should line up best at a lag of 0 h.
  * Only ground strokes (type G) by default. The 2022–23 and 2023–24 season files contain ground strokes
    only, so this keeps all years comparable (--types all keeps the cloud strokes, type C, of the other
    files too). IDC_2009/2010 have no type column: all their strokes are kept.
  * Files that cover the same days ('ILDN July 2017- June 2020' = the four IDC files of that period):
    each day is taken from ONE file — the one with the most strokes that day — so nothing counts twice.
  * A file covers the days from its first to its last stroke. Hours that no file covers get
    data_available = 0: missing, not "no lightning".
  * Each stroke is counted in the nearest grid point (as process_wwln.py). Grid: 27–38°N, 28–39.25°E.
  * The *_for_yoav_including_cloud.txt files (used by ildn_eval.py) are a different ILDN product (other
    locations and stroke types); if they are in data/ILDN they are skipped.

Usage (on EC2, from the repo folder):
    python process_ildn.py               # ground strokes (G), all files in data/ILDN
    python process_ildn.py --types all   # ground + cloud strokes
Then:  python train_unet.py --target ildn --inputs ours+burq+ir [--finetune]
"""
import argparse
import datetime as dt
import glob
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

HERE     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')
ILDN_DIR = os.path.join(DATA_DIR, 'ILDN')
OUT_FMT  = os.path.join(DATA_DIR, 'ildn_on_era5_grid_{year}.nc')
INV_PATH = os.path.join(DATA_DIR, 'ildn_inventory.csv')
WWLLN_FMT = os.path.join(DATA_DIR, 'wwln_on_era5_grid_{year}.nc')     # for the time check (process_wwln.py)

RES  = 0.25
LATS = np.round(np.arange(38.0, 27.0 - RES / 2, -RES), 2).astype('float32')   # north → south, like ERA5
LONS = np.round(np.arange(28.0, 39.25 + RES / 2, RES), 2).astype('float32')
BOX  = (30.0, 34.5, 32.0, 36.5)      # lat_min, lat_max, lon_min, lon_max — the box train_unet.py learns
                                     # (same as ildn_eval.py); used here for the inventory and the time check

ap = argparse.ArgumentParser(description='ILDN strokes → hourly counts on the ERA5 0.25° grid')
ap.add_argument('--types', choices=['G', 'all'], default='G',
                help="'G' = ground strokes only (default), 'all' = ground + cloud strokes")
args = ap.parse_args()


# ── Reading ─────────────────────────────────────────────────────────────────────
def excel_engine():
    try:
        import python_calamine  # noqa: F401   (pip install python-calamine: ~10× faster)
        return 'calamine'
    except ImportError:
        return 'openpyxl'

ENGINE = excel_engine()


def _norm(v):
    return re.sub(r'\s+', ' ', v).strip().lower() if isinstance(v, str) else ''

FIELDS = {
    'date': lambda n: n == 'date',
    'time': lambda n: 'time' in n and not any(w in n for w in ('rise', 'zero', 'fall')),
    'lat':  lambda n: n.startswith('lat'),
    'lon':  lambda n: n.startswith('lon'),
    'type': lambda n: n == 'type' or 'nature' in n or 'g-cg' in n,
}


def _dates(col):
    """date cells → Timestamp at midnight (Excel dates, or text written day first)"""
    is_dt = col.map(lambda v: isinstance(v, (dt.datetime, dt.date, pd.Timestamp)))
    d = pd.Series(pd.NaT, index=col.index, dtype='datetime64[ns]')
    if is_dt.any():
        d[is_dt] = pd.to_datetime(col[is_dt].map(lambda v: pd.Timestamp(v)), errors='coerce')
    is_txt = col.map(lambda v: isinstance(v, str))
    if is_txt.any():
        d[is_txt] = pd.to_datetime(col[is_txt].str.strip(), dayfirst=True, errors='coerce')
    return d.dt.normalize()


def _times_of_day(col):
    """time cells → Timedelta: datetime.time, 'hh:mm:ss[.ffffff]' text, or Excel fractions of a day"""
    def as_text(v):
        if isinstance(v, (dt.datetime, pd.Timestamp)):
            return v.time().isoformat()
        if isinstance(v, dt.time):
            return v.isoformat()
        if isinstance(v, str):
            return v.strip()
        return None
    out = pd.to_timedelta(col.map(as_text), errors='coerce')
    num = pd.to_numeric(col.where(col.map(lambda v: isinstance(v, (int, float, np.number)))), errors='coerce')
    frac = num.notna() & (num >= 0) & (num < 1)
    if frac.any():
        out[frac] = pd.to_timedelta(num[frac], unit='D')
    return out


def read_excel(path):
    sheets = pd.read_excel(path, header=None, sheet_name=None, engine=ENGINE)
    parts = []
    for name, raw in sheets.items():
        hdr = next((i for i in range(min(20, len(raw)))
                    if any(_norm(v) == 'date' for v in raw.iloc[i])
                    and any(_norm(v).startswith('lat') for v in raw.iloc[i])), None)
        if hdr is None:
            print(f"    sheet '{name}': no header row with date / lat columns — skipped", flush=True)
            continue
        names = [_norm(v) for v in raw.iloc[hdr]]
        col = {}
        for f, test in FIELDS.items():
            hit = [j for j, n in enumerate(names) if test(n)]
            if hit:
                col[f] = hit[0]
        missing = [f for f in ('date', 'time', 'lat', 'lon') if f not in col]
        if missing:
            print(f"    sheet '{name}': no {missing} column — skipped (header: {raw.iloc[hdr].tolist()})", flush=True)
            continue
        body = raw.iloc[hdr + 1:]
        typ = (body[col['type']].astype(str).str.strip().str.upper().str[:1] if 'type' in col
               else pd.Series('?', index=body.index))
        parts.append(pd.DataFrame({'t': _dates(body[col['date']]) + _times_of_day(body[col['time']]),
                                   'lat': pd.to_numeric(body[col['lat']], errors='coerce'),
                                   'lon': pd.to_numeric(body[col['lon']], errors='coerce'),
                                   'type': typ.values}))
        print(f"    sheet '{name}': header row {hdr + 1}, columns "
              + ', '.join(f"{f}='{raw.iloc[hdr, j]}'".replace('\n', ' ') for f, j in col.items()), flush=True)
    return pd.concat(parts, ignore_index=True) if parts else None


def read_csv(path):
    raw = pd.read_csv(path, sep=r'\s+', header=None, dtype=str)
    first = str(raw.iloc[0, 0])
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}', first):
        print("    looks like a *_for_yoav_including_cloud.txt file (another ILDN product) — skipped", flush=True)
        return None
    if not re.fullmatch(r'\d{1,2}/\d{1,2}/\d{4}', first) or raw.shape[1] < 5:
        print(f"    unknown layout (first row: {raw.iloc[0].tolist()}) — skipped. Expected: date dd/mm/yyyy, "
              f"time, fraction of a second, lat, lon, …", flush=True)
        return None
    t = pd.to_datetime(raw[0] + ' ' + raw[1].str[:8], format='%d/%m/%Y %H:%M:%S', errors='coerce')
    print("    columns: date (dd/mm/yyyy), time, fraction of a second, lat, lon, … (no stroke type)", flush=True)
    return pd.DataFrame({'t': t, 'lat': pd.to_numeric(raw[3], errors='coerce'),
                         'lon': pd.to_numeric(raw[4], errors='coerce'), 'type': '?'})


files = sorted(f for f in glob.glob(os.path.join(ILDN_DIR, '*'))
               if f.lower().endswith(('.xlsx', '.xls', '.csv', '.txt')) and not os.path.basename(f).startswith('~$'))
if not files:
    sys.exit(f"No .xlsx / .csv files in {ILDN_DIR}")
print(f"Reading {len(files)} files from {ILDN_DIR} (Excel reader: {ENGINE}"
      + ('' if ENGINE == 'calamine' else '; pip install python-calamine makes this ~10× faster') + ")", flush=True)

frames = []
for f in files:
    name = os.path.basename(f)
    t0 = time.time()
    print(f"  {name}", flush=True)
    if 'for_yoav' in name:
        print("    a *_for_yoav_including_cloud.txt file (another ILDN product, used by ildn_eval.py) — skipped",
              flush=True)
        continue
    df = read_excel(f) if name.lower().endswith(('.xlsx', '.xls')) else read_csv(f)
    if df is None or df.empty:
        continue
    blank = df['lat'].isna() & df['lon'].isna() & df['t'].isna()          # empty rows, unit rows under the header
    bad = (df['t'].isna() | df['lat'].isna() | df['lon'].isna()) & ~blank
    df = df[~(bad | blank)].copy()
    df['src'] = name
    tc = df['type'].value_counts()
    print(f"    {len(df):,} strokes, {df.t.min():%Y-%m-%d} → {df.t.max():%Y-%m-%d}"
          + (f", {int(bad.sum())} unreadable rows skipped" if bad.sum() else '')
          + f"; types: " + ', '.join(f"{k} {v:,}" for k, v in tc.items())
          + f"  ({time.time() - t0:.1f} s)", flush=True)
    frames.append(df)
if not frames:
    sys.exit("No strokes read.")
S = pd.concat(frames, ignore_index=True)

# lat/lon order: every file's map should look like the others' (a swapped file would not)
def _density(lat, lon):
    H, _, _ = np.histogram2d(lat, lon, bins=[np.arange(27, 38.01, 0.5), np.arange(28, 40.01, 0.5)])
    return np.log1p(1e4 * H / max(H.sum(), 1)).ravel()
ref = _density(S.lat, S.lon)
for name, g in S.groupby('src'):
    r_ok = np.corrcoef(_density(g.lat, g.lon), ref)[0, 1]
    r_sw = np.corrcoef(_density(g.lon, g.lat), ref)[0, 1]
    if r_sw > r_ok:
        print(f"WARNING {name}: its map fits the other files better with lat and lon SWAPPED "
              f"(r = {r_sw:.2f} vs {r_ok:.2f}). Check its columns before training!", flush=True)

# ── One file per day, coverage ─────────────────────────────────────────────────
S['day'] = S['t'].dt.floor('D')
per_day = S.groupby(['day', 'src']).size()
best = per_day.groupby(level='day').idxmax()                       # (day, file) with the most strokes
chosen = pd.MultiIndex.from_tuples(best.values, names=['day', 'src'])
n_before = len(S)
S = S[pd.MultiIndex.from_frame(S[['day', 'src']]).isin(chosen)]
if len(S) < n_before:
    print(f"\nOverlapping files: {n_before - len(S):,} strokes are in days taken from another file "
          f"(each day comes from one file only)", flush=True)

spans = {name: (g['day'].min(), g['day'].max()) for name, g in pd.concat(frames).assign(
    day=lambda d: d['t'].dt.floor('D')).groupby('src')}
covered = pd.DatetimeIndex(sorted(set().union(*[pd.date_range(a, b, freq='D') for a, b in spans.values()])))
print("Periods covered (first → last day with a stroke):", flush=True)
for name, (a, b) in sorted(spans.items(), key=lambda kv: kv[1][0]):
    print(f"  {a:%Y-%m-%d} → {b:%Y-%m-%d}  {name}", flush=True)

if args.types == 'G':
    kept = S['type'].isin(['G', '?'])
    print(f"Stroke type: ground strokes only — {int((~kept).sum()):,} cloud strokes (C) left out", flush=True)
    S = S[kept]

# ── Grid, per year ─────────────────────────────────────────────────────────────
S = S.assign(i=np.round((LATS[0] - S['lat']) / RES).astype(int),
             j=np.round((S['lon'] - LONS[0]) / RES).astype(int))
inside = (S.i >= 0) & (S.i < len(LATS)) & (S.j >= 0) & (S.j < len(LONS))
if (~inside).any():
    print(f"{int((~inside).sum()):,} strokes outside the grid {LATS.min()}–{LATS.max()}°N, "
          f"{LONS.min()}–{LONS.max()}°E — left out", flush=True)
S = S[inside]
S['in_box'] = ((S.lat >= BOX[0] - RES / 2) & (S.lat < BOX[1] + RES / 2)
               & (S.lon >= BOX[2] - RES / 2) & (S.lon < BOX[3] + RES / 2))

inv_rows = []
years = sorted(set(covered.year))
print(f"\nWriting hourly files for {years}", flush=True)
for year in years:
    times = pd.date_range(f'{year}-01-01', f'{year + 1}-01-01', freq='h', inclusive='left')
    avail = np.isin(times.floor('D'), covered).astype('int8')
    Y = S[S.t.dt.year == year]
    k = ((Y.t - times[0]) // pd.Timedelta(hours=1)).values.astype(int)
    counts = np.zeros((len(times), len(LATS), len(LONS)), dtype='int32')
    np.add.at(counts, (k, Y.i.values, Y.j.values), 1)
    dtype = 'int16' if counts.max() < 32767 else 'int32'
    ds = xr.Dataset(
        {'lightning_count': xr.DataArray(counts.astype(dtype), dims=['time', 'lat', 'lon'],
                                         attrs={'units': 'count', 'long_name': 'ILDN strokes per grid cell per hour',
                                                'stroke_types': 'ground (G) only' if args.types == 'G'
                                                else 'ground (G) and cloud (C)'}),
         'data_available': xr.DataArray(avail, dims=['time'],
                                        attrs={'long_name': '1 = hour inside an ILDN file period, 0 = no ILDN data',
                                               'note': 'lightning_count is 0 for hours without data: treat as missing'})},
        coords={'time': times, 'lat': LATS, 'lon': LONS},
        attrs={'source': 'Israel Lightning Detection Network (ILDN), files in data/ILDN',
               'files': '; '.join(sorted(set(Y['src']))), 'stroke_types': args.types,
               'created_by': 'process_ildn.py', 'grid': f'{RES} deg, nearest grid point'})
    path = OUT_FMT.format(year=year)
    ds.to_netcdf(path, encoding={'lightning_count': {'zlib': True, 'complevel': 4}})
    # inventory: per month
    line = []
    for m in range(1, 13):
        sel_t = times.month == m
        days_cov = int(avail[sel_t].sum() // 24)
        ym = Y[Y.t.dt.month == m]
        n_box = int(ym.in_box.sum())
        srcs = sorted(set(ym['src'])) or sorted({n for n, (a, b) in spans.items()
                                                 if a <= times[sel_t][-1] and b >= times[sel_t][0]})
        inv_rows.append({'year': year, 'month': m, 'days_covered': days_cov, 'strokes_grid': len(ym),
                         'strokes_box': n_box, 'files': '; '.join(srcs)})
        line.append(f"{pd.Timestamp(2000, m, 1):%b} " + ('   -  ' if days_cov == 0 else
                                                         f"{n_box / 1000:5.1f}k" if n_box >= 1000 else f"{n_box:6d}"))
    print(f"  {year}: {Y.shape[0]:>9,} strokes on the grid, {int(avail.sum() // 24)} days covered → "
          f"{os.path.basename(path)}", flush=True)
    print(f"        strokes in the training box per month ('-' = no ILDN data): " + '  '.join(line), flush=True)
pd.DataFrame(inv_rows).to_csv(INV_PATH, index=False)
print(f"Inventory → {INV_PATH}", flush=True)

# ── Time check against WWLLN (hourly totals in the box, years with WWLLN files) ─────────────────
print(f"\nTime check: hourly strokes in the box, ILDN vs WWLLN, correlation at lags −4…+4 h "
      f"(0 h = both in UTC)", flush=True)
ww = []
for year in years:
    p = WWLLN_FMT.format(year=year)
    if not os.path.exists(p):
        continue
    with xr.open_dataset(p) as w:
        b = w['lightning_count'].sel(lat=slice(BOX[1] + 0.01, BOX[0] - 0.01), lon=slice(BOX[2] - 0.01, BOX[3] + 0.01))
        tot = b.sum(['lat', 'lon']).to_series().astype(float)
        if 'data_available' in w:
            tot[w['data_available'].to_series().values == 0] = np.nan
        ww.append(tot)
if not ww:
    print(f"  no {os.path.basename(WWLLN_FMT.format(year='YYYY'))} files in {DATA_DIR} — time check skipped",
          flush=True)
else:
    ww = pd.concat(ww)
    R = pd.concat(frames, ignore_index=True)            # every file's own strokes (before one-file-per-day)
    if args.types == 'G':
        R = R[R['type'].isin(['G', '?'])]
    R = R[(R.lat >= BOX[0] - RES / 2) & (R.lat < BOX[1] + RES / 2) & (R.lon >= BOX[2] - RES / 2)
          & (R.lon < BOX[3] + RES / 2)]
    for name, (a, b) in sorted(spans.items(), key=lambda kv: kv[1][0]):
        g = R[R.src == name]
        hours = pd.date_range(a, b + pd.Timedelta(hours=23), freq='h')
        il = g.groupby(g.t.dt.floor('h')).size().reindex(hours, fill_value=0).astype(float)
        w_ = ww.reindex(hours)
        if w_.notna().sum() < 500 or il.sum() < 100:
            print(f"  {name}: too little overlap with WWLLN — not checked", flush=True)
            continue
        cors = {}
        for L in range(-4, 5):                          # corr( WWLLN(t), ILDN(t + L) )
            x, y = np.log1p(w_.values), np.log1p(il.shift(-L).values)
            ok = np.isfinite(x) & np.isfinite(y)
            cors[L] = np.corrcoef(x[ok], y[ok])[0, 1]
        best = max(cors, key=cors.get)
        msg = 'OK, UTC' if best == 0 else f'WARNING: best at {best:+d} h — are these times local time?'
        print(f"  {name}: r at 0 h = {cors[0]:.2f}, best lag {best:+d} h (r = {cors[best]:.2f}) — {msg}",
              flush=True)

print("\nDone. Next: python train_unet.py --target ildn --inputs ours+burq+ir   (add --finetune to start from "
      "the WWLLN model)", flush=True)
