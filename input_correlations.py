"""
input_correlations.py — which variables go together with lightning? (Spearman rank correlation)

For every variable in the hourly data file (jones_israel_all_years.nc), on the same 12-hour windows the
model uses, it measures how strongly the variable and the WWLLN stroke count rise and fall together,
cell by cell and window by window. Only the TRAINING years are read (the validation and test years are
never opened), so picking new inputs from this figure does not peek at the years we score on.

Spearman ρ works on ranks, so it catches any one-way relation (more CAPE → more strokes), straight or
curved. ρ = +1: always more lightning when the variable is higher; −1: always less; 0: no one-way
relation. It looks at ONE variable at a time: two variables that carry the same information (K index
and Total Totals) both get a high ρ, and a variable that only helps together with others (wind shear)
can get a low one. So it is a screen for candidates, not the model's own ranking of its inputs.

Two seasons:
  Sep–Dec  every variable was downloaded for these months, so all variables are compared on the
           same windows.
  Mar–May  our weakest season. January–August was downloaded with --model-vars-only, so only the
           model's current inputs have data there; the other variables show "no data".
Error bars: the lowest and the highest ρ of the single training years (how stable the relation is).

Usage (it prints its progress; reading the hourly file takes a few minutes):
    python input_correlations.py
    python input_correlations.py --replot        # redraw the figure from the saved table (seconds)

Output: figures/inputs/spearman_{AGG_HOURS}h.png (+ .pdf) and data/spearman_inputs_{AGG_HOURS}h.csv
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from run_info import read_train_config, TRAIN_SCRIPT, HERE

SEASONS = {'Sep–Dec': [9, 10, 11, 12], 'Mar–May': [3, 4, 5]}
COLORS  = {'Sep–Dec': '#0072B2', 'Mar–May': '#D55E00'}      # colour-blind safe pair
REF     = 'cape_x_p'                                          # CAPE × P, shown for reference
NICE = {
    'cape': 'CAPE', 'precipitation': 'Precipitation (IMERG)', 'lsm': 'Land–sea mask',
    'k_index': 'K index', 'total_totals_index': 'Total Totals index',
    'total_column_cloud_ice_water': 'Total column cloud ice', 'total_column_cloud_liquid_water': 'Total column cloud liquid',
    'ciwc500': 'Cloud ice 500 hPa', 'ciwc1000': 'Cloud ice 1000 hPa',
    'clwc500': 'Cloud liquid 500 hPa', 'clwc1000': 'Cloud liquid 1000 hPa',
    't2m': '2-m temperature', 't500': 'Temperature 500 hPa', 't1000': 'Temperature 1000 hPa',
    'q500': 'Specific humidity 500 hPa', 'q1000': 'Specific humidity 1000 hPa',
    'z500': 'Geopotential 500 hPa', 'z1000': 'Geopotential 1000 hPa',
    'u500': 'West–east wind 500 hPa', 'u1000': 'West–east wind 1000 hPa',
    'v500': 'South–north wind 500 hPa', 'v1000': 'South–north wind 1000 hPa',
    'vertical_velocity_500hPa': 'Vertical velocity 500 hPa', 'vertical_velocity_1000hPa': 'Vertical velocity 1000 hPa',
    'rh': 'Relative humidity 500–1000 hPa', 'shear': 'Wind shear 500–1000 hPa',
    'surface_pressure': 'Surface pressure', 'cloud_base_height': 'Cloud base height',
    'zero_degree_level': 'Freezing-level height', 'wcd': 'Warm cloud depth',
    REF: 'CAPE × P (reference)',
}


def _dur(sec):
    sec = int(round(sec))
    return f'{sec // 60} min {sec % 60:02d} s' if sec >= 60 else f'{sec} s'


def _block(n_idx):
    """Index array of a contiguous block → slice (fast reading from the netCDF file)."""
    assert len(n_idx) and np.all(np.diff(n_idx) == 1), 'expected one contiguous block'
    return slice(int(n_idx[0]), int(n_idx[-1]) + 1)


def complete_windows(times, agg):
    """Hour indices (n_windows × agg) of the windows whose `agg` hours are all present, aligned at 00 UTC
    like the resample in train_unet.py."""
    start = pd.DatetimeIndex(times).floor(f'{agg}h')
    codes, _ = pd.factorize(start)
    counts = np.bincount(codes)
    first = np.r_[0, np.cumsum(counts)[:-1]]
    first = first[counts == agg]
    return first[:, None] + np.arange(agg)


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 1000 or np.nanstd(a[ok]) == 0:
        return np.nan, ok.mean()
    return float(spearmanr(a[ok], b[ok])[0]), ok.mean()


def compute(cfg, args):
    data_dir = cfg.get('DATA_DIR') or os.path.join(HERE, 'data')
    src = os.path.join(data_dir, os.path.basename(cfg['DATA_PATH']))
    agg = int(cfg.get('AGG_HOURS', 12))
    wcd_min = float(cfg.get('WCD_MIN', -2000.0))
    ds = xr.open_dataset(src)
    lat_i = np.where((ds.lat >= cfg['LAT_MIN']) & (ds.lat <= cfg['LAT_MAX']))[0]
    lon_i = np.where((ds.lon >= cfg['LON_MIN']) & (ds.lon <= cfg['LON_MAX']))[0]
    ds = ds.isel(lat=_block(lat_i), lon=_block(lon_i))
    nlat, nlon = ds.sizes['lat'], ds.sizes['lon']
    t = pd.DatetimeIndex(ds.time.values)
    not_train = set(cfg.get('EXCLUDE_YEARS', [])) | set(cfg.get('VAL_YEARS', [])) | set(cfg.get('TEST_YEARS', []))
    years = sorted(set(t.year) - not_train)
    variables = [v for v in ds.data_vars if v != 'ltg' and {'lat', 'lon'} <= set(ds[v].dims)]
    print(f"Training years {years[0]}–{years[-1]} ({len(years)} years). Not read: "
          f"{', '.join(str(y) for y in sorted(not_train & set(t.year)))} (validation, test, excluded).", flush=True)
    print(f"{os.path.basename(src)}: {len(variables)} variables, {nlat} × {nlon} cells, "
          f"{agg}-h windows, {args.points:,} cell-windows sampled per season and year.\n", flush=True)

    rng = np.random.default_rng(args.seed)
    samples = {s: [] for s in SEASONS}           # per season: one dict of sampled values per year
    blocks = [(y, s) for y in years for s in SEASONS]
    t_start = time.time()
    for b, (yr, sname) in enumerate(blocks, start=1):
        t0 = time.time()
        idx = np.where((t.year == yr) & t.month.isin(SEASONS[sname]))[0]
        if len(idx) == 0:
            print(f"  {yr} {sname}: no hours in the file — skipped", flush=True)
            continue
        sub = ds.isel(time=_block(idx))
        ltg = sub['ltg'].values.astype('float32')
        hour_ok = ~np.isnan(ltg).all((1, 2))              # hours with WWLLN data (missing days are NaN)
        H = complete_windows(sub.time.values, agg)
        H = H[hour_ok[H].all(1)]
        n_cells = nlat * nlon
        pick = rng.choice(len(H) * n_cells, size=min(args.points, len(H) * n_cells), replace=False)
        w, cell = pick // n_cells, pick % n_cells
        iy, ix = (cell // nlon)[:, None], (cell % nlon)[:, None]
        rows = H[w]                                       # (points, agg) hour indices
        vals = {'ltg': ltg[rows, iy, ix].sum(1)}
        for k, v in enumerate(variables, start=1):
            print(f"\r  {yr} {sname}: {len(H)} windows — variable {k}/{len(variables)} {v:<34}",
                  end='', flush=True)
            da = sub[v]
            if 'time' not in da.dims:                    # a field without time (e.g. a static land–sea mask)
                vals[v] = da.values.astype('float32')[iy[:, 0], ix[:, 0]]
                continue
            a = da.values.astype('float32')
            if v == 'wcd':                               # same treatment as train_unet.py
                a = np.nan_to_num(a, nan=0.0).clip(min=wcd_min)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN windows → NaN (no data)
                vals[v] = np.nanmean(a[rows, iy, ix], axis=1)
        if 'cape' in vals and 'precipitation' in vals:
            vals[REF] = np.clip(vals['cape'], 0, None) * np.clip(vals['precipitation'], 0, None)
        samples[sname].append((yr, vals))
        spent = time.time() - t_start
        left = (len(blocks) - b) * spent / b
        print(f"\r  {yr} {sname}: {len(H)} windows, {len(pick):,} cell-windows — done in {_dur(time.time() - t0)}"
              + (f" (about {_dur(left)} left)" if b < len(blocks) else '') + ' ' * 30, flush=True)

    print('\nComputing the correlations …', flush=True)
    inputs = set(cfg.get('feature_name', []))
    rows = []
    for v in variables + [REF]:
        r = {'variable': v, 'name': NICE.get(v, ds[v].attrs.get('long_name', v) if v in ds else v),
             'model_input': v in inputs, 'reference': v == REF}
        for sname, per_year in samples.items():
            key = 'sepdec' if sname == 'Sep–Dec' else 'marmay'
            ys = [vals for _, vals in per_year if v in vals]
            if not ys:
                r.update({f'rho_{key}': np.nan, f'lo_{key}': np.nan, f'hi_{key}': np.nan, f'frac_{key}': 0.0})
                continue
            rho, frac = spearman(np.concatenate([d[v] for d in ys]), np.concatenate([d['ltg'] for d in ys]))
            per = [spearman(d[v], d['ltg'])[0] for d in ys]
            per = [p for p in per if np.isfinite(p)]
            r.update({f'rho_{key}': rho, f'frac_{key}': frac,
                      f'lo_{key}': min(per) if len(per) > 1 else np.nan,
                      f'hi_{key}': max(per) if len(per) > 1 else np.nan})
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab['years'] = f'{years[0]}-{years[-1]}'
    tab['agg_hours'] = agg
    return tab


def print_table(tab):
    tab = tab.reindex(tab['rho_sepdec'].abs().sort_values(ascending=False, na_position='last').index)
    fmt = lambda r, lo, hi: ('   no data         ' if not np.isfinite(r) else
                             f"{r:+.2f}" + (f" ({lo:+.2f} to {hi:+.2f})" if np.isfinite(lo) else ' ' * 15))
    print(f"\n  {'variable':<32} {'Sep–Dec ρ (single years)':<26} {'Mar–May ρ (single years)':<26} model input")
    for _, r in tab.iterrows():
        note = ' (data in {:.0%} of windows)'.format(r['frac_sepdec']) if 0 < r['frac_sepdec'] < 0.95 else ''
        print(f"  {r['name'][:32]:<32} {fmt(r['rho_sepdec'], r['lo_sepdec'], r['hi_sepdec']):<26} "
              f"{fmt(r['rho_marmay'], r['lo_marmay'], r['hi_marmay']):<26} "
              f"{'yes' if r['model_input'] else ('reference' if r['reference'] else '')}{note}")


def plot(tab, path):
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False, 'pdf.fonttype': 42})
    tab = tab.reindex(tab['rho_sepdec'].abs().sort_values(ascending=False, na_position='last').index)
    n = len(tab)
    fig, ax = plt.subplots(figsize=(7.2, 0.26 * n + 1.3))
    y = np.arange(n)
    h = 0.4
    for k, (sname, key) in enumerate([('Sep–Dec', 'sepdec'), ('Mar–May', 'marmay')]):
        yy = y + (k - 0.5) * h
        rho = tab[f'rho_{key}'].values
        lo, hi = tab[f'lo_{key}'].values, tab[f'hi_{key}'].values
        ok = np.isfinite(rho)
        ax.barh(yy[ok], rho[ok], height=h * 0.85, color=COLORS[sname], label=sname, zorder=2)
        e = ok & np.isfinite(lo)
        ax.errorbar(rho[e], yy[e], xerr=[rho[e] - lo[e], hi[e] - rho[e]], fmt='none', ecolor='0.25',
                    elinewidth=0.6, capsize=1.5, zorder=3)
        for yv in yy[~ok]:
            ax.text(0.005, yv, 'no data (Jan–Aug not downloaded)' if sname == 'Mar–May' else 'no data',
                    fontsize=6, color='0.45', va='center', ha='left')
    ax.set_yticks(y)
    ax.set_yticklabels(tab['name'])
    for tick, (_, r) in zip(ax.get_yticklabels(), tab.iterrows()):
        if r['model_input']:
            tick.set_fontweight('bold')
        if r['reference']:
            tick.set_fontstyle('italic')
    ax.invert_yaxis()
    ax.set_ylim(n - 0.4, -0.6)
    ax.axvline(0, color='k', lw=0.6, zorder=2)
    ax.grid(axis='x', color='0.9', lw=0.5, zorder=0)
    lim = np.nanmax(np.abs(tab[['rho_sepdec', 'hi_sepdec', 'lo_sepdec', 'rho_marmay', 'hi_marmay',
                                'lo_marmay']].values.astype(float)))
    ax.set_xlim(-max(lim * 1.1, 0.1), max(lim * 1.1, 0.1))
    agg, years = int(tab['agg_hours'].iloc[0]), tab['years'].iloc[0].replace('-', '–')
    ax.set_xlabel(f'Spearman ρ with WWLLN strokes per cell per {agg} h   (training years {years})')
    ax.set_title('Which variables go together with lightning?', fontsize=9, loc='left', pad=14)
    ax.text(0, 1.005, 'bold = input of the model now   ·   error bars = lowest to highest single training year',
            transform=ax.transAxes, fontsize=7, color='0.35', va='bottom')
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=7, handlelength=1.2)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    fig.savefig(os.path.splitext(path)[0] + '.pdf')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--replot', action='store_true', help='redraw the figure from the saved table')
    ap.add_argument('--points', type=int, default=150_000, help='cell-windows sampled per season and year')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    cfg = read_train_config(TRAIN_SCRIPT)
    agg = int(cfg.get('AGG_HOURS', 12))
    data_dir = cfg.get('DATA_DIR') or os.path.join(HERE, 'data')
    csv_path = os.path.join(data_dir, f'spearman_inputs_{agg}h.csv')
    fig_path = os.path.join(HERE, 'figures', 'inputs', f'spearman_{agg}h.png')
    if args.replot:
        tab = pd.read_csv(csv_path)
    else:
        tab = compute(cfg, args)
        tab.to_csv(csv_path, index=False)
        print(f"\nTable saved: {csv_path}")
    print_table(tab)
    plot(tab, fig_path)
    print(f"\nFigure saved: {fig_path} (+ .pdf)")


if __name__ == '__main__':
    main()
