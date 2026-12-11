"""
input_correlations.py — which variables go together with lightning, and which ones know something the
U-Net misses? (Spearman rank correlations)

1) python input_correlations.py
   For every variable in the hourly data file (jones_israel_all_years.nc), on the same 12-hour windows the
   model uses, it measures how strongly the variable and the WWLLN stroke count rise and fall together,
   cell by cell and window by window. Only the TRAINING years are read (validation and test years are
   never opened).

   Spearman ρ works on ranks, so it catches any one-way relation (more CAPE → more strokes), straight or
   curved. ρ = +1: always more lightning when the variable is higher; −1: always less; 0: no one-way
   relation. It looks at ONE variable at a time: two variables that carry the same information (K index
   and Total Totals) both get a high ρ, and a variable that only helps together with others can get a
   low one. So it is a screen for candidates, not the model's own ranking of its inputs.

2) python input_correlations.py --errors
   Does a variable know something the U-Net does not? It compares cell-windows to which the U-Net gave
   the SAME forecast (the validation windows are put in 100 groups by the U-Net's expected strokes) and
   asks whether the variable tells which of them really got lightning (≥ 1 stroke). In numbers: the rank
   correlation between the variable and lightning after the U-Net forecast is taken out (a partial rank
   correlation). 0 = nothing new: whatever the variable says, the forecast already says it. > 0 = at the
   same forecast, lightning is more frequent where the variable is higher, so the model misses (or does
   not use) that information; < 0 = the same with lower values. It uses the validation years 2021–2022
   (they are for decisions like this) and their saved predictions (…_predictions_val.nc from
   train_unet.py). The test year is never opened. The model's own inputs are shown too: what they
   still explain is what the model leaves unused, the level a new variable has to beat.

Two seasons in both:
  Sep–Dec  every variable was downloaded for these months, so all variables are compared on the
           same windows.
  Mar–May  our weakest season. January–August was downloaded with --model-vars-only, so only the
           model's current inputs have data there; the other variables show "no data".
Error bars: the lowest and highest value of the single years (how stable the relation is).

Usage (it prints its progress; reading the hourly file takes a few minutes):
    python input_correlations.py
    python input_correlations.py --errors
    python input_correlations.py [--errors] --replot   # redraw the figure from the saved table (seconds)

Output: figures/inputs/spearman_{AGG_HOURS}h.png / spearman_errors_{AGG_HOURS}h.png (+ .pdf)
        data/spearman_inputs_{AGG_HOURS}h.csv / data/spearman_errors_{AGG_HOURS}h.csv
"""
import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import spearmanr, rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from run_info import read_train_config, TRAIN_SCRIPT, HERE

SEASONS = {'Sep–Dec': [9, 10, 11, 12], 'Mar–May': [3, 4, 5]}
KEYS    = {'Sep–Dec': 'sepdec', 'Mar–May': 'marmay'}
COLORS  = {'Sep–Dec': '#0072B2', 'Mar–May': '#D55E00'}      # colour-blind safe pair
REF     = 'cape_x_p'                                          # CAPE × P, shown for reference
N_GROUPS = 100                                                # --errors: groups of equal U-Net forecast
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
    'cp': 'Convective precipitation (ERA5)', 'mu_li': 'Most-unstable lifted index',
    'mu_mixr': 'Most-unstable mixing ratio', 'rh_500_850': 'Relative humidity 850–500 hPa',
    'tb_mean': 'Cloud-top temperature, mean (IR)', 'tb_min': 'Coldest cloud top (IR)',
    'cold_frac': 'Share of cloud tops < 235 K (IR)',
    REF: 'CAPE × P (reference)',
}


def _dur(sec):
    sec = int(round(sec))
    return f'{sec // 60} min {sec % 60:02d} s' if sec >= 60 else f'{sec} s'


def _block(idx):
    """Index array of one contiguous block → slice (fast reading from the netCDF file)."""
    assert len(idx) and np.all(np.diff(idx) == 1), 'expected one contiguous block'
    return slice(int(idx[0]), int(idx[-1]) + 1)


def complete_windows(times, agg):
    """Hour indices (n_windows × agg) of the windows whose `agg` hours are all present, aligned at 00 UTC
    like the resample in train_unet.py."""
    start = pd.DatetimeIndex(times).floor(f'{agg}h')
    codes, _ = pd.factorize(start)
    counts = np.bincount(codes)
    first = np.r_[0, np.cumsum(counts)[:-1]]
    first = first[counts == agg]
    return first[:, None] + np.arange(agg)


def open_hourly(cfg):
    data_dir = cfg.get('DATA_DIR') or os.path.join(HERE, 'data')
    src = os.path.join(data_dir, os.path.basename(cfg['DATA_PATH']))
    ds = xr.open_dataset(src)
    lat_i = np.where((ds.lat >= cfg['LAT_MIN']) & (ds.lat <= cfg['LAT_MAX']))[0]
    lon_i = np.where((ds.lon >= cfg['LON_MIN']) & (ds.lon <= cfg['LON_MAX']))[0]
    ds = ds.isel(lat=_block(lat_i), lon=_block(lon_i))
    variables = [v for v in ds.data_vars if v != 'ltg' and {'lat', 'lon'} <= set(ds[v].dims)]
    return ds, src, variables


def window_means(sub, variables, rows, iy, ix, wcd_min, label):
    """12-h means of every variable at the sampled cell-windows (rows = hour indices, points × agg)."""
    vals = {}
    for k, v in enumerate(variables, start=1):
        print(f"\r  {label} — variable {k}/{len(variables)} {v:<34}", end='', flush=True)
        da = sub[v]
        if 'time' not in da.dims:                        # a field without time (e.g. a static land–sea mask)
            vals[v] = da.values.astype('float32')[iy[:, 0], ix[:, 0]]
            continue
        a = da.values.astype('float32')
        if v == 'wcd':                                   # same treatment as train_unet.py
            a = np.nan_to_num(a, nan=0.0).clip(min=wcd_min)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)       # all-NaN windows → NaN (no data)
            vals[v] = np.nanmean(a[rows, iy, ix], axis=1)
    if 'cape' in vals and 'precipitation' in vals:
        vals[REF] = np.clip(vals['cape'], 0, None) * np.clip(vals['precipitation'], 0, None)
    return vals


# ── the two measures ──────────────────────────────────────────────────────────────────────────
def rank_corr(a, b, *_):
    """Spearman ρ between a variable and the stroke count."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 1000 or np.nanstd(a[ok]) == 0:
        return np.nan, ok.mean()
    return float(spearmanr(a[ok], b[ok])[0]), ok.mean()


def partial_rank_corr(a, event, rate):
    """Rank correlation of a variable with lightning (≥ 1 stroke) among cell-windows with the same U-Net
    forecast: windows are put in N_GROUPS equal-size groups by the U-Net's expected strokes, and the group
    means of the variable's rank and of the lightning frequency are subtracted before correlating.
    What is left of lightning is the model's mistake (lightning minus the frequency at that forecast)."""
    ok = np.isfinite(a) & np.isfinite(event) & np.isfinite(rate)
    if ok.sum() < 1000 or np.nanstd(a[ok]) == 0:
        return np.nan, ok.mean()
    a, e, r = a[ok], event[ok].astype('float64'), rate[ok]
    g = np.minimum((rankdata(r, method='ordinal') - 1) * N_GROUPS // len(r), N_GROUPS - 1).astype(int)
    n = np.bincount(g, minlength=N_GROUPS)
    demean = lambda x: x - (np.bincount(g, x, minlength=N_GROUPS) / np.maximum(n, 1))[g]
    ra, re = demean(rankdata(a)), demean(e)
    den = np.sqrt((ra ** 2).sum() * (re ** 2).sum())
    return (float((ra * re).sum() / den) if den > 0 else np.nan), ok.mean()


def summarise(samples, variables, inputs, measure, target, extra):
    """One row per variable: pooled value per season, the single years' lowest and highest value."""
    rows = []
    for v in variables + [REF]:
        r = {'variable': v, 'name': NICE.get(v, v), 'model_input': v in inputs, 'reference': v == REF}
        for sname, per_year in samples.items():
            key = KEYS[sname]
            ys = [d for _, d in per_year if v in d]
            if not ys:
                r.update({f'rho_{key}': np.nan, f'lo_{key}': np.nan, f'hi_{key}': np.nan, f'frac_{key}': 0.0})
                continue
            cat = lambda name: np.concatenate([d[name] for d in ys])
            val, frac = measure(cat(v), cat(target), *([cat(extra)] if extra else []))
            per = [measure(d[v], d[target], *([d[extra]] if extra else []))[0] for d in ys]
            per = [p for p in per if np.isfinite(p)]
            r.update({f'rho_{key}': val, f'frac_{key}': frac,
                      f'lo_{key}': min(per) if len(per) > 1 else np.nan,
                      f'hi_{key}': max(per) if len(per) > 1 else np.nan})
        rows.append(r)
    return pd.DataFrame(rows)


# ── 1) training years: correlation with lightning ─────────────────────────────────────────────
def compute(cfg, args):
    agg = int(cfg.get('AGG_HOURS', 12))
    wcd_min = float(cfg.get('WCD_MIN', -2000.0))
    ds, src, variables = open_hourly(cfg)
    nlat, nlon = ds.sizes['lat'], ds.sizes['lon']
    t = pd.DatetimeIndex(ds.time.values)
    not_train = set(cfg.get('EXCLUDE_YEARS', [])) | set(cfg.get('VAL_YEARS', [])) | set(cfg.get('TEST_YEARS', []))
    years = sorted(set(t.year) - not_train)
    points = args.points or 150_000
    print(f"Training years {years[0]}–{years[-1]} ({len(years)} years). Not read: "
          f"{', '.join(str(y) for y in sorted(not_train & set(t.year)))} (validation, test, excluded).", flush=True)
    print(f"{os.path.basename(src)}: {len(variables)} variables, {nlat} × {nlon} cells, "
          f"{agg}-h windows, {points:,} cell-windows sampled per season and year.\n", flush=True)

    rng = np.random.default_rng(args.seed)
    samples = {s: [] for s in SEASONS}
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
        pick = rng.choice(len(H) * n_cells, size=min(points, len(H) * n_cells), replace=False)
        w, cell = pick // n_cells, pick % n_cells
        iy, ix = (cell // nlon)[:, None], (cell % nlon)[:, None]
        rows = H[w]
        vals = window_means(sub, variables, rows, iy, ix, wcd_min, f"{yr} {sname}: {len(H)} windows")
        vals['ltg'] = ltg[rows, iy, ix].sum(1)
        samples[sname].append((yr, vals))
        spent = time.time() - t_start
        left = (len(blocks) - b) * spent / b
        print(f"\r  {yr} {sname}: {len(H)} windows, {len(pick):,} cell-windows — done in {_dur(time.time() - t0)}"
              + (f" (about {_dur(left)} left)" if b < len(blocks) else '') + ' ' * 30, flush=True)

    print('\nComputing the correlations …', flush=True)
    tab = summarise(samples, variables, set(cfg.get('feature_name', [])), rank_corr, 'ltg', None)
    tab['years'] = f'{years[0]}-{years[-1]}'
    tab['agg_hours'] = agg
    return tab


# ── 2) validation years: correlation with the U-Net's mistakes ────────────────────────────────
def compute_errors(cfg, args):
    agg = int(cfg.get('AGG_HOURS', 12))
    wcd_min = float(cfg.get('WCD_MIN', -2000.0))
    thr = float(cfg.get('FSS_THRESHOLD', 1.0))
    data_dir = cfg.get('DATA_DIR') or os.path.join(HERE, 'data')
    vpath = os.path.join(data_dir, os.path.basename(cfg['VAL_PRED_PATH']))
    if not os.path.exists(vpath):
        raise SystemExit(f"{vpath} not found — run train_unet.py first (it saves the validation predictions).")
    vp = xr.open_dataset(vpath)
    rate_all = vp['pred_count_raw']                    # U-Net expected strokes (before calibration)
    obs_all = vp['obs_count']
    vt = pd.DatetimeIndex(vp.time.values)
    years = sorted(set(vt.year))
    ds, src, variables = open_hourly(cfg)
    ds = ds.sel(lat=vp.lat.values, lon=vp.lon.values, method='nearest', tolerance=1e-4)   # the model's grid
    nlat, nlon = ds.sizes['lat'], ds.sizes['lon']
    hour_pos = pd.Series(np.arange(ds.sizes['time']), index=pd.DatetimeIndex(ds.time.values))
    points = args.points or 400_000
    print(f"Validation years {', '.join(map(str, years))} — predictions: {os.path.basename(vpath)}. "
          f"The test year is not read.", flush=True)
    print(f"{os.path.basename(src)}: {len(variables)} variables on the model grid ({nlat} × {nlon} cells), "
          f"{points:,} cell-windows sampled per season and year, lightning = ≥ {thr:g} stroke per {agg} h.\n",
          flush=True)

    rng = np.random.default_rng(args.seed)
    samples = {s: [] for s in SEASONS}
    for yr in years:
        for sname, months in SEASONS.items():
            t0 = time.time()
            wsel = np.where((vt.year == yr) & vt.month.isin(months))[0]
            if len(wsel) == 0:
                continue
            starts = hour_pos.reindex(vt[wsel]).values
            if np.isnan(starts).any():
                raise SystemExit(f"{yr} {sname}: some validation windows are not in {os.path.basename(src)}")
            starts = starts.astype(int)
            h0 = int(starts.min())
            sub = ds.isel(time=slice(h0, int(starts.max()) + agg))
            obs = obs_all.isel(time=wsel).values.reshape(len(wsel), -1)
            rate = rate_all.isel(time=wsel).values.reshape(len(wsel), -1)
            cand = np.flatnonzero(np.isfinite(obs).ravel())
            pick = rng.choice(cand, size=min(points, len(cand)), replace=False)
            w, cell = pick // (nlat * nlon), pick % (nlat * nlon)
            iy, ix = (cell // nlon)[:, None], (cell % nlon)[:, None]
            rows = (starts[w] - h0)[:, None] + np.arange(agg)
            vals = window_means(sub, variables, rows, iy, ix, wcd_min, f"{yr} {sname}: {len(wsel)} windows")
            vals['event'] = (obs[w, cell] >= thr).astype('float32')
            vals['rate'] = rate[w, cell]
            samples[sname].append((yr, vals))
            print(f"\r  {yr} {sname}: {len(wsel)} windows, {len(pick):,} cell-windows, "
                  f"{vals['event'].mean():.1%} with lightning — done in {_dur(time.time() - t0)}" + ' ' * 30,
                  flush=True)

    print('\nComputing the correlations …', flush=True)
    tab = summarise(samples, variables, set(cfg.get('feature_name', [])), partial_rank_corr, 'event', 'rate')
    tab['years'] = f'{years[0]}-{years[-1]}'
    tab['agg_hours'] = agg
    return tab


# ── output ────────────────────────────────────────────────────────────────────────────────────
def _sorted(tab):
    return tab.reindex(tab['rho_sepdec'].abs().sort_values(ascending=False, na_position='last').index)


def print_table(tab, head, train_tab=None):
    fmt = lambda r, lo, hi: ('   no data         ' if not np.isfinite(r) else
                             f"{r:+.3f}" + (f" ({lo:+.3f} to {hi:+.3f})" if np.isfinite(lo) else ' ' * 18))
    ref = dict(zip(train_tab['variable'], train_tab['rho_sepdec'])) if train_tab is not None else {}
    print(f"\n  {'variable':<32} {head + ' Sep–Dec':<29} {head + ' Mar–May':<29} "
          + ('ρ with lightning (training, Sep–Dec)  ' if ref else '') + 'model input')
    for _, r in _sorted(tab).iterrows():
        note = ' (data in {:.0%} of windows)'.format(r['frac_sepdec']) if 0 < r['frac_sepdec'] < 0.95 else ''
        tr = (f"{ref[r['variable']]:+.2f}" if np.isfinite(ref.get(r['variable'], np.nan)) else '') if ref else None
        print(f"  {r['name'][:32]:<32} {fmt(r['rho_sepdec'], r['lo_sepdec'], r['hi_sepdec']):<29} "
              f"{fmt(r['rho_marmay'], r['lo_marmay'], r['hi_marmay']):<29} "
              + (f"{tr:<38}" if tr is not None else '')
              + f"{'yes' if r['model_input'] else ('reference' if r['reference'] else '')}{note}")


def plot(tab, path, title, note, xlabel):
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'legend.frameon': False, 'pdf.fonttype': 42})
    tab = _sorted(tab)
    n = len(tab)
    fig, ax = plt.subplots(figsize=(7.2, 0.26 * n + 1.3))
    y = np.arange(n)
    h = 0.4
    for k, sname in enumerate(SEASONS):
        key = KEYS[sname]
        yy = y + (k - 0.5) * h
        rho = tab[f'rho_{key}'].values.astype(float)
        lo, hi = tab[f'lo_{key}'].values.astype(float), tab[f'hi_{key}'].values.astype(float)
        ok = np.isfinite(rho)
        ax.barh(yy[ok], rho[ok], height=h * 0.85, color=COLORS[sname], label=sname, zorder=2)
        e = ok & np.isfinite(lo)
        ax.errorbar(rho[e], yy[e], xerr=[np.maximum(rho[e] - lo[e], 0), np.maximum(hi[e] - rho[e], 0)],
                    fmt='none', ecolor='0.25', elinewidth=0.6, capsize=1.5, zorder=3)
        for yv in yy[~ok]:
            ax.text(0.003, yv, 'no data (Jan–Aug not downloaded)' if sname == 'Mar–May' else 'no data',
                    fontsize=6, color='0.45', va='center', ha='left')
    ax.set_yticks(y)
    ax.set_yticklabels(tab['name'])
    for tick, (_, r) in zip(ax.get_yticklabels(), tab.iterrows()):
        if r['model_input']:
            tick.set_fontweight('bold')
        if r['reference']:
            tick.set_fontstyle('italic')
    ax.set_ylim(n - 0.4, -0.6)
    ax.axvline(0, color='k', lw=0.6, zorder=2)
    ax.grid(axis='x', color='0.9', lw=0.5, zorder=0)
    lim = np.nanmax(np.abs(tab[['rho_sepdec', 'hi_sepdec', 'lo_sepdec', 'rho_marmay', 'hi_marmay',
                                'lo_marmay']].values.astype(float)))
    lim = max(lim * 1.1, 0.02)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=9, loc='left', pad=14)
    ax.text(0, 1.005, note, transform=ax.transAxes, fontsize=7, color='0.35', va='bottom')
    ax.legend(loc='lower right', bbox_to_anchor=(1.0, 1.045), ncol=2, fontsize=7, handlelength=1.2)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200)
    fig.savefig(os.path.splitext(path)[0] + '.pdf')
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description='Spearman correlations of the input variables with lightning '
                                             '(--errors: with the U-Net\'s mistakes)')
    ap.add_argument('--errors', action='store_true',
                    help='correlate with the U-Net\'s mistakes on the validation years (partial rank correlation)')
    ap.add_argument('--replot', action='store_true', help='redraw the figure from the saved table')
    ap.add_argument('--points', type=int, default=None,
                    help='cell-windows sampled per season and year (default 150,000; --errors 400,000)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--inputs', choices=['ours', 'burq', 'ours+burq', 'ours+burq+ir'],
                    help="which train_unet.py run (--inputs there): its inputs are shown in bold, and --errors uses "
                         "its validation predictions (default: the setting in train_unet.py)")
    args = ap.parse_args()
    cfg = read_train_config(TRAIN_SCRIPT, {'INPUTS': args.inputs} if args.inputs else None)
    agg = int(cfg.get('AGG_HOURS', 12))
    data_dir = cfg.get('DATA_DIR') or os.path.join(HERE, 'data')
    tag = cfg.get('INPUT_TAG', '') if args.errors else ''     # the mistakes of which model
    name = 'errors' if args.errors else 'inputs'
    csv_path = os.path.join(data_dir, f'spearman_{name}_{agg}h{tag}.csv')
    fig_path = os.path.join(HERE, 'figures', 'inputs', f"spearman{'_errors' if args.errors else ''}_{agg}h{tag}.png")
    print(f"U-Net inputs: {cfg.get('INPUTS', 'ours')} ({len(cfg.get('feature_name', []))})", flush=True)
    if args.replot:
        tab = pd.read_csv(csv_path)
    else:
        tab = compute_errors(cfg, args) if args.errors else compute(cfg, args)
        tab.to_csv(csv_path, index=False)
        print(f"\nTable saved: {csv_path}")
    years = tab['years'].iloc[0].replace('-', '–')
    if args.errors:
        train_csv = os.path.join(data_dir, f'spearman_inputs_{agg}h.csv')
        print_table(tab, 'with mistakes', pd.read_csv(train_csv) if os.path.exists(train_csv) else None)
        plot(tab, fig_path, f"Which variables know something the U-Net ({cfg.get('INPUTS', 'ours')} inputs) misses?",
             '0 = nothing new beyond the U-Net forecast   ·   bold = model input now   ·   error bars = single years',
             f'partial rank correlation with lightning (≥ 1 stroke per {agg} h)   (validation years {years})')
    else:
        print_table(tab, 'ρ')
        plot(tab, fig_path, 'Which variables go together with lightning?',
             'bold = model input now   ·   error bars = lowest to highest single training year',
             f'Spearman ρ with WWLLN strokes per cell per {agg} h   (training years {years})')
    print(f"\nFigure saved: {fig_path} (+ .pdf)")


if __name__ == '__main__':
    main()
