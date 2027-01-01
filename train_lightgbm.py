"""
train_lightgbm.py — LightGBM (gradient-boosted decision trees) for the same task as the U-Net: the number of WWLLN
strokes per 0.25° cell in a 12-h window, with the same windows, inputs, years, loss (Poisson), calibration (quantile
mapping on the validation years) and scores. Unlike the U-Net it predicts every grid cell on its own, from a row of
numbers for that cell:

  --features cell    the 15 inputs of the cell (window means), like the single-cell models of Burq et al. (2026)
  --features neigh   + the mean of each input over the 3 × 3 and 7 × 7 cells around it (45 numbers): some of the
                     spatial view the U-Net has

Rows: every cell of every window is one row (about 35 million in the training years). To keep memory low, all rows
with lightning are kept and only ZERO_FRAC of the rows without lightning; those get the weight 1 / ZERO_FRAC, so the
Poisson loss still estimates the mean correctly. Validation rows (early stopping) are sampled the same way; the
predictions and all scores use every cell.

Outputs (data folder; named like the U-Net's files, so thesis_figures can score them next to the U-Net):
  lgbm_12h_poisson{inputs}_{cell|neigh}_ALL_predictions.nc        test year (pred_count, pred_count_raw, obs_count)
  lgbm_12h_poisson{inputs}_{cell|neigh}_ALL_predictions_val.nc    validation years
  lgbm_12h_poisson{inputs}_{cell|neigh}_ALL_predictions_extra.nc  2023 (held out, as for the U-Net)
  lgbm_12h_poisson{inputs}_{cell|neigh}_ALL_model.txt             the trained trees
  lgbm_12h_poisson{inputs}_{cell|neigh}_ALL_shap.json             TreeSHAP importance of every input (test year)

Run on EC2, from the repo folder, in the foreground (it prints its progress). The 12-h data file of the inputs must
exist (train_unet.py --inputs ours+burq+ir builds it):
    pip install lightgbm
    python train_lightgbm.py --features cell
    python train_lightgbm.py --features neigh
    python train_lightgbm.py --features cell --show-test     # test-year scores, once, for the final model
    python train_lightgbm.py --features neigh --shap-only    # only the TreeSHAP importance, with the saved model
TreeSHAP is slow for many large trees, so it runs on --shap-rows random test rows (default 20,000; the same rows
for cell and neigh), in pieces, and prints its progress.
"""
import argparse, json, os, sys, time, datetime
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import uniform_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from thesis_figures.common import read_train_config       # the settings of train_unet.py, without running it

ap = argparse.ArgumentParser(description='LightGBM per grid cell, same data and scores as the U-Net')
ap.add_argument('--features', choices=['cell', 'neigh'], default='cell',
                help="'cell' = the inputs of the cell; 'neigh' = + their 3 × 3 and 7 × 7 means")
ap.add_argument('--inputs', default='ours+burq+ir', help='input set, as train_unet.py --inputs (default: the final 15)')
ap.add_argument('--data-dir', help='data folder (default: DATA_DIR of train_unet.py)')
ap.add_argument('--show-test', action='store_true', help='also print the test-year scores (only for the final model)')
ap.add_argument('--shap-only', action='store_true',
                help='only the TreeSHAP importance, with the saved model (_model.txt): no training, no predictions')
ap.add_argument('--shap-rows', type=int, default=20_000,
                help='test rows (cell-windows) for the TreeSHAP importance (default 20,000)')
args = ap.parse_args()

# ── settings ───────────────────────────────────────────────────────────────────────────────
ZERO_FRAC   = 0.1            # share of the rows without lightning that is kept for training / early stopping
NEIGH_SIZES = [3, 7]         # --features neigh: neighbourhood means over these squares (cells)
SHAP_ROWS   = args.shap_rows # test rows (cell-windows) for the TreeSHAP importance; the same rows for cell and neigh
SHAP_CHUNK  = 2_000          # rows per TreeSHAP call (progress is printed after each)
PARAMS = {'objective': 'poisson', 'metric': 'poisson', 'learning_rate': 0.05, 'num_leaves': 127,
          'min_data_in_leaf': 500, 'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1,
          'lambda_l2': 1.0, 'verbose': -1}
MAX_ROUNDS, EARLY_STOP, LOG_EVERY = 3000, 100, 50

over = {'INPUTS': args.inputs}
if args.data_dir:
    over['DATA_DIR'] = args.data_dir
cfg = read_train_config(os.path.join(HERE, 'train_unet.py'), over)
DATA_DIR, PREP_PATH = cfg['DATA_DIR'], cfg['PREP_PATH']
FEATS = list(cfg['feature_name'])
AGG = cfg['AGG_HOURS']
VAL_YEARS, TEST_YEARS, EXCLUDE = cfg['VAL_YEARS'], cfg['TEST_YEARS'], cfg['EXCLUDE_YEARS']
EXTRA_YEARS = cfg.get('EXTRA_PRED_YEARS', [])
ACTIVE_MONTHS, TEST_MONTHS = cfg['ACTIVE_MONTHS'], cfg['TEST_MONTHS']
SEED, THR = cfg.get('SEED', 13), cfg.get('FSS_THRESHOLD', 1.0)
SEASON = 'ALL' if ACTIVE_MONTHS == list(range(1, 13)) else cfg.get('SEASON', 'ALL')
RUN = f"lgbm_{AGG}h_poisson{cfg['INPUT_TAG']}_{args.features}_{SEASON}"
OUT = lambda suffix: os.path.join(DATA_DIR, RUN + suffix)
PARAMS['seed'] = SEED
print(f"LightGBM, {args.features}: {len(FEATS)} inputs{' + neighbourhood means ' + str(NEIGH_SIZES) if args.features == 'neigh' else ''}"
      f" | data {os.path.basename(PREP_PATH)} | run {RUN}", flush=True)

# ── data: the 12-h windows of the U-Net (same file, same grid, same split) ─────────────────────
if not os.path.exists(PREP_PATH):
    sys.exit(f"{PREP_PATH} not found — run python train_unet.py --inputs {args.inputs} first (it builds this file)")
ds = xr.open_dataset(PREP_PATH).load()
n_lat, n_lon = (ds.sizes['lat'] // 4) * 4, (ds.sizes['lon'] // 4) * 4          # the U-Net's grid (multiple of 4)
ds = ds.isel(lat=slice(0, n_lat), lon=slice(0, n_lon))
years, months = ds.time.dt.year.values, ds.time.dt.month.values
keep = ~np.isin(years, EXCLUDE)
in_tr, in_te = np.isin(months, ACTIVE_MONTHS), np.isin(months, TEST_MONTHS)
idx_val = np.where(keep & np.isin(years, VAL_YEARS) & in_tr)[0]
idx_test = np.where(keep & np.isin(years, TEST_YEARS) & in_te)[0]
idx_train = np.where(keep & ~np.isin(years, VAL_YEARS + TEST_YEARS) & in_tr)[0]
ex_years = [y for y in EXTRA_YEARS if y in set(years.tolist())]
idx_extra = np.where(np.isin(years, ex_years) & in_te)[0]
train_years = sorted(set(years[idx_train].tolist()))
print(f"Windows — train {len(idx_train)} {train_years}, val {len(idx_val)} {VAL_YEARS}, test {len(idx_test)} "
      f"{TEST_YEARS}, extra {len(idx_extra)} {ex_years}; grid {n_lat} × {n_lon}", flush=True)

X_all = np.stack([ds[v].transpose('time', 'lat', 'lon').values.astype('float32') for v in FEATS], axis=1)  # (t, F, y, x)
y_all = np.nan_to_num(ds['ltg'].transpose('time', 'lat', 'lon').values.astype('float32'))
# missing inputs → the training mean of that input (the U-Net gets 0 after standardisation, the same thing)
tr_mean = np.nanmean(X_all[np.isin(years, train_years)], axis=(0, 2, 3))
for f in range(len(FEATS)):
    bad = ~np.isfinite(X_all[:, f])
    if bad.any():
        X_all[:, f][bad] = tr_mean[f]
NAMES = list(FEATS) + ([f'{v}_{k}x{k}' for k in NEIGH_SIZES for v in FEATS] if args.features == 'neigh' else [])
GROUP = [next(v for v in FEATS if n == v or n.startswith(v + '_') and n[len(v) + 1:].replace('x', '').isdigit())
         for n in NAMES]                                                           # the input each column belongs to


def rows(widx):
    """feature matrix (windows·cells, columns) of the windows widx, cells in row-major order"""
    X = X_all[widx]                                                                # (n, F, y, x)
    cols = [X]
    if args.features == 'neigh':
        for k in NEIGH_SIZES:
            cols.append(uniform_filter(X, size=(1, 1, k, k), mode='nearest'))
    Z = np.concatenate(cols, axis=1)                                               # (n, C, y, x)
    return np.ascontiguousarray(Z.transpose(0, 2, 3, 1).reshape(-1, Z.shape[1]))


def sampled(widx, rng, label):
    """all cells with lightning + ZERO_FRAC of the others, with weights 1 / ZERO_FRAC for those"""
    Xs, ys, ws = [], [], []
    for k in range(0, len(widx), 200):
        w = widx[k:k + 200]
        X, y = rows(w), y_all[w].ravel()
        pick = (y > 0) | (rng.random(len(y)) < ZERO_FRAC)
        Xs.append(X[pick]); ys.append(y[pick]); ws.append(np.where(y[pick] > 0, 1.0, 1.0 / ZERO_FRAC).astype('float32'))
    X, y, w = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)
    print(f"  {label}: {len(y):,} rows ({100 * (y > 0).mean():.1f} % with lightning; {X.nbytes / 1e9:.2f} GB)", flush=True)
    return X, y, w


def predict(booster, widx):
    """expected strokes per cell and window for the windows widx: (n, y, x)"""
    out = np.empty((len(widx), n_lat, n_lon), dtype='float32')
    for k in range(0, len(widx), 100):
        w = widx[k:k + 100]
        out[k:k + len(w)] = booster.predict(rows(w), num_iteration=booster.best_iteration).reshape(len(w), n_lat, n_lon)
    return out


def fit_quantile_map(pred, obs):            # exactly as train_unet.py
    probs = np.unique(np.concatenate([np.linspace(0, 0.9, 200), 1 - np.logspace(-6, -1, 2000)]))
    qp = np.quantile(pred.ravel(), probs)
    qo = np.quantile(np.nan_to_num(obs).ravel(), probs)
    return np.maximum.accumulate(qp) + np.arange(len(qp)) * 1e-12, qo


def fss_windows(obs, pred, w):
    ob = (obs >= THR).astype('float32'); pb = (pred >= THR).astype('float32')
    of = uniform_filter(ob, size=(1, w, w), mode='constant'); pf = uniform_filter(pb, size=(1, w, w), mode='constant')
    num, den = ((pf - of) ** 2).sum((1, 2)), (pf ** 2 + of ** 2).sum((1, 2))
    out = np.full(len(obs), np.nan); ok = den > 0
    out[ok] = 1 - num[ok] / den[ok]
    return out, num, den


def block_ci(vals, times, days=7, n=1000):
    ok = np.isfinite(vals)
    if ok.sum() < 3:
        return np.nan, np.nan
    t = pd.DatetimeIndex(times)[ok]
    blk = np.asarray((t - t.min()).days // days)
    ub, inv = np.unique(blk, return_inverse=True)
    sums, cnt = np.bincount(inv, vals[ok]), np.bincount(inv).astype(float)
    pick = np.random.default_rng(0).integers(0, len(ub), (n, len(ub)))
    return tuple(np.percentile(sums[pick].sum(1) / cnt[pick].sum(1), [2.5, 97.5]))


def score_table(label, obs, fields, times):
    print(f"\n  {label}: mean FSS (3 × 3 with 95 % interval; 1 × 1, 5 × 5) and pooled FSS (3 × 3), ≥ {THR:g} stroke")
    for name, est in fields.items():
        f1 = np.nanmean(fss_windows(obs, est, 1)[0]); f5 = np.nanmean(fss_windows(obs, est, 5)[0])
        s3, num, den = fss_windows(obs, est, 3)
        lo, hi = block_ci(s3, times)
        print(f"    {name:<34} {np.nanmean(s3):.3f} [{lo:.3f}, {hi:.3f}]   1×1 {f1:.3f}   5×5 {f5:.3f}   "
              f"pooled {1 - num.sum() / den.sum():.3f}", flush=True)


def save(path, pred, raw, widx, extra=None):
    t = ds.time.values[widx]
    co = {'time': t, 'lat': ds.lat.values, 'lon': ds.lon.values}
    dims = ('time', 'lat', 'lon')
    out = xr.Dataset({
        'pred_count': xr.DataArray(pred.astype('float32'), dims=dims, coords=co,
                                   attrs={'description': f'predicted strokes per {AGG} h (quantile mapping on {VAL_YEARS})'}),
        'pred_count_raw': xr.DataArray(raw.astype('float32'), dims=dims, coords=co,
                                       attrs={'description': 'LightGBM expected strokes, before calibration'}),
        'obs_count': ds['ltg'].isel(time=widx).astype('float32')},
        attrs={'agg_hours': AGG, 'loss': 'poisson', 'model_type': 'LightGBM', 'lgbm_features': args.features,
               'calibration': f'quantile mapping fitted on {VAL_YEARS}', 'val_years': str(VAL_YEARS),
               'test_years': str(TEST_YEARS), 'excluded_years': str(EXCLUDE), 'train_years': json.dumps(train_years),
               'features': json.dumps(FEATS), 'columns': json.dumps(NAMES), 'months': json.dumps(ACTIVE_MONTHS),
               'test_months': json.dumps(TEST_MONTHS), 'run_name': RUN, 'run_tag': cfg['INPUT_TAG'] + '_' + args.features,
               'seed': SEED, 'zero_frac': ZERO_FRAC, 'params': json.dumps(PARAMS),
               'best_iteration': int(booster.best_iteration), 'trained_at': trained_at,
               'fss_threshold': THR, **(extra or {})})
    out.to_netcdf(path)
    print(f"Saved → {path}", flush=True)


# ── TreeSHAP importance on the test year (log of the expected strokes), grouped by input ────────────
def shap_importance(booster):
    """mean |SHAP| of every input (its cell column + its 3 × 3 and 7 × 7 columns), on SHAP_ROWS random test rows"""
    n_it = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()   # loaded model: -1
    ncell = n_lat * n_lon
    pick = np.sort(np.random.default_rng(SEED + 1).choice(len(idx_test) * ncell,      # own generator: the same
                                                           size=min(SHAP_ROWS, len(idx_test) * ncell), replace=False))
    w_of, c_of = pick // ncell, pick % ncell                                            # rows for cell and neigh
    Xs = np.concatenate([rows(idx_test[[w]])[c_of[w_of == w]] for w in np.unique(w_of)])
    ys = np.concatenate([y_all[idx_test[w]].ravel()[c_of[w_of == w]] for w in np.unique(w_of)])
    print(f"\nTreeSHAP on {len(ys):,} random test rows ({n_it} trees; {SHAP_CHUNK:,} rows at a time) …", flush=True)
    contrib, err, ts = [], 0.0, time.time()
    for k in range(0, len(ys), SHAP_CHUNK):
        x = Xs[k:k + SHAP_CHUNK]
        c = booster.predict(x, num_iteration=n_it, pred_contrib=True)
        err = max(err, float(np.abs(c.sum(1) - booster.predict(x, num_iteration=n_it, raw_score=True)).max()))
        contrib.append(c[:, :-1])                                                # the last column is the base value
        done = min(k + SHAP_CHUNK, len(ys)); el = time.time() - ts
        print(f"\r  {done:,}/{len(ys):,} rows, {el / 60:.1f} min, about {el / done * (len(ys) - done) / 60:.1f} min left   ",
              end='', flush=True)
    contrib = np.concatenate(contrib)
    print(f"\n  check: SHAP values + base value = the model's log output within {err:.1e}", flush=True)
    grp = {v: contrib[:, [k for k, g in enumerate(GROUP) if g == v]].sum(1) for v in FEATS}    # SHAP values add up
    imp_all = {v: float(np.abs(grp[v]).mean()) for v in FEATS}
    imp_ltg = {v: float(np.abs(grp[v][ys > 0]).mean()) if (ys > 0).any() else None for v in FEATS}
    gain = booster.feature_importance('gain', iteration=n_it)
    gain_g = {v: float(sum(g for g, n in zip(gain, GROUP) if n == v)) for v in FEATS}
    tot = sum(imp_all.values())
    print("  mean |SHAP| per input (log of the expected strokes), share of the total:")
    for v in sorted(FEATS, key=lambda v: -imp_all[v]):
        print(f"    {v:<34} {imp_all[v]:.4f}  ({100 * imp_all[v] / tot:4.1f} %)", flush=True)
    json.dump({'run': RUN, 'features': args.features, 'scale': 'log of the expected strokes per cell and window (TreeSHAP)',
               'n_rows': int(len(ys)), 'n_rows_lightning': int((ys > 0).sum()),
               'mean_abs_shap': imp_all, 'mean_abs_shap_lightning_rows': imp_ltg, 'gain': gain_g,
               'best_iteration': int(n_it)}, open(OUT('_shap.json'), 'w'), indent=1)
    print(f"Saved → {OUT('_shap.json')}", flush=True)


# ── training ───────────────────────────────────────────────────────────────────────────────
import lightgbm as lgb
rng = np.random.default_rng(SEED)
t0 = time.time()
if args.shap_only:
    if not os.path.exists(OUT('_model.txt')):
        sys.exit(f"{OUT('_model.txt')} not found — run python train_lightgbm.py --features {args.features} "
                 f"--inputs {args.inputs} first")
    booster = lgb.Booster(model_file=OUT('_model.txt'))
    print(f"--shap-only: the saved model {os.path.basename(OUT('_model.txt'))} ({booster.current_iteration()} trees); "
          f"no training, no predictions", flush=True)
    shap_importance(booster)
    print(f"Done in {time.time() - t0:.0f} s", flush=True)
    sys.exit(0)
print("Building the rows (cell-windows):", flush=True)
Xtr, ytr, wtr = sampled(idx_train, rng, 'training')
Xva, yva, wva = sampled(idx_val, rng, 'early stopping (validation years)')
dtr = lgb.Dataset(Xtr, ytr, weight=wtr, feature_name=NAMES, free_raw_data=True)
dva = lgb.Dataset(Xva, yva, weight=wva, reference=dtr, free_raw_data=True)
print(f"Training (at most {MAX_ROUNDS} trees; stops after {EARLY_STOP} without improvement on the validation years):",
      flush=True)
booster = lgb.train(PARAMS, dtr, num_boost_round=MAX_ROUNDS, valid_sets=[dva], valid_names=['validation'],
                    callbacks=[lgb.early_stopping(EARLY_STOP, verbose=True), lgb.log_evaluation(LOG_EVERY)])
trained_at = datetime.datetime.now().isoformat(timespec='seconds')
del Xtr, ytr, wtr, Xva, yva, wva, dtr, dva
booster.save_model(OUT('_model.txt'), num_iteration=booster.best_iteration)
print(f"Best iteration {booster.best_iteration}; {time.time() - t0:.0f} s; model → {OUT('_model.txt')}", flush=True)

# ── predictions, calibration (fitted on the validation years), files ───────────────────────────
print("Predicting every cell of the validation, test and extra windows …", flush=True)
raw_val, raw_test = predict(booster, idx_val), predict(booster, idx_test)
qp, qo = fit_quantile_map(raw_val, ds['ltg'].isel(time=idx_val).values)
print(f"Mean strokes per cell and window in the validation years: LightGBM {raw_val.mean():.4f}, observed "
      f"{y_all[idx_val].mean():.4f} (before calibration; close = the weighting of the sampled rows works)", flush=True)
cal = lambda r: np.interp(r, qp, qo).reshape(r.shape).astype('float32')
save(OUT('_predictions.nc'), cal(raw_test), raw_test, idx_test)
save(OUT('_predictions_val.nc'), cal(raw_val), raw_val, idx_val, {'role': 'validation'})
if len(idx_extra):
    raw_ex = predict(booster, idx_extra)
    save(OUT('_predictions_extra.nc'), cal(raw_ex), raw_ex, idx_extra, {'prediction_years': json.dumps(ex_years)})

# ── scores on the validation years (the test year only with --show-test), next to the U-Net ────────
obs_val = y_all[idx_val]
fields = {f'LightGBM ({args.features})': cal(raw_val)}
unet_val = os.path.join(DATA_DIR, f"unet_{AGG}h_poisson{cfg['INPUT_TAG']}_{SEASON}_predictions_val.nc")
if os.path.exists(unet_val):
    with xr.open_dataset(unet_val) as u:
        if np.array_equal(u.time.values, ds.time.values[idx_val]):
            fields['U-Net (same inputs)'] = np.nan_to_num(u['pred_count'].values.astype('float32'))
score_table(f'Validation {VAL_YEARS}', obs_val, fields, ds.time.values[idx_val])
if args.show_test:
    obs_te = y_all[idx_test]
    fields = {f'LightGBM ({args.features})': cal(raw_test)}
    unet_te = unet_val.replace('_predictions_val.nc', '_predictions.nc')
    if os.path.exists(unet_te):
        with xr.open_dataset(unet_te) as u:
            if np.array_equal(u.time.values, ds.time.values[idx_test]):
                fields['U-Net (same inputs)'] = np.nan_to_num(u['pred_count'].values.astype('float32'))
    score_table(f'TEST {TEST_YEARS}', obs_te, fields, ds.time.values[idx_test])
else:
    print(f"\n  Test year {TEST_YEARS}: predictions saved, scores not shown (--show-test, once, for the final model)")

shap_importance(booster)
print(f"Done in {time.time() - t0:.0f} s", flush=True)
